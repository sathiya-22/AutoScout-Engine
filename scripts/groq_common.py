#!/usr/bin/env python3
"""Shared helpers for AutoScout-Engine: Groq call wrapper + file-section
parsing (same '=== path ===' convention AutoScout-Lab uses).

Model: openai/gpt-oss-120b. The previous model, llama-3.3-70b-versatile, was
shut down by Groq for free/developer-tier keys on 2026-08-16 — every
scheduled run after that failed fast with a model error until GitHub
auto-disabled the workflow. gpt-oss-120b is Groq's recommended replacement
and is available on the free tier. It is a reasoning model, so reasoning_effort
is pinned low to keep reasoning tokens from crowding out the code the engine
asked for, and the non-deprecated max_completion_tokens parameter is used.

Free-tier budget for this model: 8K TPM, 1K RPD, 30 RPM. That TPM is *lower*
than the retired model's 12K, so the prompt/context caps in advance_repo.py
are deliberately tight — one request's input+output must stay under ~8K tokens.
"""

import json
import re
import sys
import time
import urllib.error
import urllib.request

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "openai/gpt-oss-120b"
# gpt-oss reasons by default; "low" keeps reasoning tokens from eating the
# output budget the actual code has to fit into.
REASONING_EFFORT = "low"
_REASONING_MODEL_PREFIXES = ("openai/gpt-oss", "qwen/")
MAX_RETRIES = 2
RETRY_BASE_SEC = 20  # back-off: 20s, 40s


def parse_sections(raw: str) -> dict[str, str]:
    """Parse '=== path ===\\ncontent' sections into {path: content}.

    Paths come from model output, so absolute paths and '..' components are
    dropped — they would escape the temp checkout these files get written to."""
    files: dict[str, str] = {}
    pattern = r"=== ([\w./\-]+) ===\n(.*?)(?==== [\w./\-]+ ===|\Z)"
    for match in re.finditer(pattern, raw, re.DOTALL):
        path = match.group(1).strip()
        if path.startswith("/") or ".." in path.split("/"):
            print(f"  WARN: skipping unsafe path from model output: {path!r}",
                  file=sys.stderr)
            continue
        files[path] = match.group(2).strip()
    return files


def broken_python_files(files: dict[str, str]) -> list[str]:
    """Names of .py files in the set that fail to even compile — the
    cheapest possible 'did the model write valid code' check."""
    broken = []
    for path, content in files.items():
        if path.endswith(".py"):
            try:
                compile(content, path, "exec")
            except SyntaxError as e:
                print(f"  WARN: {path} has a syntax error: {e}", file=sys.stderr)
                broken.append(path)
    return broken


def _is_transient(err: str) -> bool:
    if any(x in err for x in ("404", "403", "401")):
        return False
    # A 413 naming "tokens per minute" is a rolling-60s-window collision —
    # e.g. multiple Groq calls (eval harness propose, main call, research
    # propose/interpret, judge score) landing within the same window — not
    # a single request permanently too big for the model. A short wait
    # clears it, same as a 429; real "request too large" 413s from one
    # oversized payload don't mention TPM and fall through to non-transient.
    # (gpt-oss-120b's free-tier TPM is only 8K, so this window matters more
    # than it did on the retired 12K model.)
    if "413" in err and "tokens per minute" in err.lower():
        return True
    keywords = ("429", "503", "rate limit", "overloaded", "unavailable", "retry")
    return any(k.lower() in err.lower() for k in keywords)


def call_groq(api_key: str, prompt: str, system: str, max_tokens: int) -> str:
    """One prompt -> response text via Groq's OpenAI-compatible endpoint."""
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        # max_tokens is deprecated in Groq's API; max_completion_tokens is
        # the current parameter (and the only one gpt-oss documents).
        "max_completion_tokens": max_tokens,
        "temperature": 0.5,
    }
    if MODEL.startswith(_REASONING_MODEL_PREFIXES):
        payload["reasoning_effort"] = REASONING_EFFORT
    body = json.dumps(payload).encode()

    for attempt in range(1, MAX_RETRIES + 1):
        req = urllib.request.Request(GROQ_API_URL, data=body, method="POST")
        req.add_header("Authorization", f"Bearer {api_key}")
        req.add_header("Content-Type", "application/json")
        req.add_header("Accept", "application/json")
        # Groq's endpoint sits behind Cloudflare, which blocks urllib's
        # default "Python-urllib/x.x" User-Agent as a bot signature (403,
        # error code 1010) — a normal-looking UA clears it.
        req.add_header("User-Agent", "Mozilla/5.0 (compatible; AutoScout-Engine/1.0)")
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read())
                text = data["choices"][0]["message"]["content"]
                if not text:
                    raise RuntimeError("empty response")
                return text
        except urllib.error.HTTPError as e:
            err_body = e.read().decode(errors="replace")[:300]
            err = f"{e.code} {err_body}"
        except Exception as e:
            err = str(e)

        if _is_transient(err) and attempt < MAX_RETRIES:
            wait = RETRY_BASE_SEC * (2 ** (attempt - 1))
            print(f"  Transient error (attempt {attempt}/{MAX_RETRIES}), "
                 f"retrying in {wait}s... [{err[:150]}]", flush=True)
            time.sleep(wait)
        else:
            print(f"  Groq call failed after {attempt} attempt(s): {err[:200]}",
                 file=sys.stderr)
            break

    raise RuntimeError("Groq API call exhausted retries")
