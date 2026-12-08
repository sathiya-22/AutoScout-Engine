#!/usr/bin/env python3
"""AutoScout-Engine: deep advancement + productization.

Default mode (`AUTOSCOUT_MODE=productize`, the default): selector.pick_target
chooses the ONE agent-based repo with the most measured future growth
(GitHub momentum + Hacker News + Stack Overflow + arXiv, cached), and
productize.run_productize drives that repo toward a product-level system one
substantial step per run, tracking a deterministic readiness checklist in the
repo's PRODUCT_PLAN.md. When it's product-level, the next winner is selected.

Legacy mode (`AUTOSCOUT_MODE=advance`): each run picks the ONE repo most
overdue for review, researches what's currently happening around that repo's
SPECIFIC problem (targeted HN + GitHub searches — free, no Groq tokens
spent), and asks Groq's openai/gpt-oss-120b to combine that research with its
own knowledge to propose and directly implement ONE substantial advancement.
Commits straight to the repo's main and logs it in its ADVANCEMENT_LOG.md.

Runs daily. The model is a reasoning model on a free-tier 8K-TPM budget, so
the context caps below are deliberately tight and reasoning_effort is pinned
low (see groq_common.py). Before pushing, candidate files run through a
sandboxed runtime check (verify.py) — not just "does it parse" but "does it
actually run" — with up to 2 model-driven fix attempts if it doesn't. A pass
still broken after retries aborts without pushing rather than degrading a
working repo.

A failed pass is recorded in the registry (last_attempt / consecutive_failures)
so ONE persistently-failing repo can't stall the whole fleet — the next run
moves on and the repo is retried after the rest of the rotation. Without
this, a single bad repo (or a retired model) blocks every subsequent run
forever, which is exactly how the daily workflow died in Aug 2026.
"""

import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import eval_harness
import selector
from digest import update_section
from groq_common import MODEL, broken_python_files, call_groq, parse_sections
from registry import pick_due_repo, save_registry, sync_registry
from research import RESEARCH_LOG, run_research_stage
from verify import verify_python_repo

MAX_VERIFY_RETRIES = 2

FIX_TEMPLATE = """\
Your previous output for this file set failed verification.

Error: {error}

Current files (these are what you just wrote — the bug is somewhere in here):
{file_dump}

Fix ONLY what's needed to resolve this error. Output the corrected file(s) \
in EXACTLY this form (only files you're changing, real filename \
substituted in, never the literal word "path"):

=== <filename-or-relative-path> ===
<the file's full corrected content>

No markdown fences inside file content. Be concise.
"""

GITHUB_API = "https://api.github.com"
# gpt-oss-120b's free tier is 8K TPM *per request* (input + output + any
# reasoning tokens). These caps keep one call comfortably under that: ~12K
# chars of file content ≈ 3K tokens, plus system/template/research ≈ 1.5K,
# plus the output budget below.
MAX_OUTPUT_TOKENS = 2500

MAX_FILES_READ = 12
MAX_FILE_BYTES = 6_000
MAX_CONTEXT_CHARS = 12_000
# Engine-managed logs are fetched separately (see fetch_repo_context) under
# this larger cap, so a long ADVANCEMENT_LOG can never be dropped from the
# context — sanitize_log() needs the real prior history to avoid silently
# truncating it.
MAX_LOG_BYTES = 40_000

ADVANCEMENT_LOG = "ADVANCEMENT_LOG.md"
# Files this engine writes itself and reads back as ground truth.
ENGINE_LOGS = (ADVANCEMENT_LOG, RESEARCH_LOG)
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build"}
SKIP_EXTS = (".png", ".jpg", ".jpeg", ".gif", ".ico", ".woff", ".woff2", ".lock")
# research.py's benchmark scripts and eval_harness.py's frozen harness are
# read separately by those modules directly off the fetched `files` dict —
# they don't need to also ride along in the advancement prompt's own file
# dump. A repo that's had many maturation + research + eval cycles can
# accumulate enough of these to blow past Groq's 12,000 TPM limit on its
# own (a real incident: 2026-07-29/30, this exact repo, 413 "Request too
# large") without adding anything the model needs for its actual decision.
PROMPT_DUMP_EXCLUDE_PREFIXES = ("research/", "eval/")
USER_AGENT = "AutoScout-Engine (github.com/sathiya-22/AutoScout-Engine)"


class PassAborted(Exception):
    """Raised when this pass can't complete. main() records the attempt so a
    single persistently-failing repo can't stall the whole daily rotation."""


def _abort(msg: str) -> None:
    raise PassAborted(msg)


def _record_failure(entry: dict, registry: list[dict]) -> None:
    """Mark this repo as attempted so pick_due_repo moves past it. Best-effort:
    a registry write failure must not mask the original error."""
    entry["last_attempt"] = date.today().isoformat()
    entry["consecutive_failures"] = entry.get("consecutive_failures", 0) + 1
    try:
        save_registry(registry)
    except Exception as e:
        print(f"  WARN: could not persist failure record: {e}", file=sys.stderr)


def _redact_token(text: str, token: str) -> str:
    """Keep the PAT out of exception messages / logs — the clone URL embeds
    it, and a CalledProcessError prints its command line."""
    return text.replace(token, "***") if token else text


# ── GitHub helpers ───────────────────────────────────────────────────────────

def _gh(method: str, path: str, token: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"{GITHUB_API}{path}", data=data, method=method)
    req.add_header("Authorization", f"token {token}")
    req.add_header("Accept", "application/vnd.github+json")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise RuntimeError(f"GitHub API {method} {path} failed: {e.code} "
                           f"{e.read().decode()[:300]}") from e


def get_authenticated_user(token: str) -> str:
    return _gh("GET", "/user", token)["login"]


def _fetch_blob(full_name: str, sha: str, token: str) -> str | None:
    blob = _gh("GET", f"/repos/{full_name}/git/blobs/{sha}", token)
    if not blob:
        return None
    try:
        return base64.b64decode(blob["content"]).decode("utf-8")
    except (UnicodeDecodeError, ValueError):
        return None


def fetch_repo_context(full_name: str, token: str) -> dict[str, str] | None:
    tree = _gh("GET", f"/repos/{full_name}/git/trees/main?recursive=1", token)
    if not tree:
        return None
    items = tree.get("tree", [])
    log_items = [i for i in items
                 if i["type"] == "blob" and i["path"] in ENGINE_LOGS]
    files: dict[str, str] = {}
    total = 0
    for item in items:
        if item["type"] != "blob":
            continue
        path = item["path"]
        if any(part in SKIP_DIRS for part in path.split("/")):
            continue
        # research/*.py are this engine's own benchmark scripts. Nothing
        # reads them back (the research stage proposes a fresh one each pass),
        # but they accumulate and — since the tree is walked in path order —
        # could crowd main.py out of the file/char budget on a mature repo.
        if path.startswith("research/"):
            continue
        # Engine-managed logs are fetched separately below under a larger
        # cap, so a long ADVANCEMENT_LOG is never dropped from the context.
        if path in ENGINE_LOGS:
            continue
        if path.endswith(SKIP_EXTS):
            continue
        if item.get("size", 0) > MAX_FILE_BYTES:
            continue
        if len(files) >= MAX_FILES_READ or total >= MAX_CONTEXT_CHARS:
            break
        content = _fetch_blob(full_name, item["sha"], token)
        if content is None:
            continue
        files[path] = content
        total += len(content)

    for item in log_items:
        if item.get("size", 0) > MAX_LOG_BYTES:
            continue
        content = _fetch_blob(full_name, item["sha"], token)
        if content is not None:
            files[item["path"]] = content
    return files


# ── Research (free — no Groq tokens spent) ──────────────────────────────────

def _get_json(url: str, headers: dict | None = None):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())
    except Exception as e:
        print(f"  WARN: research fetch failed: {str(e)[:120]}", file=sys.stderr)
        return None


RESEARCH_STOPWORDS = {
    "and", "or", "the", "a", "an", "of", "for", "in", "on", "with", "to",
    "from", "into", "via", "before", "after", "lack", "need", "better",
    "challenges", "difficulty", "high", "low", "robust", "existing",
    "excessive", "unpredictable", "rising",
}


def research_keywords(topic: str) -> str:
    """Boil an auto-generated problem title down to its searchable core.

    Searching the full literal title ('lack of robust tools for ai agents
    to interact with office files') matches almost nothing; its keyword
    core ('ai agents office files') actually finds related work."""
    words = [w for w in re.sub(r"[^a-z0-9 ]", " ", topic.lower()).split()
             if w not in RESEARCH_STOPWORDS and len(w) > 1]
    return " ".join(words[:4])


def research_topic(topic: str, gh_token: str) -> list[dict]:
    """Targeted HN + GitHub signals for this repo's SPECIFIC problem, not
    the general agentic-AI space — grounds the advancement in what's
    currently happening around that exact idea.

    Tries the specific (up to 4 keyword) query first; if that ANDed query
    matches nothing, falls back once to a broader 2-keyword query rather
    than handing the model an empty research section."""
    query = research_keywords(topic)
    signals = _search_signals(query, gh_token)
    if not signals and len(query.split()) > 2:
        fallback = " ".join(query.split()[:2])
        print(f"Query      : {query!r} found nothing — retrying as {fallback!r}")
        signals = _search_signals(fallback, gh_token)
    return signals


def _search_signals(query: str, gh_token: str) -> list[dict]:
    since_ts = int((datetime.now(timezone.utc) - timedelta(days=120)).timestamp())
    print(f"Query      : {query!r}")
    signals = []

    params = urllib.parse.urlencode({
        "query": query, "tags": "story",
        "numericFilters": f"created_at_i>{since_ts}", "hitsPerPage": 8,
    })
    data = _get_json(f"https://hn.algolia.com/api/v1/search_by_date?{params}")
    for hit in (data or {}).get("hits", []):
        signals.append({
            "source": "hackernews",
            "title": hit.get("title") or "",
            "url": f"https://news.ycombinator.com/item?id={hit['objectID']}",
            "score": (hit.get("points") or 0) + (hit.get("num_comments") or 0),
        })

    headers = {"Accept": "application/vnd.github+json"}
    if gh_token:
        headers["Authorization"] = f"token {gh_token}"
    # name/description only — README matching drags in mega "awesome list"
    # repos that mention everything; the star cap filters the same noise.
    params = urllib.parse.urlencode({
        "q": f"{query} in:name,description stars:10..50000",
        "sort": "stars", "order": "desc", "per_page": 8,
    })
    data = _get_json(f"https://api.github.com/search/repositories?{params}", headers)
    for r in (data or {}).get("items", []):
        signals.append({
            "source": "github-repo",
            "title": f"{r['full_name']}: {r.get('description') or ''}".strip(": "),
            "url": r.get("html_url") or "",
            "score": r.get("stargazers_count", 0),
        })

    signals = [s for s in signals if s["title"] and s["url"]]
    signals.sort(key=lambda s: -s["score"])
    return signals[:8]


# ── Prompt ───────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are AutoScout-Engine, a deep-advancement engineer for agentic-AI "
    "prototypes. Combine the research signals given with your own knowledge "
    "to implement ONE substantial advancement — a real step forward, not a "
    "trivial tweak. Never regenerate the whole project; only output files "
    "you are creating or changing, and never break what already works.\n\n"
    "Hard rules:\n"
    "1. NEVER replace real, working logic (a real API call, a real "
    "computation) with a stub, mock, placeholder, or simulated/fake data — "
    "that is a regression, not an advancement, even if the surrounding code "
    "looks cleaner.\n"
    "2. Only add complexity (e.g. threading, new abstractions) if it "
    "produces a real, measurable benefit — not for appearance.\n"
    "3. The advancement log is exactly what is shown to you. If it says "
    "'none yet', do not invent any prior entries — write ONLY the one new "
    "line, using the exact date given, not a guessed or remembered one.\n"
    "4. If you introduce a new import/package, you MUST also update the "
    "dependency manifest (requirements.txt, package.json, go.mod, etc.) in "
    "the same response — an import with no declared dependency is broken."
)

ADVANCE_TEMPLATE = """\
Repo: {full_name}
Problem: {topic}
Advancement pass: {pass_num}
Today's date (use this exact date in the log, do not guess another one): {today}

Research on this SPECIFIC problem (may be sparse — use your own knowledge too):
{research}

Advancement log so far — this is the COMPLETE history, verbatim, nothing is \
hidden from you:
{advancement_log}

Current files:
{file_dump}

Pick the ONE most valuable substantial advancement (a real feature, better \
architecture, error handling, tests, or catching up to a now-standard \
technique) — bigger than a routine bugfix. Do not remove or fake any \
existing real functionality (see hard rule 1).

Output ONLY changed/new files, one header per file, in EXACTLY this form \
(real filename substituted in, never the literal word "path"):

=== <filename-or-relative-path> ===
<the file's full new content>

You MUST include an updated === {log_name} === with exactly ONE new bullet \
appended, dated {today} — keep every prior line exactly as shown above, and \
do not add any entry that isn't shown above plus this one new one.

No markdown fences inside file content. Be concise.
"""


def _trim_log_for_prompt(log: str, max_lines: int = 40) -> str:
    """Bound the log's share of the prompt. sanitize_log() still receives the
    FULL log (it's the ground truth for preserving history); the model only
    needs the recent tail to avoid repeating the last change."""
    lines = log.splitlines()
    if len(lines) <= max_lines:
        return log
    omitted = len(lines) - max_lines
    return ("\n".join(lines[-max_lines:])
            + f"\n(... {omitted} earlier line(s) omitted here; the full history "
              f"is preserved in the log itself ...)")


def build_prompt(entry: dict, files: dict[str, str], research: list[dict]) -> str:
    advancement_log = files.get(ADVANCEMENT_LOG, "")
    if not advancement_log:
        advancement_log = ("(none yet — this is truly the first advancement "
                           "pass; do not invent any earlier entries.)")
    else:
        advancement_log = _trim_log_for_prompt(advancement_log)
    dump = "\n\n".join(f"----- FILE: {path} -----\n{content}"
                       for path, content in files.items()
                       if not path.startswith(PROMPT_DUMP_EXCLUDE_PREFIXES)
                       and path not in ENGINE_LOGS)
    research_text = "\n".join(f"- [{s['source']}, score {s['score']}] {s['title']} ({s['url']})"
                              for s in research) or "(no strong external signals found)"
    return ADVANCE_TEMPLATE.format(
        full_name=entry["full_name"],
        topic=entry.get("topic", entry["name"]),
        pass_num=entry.get("advancement_passes", 0) + 1,
        today=date.today().isoformat(),
        research=research_text,
        advancement_log=advancement_log,
        file_dump=dump,
        log_name=ADVANCEMENT_LOG,
    )


def sanitize_log(old_log: str, model_log: str, today: str) -> str:
    """Rebuild the log deterministically instead of trusting the model to
    reproduce prior lines unchanged and not invent new ones: keep the real
    old_log verbatim, and append ONLY genuinely-new lines dated today. A
    70B model still fabricated a fake prior entry in testing despite being
    told explicitly not to — prompting alone isn't reliable enough here."""
    old_lines = set(old_log.splitlines())
    new_dated_lines = [line for line in model_log.splitlines()
                      if line.strip() and line not in old_lines and today in line]
    if not new_dated_lines:
        return old_log  # model didn't produce a valid dated line — caller falls back
    return (old_log.rstrip("\n") + "\n" if old_log.strip() else "") + "\n".join(new_dated_lines)


def verify_with_retries(api_key: str, base_files: dict[str, str],
                        edited_files: dict[str, str]) -> tuple[dict[str, str] | None, str]:
    """Sandboxed runtime check against the MERGED view (unchanged repo files
    + this pass's edits) — verifying edited_files alone would miss a change
    that breaks an untouched file that depends on it. Up to
    MAX_VERIFY_RETRIES model-driven fix attempts. Returns
    (verified_edited_subset, reason) on success — only the edited subset is
    ever pushed — or (None, reason) if still broken after all retries."""
    current_edits = edited_files
    for attempt in range(1, MAX_VERIFY_RETRIES + 2):
        merged = {**base_files, **current_edits}
        broken = broken_python_files(current_edits)
        result = ({"ok": False, "reason": f"{broken[0]} doesn't compile"} if broken
                 else verify_python_repo(merged))
        if result["ok"]:
            print(f"  Verify attempt {attempt}: OK ({result['reason']})")
            return current_edits, result["reason"]

        print(f"  Verify attempt {attempt}: FAILED ({result['reason']})")
        if attempt == MAX_VERIFY_RETRIES + 1:
            return None, result["reason"]

        dump = "\n\n".join(f"----- FILE: {p} -----\n{c}" for p, c in merged.items()
                          if p not in ENGINE_LOGS)
        try:
            raw = call_groq(api_key, FIX_TEMPLATE.format(error=result["reason"], file_dump=dump),
                            SYSTEM_PROMPT, max_tokens=MAX_OUTPUT_TOKENS)
        except RuntimeError as e:
            print(f"  Fix attempt failed to call Groq: {e}")
            return None, result["reason"]
        fix = parse_sections(raw)
        if not fix:
            return None, result["reason"]
        current_edits = {**current_edits, **fix}
    return None, "exhausted retries"  # unreachable, satisfies static analysis


def commit_summary(old_log: str, new_log: str) -> str:
    old_lines = set(old_log.splitlines())
    for line in new_log.splitlines():
        if line.strip() and line not in old_lines:
            return line.strip("- ").strip()[:72]
    return "advancement pass"


# ── Apply changes ────────────────────────────────────────────────────────────

def push_advancement(full_name: str, files: dict[str, str], token: str,
                     pass_num: int, summary: str) -> None:
    authed_url = f"https://x-access-token:{token}@github.com/{full_name}.git"
    with tempfile.TemporaryDirectory() as tmp:
        repo_dir = Path(tmp)

        def run(*args: str) -> None:
            subprocess.run(args, cwd=repo_dir, check=True)

        try:
            subprocess.run(["git", "clone", "--depth", "1", "-q", authed_url,
                            str(repo_dir)], check=True)
            run("git", "config", "user.name", "AutoScout Engine")
            run("git", "config", "user.email",
                "autoscout-engine@users.noreply.github.com")

            for filename, content in files.items():
                target = repo_dir / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content + "\n", encoding="utf-8")
                print(f"  wrote {filename}  ({len(content):,} chars)")

            run("git", "add", "-A")
            run("git", "commit", "-q", "-m",
               f"feat(autoscout-engine): advancement pass {pass_num} — {summary} "
               f"(powered by {MODEL})")
            run("git", "push", "-q")
        except subprocess.CalledProcessError as e:
            # The clone URL embeds the PAT; never let it reach logs.
            e.cmd = _redact_token(str(e.cmd), token)
            raise


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    groq_key = os.environ.get("GROQ_API_KEY", "")
    if not groq_key:
        print("ERROR: GROQ_API_KEY is not set.", file=sys.stderr)
        sys.exit(1)

    gh_token = os.environ.get("SCOUT_PAT", "")
    if not gh_token:
        print("ERROR: SCOUT_PAT is not set.", file=sys.stderr)
        sys.exit(1)

    # Dedicated to the research stage + eval-harness judge calls, isolated
    # from the main advancement GROQ_API_KEY's budget above — a separate
    # Groq key/quota, not a separate provider. Optional — both stages are
    # simply skipped if this isn't configured yet.
    research_key = os.environ.get("GROQ_RESEARCH_API_KEY", "")

    print("─── AutoScout-Engine: deep advancement pass ───")
    owner = get_authenticated_user(gh_token)
    registry = sync_registry(owner, gh_token)
    print(f"Registry   : {len(registry)} tracked repo(s)")

    if not registry:
        print("No repos to advance yet.")
        return

    # Default mode: select the highest-growth agent repo and productize it.
    # Set AUTOSCOUT_MODE=advance for the legacy round-robin advancement pass.
    mode = os.environ.get("AUTOSCOUT_MODE", "productize").strip().lower()
    if mode == "productize":
        target = selector.pick_target(registry, gh_token)
        if target is None:
            print("No agent-based repo scored yet — nothing to productize.")
            save_registry(registry)
            return
        save_registry(registry)  # persist scores + selection before the long pass
        print(f"Selected  : {target['full_name']}  "
              f"(growth {target.get('growth_score')}, "
              f"agent score {target.get('agent_score')})")
        print(f"Growth    : {target.get('growth_detail') or '(no signals)'}")
        import productize
        productize.run_productize(registry, target, gh_token, groq_key,
                                  research_key)
        return

    entry = pick_due_repo(registry)
    full_name = entry["full_name"]
    pass_num = entry.get("advancement_passes", 0) + 1
    print(f"Due repo   : {full_name}  (pass {pass_num}, "
         f"last reviewed: {entry.get('last_reviewed') or 'never'})")

    try:
        files = fetch_repo_context(full_name, gh_token)
        if files is None:
            print(f"WARN: {full_name} has no 'main' branch content — "
                 "dropping from registry.", file=sys.stderr)
            registry = [e for e in registry if e["full_name"] != full_name]
            save_registry(registry)
            return

        research = research_topic(entry.get("topic", entry["name"]), gh_token)
        print(f"Research   : {len(research)} signal(s) for '{entry.get('topic')}'")

        original_files = files  # pre-pass snapshot — the freeze-check baseline
        old_log = files.get(ADVANCEMENT_LOG, "")

        before_score = None
        harness_files: dict[str, str] = {}
        if research_key and eval_harness.EVAL_SCRIPT not in files:
            harness_files = eval_harness.propose_eval_harness(
                call_groq, research_key, entry, files) or {}
            if harness_files:
                files = {**files, **harness_files}
                before_score = eval_harness.run_eval(files)
                print(f"  eval harness: created ({eval_harness.EVAL_DATASET}, "
                     f"{eval_harness.EVAL_SCRIPT}) — baseline score {before_score}")
        elif eval_harness.EVAL_SCRIPT in files:
            before_score = eval_harness.run_eval(files)
            print(f"  eval harness: baseline score {before_score}")

        prompt = build_prompt(entry, files, research)

        try:
            raw = call_groq(groq_key, prompt, SYSTEM_PROMPT,
                            max_tokens=MAX_OUTPUT_TOKENS)
        except RuntimeError as e:
            _abort(f"{e} — leaving registry untouched for a retry next cycle.")

        edited = parse_sections(raw)
        if not edited:
            print(raw[:1000], file=sys.stderr)
            _abort("no sections found in model response.")
        edited = eval_harness.freeze_eval_files(edited, original_files)

        verified, reason = verify_with_retries(groq_key, files, edited)
        if verified is None:
            # Pushing broken code would degrade a working repo — abort; the
            # attempt is still recorded so one bad repo can't stall the fleet.
            _abort(f"still broken after {MAX_VERIFY_RETRIES} fix attempt(s) "
                   f"({reason}) — not pushing.")
        edited = verified
        edited.update(harness_files)  # always push a newly-created harness this pass

        after_score = (eval_harness.run_eval({**files, **edited})
                       if before_score is not None else None)
        if eval_harness.is_regression(before_score, after_score):
            _abort(f"eval score regressed ({before_score} -> {after_score}) — "
                   f"not pushing.")

        today = date.today().isoformat()
        model_log = edited.get(ADVANCEMENT_LOG, "")
        new_log = sanitize_log(old_log, model_log, today) if model_log else old_log
        if new_log == old_log:
            # model gave no usable dated line — fall back to a generic one so
            # the log still records that a pass happened
            new_log = (old_log.rstrip("\n") + "\n" if old_log.strip() else "") + \
                     f"- {today}: advancement pass {pass_num} (see commit for details)"
        edited[ADVANCEMENT_LOG] = new_log

        summary = commit_summary(old_log, new_log)

        old_research_log = files.get(RESEARCH_LOG, "")
        if research_key:
            research_files, research_entry = run_research_stage(
                call_groq, research_key, entry, {**files, **edited}, old_research_log,
                today, pass_num)
            if research_entry:
                edited[RESEARCH_LOG] = (old_research_log.rstrip("\n") + "\n\n"
                                        if old_research_log.strip() else "") + research_entry
                edited.update(research_files)
                summary += " + research"
                print(f"  research  : {research_entry.splitlines()[1]}")

        if before_score is not None:
            old_scores_log = files.get(eval_harness.EVAL_SCORES_LOG, "")
            judge = None
            if research_key:
                diff_summary = "\n\n".join(
                    f"--- {p} ---\n{c[:800]}" for p, c in edited.items()
                    if p not in (eval_harness.EVAL_DATASET, eval_harness.EVAL_SCRIPT,
                                eval_harness.EVAL_SCORES_LOG))
                judge = eval_harness.judge_score(call_groq, research_key,
                                                 diff_summary, before_score, after_score)
            edited[eval_harness.EVAL_SCORES_LOG] = eval_harness.append_score_log(
                old_scores_log, today, pass_num, after_score, judge)
            summary += " + eval"
            print(f"  eval score : {before_score} -> {after_score}  (judge: {judge})")

        try:
            push_advancement(full_name, edited, gh_token, pass_num, summary)
        except subprocess.CalledProcessError as e:
            _abort(f"failed to push to {full_name}: {e}")
    except PassAborted as e:
        # Record the attempt so ONE bad repo can't stall the whole fleet: the
        # next run moves on, and this repo is retried after the rest rotate.
        _record_failure(entry, registry)
        print(f"ERROR: {e}", file=sys.stderr)
        print(f"  {full_name} marked attempted "
              f"({entry['consecutive_failures']} consecutive failure(s)); "
              f"the rotation moves on.", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        # Unexpected infra error (GitHub 5xx, disk, ...): still record the
        # attempt so the rotation moves on, then surface the traceback.
        _record_failure(entry, registry)
        print(f"ERROR: unexpected failure: {e}", file=sys.stderr)
        raise

    entry["advancement_passes"] = pass_num
    entry["last_reviewed"] = date.today().isoformat()
    entry["last_attempt"] = date.today().isoformat()
    entry["consecutive_failures"] = 0
    save_registry(registry)

    update_section(gh_token, "advance",
                  f"**Repo**: [{full_name}](https://github.com/{full_name}) — pass {pass_num}\n"
                  f"**Change**: {summary}")

    print(f"\nDone — {full_name} advanced to pass {pass_num}: {summary}")


if __name__ == "__main__":
    main()
