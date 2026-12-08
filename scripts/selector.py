#!/usr/bin/env python3
"""Target selection + product-readiness scoring.

The engine's job is to pick the ONE AutoScout-generated repo with the most
future growth and drive it to a product-level system, one substantial step per
run. This module owns the deterministic halves of that:

  * agent classification — is this repo actually an agent-based system?
  * growth scoring — multi-source, cached, failure-tolerant internet signals
    (GitHub momentum, Hacker News, Stack Overflow, arXiv)
  * the light product-readiness checklist — the sanity gate the model's own
    plan is checked against.

Nothing here trusts the model: the model proposes the next productization
step, but the checklist/readiness and the growth ranking are computed from
real files and real API responses. Every network source is failure-tolerant —
one dead API must not kill a run, it just contributes no signal.
"""

import json
import math
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone

GITHUB_API = "https://api.github.com"
STACKEXCHANGE_API = "https://api.stackexchange.com/2.3"
ARXIV_API = "http://export.arxiv.org/api/query"
HN_API = "https://hn.algolia.com/api/v1/search_by_date"
USER_AGENT = "AutoScout-Engine (github.com/sathiya-22/AutoScout-Engine)"

# Growth scores are cached per repo; re-scoring the whole fleet daily would
# burn the GitHub search rate limit (30/min) and the CI time budget for no
# new information.
GROWTH_CACHE_DAYS = 7
# Max repos to (re)score in one run. Selection is incremental: each run with
# no active target scores the next batch, and the best scored repo wins.
GROWTH_BATCH = 25

# A repo is "product level" at this readiness score, or after this many
# passes (a safety valve so a stubborn repo can't hold the engine forever).
PRODUCT_DONE_SCORE = 80.0
MAX_PRODUCT_PASSES = 25

PRODUCT_PLAN = "PRODUCT_PLAN.md"

# Near-definitive agent terms; weak terms need company to count.
_STRONG_AGENT_TERMS = (
    "agent", "agents", "agentic", "llm", "llms", "mcp", "multi-agent",
    "tool call", "tool-call", "function call", "orchestrat", "autonomous",
    "reasoning", "rag",
)
_WEAK_AGENT_TERMS = (
    "prompt", "memory", "eval", "observability", "tracing", "guardrail",
    "sandbox", "checkpoint", "state management", "workflow", "pipeline",
    "inference", "embedding", "vector", "retrieval", "planner", "reflection",
    "token", "tool", "protocol", "integration",
)

# The light sanity checklist. Deliberately coarse — it's a gate, not the plan.
PRODUCT_CHECKLIST = (
    ("packaging", "Packaging (pyproject.toml / setup.py / setup.cfg)"),
    ("deps", "Declared dependencies"),
    ("readme", "README with install + usage"),
    ("tests", "Tests"),
    ("ci", "CI workflow"),
    ("license", "LICENSE"),
    ("cli", "CLI / argument parsing"),
    ("logging", "Logging"),
    ("config", "Configuration / env handling"),
    ("errors", "Error handling"),
    ("docker", "Dockerfile or deploy notes"),
)

# Growth sources, their weights, and the raw scale each is normalized against
# (roughly the value that maps to a full 1.0 for that source).
_GROWTH_WEIGHTS = {
    "github-momentum": 0.40,
    "hackernews": 0.20,
    "stackoverflow": 0.20,
    "arxiv": 0.20,
}
_GROWTH_SCALES = {
    "github-momentum": 200_000.0,   # combined stars of young matching repos
    "hackernews": 5_000.0,          # points + comments over 180 days
    "stackoverflow": 200_000.0,     # questions over 12 months
    "arxiv": 10_000.0,              # papers matched
}

_STOPWORDS = {
    "and", "or", "the", "a", "an", "of", "for", "in", "on", "with", "to",
    "from", "into", "via", "before", "after", "lack", "need", "better",
    "challenges", "difficulty", "high", "low", "robust", "existing",
    "excessive", "unpredictable", "rising", "missing", "support", "issues",
    "issue", "problem", "problems",
}


# ── Agent classification ─────────────────────────────────────────────────────

def classify_agent_repo(entry: dict, readme: str = "") -> dict:
    """Keyword-based agent classification over the topic/name (and README when
    available). Cheap enough to run on every repo every sync — no API calls."""
    text = " ".join([entry.get("topic") or entry.get("name", ""),
                     entry.get("name", ""), readme]).lower()
    strong = sorted({t for t in _STRONG_AGENT_TERMS if t in text})
    weak = sorted({t for t in _WEAK_AGENT_TERMS if t in text})
    score = 3 * len(strong) + len(weak)
    return {"is_agent": bool(strong) or score >= 4,
            "score": score, "strong": strong, "weak": weak}


# ── Growth research (free, failure-tolerant) ─────────────────────────────────

def _keywords(topic: str, limit: int = 4) -> str:
    words = [w for w in re.sub(r"[^a-z0-9 ]", " ", (topic or "").lower()).split()
             if w not in _STOPWORDS and len(w) > 1]
    return " ".join(words[:limit])


def _get_json(url: str, headers: dict | None = None) -> dict | None:
    req = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())
    except Exception as e:
        print(f"  WARN: growth fetch failed: {str(e)[:120]}", file=sys.stderr)
        return None


def _github_momentum(topic: str, gh_token: str) -> dict | None:
    """Young repos matching the topic, by stars — a proxy for rising interest.
    One search call, no pagination."""
    q = _keywords(topic)
    if not q:
        return None
    since = (datetime.now(timezone.utc) - timedelta(days=365)).strftime("%Y-%m-%d")
    params = urllib.parse.urlencode({
        "q": f"{q} in:name,description,readme created:>{since} stars:>5",
        "sort": "stars", "order": "desc", "per_page": 20,
    })
    headers = {"Accept": "application/vnd.github+json"}
    if gh_token:
        headers["Authorization"] = f"token {gh_token}"
    data = _get_json(f"{GITHUB_API}/search/repositories?{params}", headers)
    items = (data or {}).get("items", [])
    if not items:
        return None
    total_stars = sum(r.get("stargazers_count", 0) for r in items)
    return {"source": "github-momentum",
            "raw": float(total_stars + 10 * len(items)),
            "detail": f"{len(items)} young repo(s), {total_stars:,} combined stars"}


def _hn_signals(topic: str, gh_token: str = "") -> dict | None:
    q = _keywords(topic)
    if not q:
        return None
    since_ts = int((datetime.now(timezone.utc) - timedelta(days=180)).timestamp())
    params = urllib.parse.urlencode({
        "query": q, "tags": "story",
        "numericFilters": f"created_at_i>{since_ts}", "hitsPerPage": 20,
    })
    data = _get_json(f"{HN_API}?{params}")
    hits = (data or {}).get("hits", [])
    if not hits:
        return None
    points = sum((h.get("points") or 0) + (h.get("num_comments") or 0) for h in hits)
    return {"source": "hackernews", "raw": float(points),
            "detail": f"{len(hits)} story/stories, {points:,} points+comments"}


def _stackoverflow_signals(topic: str, gh_token: str = "") -> dict | None:
    q = _keywords(topic, limit=3)
    if not q:
        return None
    since = int((datetime.now(timezone.utc) - timedelta(days=365)).timestamp())
    params = urllib.parse.urlencode({
        "order": "desc", "sort": "creation", "q": q,
        "site": "stackoverflow", "pagesize": 1, "fromdate": since,
    })
    data = _get_json(f"{STACKEXCHANGE_API}/search/advanced?{params}")
    total = (data or {}).get("total") or 0
    if not total:
        return None
    return {"source": "stackoverflow", "raw": float(total),
            "detail": f"{total:,} question(s) in 12 months"}


def _arxiv_signals(topic: str, gh_token: str = "") -> dict | None:
    q = _keywords(topic, limit=3)
    if not q:
        return None
    params = urllib.parse.urlencode({
        "search_query": f"all:{q}", "start": 0, "max_results": 1,
        "sortBy": "submittedDate", "sortOrder": "descending",
    })
    # arXiv asks for ~3s between requests; 1s keeps a batch polite without
    # slowing a single-repo run noticeably.
    time.sleep(1.0)
    req = urllib.request.Request(f"{ARXIV_API}?{params}",
                                 headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            xml = resp.read().decode("utf-8", "replace")
    except Exception as e:
        print(f"  WARN: arxiv fetch failed: {str(e)[:120]}", file=sys.stderr)
        return None
    m = re.search(r"<opensearch:totalResults[^>]*>(\d+)</opensearch:totalResults>", xml)
    if not m:
        return None
    total = int(m.group(1))
    if not total:
        return None
    return {"source": "arxiv", "raw": float(total),
            "detail": f"{total:,} paper(s) matched"}


def research_growth(topic: str, gh_token: str) -> list[dict]:
    """All available growth signals for a topic. Each source is independent:
    a failure returns None and is simply skipped."""
    signals = []
    for fetch in (_github_momentum, _hn_signals, _stackoverflow_signals,
                  _arxiv_signals):
        try:
            s = fetch(topic, gh_token)
        except Exception as e:
            print(f"  WARN: growth source {fetch.__name__} failed: {str(e)[:120]}",
                  file=sys.stderr)
            s = None
        if s:
            signals.append(s)
    return signals


def compute_growth_score(signals: list[dict]) -> float:
    """Weighted 0-100 composite over whatever sources returned. Missing sources
    are renormalized out rather than scored as zero — an unavailable API must
    not masquerade as 'no growth'."""
    if not signals:
        return 0.0
    total_w = sum(_GROWTH_WEIGHTS.get(s["source"], 0.0) for s in signals)
    if total_w <= 0:
        return 0.0
    score = 0.0
    for s in signals:
        w = _GROWTH_WEIGHTS.get(s["source"], 0.0)
        scale = _GROWTH_SCALES.get(s["source"], 1.0)
        norm = min(1.0, math.log1p(max(0.0, s.get("raw", 0.0))) / math.log1p(scale))
        score += w * norm
    return round(100.0 * score / total_w, 2)


# ── Selection ────────────────────────────────────────────────────────────────

def _classify_all(registry: list[dict], today: date) -> None:
    for e in registry:
        c = classify_agent_repo(e)
        e.setdefault("is_agent", c["is_agent"])
        e.setdefault("agent_score", c["score"])
        e["agent_scored_at"] = today.isoformat()


def _score_stale(candidates: list[dict], gh_token: str, today: date,
                 batch: int = GROWTH_BATCH) -> None:
    stale = [e for e in candidates
             if not e.get("growth_scored_at")
             or (today - date.fromisoformat(e["growth_scored_at"])).days > GROWTH_CACHE_DAYS]
    for e in stale[:batch]:
        signals = research_growth(e.get("topic") or e.get("name", ""), gh_token)
        e["growth_score"] = compute_growth_score(signals)
        e["growth_scored_at"] = today.isoformat()
        e["growth_sources"] = [s["source"] for s in signals]
        e["growth_detail"] = "; ".join(s.get("detail", "") for s in signals) or "(no signals)"


def pick_target(registry: list[dict], gh_token: str,
                today: date | None = None) -> dict | None:
    """Choose the repo to productize.

    While a target is selected and not yet product-level, it is kept (no new
    research, no re-ranking — the engine is all-in on it). Otherwise the next
    batch of agent repos is growth-scored and the highest score wins.
    """
    today = today or date.today()
    _classify_all(registry, today)

    active = [e for e in registry
              if e.get("selected") and not e.get("product_done")]
    if active:
        return max(active, key=lambda e: e.get("growth_score", 0.0))

    candidates = [e for e in registry
                  if e.get("is_agent") and not e.get("product_done")]
    _score_stale(candidates, gh_token, today)
    scored = [e for e in candidates if e.get("growth_score") is not None]
    if not scored:
        return None
    winner = max(scored, key=lambda e: (e.get("growth_score", 0.0),
                                        e.get("stars", 0)))
    winner["selected"] = True
    winner["product_started"] = today.isoformat()
    return winner


# ── Product readiness (light sanity checklist) ───────────────────────────────

def _source_blob(files: dict[str, str]) -> str:
    return "\n".join(c for p, c in files.items()
                     if p.endswith(".py") and not p.startswith(("research/", "eval/"))
                     ).lower()


def readiness(files: dict[str, str]) -> dict:
    """Deterministic product-readiness score from the actual files. The model
    decides *what* to do; this decides whether it's done."""
    names = set(files)
    blob = _source_blob(files)
    checks = {
        "packaging": bool(names & {"pyproject.toml", "setup.py", "setup.cfg"}),
        "deps": bool(names & {"requirements.txt", "pyproject.toml",
                              "package.json", "go.mod"}),
        "readme": "README.md" in names and len(files.get("README.md", "")) >= 200,
        "tests": any(p.startswith(("test", "tests/")) or "/test" in p
                     or p.endswith("_test.py") for p in names),
        "ci": any(p.startswith(".github/workflows/") for p in names),
        "license": bool(names & {"LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING"}),
        "cli": any(m in blob for m in ("argparse", "typer", "click", "fire",
                                       "sys.argv")),
        "logging": any(m in blob for m in ("import logging", "loguru",
                                           "structlog", "logger")),
        "config": any(m in blob for m in ("os.environ", "dotenv", "pydantic",
                                          "configparser", ".env")),
        "errors": ("try:" in blob and "except" in blob),
        "docker": ("Dockerfile" in names
                   or "docker" in files.get("README.md", "").lower()),
    }
    score = round(100.0 * sum(checks.values()) / len(checks), 1)
    return {"score": score, "checks": checks,
            "missing": [k for k, v in checks.items() if not v]}


# ── Product plan (engine-managed checklist + model's dated log) ──────────────

def split_product_plan(plan_text: str) -> str:
    """The '## Log' body of an existing plan (everything the model appended)."""
    if not plan_text:
        return ""
    if "## Log" in plan_text:
        return plan_text.split("## Log", 1)[1].strip("\n")
    return plan_text.strip("\n")


def extract_new_plan_line(old_log: str, model_plan: str, today: str) -> str:
    """Only genuinely-new lines dated today — same 'don't trust the model to
    reproduce history' pattern as sanitize_log()."""
    old_lines = set((old_log or "").splitlines())
    return "\n".join(line for line in (model_plan or "").splitlines()
                     if line.strip() and line not in old_lines and today in line)


def compose_product_plan(files: dict[str, str], old_log: str, new_line: str,
                         pass_num: int, target_name: str = "") -> str:
    r = readiness(files)
    lines = ["# Product Plan", ""]
    if target_name:
        lines += [f"Target: {target_name}", ""]
    lines += [f"Readiness: {r['score']:.0f}/100 "
              f"(product level at {PRODUCT_DONE_SCORE:.0f})", "", "## Checklist"]
    for key, label in PRODUCT_CHECKLIST:
        lines.append(f"- [{'x' if r['checks'][key] else ' '}] {label}")
    lines += ["", "## Log"]
    body = (old_log or "").strip("\n")
    new_line = (new_line or "").strip("\n")
    if new_line:
        body = f"{body}\n{new_line}" if body else new_line
    if body:
        lines.append(body)
    return "\n".join(lines) + "\n"


def plan_summary_line(line: str) -> str:
    """Trim a plan bullet to a commit-summary-friendly string."""
    text = (line or "").strip().splitlines()
    text = text[0] if text else ""
    text = re.sub(r"^-\s*", "", text)
    text = re.sub(r"^\d{4}-\d{2}-\d{2}:\s*", "", text)
    return text.strip()[:72] or "product pass"
