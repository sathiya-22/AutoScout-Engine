# AutoScout-Engine

The "engine" to [AutoScout-Lab](https://github.com/sathiya-22/AutoScout-Lab)'s
"fuel." AutoScout-Lab generates a new agentic-AI prototype repo every day.
This repo runs a separate, *deeper* strategy: it scans the generated repos,
finds the agent-based ones, picks the single technology with the most future
growth (measured from the internet), and then builds that repo into a
product-level system — one substantial, verified step per day — before moving
on to the next winner.

## Why a separate repo, and why Groq

- **Separate from AutoScout-Lab** so the two systems don't compete for the
  same budget or step on each other's commits.
- **Powered by Groq** instead of Gemini — its free tier renews every day
  (unlike a one-time credit pool), so this can run indefinitely without ever
  needing a manual top-up.
- **Model: `openai/gpt-oss-120b`**. The engine makes only a handful of calls
  a day, so raw request quota was never the constraint — code judgment is.
  This is Groq's recommended replacement for `llama-3.3-70b-versatile`,
  which Groq **shut down for free/developer-tier keys on 2026-08-16**; every
  scheduled run after that failed fast until GitHub auto-disabled the
  workflow. `gpt-oss-120b` is a reasoning model on a free-tier budget of
  **8K TPM / 1K RPD / 30 RPM**, so `reasoning_effort` is pinned `low` and the
  prompt/context caps in `advance_repo.py` are deliberately tight. (An early
  live run on a weaker model produced a real regression — a working Gemini
  API call replaced with a hardcoded stub — plus a fabricated log entry,
  which is why model quality still wins over quota headroom here.)
- **Runs daily** — since Groq's quota resets every day, there's no scarcity
  reason to throttle the cadence the way NVIDIA's one-time pool would have
  required.
- **Fails safe** — a pass that can't complete is recorded against that repo
  (`last_attempt` / `consecutive_failures`) and the rotation moves on, so one
  bad repo can't stall the whole fleet. A change that fails sandbox
  verification, or that regresses the frozen eval score, is aborted rather
  than pushed.

## How a cycle works (default: productize)

1. Sync the local repo registry against GitHub's actual repo list (adds any
   AutoScout-generated repo not yet tracked, drops any deleted).
2. Classify every repo as agent-based or not — keyword scoring over its
   topic/name, free and API-free.
3. Growth-score the agent repos from several free sources: GitHub momentum
   (young matching repos by stars), Hacker News, Stack Overflow question
   volume, and arXiv paper counts. Scores are cached for 7 days and only the
   next batch is researched per run, so a growing fleet doesn't blow the API
   rate limits or the CI time budget.
4. Pick the highest-growth agent repo that isn't already product-level. While
   one is selected the engine is all-in on it — no re-ranking, no scanning.
5. Compute a deterministic product-readiness report (packaging, deps, README,
   tests, CI, license, CLI, logging, config, error handling, Docker).
6. Ask Groq's `openai/gpt-oss-120b` for ONE next step that most raises
   readiness, and implement it — with the same anti-stubbing guardrails and
   sandbox verification as before.
7. Push to that repo's `main` and record the step in its `PRODUCT_PLAN.md`.
8. When readiness reaches 80/100 (or the pass cap is hit), mark it
   product-level and select the next winner on the following run.

Legacy mode: set `AUTOSCOUT_MODE=advance` to restore the old round-robin
"advance the most-overdue repo" pass.

## Setup

This repo needs two secrets, plus one optional (add via Settings → Secrets
and variables → Actions → New repository secret — never paste them anywhere
else):

- `SCOUT_PAT` — a GitHub PAT with `repo` scope (same one AutoScout-Lab uses)
- `GROQ_API_KEY` — a free key from [console.groq.com](https://console.groq.com)
  (sign up, go to API Keys, create one — no credit card needed)
- `GROQ_RESEARCH_API_KEY` — *(optional)* a second free key. Enables the
  eval-harness stage; without it that stage is skipped and the core
  productization pass still runs.

Modes: `AUTOSCOUT_MODE=productize` (default) selects and productizes the
highest-growth agent repo; `AUTOSCOUT_MODE=advance` runs the legacy
round-robin advancement pass.

## State

[`state/registry.jsonl`](state/registry.jsonl) tracks every repo this engine
knows about: whether it's agent-based, its cached growth score and the signals
behind it, whether it's the selected target, its productization pass count and
readiness, and — for repos whose pass aborted — the last attempt and
consecutive-failure count. It's independent from AutoScout-Lab's own
`repos/registry.jsonl` — same discovery method (GitHub repos whose
description starts with `AutoScout AI-generated prototype:`), kept separate
on purpose so neither system depends on the other's internals.
