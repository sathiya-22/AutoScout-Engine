# AutoScout-Engine

The "engine" to [AutoScout-Lab](https://github.com/sathiya-22/AutoScout-Lab)'s
"fuel." AutoScout-Lab generates a new agentic-AI prototype repo every day and
gives each one small daily increments. This repo runs a separate, *deeper*
pass: it researches what's currently happening around a repo's specific
problem, then advances that repo toward it — a real upgrade, not just a
small tweak.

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

## How a cycle works

1. Sync the local repo registry against GitHub's actual repo list (adds any
   AutoScout-generated repo not yet tracked, drops any deleted).
2. Pick the ONE repo most overdue for review — never-touched repos first
   (oldest created), then oldest-last-touched (a completed review or a
   recorded failed attempt both count as a touch).
3. Fetch that repo's current files (capped to fit the model's token budget).
4. Research signals specific to that repo's problem — targeted Hacker News
   and GitHub searches (free, no Groq tokens spent) — so the model isn't
   reasoning from training-data knowledge alone.
5. Ask Groq's `openai/gpt-oss-120b` to combine that research with its
   own knowledge and propose ONE substantial advancement — with explicit
   guardrails against faking/stubbing out real functionality and against
   inventing log history that didn't happen.
6. Commit the change straight to that repo's `main`, and log it in that
   repo's own `ADVANCEMENT_LOG.md`.

## Setup

This repo needs two secrets, plus one optional (add via Settings → Secrets
and variables → Actions → New repository secret — never paste them anywhere
else):

- `SCOUT_PAT` — a GitHub PAT with `repo` scope (same one AutoScout-Lab uses)
- `GROQ_API_KEY` — a free key from [console.groq.com](https://console.groq.com)
  (sign up, go to API Keys, create one — no credit card needed)
- `GROQ_RESEARCH_API_KEY` — *(optional)* a second free key. Enables the
  research-benchmark and eval-harness stages; without it those stages are
  skipped and the core advancement pass still runs.

## State

[`state/registry.jsonl`](state/registry.jsonl) tracks every repo this engine
knows about, when it last reviewed each one, and — for repos whose pass
aborted — the last attempt and consecutive-failure count that keep the
rotation moving. It's independent from AutoScout-Lab's own
`repos/registry.jsonl` — same discovery method (GitHub repos whose
description starts with `AutoScout AI-generated prototype:`), kept separate
on purpose so neither system depends on the other's internals.
