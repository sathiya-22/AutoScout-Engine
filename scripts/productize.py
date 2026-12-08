#!/usr/bin/env python3
"""Productization pass: drive the selected repo toward a product-level system.

Selection (which repo, and why) lives in selector.py. This module does the
daily work on that ONE repo: it shows the model the measured growth case, the
deterministic readiness report and the product plan so far, and asks for ONE
substantial step that raises product readiness — implemented directly, then
sandbox-verified and pushed exactly like an advancement pass.

The model decides *what* the next step is (product_level = "model" in the
product's own terms); the readiness checklist is the light sanity gate that
decides when the repo is done and the engine should pick a new target.
"""

import subprocess
import sys
from datetime import date

import eval_harness
import selector
from advance_repo import (ENGINE_LOGS, MAX_OUTPUT_TOKENS, MAX_VERIFY_RETRIES,
                          PROMPT_DUMP_EXCLUDE_PREFIXES, PassAborted, _abort,
                          _record_failure, fetch_repo_context,
                          push_advancement, verify_with_retries)
from groq_common import call_groq, parse_sections
from registry import save_registry

SYSTEM_PRODUCTIZE_PROMPT = (
    "You are AutoScout-Engine's productization stage. Take the selected repo "
    "ONE substantial step closer to a product-level system: installable, "
    "documented, tested, robust and operable — not a demo script. The next "
    "step should be the one that most raises the readiness report.\n\n"
    "Hard rules:\n"
    "1. NEVER stub, mock, or remove real working functionality — that is a "
    "regression, not productization.\n"
    "2. Implement the next highest-value gap; do not redesign what already "
    "works, and do not attempt the whole checklist in one pass.\n"
    "3. If you add a dependency, update the dependency manifest in the same "
    "response.\n"
    "4. Keep it one coherent, reviewable step.\n"
)

PRODUCTIZE_TEMPLATE = """\
Repo: {full_name}
Product pass: {pass_num}
Today's date (use this exact date in the plan, do not guess another one): {today}

Why this repo was selected (measured growth signals):
{growth_detail}

Readiness report (deterministic, computed from the actual files):
{readiness}

Product plan so far:
{product_plan}

Current files:
{file_dump}

Pick the ONE next step that most raises product readiness and implement it. \
Output ONLY changed/new files, one header per file, in EXACTLY this form:

=== <filename-or-relative-path> ===
<the file's full new content>

You MUST include an updated === {plan_name} === whose "## Log" section has \
exactly ONE new bullet appended, dated {today}; keep every prior log line \
exactly as shown. If the checklist is now satisfied and no further \
productization is warranted, start that bullet with "PRODUCT LEVEL REACHED:".

No markdown fences inside file content. Be concise.
"""


def build_productize_prompt(entry: dict, files: dict[str, str], growth_detail: str,
                            readiness_report: str, product_plan: str,
                            pass_num: int, today: str) -> str:
    dump = "\n\n".join(f"----- FILE: {path} -----\n{content}"
                       for path, content in files.items()
                       if not path.startswith(PROMPT_DUMP_EXCLUDE_PREFIXES)
                       and path not in ENGINE_LOGS)
    return PRODUCTIZE_TEMPLATE.format(
        full_name=entry["full_name"],
        pass_num=pass_num,
        today=today,
        growth_detail=growth_detail or "(no growth signals yet)",
        readiness=readiness_report,
        product_plan=product_plan,
        file_dump=dump,
        plan_name=selector.PRODUCT_PLAN,
    )


def _readiness_report(readiness: dict) -> str:
    missing = ", ".join(readiness["missing"]) or "nothing — consider hardening/polish"
    lines = [f"{readiness['score']:.0f}/100 — missing: {missing}"]
    lines += [f"  [{'x' if readiness['checks'][k] else ' '}] {label}"
              for k, label in selector.PRODUCT_CHECKLIST]
    return "\n".join(lines)


def run_productize(registry: list[dict], entry: dict, gh_token: str,
                   groq_key: str, research_key: str,
                   today: str | None = None) -> None:
    today = today or date.today().isoformat()
    full_name = entry["full_name"]
    pass_num = entry.get("product_passes", 0) + 1
    print(f"Target    : {full_name}  (growth {entry.get('growth_score')}, "
          f"product pass {pass_num})")
    print(f"Growth    : {entry.get('growth_detail') or '(no signals)'}")

    try:
        files = fetch_repo_context(full_name, gh_token)
        if files is None:
            print(f"WARN: {full_name} has no 'main' branch content — "
                  "dropping from registry.", file=sys.stderr)
            registry[:] = [e for e in registry if e["full_name"] != full_name]
            save_registry(registry)
            return

        original_files = files  # pre-pass snapshot — the freeze-check baseline
        old_plan = files.get(selector.PRODUCT_PLAN, "")
        old_log_body = selector.split_product_plan(old_plan)
        readiness = selector.readiness(files)
        print(f"Readiness : {_readiness_report(readiness).splitlines()[0]}")

        # Eval harness (optional, research-key-gated) — same gating as advance.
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

        prompt = build_productize_prompt(
            entry, files, entry.get("growth_detail", ""),
            _readiness_report(readiness), old_plan or
            "(no product plan yet — this is the first productization pass.)",
            pass_num, today)

        try:
            raw = call_groq(groq_key, prompt, SYSTEM_PRODUCTIZE_PROMPT,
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
            _abort(f"still broken after {MAX_VERIFY_RETRIES} fix attempt(s) "
                   f"({reason}) — not pushing.")
        edited = verified
        edited.update(harness_files)  # always push a newly-created harness this pass

        after_score = (eval_harness.run_eval({**files, **edited})
                       if before_score is not None else None)
        if eval_harness.is_regression(before_score, after_score):
            _abort(f"eval score regressed ({before_score} -> {after_score}) — "
                   "not pushing.")

        # Product plan: engine-owned checklist + the model's dated log line.
        new_line = selector.extract_new_plan_line(
            old_log_body, edited.get(selector.PRODUCT_PLAN, ""), today)
        if not new_line:
            new_line = f"- {today}: product pass {pass_num} (see commit for details)"
        edited[selector.PRODUCT_PLAN] = selector.compose_product_plan(
            {**files, **edited}, old_log_body, new_line, pass_num,
            target_name=full_name)
        summary = selector.plan_summary_line(new_line)

        if before_score is not None:
            old_scores_log = files.get(eval_harness.EVAL_SCORES_LOG, "")
            judge = None
            if research_key:
                diff_summary = "\n\n".join(
                    f"--- {p} ---\n{c[:800]}" for p, c in edited.items()
                    if p not in (eval_harness.EVAL_DATASET, eval_harness.EVAL_SCRIPT,
                                 eval_harness.EVAL_SCORES_LOG, selector.PRODUCT_PLAN))
                judge = eval_harness.judge_score(call_groq, research_key,
                                                 diff_summary, before_score,
                                                 after_score)
            edited[eval_harness.EVAL_SCORES_LOG] = eval_harness.append_score_log(
                old_scores_log, today, pass_num, after_score, judge)
            summary += " + eval"
            print(f"  eval score : {before_score} -> {after_score}  (judge: {judge})")

        try:
            push_advancement(full_name, edited, gh_token, pass_num, summary)
        except subprocess.CalledProcessError as e:
            _abort(f"failed to push to {full_name}: {e}")
    except PassAborted as e:
        _record_failure(entry, registry)
        print(f"ERROR: {e}", file=sys.stderr)
        print(f"  {full_name} marked attempted "
              f"({entry['consecutive_failures']} consecutive failure(s)); "
              f"the rotation moves on.", file=sys.stderr)
        sys.exit(1)

    entry["product_passes"] = pass_num
    entry["last_attempt"] = today
    entry["last_reviewed"] = today
    entry["consecutive_failures"] = 0

    after = selector.readiness({**files, **edited})
    if (after["score"] >= selector.PRODUCT_DONE_SCORE
            or pass_num >= selector.MAX_PRODUCT_PASSES):
        entry["product_done"] = True
        entry["selected"] = False
        print(f"  product level reached ({after['score']:.0f}/100) — "
              "a new target will be selected next run")
    save_registry(registry)
    print(f"\nDone — {full_name} product pass {pass_num}: {summary}")
