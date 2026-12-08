#!/usr/bin/env python3
"""Tests for the selection + product-readiness core (selector.py) and the
productization prompt. Pure-logic / mocked-network only."""

import sys
import unittest
import unittest.mock
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import productize  # noqa: E402
import selector  # noqa: E402

TODAY = date(2026, 12, 7)


class TestClassifyAgentRepo(unittest.TestCase):
    def test_agent_topic_detected(self):
        r = selector.classify_agent_repo({"topic": "agent memory persistence",
                                          "name": "agent-memory-2026-07-18"})
        self.assertTrue(r["is_agent"])
        self.assertIn("agent", r["strong"])

    def test_non_agent_topic_rejected(self):
        r = selector.classify_agent_repo({"topic": "Missing support for Python 3.14",
                                          "name": "missing-support-for-python-3-14"})
        self.assertFalse(r["is_agent"])

    def test_weak_terms_alone_not_enough(self):
        r = selector.classify_agent_repo({"topic": "pipeline token limits",
                                          "name": "x"})
        self.assertFalse(r["is_agent"])


class TestComputeGrowthScore(unittest.TestCase):
    def test_empty_is_zero(self):
        self.assertEqual(selector.compute_growth_score([]), 0.0)

    def test_unknown_source_ignored(self):
        self.assertEqual(selector.compute_growth_score(
            [{"source": "nope", "raw": 100.0}]), 0.0)

    def test_weighted_and_bounded(self):
        signals = [{"source": "github-momentum", "raw": 1_000_000.0},
                   {"source": "arxiv", "raw": 100.0}]
        s = selector.compute_growth_score(signals)
        self.assertGreater(s, 50.0)
        self.assertLessEqual(s, 100.0)

    def test_missing_source_renormalizes(self):
        only = selector.compute_growth_score([{"source": "hackernews", "raw": 5_000.0}])
        self.assertEqual(only, 100.0)


class TestResearchGrowthTolerance(unittest.TestCase):
    def test_all_sources_dead_still_returns_empty(self):
        with unittest.mock.patch("selector._github_momentum", return_value=None), \
             unittest.mock.patch("selector._hn_signals", return_value=None), \
             unittest.mock.patch("selector._stackoverflow_signals", return_value=None), \
             unittest.mock.patch("selector._arxiv_signals", return_value=None):
            self.assertEqual(selector.research_growth("agent memory", "tok"), [])


class TestReadiness(unittest.TestCase):
    def test_bare_script_is_low(self):
        r = selector.readiness({"main.py": "print(1)\n"})
        self.assertLess(r["score"], 50.0)
        self.assertIn("packaging", r["missing"])

    def test_product_like_repo_is_high(self):
        files = {
            "pyproject.toml": "[project]\nname = 'x'\n",
            "requirements.txt": "pytest==8.0.0\n",
            "README.md": ("# x\n\nInstall: pip install x\n\nUsage: `x.run()`\n" * 6),
            "test_x.py": "def test_x():\n    assert True\n",
            ".github/workflows/ci.yml": "on: push\n",
            "LICENSE": "MIT\n",
            "main.py": ("import argparse, logging, os\n"
                        "logger = logging.getLogger(__name__)\n"
                        "try:\n    x = 1\nexcept Exception:\n    raise\n"),
            "Dockerfile": "FROM python:3.11\n",
        }
        r = selector.readiness(files)
        self.assertGreaterEqual(r["score"], selector.PRODUCT_DONE_SCORE)


class TestPickTarget(unittest.TestCase):
    def _reg(self):
        return [
            {"full_name": "a/low", "name": "low", "topic": "agent memory",
             "is_agent": True, "agent_score": 5, "growth_score": 10.0,
             "growth_scored_at": TODAY.isoformat(), "stars": 0},
            {"full_name": "a/high", "name": "high", "topic": "llm tool calling",
             "is_agent": True, "agent_score": 9, "growth_score": 90.0,
             "growth_scored_at": TODAY.isoformat(), "stars": 0},
        ]

    def test_picks_highest_growth(self):
        target = selector.pick_target(self._reg(), "tok", TODAY)
        self.assertEqual(target["full_name"], "a/high")
        self.assertTrue(target["selected"])

    def test_active_target_is_kept(self):
        reg = self._reg()
        reg[0]["selected"] = True
        with unittest.mock.patch("selector.research_growth") as rg:
            target = selector.pick_target(reg, "tok", TODAY)
        rg.assert_not_called()  # no re-scoring while all-in on the target
        self.assertEqual(target["full_name"], "a/low")

    def test_product_done_excluded(self):
        reg = self._reg()
        reg[1]["product_done"] = True
        target = selector.pick_target(reg, "tok", TODAY)
        self.assertEqual(target["full_name"], "a/low")

    def test_stale_scores_refreshed(self):
        reg = self._reg()
        reg[0]["growth_scored_at"] = "2026-11-01"  # stale
        with unittest.mock.patch("selector.research_growth",
                                 return_value=[{"source": "arxiv", "raw": 10.0}]) as rg:
            selector.pick_target(reg, "tok", TODAY)
        self.assertEqual(rg.call_count, 1)


class TestProductPlan(unittest.TestCase):
    def test_compose_split_roundtrip(self):
        plan = selector.compose_product_plan({"main.py": "print(1)\n"}, "",
                                             "- 2026-12-07: first step", 1, "x/y")
        self.assertIn("## Checklist", plan)
        self.assertIn("Target: x/y", plan)
        body = selector.split_product_plan(plan)
        self.assertIn("first step", body)

    def test_extract_only_new_dated_lines(self):
        old = "- 2026-12-07: first step"
        model = old + "\n- 2026-12-07: second step\n- 2025-01-01: invented"
        new = selector.extract_new_plan_line(old, model, "2026-12-07")
        self.assertEqual(new, "- 2026-12-07: second step")

    def test_plan_summary_line(self):
        self.assertEqual(selector.plan_summary_line("- 2026-12-07: add pyproject"),
                         "add pyproject")


class TestProductizePrompt(unittest.TestCase):
    def test_prompt_excludes_artifacts_and_logs(self):
        files = {"main.py": "print(1)\n",
                 "research/bench.py": "print('AUTOSCOUT_RESEARCH_RESULT: {}')",
                 "eval/run_eval.py": "print('AUTOSCOUT_EVAL_SCORE: {}')",
                 "ADVANCEMENT_LOG.md": "- old",
                 "PRODUCT_PLAN.md": "# Product Plan\n\n## Log\n- old"}
        prompt = productize.build_productize_prompt(
            {"full_name": "x/y"}, files, "growth detail",
            productize._readiness_report(selector.readiness(files)),
            "(no plan)", 1, "2026-12-07")
        self.assertIn("main.py", prompt)
        self.assertNotIn("bench.py", prompt)
        self.assertNotIn("run_eval.py", prompt)
        self.assertNotIn("ADVANCEMENT_LOG.md", prompt)


class TestRunProductize(unittest.TestCase):
    """End-to-end productization pass with the network/model/push mocked."""

    def _run(self, files, edited, entry, raw):
        reg = [entry]
        with unittest.mock.patch("productize.fetch_repo_context",
                                 return_value=dict(files)), \
             unittest.mock.patch("productize.call_groq", return_value=raw), \
             unittest.mock.patch("productize.verify_with_retries",
                                 return_value=(dict(edited), "ok")), \
             unittest.mock.patch("productize.push_advancement") as push, \
             unittest.mock.patch("productize.save_registry"):
            productize.run_productize(reg, entry, "tok", "key", "",
                                      today="2026-12-07")
        return push

    def test_full_pass_pushes_code_and_plan(self):
        files = {"main.py": "print('hi')\n", "README.md": "# x\n"}
        edited = {"main.py": "print('hello world')\n",
                  selector.PRODUCT_PLAN: "# Product Plan\n\n## Log\n"
                                         "- 2026-12-07: added a greeting"}
        raw = ("=== main.py ===\nprint('hello world')\n\n"
               "=== PRODUCT_PLAN.md ===\n# Product Plan\n\n## Log\n"
               "- 2026-12-07: added a greeting")
        entry = {"full_name": "x/y", "name": "y", "topic": "agent memory",
                 "growth_score": 50.0, "growth_detail": "5 young repos",
                 "product_passes": 0, "selected": True}
        push = self._run(files, edited, entry, raw)
        pushed = push.call_args.args[1]
        self.assertIn("main.py", pushed)
        self.assertIn(selector.PRODUCT_PLAN, pushed)
        self.assertIn("added a greeting", pushed[selector.PRODUCT_PLAN])
        self.assertIn("## Checklist", pushed[selector.PRODUCT_PLAN])
        self.assertEqual(push.call_args.args[4], "added a greeting")
        self.assertEqual(entry["product_passes"], 1)
        self.assertEqual(entry["last_reviewed"], "2026-12-07")

    def test_high_readiness_marks_product_done(self):
        # NOTE: pass a fresh dict (run_productize mutates the entry in place).
        files = {
            "pyproject.toml": "[project]\nname = 'x'\n",
            "requirements.txt": "pytest==8.0.0\n",
            "README.md": ("# x\n\nInstall: pip install x\n\nUsage: `x.run()`\n" * 6),
            "test_x.py": "def test_x():\n    assert True\n",
            ".github/workflows/ci.yml": "on: push\n",
            "LICENSE": "MIT\n",
            "main.py": ("import argparse, logging, os\n"
                        "logger = logging.getLogger(__name__)\n"
                        "try:\n    x = 1\nexcept Exception:\n    raise\n"),
            "Dockerfile": "FROM python:3.11\n",
        }
        edited = {"README.md": files["README.md"] + "\nMore docs.\n"}
        raw = f"=== README.md ===\n{edited['README.md']}"
        entry = {"full_name": "x/y", "name": "y", "topic": "agent memory",
                 "growth_score": 50.0, "growth_detail": "d",
                 "product_passes": 0, "selected": True}
        self._run(files, edited, entry, raw)
        self.assertTrue(entry["product_done"])
        self.assertFalse(entry["selected"])


if __name__ == "__main__":
    unittest.main()
