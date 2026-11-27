"""
evals/runner.py
Isolated per-scenario runner and CLI scorecard for StockWise AI's Golden-Trajectory Eval Suite.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from evals.scenarios import GOLDEN_SCENARIOS, ScenarioFailure


def _close_shared_checkpointer(runner_mod: Any) -> None:
    """Safely closes the shared SqliteSaver connection if present."""
    checkpointer = getattr(runner_mod, "_SHARED_CHECKPOINTER", None)
    conn = getattr(checkpointer, "conn", None)
    if conn is not None:
        try:
            conn.close()
        except sqlite3.Error:
            pass


def _run_isolated_scenario(
    name: str,
    scenario_fn: Callable[[], Dict[str, int]],
) -> Dict[str, Any]:
    """Executes one scenario in a fresh TemporaryDirectory with full SQLite & checkpointer isolation."""
    from src.backend import db as db_mod

    orig_db_env = os.environ.get("STOCKWISE_DB_PATH")
    orig_ckpt_env = os.environ.get("STOCKWISE_CHECKPOINT_DB_PATH")
    orig_db_path = db_mod.DB_PATH
    has_backend_db = "backend.db" in sys.modules
    orig_backend_db_path = (
        getattr(sys.modules["backend.db"], "DB_PATH", orig_db_path)
        if has_backend_db
        else orig_db_path
    )

    started = time.perf_counter()
    passed = False
    checks_passed = 0
    checks_total = 0
    error: Optional[str] = None
    runner_mod: Any = None

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=False) as tmp_dir:
        tmp_path = Path(tmp_dir)
        eval_db = str(tmp_path / "eval_stockwise.db")
        eval_ckpt = str(tmp_path / "eval_checkpoints.db")

        try:
            os.environ["STOCKWISE_DB_PATH"] = eval_db
            os.environ["STOCKWISE_CHECKPOINT_DB_PATH"] = eval_ckpt
            db_mod.DB_PATH = eval_db
            if "backend.db" in sys.modules:
                sys.modules["backend.db"].DB_PATH = eval_db

            from src.agent import runner as imported_runner

            runner_mod = imported_runner
            runner_mod.reset_shared_pipeline(eval_ckpt)

            counts = scenario_fn()
            checks_passed = int(counts.get("checks_passed", 0))
            checks_total = int(counts.get("checks_total", 0))
            passed = True
        except ScenarioFailure as exc:
            checks_passed = exc.checks_passed
            checks_total = exc.checks_total
            error = str(exc)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            if runner_mod is not None:
                _close_shared_checkpointer(runner_mod)

            if orig_db_env is None:
                os.environ.pop("STOCKWISE_DB_PATH", None)
            else:
                os.environ["STOCKWISE_DB_PATH"] = orig_db_env

            if orig_ckpt_env is None:
                os.environ.pop("STOCKWISE_CHECKPOINT_DB_PATH", None)
            else:
                os.environ["STOCKWISE_CHECKPOINT_DB_PATH"] = orig_ckpt_env

            db_mod.DB_PATH = orig_db_path
            if "backend.db" in sys.modules:
                sys.modules["backend.db"].DB_PATH = orig_backend_db_path

            if runner_mod is not None:
                # Rebind to original checkpoint path if configured, else :memory: to avoid
                # creating a stray stockwise_checkpoints.db in the workspace root.
                if orig_ckpt_env is not None:
                    runner_mod.reset_shared_pipeline()
                else:
                    runner_mod.reset_shared_pipeline(":memory:")

    duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
    return {
        "name": name,
        "passed": passed,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "duration_ms": duration_ms,
        "error": error,
    }


def run_golden_eval_suite() -> Dict[str, Any]:
    """Runs all golden evaluation scenarios and returns the aggregate scorecard."""
    results: List[Dict[str, Any]] = [
        _run_isolated_scenario(name, fn) for name, fn in GOLDEN_SCENARIOS
    ]
    total_scenarios = len(results)
    passed_scenarios = sum(1 for r in results if r["passed"])
    failed_scenarios = total_scenarios - passed_scenarios
    pass_rate = round((passed_scenarios / total_scenarios) * 100.0, 1) if total_scenarios else 0.0

    return {
        "total_scenarios": total_scenarios,
        "passed_scenarios": passed_scenarios,
        "failed_scenarios": failed_scenarios,
        "pass_rate": pass_rate,
        "scenarios": results,
    }


def _format_scorecard(scorecard: Dict[str, Any]) -> str:
    """Formats the eval suite scorecard as a readable CLI table."""
    lines = [
        "StockWise AI — Golden-Trajectory Eval Scorecard",
        "=" * 74,
        f"{'Scenario':<30} {'Status':<8} {'Checks':<10} {'Duration':>10}",
        "-" * 74,
    ]
    for s in scorecard["scenarios"]:
        status = "PASS" if s["passed"] else "FAIL"
        checks = f"{s['checks_passed']}/{s['checks_total']}"
        dur = f"{s['duration_ms']:.1f} ms"
        lines.append(f"{s['name']:<30} {status:<8} {checks:<10} {dur:>10}")
        if s.get("error"):
            lines.append(f"  -> Error: {s['error']}")
    lines.append("-" * 74)
    lines.append(
        f"Total: {scorecard['passed_scenarios']}/{scorecard['total_scenarios']} passed "
        f"({scorecard['pass_rate']:.1f}% pass rate, {scorecard['failed_scenarios']} failed)"
    )
    return "\n".join(lines)


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run StockWise AI evaluation suites.")
    parser.add_argument(
        "--deepeval",
        action="store_true",
        help="Also run the deterministic offline DeepEval BaseMetric scorecard.",
    )
    parser.add_argument(
        "--llm-judge",
        action="store_true",
        help="Also run the live Gemini-as-a-judge DeepEval suite (requires Gemini API key).",
    )
    parser.add_argument(
        "--red-team",
        action="store_true",
        help="Also run the DeepEval Responsible AI & Red-Team suite (Bias, Toxicity, Fairness, Ethics).",
    )
    parser.add_argument(
        "--architecture",
        action="store_true",
        help="Also run the 10-category Architecture & Reliability evaluation suite.",
    )
    args_list = [] if argv is None else list(argv)
    return parser.parse_args(args_list)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for running the Golden-Trajectory Eval Suite and optional DeepEval suites."""
    args = _parse_args(argv)
    scorecard = run_golden_eval_suite()
    print(_format_scorecard(scorecard))
    failed = scorecard["failed_scenarios"]

    if args.deepeval:
        from evals.deepeval_suite import format_deepeval_scorecard, run_offline_deepeval_suite

        offline_de = run_offline_deepeval_suite()
        print("\n" + format_deepeval_scorecard(offline_de, "StockWise AI — DeepEval Offline Metric Scorecard"))
        failed += offline_de["failed_cases"]

    if args.llm_judge:
        from evals.deepeval_suite import format_deepeval_scorecard, run_llm_deepeval_suite

        llm_de = run_llm_deepeval_suite()
        print("\n" + format_deepeval_scorecard(llm_de, "StockWise AI — DeepEval Gemini-Judge Scorecard"))
        failed += llm_de["failed_cases"]

    if args.red_team:
        from evals.deepeval_suite import format_deepeval_scorecard, run_red_team_deepeval_suite

        rt_de = run_red_team_deepeval_suite()
        print("\n" + format_deepeval_scorecard(rt_de, "StockWise AI — DeepEval Responsible AI & Red-Team Scorecard"))
        failed += rt_de["failed_cases"]

    if args.architecture:
        from evals.architecture_suite import format_architecture_scorecard, run_architecture_eval_suite

        arch = run_architecture_eval_suite()
        print("\n" + format_architecture_scorecard(arch))
        failed += arch["failed_categories"]

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
