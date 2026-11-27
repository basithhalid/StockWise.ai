"""
tests/test_architecture_evals.py
Pytest verification of the 10-category Architecture & Reliability Evaluation Suite.
"""

from evals.architecture_suite import run_architecture_eval_suite
from evals.runner import main


def test_architecture_eval_suite_all_10_categories_pass():
    scorecard = run_architecture_eval_suite()
    assert scorecard["total_categories"] == 10
    assert scorecard["passed_categories"] == 10
    assert scorecard["failed_categories"] == 0, (
        f"Failed categories: {[c for c in scorecard['categories'] if not c['passed']]}"
    )
    assert scorecard["pass_rate"] == 100.0


def test_runner_cli_with_architecture_flag_exits_zero(capsys):
    code = main(["--architecture"])
    out = capsys.readouterr().out
    assert code == 0
    assert "10-Category Architecture & Reliability Scorecard" in out
    assert "10/10 passed" in out
