"""
tests/test_evals.py
Pytest integration wrapper for the 6-scenario offline Golden-Trajectory Eval Suite.
"""

from evals.runner import main, run_golden_eval_suite

EXPECTED_SCENARIOS = {
    "tight_budget_moq",
    "expiry_cap_and_audit",
    "whatsapp_quote_lifecycle",
    "replan_and_standing_rules",
    "feedback_calibration_loop",
    "privacy_and_offline_parity",
}


def test_golden_trajectory_eval_suite_all_scenarios_pass():
    scorecard = run_golden_eval_suite()

    assert scorecard["total_scenarios"] == 6
    assert scorecard["passed_scenarios"] == 6
    assert scorecard["failed_scenarios"] == 0, (
        f"Failed eval scenarios: {[s for s in scorecard['scenarios'] if not s['passed']]}"
    )
    assert scorecard["pass_rate"] == 100.0

    names = {s["name"] for s in scorecard["scenarios"]}
    assert names == EXPECTED_SCENARIOS
    for scenario in scorecard["scenarios"]:
        assert scenario["passed"] is True
        assert scenario["checks_total"] > 0
        assert scenario["checks_passed"] == scenario["checks_total"]
        assert scenario["duration_ms"] >= 0.0
        assert scenario["error"] is None


def test_golden_eval_cli_main_exits_zero(capsys):
    exit_code = main()
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "6/6" in captured.out
    assert "100.0%" in captured.out
