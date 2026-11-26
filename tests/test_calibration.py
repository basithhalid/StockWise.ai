"""Unit tests for closed-loop feedback outcome persistence and deterministic calibration math."""

from src.backend.db import list_feedback_outcomes, record_feedback_outcomes
from src.forecasting.calibration import (
    apply_calibration_to_deficits,
    compute_sku_calibration_factors,
)


def test_record_feedback_outcomes_skips_empty_po_id(tmp_path):
    db_file = str(tmp_path / "cal_empty.db")
    assert record_feedback_outcomes("", [{"sku_id": "SKU-001", "units_ordered": 10}], [], db_path=db_file) == 0
    assert record_feedback_outcomes("   ", [{"sku_id": "SKU-001", "units_ordered": 10}], [], db_path=db_file) == 0
    assert list_feedback_outcomes(db_path=db_file) == []


def test_record_and_list_feedback_outcomes_idempotent_and_union(tmp_path):
    db_file = str(tmp_path / "cal_test.db")
    initial = [
        {"sku_id": "SKU-001", "units_ordered": 12},
        {"sku_id": "SKU-001", "units_ordered": 8},
        {"sku_id": "SKU-002", "units_ordered": 10},
    ]
    approved = [
        {"sku_id": "SKU-001", "units_ordered": 15},
        {"sku_id": "SKU-003", "units_ordered": 6},
    ]

    inserted = record_feedback_outcomes(
        "PO-1", initial, approved, created_at="2026-11-26 10:00:00", db_path=db_file
    )
    assert inserted == 3
    # Idempotent re-write for same po_id must not duplicate
    assert (
        record_feedback_outcomes(
            "PO-1", initial, approved, created_at="2026-11-26 10:00:00", db_path=db_file
        )
        == 3
    )

    rows = list_feedback_outcomes(["SKU-001", "SKU-002", "SKU-003"], limit_per_sku=5, db_path=db_file)
    by_sku = {r["sku_id"]: r for r in rows}
    assert len(rows) == 3
    assert by_sku["SKU-001"]["suggested_qty"] == 20 and by_sku["SKU-001"]["approved_qty"] == 15
    assert by_sku["SKU-002"]["suggested_qty"] == 10 and by_sku["SKU-002"]["approved_qty"] == 0
    assert by_sku["SKU-003"]["suggested_qty"] == 0 and by_sku["SKU-003"]["approved_qty"] == 6


def test_list_feedback_outcomes_ordering_and_per_sku_limit(tmp_path):
    db_file = str(tmp_path / "cal_list.db")
    assert list_feedback_outcomes([], db_path=db_file) == []

    for idx in range(1, 5):
        record_feedback_outcomes(
            f"PO-{idx}",
            [{"sku_id": "SKU-001", "units_ordered": 20}, {"sku_id": "SKU-002", "units_ordered": 10}],
            [{"sku_id": "SKU-001", "units_ordered": 10 + idx}, {"sku_id": "SKU-002", "units_ordered": 10}],
            created_at=f"2026-11-26 10:0{idx}:00",
            db_path=db_file,
        )

    rows = list_feedback_outcomes(["SKU-001"], limit_per_sku=2, db_path=db_file)
    assert len(rows) == 2
    assert [r["po_id"] for r in rows] == ["PO-4", "PO-3"]

    all_rows = list_feedback_outcomes(None, limit_per_sku=1, db_path=db_file)
    assert len(all_rows) == 2
    assert all(r["po_id"] == "PO-4" for r in all_rows)


def test_compute_calibration_factors_bounds_consistency_and_min_samples():
    outcomes = [
        {"sku_id": "SKU-DOWN", "suggested_qty": 20, "approved_qty": 10},
        {"sku_id": "SKU-DOWN", "suggested_qty": 20, "approved_qty": 10},  # avg 0.50 -> clamped 0.75
        {"sku_id": "SKU-UP", "suggested_qty": 10, "approved_qty": 15},
        {"sku_id": "SKU-UP", "suggested_qty": 10, "approved_qty": 15},    # avg 1.50 -> clamped 1.15
        {"sku_id": "SKU-MIXED", "suggested_qty": 10, "approved_qty": 14},
        {"sku_id": "SKU-MIXED", "suggested_qty": 10, "approved_qty": 6},  # opposite directions -> 1.0
        {"sku_id": "SKU-SINGLE", "suggested_qty": 10, "approved_qty": 5}, # < 2 samples -> 1.0
        {"sku_id": "SKU-SMALL", "suggested_qty": 100, "approved_qty": 97},
        {"sku_id": "SKU-SMALL", "suggested_qty": 100, "approved_qty": 97},  # < 5% delta -> 1.0
        {"sku_id": "SKU-ZERO-SUG", "suggested_qty": 0, "approved_qty": 5},
        {"sku_id": "SKU-ZERO-SUG", "suggested_qty": 0, "approved_qty": 5},
        {"sku_id": "", "suggested_qty": 10, "approved_qty": 5},
    ]
    factors = compute_sku_calibration_factors(outcomes)

    assert factors["SKU-DOWN"]["multiplier"] == 0.75
    assert factors["SKU-DOWN"]["direction"] == "DECREASE"
    assert factors["SKU-DOWN"]["samples"] == 2
    assert isinstance(factors["SKU-DOWN"]["reason"], str) and factors["SKU-DOWN"]["reason"]

    assert factors["SKU-UP"]["multiplier"] == 1.15
    assert factors["SKU-UP"]["direction"] == "INCREASE"
    assert factors["SKU-UP"]["samples"] == 2

    assert factors["SKU-MIXED"]["multiplier"] == 1.0
    assert factors["SKU-MIXED"]["direction"] == "NEUTRAL"

    assert factors["SKU-SINGLE"]["multiplier"] == 1.0
    assert factors["SKU-SINGLE"]["direction"] == "NEUTRAL"

    assert factors["SKU-SMALL"]["multiplier"] == 1.0
    assert factors["SKU-SMALL"]["direction"] == "NEUTRAL"

    assert "SKU-ZERO-SUG" not in factors
    assert "" not in factors


def test_apply_calibration_to_deficits_does_not_mutate_raw_deficits():
    raw_deficits = [
        {"sku_id": "SKU-001", "product_name": "Milk", "units_needed": 20},
        {"sku_id": "SKU-002", "product_name": "Sugar", "units_needed": 10},
        {"sku_id": "SKU-003", "product_name": "Tea", "units_needed": 0},
    ]
    factors = {
        "SKU-001": {
            "sku_id": "SKU-001",
            "multiplier": 0.75,
            "samples": 3,
            "direction": "DECREASE",
            "reason": "3 past cuts",
        },
        "SKU-002": {
            "sku_id": "SKU-002",
            "multiplier": 1.0,
            "samples": 2,
            "direction": "NEUTRAL",
            "reason": "No change",
        },
        "SKU-003": {
            "sku_id": "SKU-003",
            "multiplier": 0.75,
            "samples": 2,
            "direction": "DECREASE",
            "reason": "2 past cuts",
        },
    }

    calibrated, notes = apply_calibration_to_deficits(raw_deficits, factors)

    assert raw_deficits[0]["units_needed"] == 20
    assert raw_deficits[1]["units_needed"] == 10
    assert raw_deficits[2]["units_needed"] == 0

    assert calibrated[0]["units_needed"] == 15
    assert calibrated[1]["units_needed"] == 10
    assert calibrated[2]["units_needed"] == 0

    assert len(notes) == 1
    assert notes[0]["sku_id"] == "SKU-001"
    assert notes[0]["product_name"] == "Milk"
    assert notes[0]["base_units"] == 20
    assert notes[0]["calibrated_units"] == 15
    assert notes[0]["multiplier"] == 0.75
    assert notes[0]["samples"] == 3
    assert notes[0]["direction"] == "DECREASE"
    assert isinstance(notes[0]["message"], str) and notes[0]["message"]
