"""
tests/test_pipeline.py
Tests LangGraph StateGraph execution and Human-in-the-Loop breakpoint.
"""
import sys
from pathlib import Path
import pytest
import pandas as pd
from src.backend import db as db_mod
from src.backend.db import (
    seed_suppliers_from_json,
    upsert_merchant_rule,
    list_merchant_rules,
    delete_merchant_rule,
)
from src.agent import runner as runner_mod
from src.agent.runner import run_restock_pipeline, resume_pipeline_with_approval

ROOT_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def isolate_test_db(tmp_path, monkeypatch):
    """Prevents pipeline tests from mutating workspace stockwise.db or stockwise_checkpoints.db."""
    test_db = str(tmp_path / "test_pipeline_stockwise.db")
    test_ckpt = str(tmp_path / "test_pipeline_checkpoints.db")
    monkeypatch.setenv("STOCKWISE_DB_PATH", test_db)
    monkeypatch.setenv("STOCKWISE_CHECKPOINT_DB_PATH", test_ckpt)
    monkeypatch.setattr(db_mod, "DB_PATH", test_db)
    if "backend.db" in sys.modules:
        monkeypatch.setattr(sys.modules["backend.db"], "DB_PATH", test_db)
    runner_mod.reset_shared_pipeline(test_ckpt)
    yield
    conn = getattr(runner_mod._SHARED_CHECKPOINTER, "conn", None)
    if conn is not None:
        conn.close()

def test_pipeline_interrupt_and_resume():
    inv_df = pd.read_csv("data/sample_inventory.csv")
    sales_df = pd.read_csv("data/sample_sales.csv")

    # 1. Forward run up to human approval gate
    state = run_restock_pipeline(
        budget_lkr=30000.0,
        inventory_records=inv_df.to_dict(orient="records"),
        sales_records=sales_df.to_dict(orient="records"),
        thread_id="test_session"
    )

    # Verify pipeline paused with allocations drafted
    assert len(state.get("deficits", [])) > 0
    assert state.get("total_allocated_cost", 0) <= 30000.0
    assert state.get("is_approved") is False

    # 2. Simulate human clicking 'Approve'
    resumed_state = resume_pipeline_with_approval(approved=True, thread_id="test_session")
    assert resumed_state.get("is_approved") is True
    assert resumed_state.get("final_purchase_order", {}).get("status") == "APPROVED"


def test_approved_po_persisted_to_sqlite(tmp_path):
    from src.backend.db import init_db, save_purchase_order, list_purchase_orders

    test_db = str(tmp_path / "test_stockwise.db")
    init_db(test_db)
    po = {
        "po_id": "PO-TEST-001",
        "created_at": "2026-11-26 17:30:00",
        "budget_limit_lkr": 30000.0,
        "total_spent_lkr": 29500.0,
        "status": "APPROVED",
        "rationale": "Persisted order check",
        "items": [{"sku_id": "SKU-001", "product_name": "Anchor Milk", "units_ordered": 4}]
    }
    save_purchase_order(po, db_path=test_db)
    rows = list_purchase_orders(limit=10, db_path=test_db)
    assert len(rows) == 1
    assert rows[0]["po_id"] == "PO-TEST-001"
    assert rows[0]["status"] == "APPROVED"
    assert len(rows[0]["items"]) == 1


def test_export_order_node_persists_to_sqlite(tmp_path, monkeypatch):
    from src.agent import graph as agent_graph
    from src.agent.state import RestockState
    from src.backend.db import list_purchase_orders, save_purchase_order

    test_db = str(tmp_path / "export_po.db")
    monkeypatch.setattr(
        agent_graph,
        "save_purchase_order",
        lambda po: save_purchase_order(po, db_path=test_db),
    )

    state = RestockState(
        budget_lkr=30000.0,
        final_purchase_order={
            "po_id": "PO-EXPORT-001",
            "created_at": "2026-11-26 17:40:00",
            "budget_limit_lkr": 30000.0,
            "total_spent_lkr": 18000.0,
            "status": "PENDING_APPROVAL",
            "rationale": "Export test",
            "items": [{"sku_id": "SKU-002", "product_name": "Red Rice", "units_ordered": 10}],
        },
    )
    result = agent_graph.export_order_node(state)
    assert result["final_purchase_order"]["status"] == "APPROVED"

    rows = list_purchase_orders(limit=10, db_path=test_db)
    assert len(rows) == 1
    assert rows[0]["po_id"] == "PO-EXPORT-001"
    assert rows[0]["status"] == "APPROVED"


def test_sqlite_checkpointer_persists_thread_state(tmp_path):
    import sqlite3
    from langgraph.checkpoint.sqlite import SqliteSaver
    from src.agent.graph import create_stockwise_pipeline
    from src.agent.runner import _SHARED_CHECKPOINTER
    from src.agent.state import RestockState

    assert isinstance(_SHARED_CHECKPOINTER, SqliteSaver)

    ckpt_db = str(tmp_path / "test_checkpoints.db")
    inv_df = pd.read_csv("data/sample_inventory.csv")
    sales_df = pd.read_csv("data/sample_sales.csv")
    config = {"configurable": {"thread_id": "persist_test_thread"}}

    conn1 = sqlite3.connect(ckpt_db, check_same_thread=False)
    pipeline1 = create_stockwise_pipeline(checkpointer=SqliteSaver(conn1))
    initial_state = RestockState(
        budget_lkr=30000.0,
        planning_horizon_days=7,
        inventory_records=inv_df.to_dict(orient="records"),
        sales_records=sales_df.to_dict(orient="records"),
    )
    pipeline1.invoke(initial_state.model_dump(), config=config)
    conn1.close()

    # Recreate pipeline against the same SQLite checkpoint file
    conn2 = sqlite3.connect(ckpt_db, check_same_thread=False)
    pipeline2 = create_stockwise_pipeline(checkpointer=SqliteSaver(conn2))
    restored = pipeline2.get_state(config)
    assert len(restored.values.get("deficits", [])) > 0
    assert restored.values.get("is_approved") is False
    conn2.close()


def test_export_order_node_logs_persistence_failure(monkeypatch, caplog):
    import logging
    from src.agent import graph as agent_graph
    from src.agent.state import RestockState

    def _boom(_po):
        raise RuntimeError("disk full")

    monkeypatch.setattr(agent_graph, "save_purchase_order", _boom)
    state = RestockState(
        budget_lkr=30000.0,
        final_purchase_order={"po_id": "PO-FAIL-001", "status": "PENDING_APPROVAL"},
    )
    with caplog.at_level(logging.ERROR):
        result = agent_graph.export_order_node(state)

    assert result["final_purchase_order"]["status"] == "APPROVED"
    assert any("PO-FAIL-001" in msg for msg in result.get("logs", []))
    assert any("PO-FAIL-001" in rec.message for rec in caplog.records)


def test_create_checkpointer_logs_warning_and_falls_back_on_sqlite_error(monkeypatch, caplog):
    import logging
    import sqlite3
    from langgraph.checkpoint.memory import MemorySaver
    from src.agent import runner

    def _fail_connect(*args, **kwargs):
        raise sqlite3.OperationalError("cannot open checkpoint db")

    monkeypatch.setattr(runner.sqlite3, "connect", _fail_connect)
    with caplog.at_level(logging.WARNING):
        saver = runner._create_checkpointer("bad_path.db")

    assert isinstance(saver, MemorySaver)
    assert any("MemorySaver" in rec.message for rec in caplog.records)


def test_merchant_rules_crud_and_replan_persistence():
    saved = upsert_merchant_rule({
        "sku_id": "SKU-002",
        "max_order_qty": 12,
        "blocked_sku": False,
        "preferred_supplier_id": "SUP-01",
        "notes": "Keep sugar below 12",
        "enabled": True,
    })
    assert saved["sku_id"] == "SKU-002"
    assert saved["max_order_qty"] == 12
    assert saved["blocked_sku"] is False
    assert saved["enabled"] is True
    assert len(list_merchant_rules()) == 1

    upsert_merchant_rule({
        "sku_id": "SKU-003",
        "max_order_qty": 5,
        "enabled": False,
    })
    assert len(list_merchant_rules(enabled_only=False)) == 2
    assert len(list_merchant_rules(enabled_only=True)) == 1
    assert delete_merchant_rule("SKU-003") is True
    assert delete_merchant_rule("SKU-003") is False

    with pytest.raises(ValueError):
        upsert_merchant_rule({"sku_id": "   "})

    with pytest.raises(ValueError):
        upsert_merchant_rule({"sku_id": "SKU-002", "max_order_qty": 0})

    with pytest.raises(ValueError):
        upsert_merchant_rule({"sku_id": "SKU-002", "max_order_qty": 3.5})

    with pytest.raises(ValueError):
        upsert_merchant_rule({"sku_id": "SKU-002", "max_order_qty": True})

    with pytest.raises(ValueError):
        upsert_merchant_rule({"sku_id": "SKU-002", "preferred_supplier_id": "SUP-01", "blocked_supplier_id": "SUP-01"})

    inv_df = pd.read_csv(ROOT_DIR / "data" / "sample_inventory.csv")
    sales_df = pd.read_csv(ROOT_DIR / "data" / "sample_sales.csv")
    seed_suppliers_from_json(str(ROOT_DIR / "data" / "sample_suppliers.json"))

    tid = "test_rule_replan_session"
    run_restock_pipeline(
        budget_lkr=30000.0,
        inventory_records=inv_df.to_dict(orient="records"),
        sales_records=sales_df.to_dict(orient="records"),
        thread_id=tid,
    )
    resumed = resume_pipeline_with_approval(
        approved=False,
        rejection_reason="cap White Sugar at 10",
        thread_id=tid,
        save_as_rule=True,
    )
    sugar_rules = [r for r in list_merchant_rules() if r["sku_id"] == "SKU-002"]
    assert sugar_rules and sugar_rules[0]["max_order_qty"] == 10
    assert resumed.get("save_feedback_as_rule") is False
    assert isinstance(resumed.get("applied_rules"), list)
    sugar_items = [it for it in resumed["optimized_items"] if it["sku_id"] == "SKU-002"]
    assert not sugar_items or sugar_items[0]["units_ordered"] <= 10

    # Partial rule save on second replan merges with existing max_order_qty=10
    resumed_pref = resume_pipeline_with_approval(
        approved=False,
        rejection_reason="prefer Pettah Central for White Sugar",
        thread_id=tid,
        save_as_rule=True,
    )
    sugar_rules_after = [r for r in list_merchant_rules() if r["sku_id"] == "SKU-002"]
    assert sugar_rules_after
    assert sugar_rules_after[0]["max_order_qty"] == 10
    assert sugar_rules_after[0]["preferred_supplier_id"] == "SUP-02"
    sugar_items_after = [it for it in resumed_pref["optimized_items"] if it["sku_id"] == "SKU-002"]
    assert not sugar_items_after or (
        sugar_items_after[0]["units_ordered"] <= 10
        and sugar_items_after[0]["supplier_id"] == "SUP-02"
    )

    # Rejecting with "never order White Sugar" & save_as_rule=True excludes SKU-002 immediately AND persists blocked_sku=True
    resumed_block = resume_pipeline_with_approval(
        approved=False,
        rejection_reason="never order White Sugar",
        thread_id=tid,
        save_as_rule=True,
    )
    sugar_rules_blocked = [r for r in list_merchant_rules() if r["sku_id"] == "SKU-002"]
    assert sugar_rules_blocked and sugar_rules_blocked[0]["blocked_sku"] is True
    assert all(it["sku_id"] != "SKU-002" for it in resumed_block["optimized_items"])

    assert delete_merchant_rule("SKU-002") is True


def test_po_audit_detects_conflicts_concentration_confidence_and_clean():
    from src.agent.po_audit import audit_purchase_order

    clean_po = {
        "budget_limit_lkr": 10000.0,
        "total_spent_lkr": 6000.0,
        "rationale": "Total spent LKR 6,000.00 across two steady staples.",
        "items": [
            {"sku_id": "SKU-1", "product_name": "Rice", "units_ordered": 10, "total_cost_lkr": 3200.0, "confidence_level": "HIGH"},
            {"sku_id": "SKU-2", "product_name": "Dhal", "units_ordered": 10, "total_cost_lkr": 2800.0, "confidence_level": "HIGH"},
        ],
    }
    clean_res = audit_purchase_order(clean_po, {"deficits": clean_po["items"], "expiry_alerts": [], "overstock_items": []})
    assert clean_res["status"] == "CLEAN"
    assert clean_res["critical_count"] == 0
    assert clean_res["warning_count"] == 0
    assert clean_res["checks"] == []

    risky_po = {
        "budget_limit_lkr": 5000.0,
        "total_spent_lkr": 5200.0,
        "rationale": "Total spent LKR 1,000.00 only.",
        "items": [
            {"sku_id": "SKU-EXP", "product_name": "Fresh Milk", "units_ordered": 10, "total_cost_lkr": 4000.0, "confidence_level": "LOW"},
            {"sku_id": "SKU-OV", "product_name": "Tea Pack", "units_ordered": 4, "total_cost_lkr": 1200.0, "confidence_level": "HIGH"},
        ],
    }
    risky_res = audit_purchase_order(
        risky_po,
        {
            "deficits": [{"sku_id": "SKU-EXP"}, {"sku_id": "SKU-OV"}],
            "expiry_alerts": [{"sku_id": "SKU-EXP", "days_to_expiry": 2}],
            "overstock_items": [{"sku_id": "SKU-OV"}],
        },
    )
    codes = {c["code"] for c in risky_res["checks"]}
    assert risky_res["status"] == "CRITICAL_FLAGS"
    assert risky_res["critical_count"] == 2
    assert risky_res["warning_count"] == 4
    assert {
        "budget_overrun",
        "expiry_conflict",
        "overstock_conflict",
        "budget_concentration",
        "low_confidence_spend",
        "rationale_mismatch",
    }.issubset(codes)


def test_po_audit_warnings_status_and_edge_cases():
    from src.agent.po_audit import audit_purchase_order

    # 0 days_to_expiry must still be treated as CRITICAL (<= 3), not defaulted to 999
    zero_exp_po = {
        "budget_limit_lkr": 10000.0,
        "total_spent_lkr": 1000.0,
        "rationale": "",
        "items": [{"sku_id": "SKU-Z", "product_name": "Yogurt", "units_ordered": 2, "total_cost_lkr": 1000.0, "confidence_level": "HIGH"}],
    }
    zero_exp_res = audit_purchase_order(
        zero_exp_po,
        {
            "deficits": [{"sku_id": "SKU-Z"}],  # len == 1 -> no budget_concentration
            "expiry_alerts": [{"sku_id": "SKU-Z", "days_to_expiry": 0}],
            "overstock_items": [],
        },
    )
    assert zero_exp_res["status"] == "CRITICAL_FLAGS"
    assert [c["code"] for c in zero_exp_res["checks"]] == ["expiry_conflict"]

    # WARNINGS-only status (days_to_expiry=4 is safe, overstock triggers WARNING)
    warn_po = {
        "budget_limit_lkr": 10000.0,
        "total_spent_lkr": 2000.0,
        "rationale": "Allocated LKR 2,000.00.",
        "items": [{"sku_id": "SKU-W", "product_name": "Sugar", "units_ordered": 5, "total_cost_lkr": 2000.0, "confidence_level": "MEDIUM"}],
    }
    warn_res = audit_purchase_order(
        warn_po,
        {
            "deficits": [{"sku_id": "SKU-W"}],
            "expiry_alerts": [{"sku_id": "SKU-W", "days_to_expiry": 4}],
            "overstock_items": [{"sku_id": "SKU-W"}],
        },
    )
    assert warn_res["status"] == "WARNINGS"
    assert warn_res["critical_count"] == 0
    assert warn_res["warning_count"] == 1
    assert warn_res["checks"][0]["code"] == "overstock_conflict"

    # Empty items with positive cited spend in rationale -> rationale_mismatch
    empty_po = {
        "budget_limit_lkr": 5000.0,
        "total_spent_lkr": 0.0,
        "rationale": "Budget used: Rs. 2,500.00 on urgent items.",
        "items": [],
    }
    empty_res = audit_purchase_order(empty_po, {})
    assert empty_res["status"] == "WARNINGS"
    assert [c["code"] for c in empty_res["checks"]] == ["rationale_mismatch"]

    # Missing / None fields never crash
    safe_res = audit_purchase_order(
        {"budget_limit_lkr": None, "total_spent_lkr": None, "rationale": None, "items": None},
        {"deficits": None, "expiry_alerts": [{"sku_id": "X", "days_to_expiry": None}], "overstock_items": None},
    )
    assert safe_res["status"] == "CLEAN"


def test_pipeline_attaches_audit_report_before_approval_gate():
    from src.agent.graph import create_stockwise_pipeline

    pipeline = create_stockwise_pipeline()
    expected_nodes = {
        "analyze_stock",
        "source_suppliers",
        "optimize_budget",
        "reason_and_draft",
        "human_approval_gate",
        "export_order",
        "replan",
    }
    assert expected_nodes.issubset(set(pipeline.nodes.keys()))
    assert len([n for n in pipeline.nodes.keys() if n != "__start__"]) == 7

    inv_df = pd.read_csv(ROOT_DIR / "data" / "sample_inventory.csv")
    sales_df = pd.read_csv(ROOT_DIR / "data" / "sample_sales.csv")
    seed_suppliers_from_json(str(ROOT_DIR / "data" / "sample_suppliers.json"))

    state = run_restock_pipeline(
        budget_lkr=30000.0,
        inventory_records=inv_df.to_dict(orient="records"),
        sales_records=sales_df.to_dict(orient="records"),
        thread_id="test_po_audit_pipeline",
        strict_offline_mode=True,
    )
    audit_report = state.get("audit_report")
    assert isinstance(audit_report, dict)
    assert audit_report["status"] in ("CLEAN", "WARNINGS", "CRITICAL_FLAGS")
    assert "critical_count" in audit_report and "warning_count" in audit_report and "checks" in audit_report
    assert state.get("final_purchase_order", {}).get("audit_report") == audit_report


def test_replan_no_more_than_cap_with_and_without_save_as_rule():
    inv_df = pd.read_csv(ROOT_DIR / "data" / "sample_inventory.csv")
    sales_df = pd.read_csv(ROOT_DIR / "data" / "sample_sales.csv")
    seed_suppliers_from_json(str(ROOT_DIR / "data" / "sample_suppliers.json"))

    # 1. Without save_as_rule
    tid1 = "test_no_more_than_ephemeral"
    init1 = run_restock_pipeline(
        budget_lkr=30000.0,
        inventory_records=inv_df.to_dict(orient="records"),
        sales_records=sales_df.to_dict(orient="records"),
        thread_id=tid1,
        strict_offline_mode=True,
    )
    assert any(it["sku_id"] == "SKU-002" and it["units_ordered"] > 8 for it in init1["optimized_items"])
    res1 = resume_pipeline_with_approval(
        approved=False,
        rejection_reason="no more than 8 White Sugar",
        thread_id=tid1,
        save_as_rule=False,
    )
    sugar1 = [it for it in res1["optimized_items"] if it["sku_id"] == "SKU-002"]
    assert not sugar1 or sugar1[0]["units_ordered"] <= 8

    # 2. With save_as_rule=True
    tid2 = "test_no_more_than_saved"
    init2 = run_restock_pipeline(
        budget_lkr=30000.0,
        inventory_records=inv_df.to_dict(orient="records"),
        sales_records=sales_df.to_dict(orient="records"),
        thread_id=tid2,
        strict_offline_mode=True,
    )
    assert any(it["sku_id"] == "SKU-002" and it["units_ordered"] > 8 for it in init2["optimized_items"])
    res2 = resume_pipeline_with_approval(
        approved=False,
        rejection_reason="no more than 8 White Sugar",
        thread_id=tid2,
        save_as_rule=True,
    )
    sugar2 = [it for it in res2["optimized_items"] if it["sku_id"] == "SKU-002"]
    assert not sugar2 or sugar2[0]["units_ordered"] <= 8
    sugar_rules = [r for r in list_merchant_rules() if r["sku_id"] == "SKU-002"]
    assert sugar_rules and sugar_rules[0]["max_order_qty"] == 8
    assert delete_merchant_rule("SKU-002") is True


def test_po_audit_duplicate_expiry_min_days_and_float_string_days():
    from src.agent.po_audit import audit_purchase_order, _to_int

    assert _to_int("2.0", 999) == 2
    assert _to_int("nan", 999) == 999
    assert _to_int(float("inf"), 999) == 999

    po = {
        "budget_limit_lkr": 10000.0,
        "total_spent_lkr": 2000.0,
        "rationale": "Allocated LKR 2,000.00.",
        "items": [
            {"sku_id": "SKU-DUP", "product_name": "Milk", "units_ordered": 2, "total_cost_lkr": 2000.0, "confidence_level": "HIGH"},
        ],
    }
    # Duplicate sku_id alerts (10 days first, 2 days second) must pick min=2 -> CRITICAL expiry_conflict
    dup_res = audit_purchase_order(
        po,
        {
            "deficits": [{"sku_id": "SKU-DUP"}],
            "expiry_alerts": [
                {"sku_id": "SKU-DUP", "days_to_expiry": 10},
                {"sku_id": "SKU-DUP", "days_to_expiry": 2},
            ],
            "overstock_items": [],
        },
    )
    assert dup_res["status"] == "CRITICAL_FLAGS"
    assert [c["code"] for c in dup_res["checks"]] == ["expiry_conflict"]

    # Float-string days_to_expiry="2.0" must parse as 2 -> CRITICAL expiry_conflict
    float_str_res = audit_purchase_order(
        po,
        {
            "deficits": [{"sku_id": "SKU-DUP"}],
            "expiry_alerts": [{"sku_id": "SKU-DUP", "days_to_expiry": "2.0"}],
            "overstock_items": [],
        },
    )
    assert float_str_res["status"] == "CRITICAL_FLAGS"
    assert [c["code"] for c in float_str_res["checks"]] == ["expiry_conflict"]


def test_closed_loop_calibration_captures_initial_snapshot_and_adjusts_third_run():
    inv_df = pd.read_csv(ROOT_DIR / "data" / "sample_inventory.csv")
    sales_df = pd.read_csv(ROOT_DIR / "data" / "sample_sales.csv")
    seed_suppliers_from_json(str(ROOT_DIR / "data" / "sample_suppliers.json"))

    # Run 2 approval cycles cutting White Sugar (SKU-002) via replan
    base_sugar_units = None
    for idx in range(2):
        tid = f"cal_cycle_{idx}"
        s1 = run_restock_pipeline(
            budget_lkr=30000.0,
            inventory_records=inv_df.to_dict(orient="records"),
            sales_records=sales_df.to_dict(orient="records"),
            thread_id=tid,
            strict_offline_mode=True,
        )
        init_map = {it["sku_id"]: it["units_ordered"] for it in s1["initial_optimized_items"]}
        assert "SKU-002" in init_map
        base_sugar_units = base_sugar_units or init_map["SKU-002"]
        reduced_target = max(4, int(round(init_map["SKU-002"] * 0.75)))
        replanned = resume_pipeline_with_approval(
            approved=False,
            rejection_reason=f"set White Sugar to {reduced_target} units",
            thread_id=tid,
            save_as_rule=False,
        )
        # initial_optimized_items stays anchored to cycle 0 snapshot after replan
        replanned_init_map = {it["sku_id"]: it["units_ordered"] for it in replanned["initial_optimized_items"]}
        assert replanned_init_map["SKU-002"] == init_map["SKU-002"]
        resume_pipeline_with_approval(approved=True, thread_id=tid)

    # 3rd run should compute <= 0.80x calibration note on SKU-002 without any standing merchant_rules
    s3 = run_restock_pipeline(
        budget_lkr=30000.0,
        inventory_records=inv_df.to_dict(orient="records"),
        sales_records=sales_df.to_dict(orient="records"),
        thread_id="cal_cycle_3",
        strict_offline_mode=True,
    )
    cal_by_sku = {n["sku_id"]: n for n in s3["calibration_notes"]}
    assert "SKU-002" in cal_by_sku
    assert cal_by_sku["SKU-002"]["multiplier"] < 1.0
    assert cal_by_sku["SKU-002"]["calibrated_units"] < cal_by_sku["SKU-002"]["base_units"]
    # 3rd-run solver allocation must reflect calibrated target (< initial cycle 0 allocation)
    opt3_by_sku = {it["sku_id"]: it for it in s3["optimized_items"]}
    assert "SKU-002" in opt3_by_sku
    assert opt3_by_sku["SKU-002"]["units_ordered"] <= cal_by_sku["SKU-002"]["calibrated_units"]
    assert opt3_by_sku["SKU-002"]["units_ordered"] < base_sugar_units
    # Raw state.deficits must remain unmutated
    deficits_by_sku = {d["sku_id"]: d for d in s3["deficits"]}
    assert deficits_by_sku["SKU-002"]["units_needed"] == cal_by_sku["SKU-002"]["base_units"]


def test_calibration_and_outcome_errors_fall_back_safely(monkeypatch, caplog):
    import logging
    from src.agent import graph as agent_graph
    from src.agent.state import RestockState

    # 1. optimize_budget_node falls back to raw deficits when list_feedback_outcomes fails
    def _boom_list(*args, **kwargs):
        raise RuntimeError("outcomes query failed")

    monkeypatch.setattr(agent_graph, "list_feedback_outcomes", _boom_list)
    monkeypatch.setattr(agent_graph, "list_merchant_rules", lambda enabled_only=True: [])
    state = RestockState(
        budget_lkr=30000.0,
        deficits=[{"sku_id": "SKU-002", "product_name": "White Sugar", "units_needed": 12, "urgency": "HIGH", "unit_cost_lkr": 250.0}],
        supplier_quotes=[{"sku_id": "SKU-002", "supplier_id": "SUP-01", "supplier_name": "Kumara", "unit_price_lkr": 255.0, "moq": 1, "lead_time_days": 2, "in_stock": 1}],
    )
    with caplog.at_level(logging.ERROR):
        opt_res = agent_graph.optimize_budget_node(state)
    assert opt_res["calibration_notes"] == []
    assert len(opt_res["initial_optimized_items"]) == 1
    assert any("calibration" in rec.message.lower() or "outcomes" in rec.message.lower() for rec in caplog.records)

    # 2. export_order_node still returns APPROVED when record_feedback_outcomes fails
    def _boom_record(*args, **kwargs):
        raise RuntimeError("outcome insert failed")

    monkeypatch.setattr(agent_graph, "save_purchase_order", lambda po: None)
    monkeypatch.setattr(agent_graph, "record_feedback_outcomes", _boom_record)
    exp_state = RestockState(
        budget_lkr=30000.0,
        initial_optimized_items=[{"sku_id": "SKU-002", "units_ordered": 12}],
        final_purchase_order={
            "po_id": "PO-CAL-FAIL-001",
            "status": "PENDING_APPROVAL",
            "items": [{"sku_id": "SKU-002", "units_ordered": 9}],
        },
    )
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        exp_res = agent_graph.export_order_node(exp_state)
    assert exp_res["final_purchase_order"]["status"] == "APPROVED"
    assert any("PO-CAL-FAIL-001" in rec.message for rec in caplog.records)


def test_po_audit_budget_concentration_guidance_and_shortfall():
    from src.agent.po_audit import audit_purchase_order

    # 1. Single dominating SKU (excess horizon padding) + 2 feasible skipped SKUs + 1 blocked + 1 expiry-capped
    dom_po = {
        "budget_limit_lkr": 30000.0,
        "total_spent_lkr": 28600.0,
        "rationale": "Allocated LKR 28,600.00 to White Sugar 1kg.",
        "items": [
            {
                "sku_id": "SKU-002",
                "product_name": "White Sugar 1kg",
                "units_ordered": 110,
                "unit_price_lkr": 260.0,
                "total_cost_lkr": 28600.0,
                "moq": 20,
                "confidence_level": "HIGH",
            }
        ],
    }
    dom_state = {
        "deficits": [
            {"sku_id": "SKU-002", "product_name": "White Sugar 1kg", "current_stock": 5, "min_safety_stock": 25, "units_needed": 110, "unit_cost_lkr": 260.0},
            {"sku_id": "SKU-005", "product_name": "Cream Cracker", "current_stock": 4, "min_safety_stock": 15, "units_needed": 35, "unit_cost_lkr": 420.0},
            {"sku_id": "SKU-007", "product_name": "Lemon Soap", "current_stock": 12, "min_safety_stock": 20, "units_needed": 30, "unit_cost_lkr": 140.0},
            {"sku_id": "SKU-BLK", "product_name": "Blocked Biscuit", "current_stock": 0, "min_safety_stock": 10, "units_needed": 20, "unit_cost_lkr": 200.0},
            {"sku_id": "SKU-EXP", "product_name": "Expiring Milk", "current_stock": 10, "min_safety_stock": 10, "units_needed": 15, "unit_cost_lkr": 500.0},
        ],
        "supplier_quotes": [
            {"sku_id": "SKU-005", "supplier_id": "SUP-01", "unit_price_lkr": 400.0, "moq": 10, "in_stock": True},
            {"sku_id": "SKU-007", "supplier_id": "SUP-01", "unit_price_lkr": 140.0, "moq": 20, "in_stock": True},
        ],
        "expiry_alerts": [{"sku_id": "SKU-EXP", "days_to_expiry": 2}],
        "overstock_items": [],
        "applied_rules": [{"sku_id": "SKU-BLK", "action": "blocked_sku", "detail": "Blocked"}],
    }
    dom_res = audit_purchase_order(dom_po, dom_state)
    assert dom_res["status"] == "WARNINGS"
    conc_checks = [c for c in dom_res["checks"] if c["code"] == "budget_concentration"]
    assert len(conc_checks) == 1
    assert "5,200" in conc_checks[0]["message"]
    assert not any(c["code"] == "budget_shortfall" for c in dom_res["checks"])

    guidance = dom_res["budget_guidance"]
    assert guidance["recommended_item_budget_lkr"] == 5200.0  # 20 survival/MOQ units * 260
    assert guidance["unallocated_feasible_count"] == 2
    assert {u["sku_id"] for u in guidance["unallocated_feasible_skus"]} == {"SKU-005", "SKU-007"}
    assert guidance["min_unlock_next_budget_lkr"] == 31400.0  # 28600 + min(4000, 2800)
    assert guidance["min_moq_all_deficits_budget_lkr"] == 12000.0  # 5200 + 4000 + 2800
    assert guidance["full_horizon_budget_lkr"] == 46800.0  # 28600 + 35*400 + 30*140

    # 2. Balanced split across 2 SKUs with 1 feasible skipped deficit -> budget_shortfall
    split_po = {
        "budget_limit_lkr": 10000.0,
        "total_spent_lkr": 10000.0,
        "rationale": "Allocated LKR 10,000.00.",
        "items": [
            {"sku_id": "SKU-A", "product_name": "Item A", "units_ordered": 10, "unit_price_lkr": 500.0, "total_cost_lkr": 5000.0, "moq": 5, "confidence_level": "HIGH"},
            {"sku_id": "SKU-B", "product_name": "Item B", "units_ordered": 10, "unit_price_lkr": 500.0, "total_cost_lkr": 5000.0, "moq": 5, "confidence_level": "HIGH"},
        ],
    }
    split_state = {
        "deficits": [
            {"sku_id": "SKU-A", "product_name": "Item A", "current_stock": 0, "min_safety_stock": 5, "units_needed": 10, "unit_cost_lkr": 500.0},
            {"sku_id": "SKU-B", "product_name": "Item B", "current_stock": 0, "min_safety_stock": 5, "units_needed": 10, "unit_cost_lkr": 500.0},
            {"sku_id": "SKU-C", "product_name": "Item C", "current_stock": 0, "min_safety_stock": 5, "units_needed": 12, "unit_cost_lkr": 300.0},
        ],
        "supplier_quotes": [{"sku_id": "SKU-C", "supplier_id": "SUP-01", "unit_price_lkr": 300.0, "moq": 10, "in_stock": True}],
        "expiry_alerts": [],
        "overstock_items": [],
        "applied_rules": [],
    }
    split_res = audit_purchase_order(split_po, split_state)
    assert split_res["status"] == "WARNINGS"
    assert [c["code"] for c in split_res["checks"]] == ["budget_shortfall"]
    assert split_res["budget_guidance"]["recommended_item_budget_lkr"] == 5000.0
    assert split_res["budget_guidance"]["min_unlock_next_budget_lkr"] == 13000.0
    assert split_res["budget_guidance"]["full_horizon_budget_lkr"] == 13600.0

    # 3. Zero-allocation PO when budget < cheapest MOQ -> budget_shortfall
    zero_po = {"budget_limit_lkr": 1000.0, "total_spent_lkr": 0.0, "rationale": "", "items": []}
    zero_res = audit_purchase_order(zero_po, split_state)
    assert zero_res["status"] == "WARNINGS"
    assert [c["code"] for c in zero_res["checks"]] == ["budget_shortfall"]
    assert zero_res["budget_guidance"]["unallocated_feasible_count"] == 3
