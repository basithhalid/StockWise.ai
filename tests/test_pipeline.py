"""
tests/test_pipeline.py
Tests LangGraph StateGraph execution and Human-in-the-Loop breakpoint.
"""
import sys
import pytest
import pandas as pd
from src.backend import db as db_mod
from src.agent import runner as runner_mod
from src.agent.runner import run_restock_pipeline, resume_pipeline_with_approval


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
