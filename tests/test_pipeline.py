"""
tests/test_pipeline.py
Tests LangGraph StateGraph execution and Human-in-the-Loop breakpoint.
"""
import pandas as pd
from src.agent.runner import run_restock_pipeline, resume_pipeline_with_approval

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