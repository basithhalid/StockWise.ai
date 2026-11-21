"""
src/agent/runner.py
Helper functions to invoke and resume the LangGraph workflow from Streamlit or CLI.
"""

from typing import Dict, Any
from src.agent.graph import create_stockwise_pipeline
from src.agent.state import RestockState


def run_restock_pipeline(
    budget_lkr: float,
    inventory_records: list,
    sales_records: list,
    thread_id: str = "default_session"
) -> Dict[str, Any]:
    """
    Starts the workflow and runs until the Human-in-the-Loop approval gate.
    """
    app = create_stockwise_pipeline()
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = RestockState(
        budget_lkr=budget_lkr,
        inventory_records=inventory_records,
        sales_records=sales_records
    )

    # Runs until interrupted before 'human_approval_gate'
    app.invoke(initial_state.model_dump(), config=config)
    current_state = app.get_state(config)
    return current_state.values


def resume_pipeline_with_approval(
    approved: bool,
    rejection_reason: str = None,
    thread_id: str = "default_session"
) -> Dict[str, Any]:
    """
    Resumes the paused LangGraph workflow after merchant reviews the draft order.
    """
    app = create_stockwise_pipeline()
    config = {"configurable": {"thread_id": thread_id}}

    # Update state with merchant decision
    app.update_state(
        config,
        {
            "is_approved": approved,
            "rejection_reason": rejection_reason
        },
        as_node="human_approval_gate"
    )

    # Continue execution to final export or replanning
    app.invoke(None, config=config)
    final_state = app.get_state(config)
    return final_state.values