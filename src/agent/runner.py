"""
src/agent/runner.py
Helper functions to invoke and resume the LangGraph workflow from FastAPI, Streamlit, or CLI.
Maintains a shared SqliteSaver checkpointer (with MemorySaver fallback) so thread_id state persists across restarts, HITL pauses, and replan cycles.
"""

import sqlite3
from typing import Dict, Any, Optional
from langgraph.checkpoint.memory import MemorySaver
from src.agent.graph import create_stockwise_pipeline
from src.agent.state import RestockState


def _create_checkpointer():
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
        conn = sqlite3.connect("stockwise_checkpoints.db", check_same_thread=False)
        return SqliteSaver(conn)
    except Exception:
        return MemorySaver()


# Shared persistent checkpointer and compiled LangGraph pipeline instance
_SHARED_CHECKPOINTER = _create_checkpointer()
_SHARED_PIPELINE = create_stockwise_pipeline(checkpointer=_SHARED_CHECKPOINTER)


def run_restock_pipeline(
    budget_lkr: float,
    inventory_records: list,
    sales_records: list,
    thread_id: str = "default_session",
    planning_horizon_days: int = 7,
    strict_offline_mode: bool = False,
) -> Dict[str, Any]:
    """
    Starts the workflow and runs until the Human-in-the-Loop approval gate.
    """
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = RestockState(
        budget_lkr=budget_lkr,
        planning_horizon_days=planning_horizon_days,
        strict_offline_mode=strict_offline_mode,
        inventory_records=inventory_records,
        sales_records=sales_records
    )

    # Runs until interrupted before 'human_approval_gate'
    _SHARED_PIPELINE.invoke(initial_state.model_dump(), config=config)
    current_state = _SHARED_PIPELINE.get_state(config)
    return current_state.values


def resume_pipeline_with_approval(
    approved: bool,
    rejection_reason: Optional[str] = None,
    thread_id: str = "default_session"
) -> Dict[str, Any]:
    """
    Resumes the paused LangGraph workflow after merchant reviews the draft order.
    """
    config = {"configurable": {"thread_id": thread_id}}

    # Update state with merchant decision
    _SHARED_PIPELINE.update_state(
        config,
        {
            "is_approved": approved,
            "rejection_reason": rejection_reason
        },
        as_node="human_approval_gate"
    )

    # Continue execution to final export or replanning
    _SHARED_PIPELINE.invoke(None, config=config)
    final_state = _SHARED_PIPELINE.get_state(config)
    return final_state.values
