"""
src/agent/runner.py
Helper functions to invoke and resume the LangGraph workflow from FastAPI, Streamlit, or CLI.
Maintains a shared SqliteSaver checkpointer (with MemorySaver fallback) so thread_id state persists across restarts, HITL pauses, and replan cycles.
"""

import logging
import os
import sqlite3
from typing import Dict, Any, Optional
from langgraph.checkpoint.memory import MemorySaver
from src.agent.graph import create_stockwise_pipeline
from src.agent.state import RestockState

logger = logging.getLogger(__name__)
CHECKPOINT_DB_PATH = "stockwise_checkpoints.db"


def _resolve_checkpoint_db_path(checkpoint_db_path: Optional[str] = None) -> str:
    if checkpoint_db_path is not None:
        return checkpoint_db_path
    return os.getenv("STOCKWISE_CHECKPOINT_DB_PATH") or CHECKPOINT_DB_PATH


def _create_checkpointer(checkpoint_db_path: Optional[str] = None):
    resolved_path = _resolve_checkpoint_db_path(checkpoint_db_path)
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
        conn = sqlite3.connect(resolved_path, check_same_thread=False)
        return SqliteSaver(conn)
    except (ImportError, sqlite3.Error) as exc:
        logger.warning(
            "Failed to initialize SqliteSaver checkpointer at %s (%s); falling back to MemorySaver.",
            resolved_path,
            exc,
        )
        return MemorySaver()


# Shared persistent checkpointer and compiled LangGraph pipeline instance
_CURRENT_CHECKPOINT_DB_PATH = _resolve_checkpoint_db_path()
_SHARED_CHECKPOINTER = _create_checkpointer(_CURRENT_CHECKPOINT_DB_PATH)
_SHARED_PIPELINE = create_stockwise_pipeline(checkpointer=_SHARED_CHECKPOINTER)


def reset_shared_pipeline(checkpoint_db_path: Optional[str] = None):
    """Rebuilds the shared checkpointer and compiled pipeline against the current DB path."""
    global _CURRENT_CHECKPOINT_DB_PATH, _SHARED_CHECKPOINTER, _SHARED_PIPELINE
    prev_conn = getattr(_SHARED_CHECKPOINTER, "conn", None)
    _CURRENT_CHECKPOINT_DB_PATH = _resolve_checkpoint_db_path(checkpoint_db_path)
    _SHARED_CHECKPOINTER = _create_checkpointer(_CURRENT_CHECKPOINT_DB_PATH)
    _SHARED_PIPELINE = create_stockwise_pipeline(checkpointer=_SHARED_CHECKPOINTER)
    if prev_conn is not None:
        try:
            prev_conn.close()
        except sqlite3.Error:
            pass
    return _SHARED_PIPELINE


def get_shared_pipeline():
    """Returns the shared compiled pipeline, rebuilding if STOCKWISE_CHECKPOINT_DB_PATH changed."""
    if _resolve_checkpoint_db_path() != _CURRENT_CHECKPOINT_DB_PATH:
        return reset_shared_pipeline()
    return _SHARED_PIPELINE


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
    pipeline = get_shared_pipeline()
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = RestockState(
        budget_lkr=budget_lkr,
        planning_horizon_days=planning_horizon_days,
        strict_offline_mode=strict_offline_mode,
        inventory_records=inventory_records,
        sales_records=sales_records
    )

    # Runs until interrupted before 'human_approval_gate'
    pipeline.invoke(initial_state.model_dump(), config=config)
    current_state = pipeline.get_state(config)
    return current_state.values


def resume_pipeline_with_approval(
    approved: bool,
    rejection_reason: Optional[str] = None,
    thread_id: str = "default_session",
    save_as_rule: bool = False,
) -> Dict[str, Any]:
    """
    Resumes the paused LangGraph workflow after merchant reviews the draft order.
    """
    pipeline = get_shared_pipeline()
    config = {"configurable": {"thread_id": thread_id}}

    # Update state with merchant decision
    pipeline.update_state(
        config,
        {
            "is_approved": approved,
            "rejection_reason": rejection_reason,
            "save_feedback_as_rule": bool(save_as_rule and not approved),
        },
        as_node="human_approval_gate"
    )

    # Continue execution to final export or replanning
    pipeline.invoke(None, config=config)
    final_state = pipeline.get_state(config)
    return final_state.values
