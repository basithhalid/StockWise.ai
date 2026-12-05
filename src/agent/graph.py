"""
src/agent/graph.py
LangGraph StateGraph orchestration pipeline with Human-in-the-Loop interrupts and adaptive replanning loops.
"""

import logging
import sys
from pathlib import Path
from typing import Literal, Dict, Any
import pandas as pd
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

logger = logging.getLogger(__name__)

# ---------------------------------------------------------
# Dynamic Path Resolution: Ensures imports work regardless of execution context
# ---------------------------------------------------------
CURRENT_DIR = Path(__file__).resolve().parent      # src/agent
SRC_DIR = CURRENT_DIR.parent                      # src
ROOT_DIR = SRC_DIR.parent                         # project root

for p in [str(SRC_DIR), str(ROOT_DIR), str(CURRENT_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

# ---------------------------------------------------------
# Standardized Module Imports
# ---------------------------------------------------------
try:
    from src.agent.telemetry import emit_execution_event, track_tool_step
except ImportError:
    try:
        from agent.telemetry import emit_execution_event, track_tool_step
    except ImportError:
        from telemetry import emit_execution_event, track_tool_step

try:
    from agent.state import RestockState
    from agent.guardrails import validate_budget_bounds, sanitize_merchant_input
    from agent.po_audit import audit_purchase_order
except ImportError:
    from state import RestockState
    from guardrails import validate_budget_bounds, sanitize_merchant_input
    from po_audit import audit_purchase_order

from forecasting.analyzer import (
    calculate_inventory_deficits,
    detect_overstock_items,
    analyze_demand_trends_and_market_intelligence,
    analyze_expiry_and_waste_risk,
    analyze_profitability_and_pricing,
)
from forecasting.optimizer import optimize_purchasing_plan, extract_standing_rules_from_feedback
try:
    from forecasting.calibration import (
        compute_sku_calibration_factors,
        apply_calibration_to_deficits,
    )
except ImportError:
    from src.forecasting.calibration import (
        compute_sku_calibration_factors,
        apply_calibration_to_deficits,
    )
try:
    from backend.db import (
        compare_suppliers_for_skus,
        save_purchase_order,
        list_merchant_rules,
        upsert_merchant_rule,
        record_feedback_outcomes,
        list_feedback_outcomes,
    )
except ImportError:
    from src.backend.db import (
        compare_suppliers_for_skus,
        save_purchase_order,
        list_merchant_rules,
        upsert_merchant_rule,
        record_feedback_outcomes,
        list_feedback_outcomes,
    )
from backend.rag import SupplierRAG
from backend.po_generator import generate_purchase_order_document

try:
    from agent.orchestrator import generate_tradeoff_rationale
except ImportError:
    try:
        from orchestrator import generate_tradeoff_rationale
    except ImportError:
        def generate_tradeoff_rationale(
            budget_lkr: float,
            deficits: list,
            allocation_plan: dict,
            strict_offline_mode: bool = False,
        ) -> str:
            spent = allocation_plan.get("total_spent_lkr", 0.0)
            return f"Restock plan optimized within LKR {budget_lkr:,.2f} budget."


# ---------------------------------------------------------
# Graph Nodes
# ---------------------------------------------------------

def ingest_and_analyze_node(state: RestockState) -> Dict[str, Any]:
    """
    Step 1: Enforces budget guardrails and deterministically calculates 7-day stock deficits.
    """
    # Guardrail check
    valid_budget, err = validate_budget_bounds(state.budget_lkr)
    if not valid_budget:
        emit_execution_event(
            "tool_failed",
            step_id="budget_constraints",
            tool_name="validate_budget_bounds",
            title="Checking budget constraints",
            description="Validating cash budget bounds",
            status="failed",
            detail=err,
        )
        return {"error_message": err}

    inv_df = pd.DataFrame(state.inventory_records)
    with track_tool_step(
        "inventory_analysis",
        "calculate_inventory_deficits",
        "Analyzing inventory",
        "Scanning current SKU stock levels, safety thresholds, expiry risk, and margins",
        detail_fn=lambda: f"{len(inv_df)} SKUs scanned ({len(expiry_alerts)} expiry alerts, {sum(1 for p in profitability if p.get('is_low_profitability'))} low-margin)",
    ):
        sales_df_for_inv = pd.DataFrame(state.sales_records)
        expiry_alerts = analyze_expiry_and_waste_risk(
            inventory_df=inv_df,
            sales_df=sales_df_for_inv
        )
        profitability = analyze_profitability_and_pricing(
            inventory_df=inv_df,
            sales_df=sales_df_for_inv
        )

    with track_tool_step(
        "sales_history_retrieval",
        "load_sales_records",
        "Retrieving sales history",
        "Preparing historical daily sales records for velocity analysis",
        detail_fn=lambda: f"{len(sales_df)} sales records processed; {len(deficits)} deficits, {len(overstock)} overstocked",
    ):
        sales_df = sales_df_for_inv
        deficits = calculate_inventory_deficits(
            inventory_df=inv_df,
            sales_df=sales_df,
            horizon_days=state.planning_horizon_days
        )
        overstock = detect_overstock_items(
            inventory_df=inv_df,
            sales_df=sales_df,
            horizon_days=state.planning_horizon_days
        )

    with track_tool_step(
        "demand_forecasting",
        "analyze_demand_trends",
        "Calculating demand forecasts",
        "Computing 7-day and 30-day demand trends and spike anomalies",
        detail_fn=lambda: f"{len(demand_trends)} SKU demand forecasts computed",
    ):
        demand_trends = analyze_demand_trends_and_market_intelligence(
            inventory_df=inv_df,
            sales_df=sales_df,
            horizon_days=state.planning_horizon_days
        )

    return {
        "deficits": deficits,
        "overstock_items": overstock,
        "demand_trends": demand_trends,
        "expiry_alerts": expiry_alerts,
        "profitability_report": profitability,
    }


def source_suppliers_node(state: RestockState) -> Dict[str, Any]:
    """
    Step 2: Fetches multi-vendor quotes from SQLite and semantic delivery terms from ChromaDB.
    """
    if not state.deficits:
        emit_execution_event(
            "tool_skipped",
            step_id="supplier_availability",
            tool_name="compare_suppliers_for_skus",
            title="Checking supplier availability",
            description="No replenishment deficits found; supplier lookup skipped",
            status="skipped",
            detail="0 deficit SKUs",
        )
        emit_execution_event(
            "tool_skipped",
            step_id="moq_evaluation",
            tool_name="evaluate_supplier_moqs",
            title="Evaluating minimum order quantities (MOQ)",
            description="No replenishment deficits found; MOQ evaluation skipped",
            status="skipped",
            detail="0 deficit SKUs",
        )
        return {"supplier_quotes": [], "supplier_pdf_terms": []}

    sku_ids = [item["sku_id"] for item in state.deficits]
    with track_tool_step(
        "supplier_availability",
        "compare_suppliers_for_skus",
        "Checking supplier availability",
        "Querying vendor quotes, stock availability, and delivery policies",
        detail_fn=lambda: f"{len(quotes)} quotes across {len(sku_ids)} SKUs; {len(term_snippets)} policy terms",
    ):
        quotes = compare_suppliers_for_skus(sku_ids)
        rag = SupplierRAG()
        pdf_terms = rag.query_terms("minimum order quantities delivery schedule payment terms", top_k=2)
        if pdf_terms:
            term_snippets = [f"Supplier {t.get('supplier_id')}: {t.get('content')}" for t in pdf_terms]
        else:
            seen_sup = {}
            for q in quotes:
                sid = str(q.get("supplier_id") or "")
                if sid and sid not in seen_sup:
                    seen_sup[sid] = (
                        f"Supplier {sid} ({q.get('supplier_name', sid)}): "
                        f"{q.get('lead_time_days', 2)}-day lead time."
                    )
            term_snippets = list(seen_sup.values())

    with track_tool_step(
        "moq_evaluation",
        "evaluate_supplier_moqs",
        "Evaluating minimum order quantities (MOQ)",
        "Checking semi-continuous MOQ floors and lead times per SKU",
        detail_fn=lambda: f"{in_stock_count}/{len(quotes)} quotes in stock (MOQ range {min_moq}–{max_moq} units)" if quotes else "No supplier quotes returned",
    ):
        in_stock_count = sum(1 for q in quotes if q.get("in_stock", True))
        moq_vals = [int(q.get("moq", 1)) for q in quotes] or [0]
        min_moq = min(moq_vals)
        max_moq = max(moq_vals)

    return {
        "supplier_quotes": quotes,
        "supplier_pdf_terms": term_snippets
    }


def optimize_budget_node(state: RestockState) -> Dict[str, Any]:
    """
    Step 3: Deterministic SciPy Knapsack Optimization strictly within available budget.
    Incorporates historical SKU demand calibration, standing merchant rules,
    merchant replanning feedback, previous order quantities, and expiry caps.
    """
    with track_tool_step(
        "budget_constraints",
        "apply_rules_and_calibration",
        "Checking budget constraints",
        "Loading standing merchant rules, demand calibration, and LKR budget bounds",
        detail_fn=lambda: f"Budget LKR {state.budget_lkr:,.2f} | {len(rules)} standing rule(s), {len(calibration_notes)} calibrated SKU(s)",
    ):
        rules = list_merchant_rules(enabled_only=True)
        solver_deficits = state.deficits
        calibration_notes: list = []
        try:
            sku_ids = [d["sku_id"] for d in state.deficits if d.get("sku_id")]
            outcomes = list_feedback_outcomes(sku_ids) if sku_ids else []
            factors = compute_sku_calibration_factors(outcomes)
            solver_deficits, calibration_notes = apply_calibration_to_deficits(
                state.deficits, factors
            )
        except Exception:
            logger.exception("Failed to compute SKU demand calibration; falling back to raw deficits")
            solver_deficits = state.deficits
            calibration_notes = []

    with track_tool_step(
        "allocation_optimization",
        "optimize_purchasing_plan",
        "Optimizing product allocation",
        "Solving MILP knapsack allocation within budget and MOQ constraints",
        detail_fn=lambda: f"{len(plan.get('items', []))} SKUs allocated (LKR {float(plan.get('total_spent_lkr', 0.0)):,.2f})",
    ):
        plan = optimize_purchasing_plan(
            budget_lkr=state.budget_lkr,
            deficits=solver_deficits,
            supplier_quotes=state.supplier_quotes,
            merchant_feedback=state.rejection_reason,
            previous_allocations=state.optimized_items,
            expiry_alerts=state.expiry_alerts,
            merchant_rules=rules,
        )

    result: Dict[str, Any] = {
        "optimized_items": plan.get("items", []),
        "total_allocated_cost": plan.get("total_spent_lkr", 0.0),
        "applied_rules": plan.get("applied_rules", []),
        "calibration_notes": calibration_notes,
    }
    if state.replanning_cycles == 0 and not state.initial_optimized_items:
        result["initial_optimized_items"] = plan.get("items", [])
    return result


def reason_and_draft_node(state: RestockState) -> Dict[str, Any]:
    """
    Step 4: Gemini synthesizes supplier trade-offs and generates a draft PO.
    """
    allocation_plan = {
        "items": state.optimized_items,
        "total_spent_lkr": state.total_allocated_cost,
        "budget_limit_lkr": state.budget_lkr,
        "remaining_budget_lkr": round(state.budget_lkr - state.total_allocated_cost, 2),
        "merchant_feedback": state.rejection_reason,
        "replanning_cycles": state.replanning_cycles
    }

    with track_tool_step(
        "shopping_list_generation",
        "generate_purchase_order_document",
        "Generating the shopping list",
        "Synthesizing supplier trade-off rationale and draft purchase order",
        detail_fn=lambda: f"PO {draft_po.get('po_id', 'draft')} with {len(state.optimized_items)} line item(s)",
    ):
        rationale = generate_tradeoff_rationale(
            budget_lkr=state.budget_lkr,
            deficits=state.deficits,
            allocation_plan=allocation_plan,
            strict_offline_mode=state.strict_offline_mode,
        )
        draft_po = generate_purchase_order_document(allocation_plan, rationale)

    with track_tool_step(
        "recommendation_validation",
        "audit_purchase_order",
        "Validating the final recommendations",
        "Running deterministic PO self-audit for budget, expiry, and confidence checks",
        detail_fn=lambda: f"Audit status: {audit_report.get('status', 'UNKNOWN')} ({len(audit_report.get('checks', []))} finding(s))",
    ):
        audit_report = audit_purchase_order(draft_po, state.model_dump())
        draft_po["audit_report"] = audit_report

    budget = float(state.budget_lkr or 0.0)
    spent = float(state.total_allocated_cost or 0.0)
    emit_execution_event(
        "execution_summary",
        extra={
            "products_analyzed": len(state.inventory_records or []),
            "products_recommended": len(state.optimized_items or []),
            "budget_lkr": budget,
            "total_estimated_cost": spent,
            "budget_utilization_pct": round((spent / budget) * 100.0, 1) if budget > 0 else 0.0,
            "validation_status": audit_report.get("status", "UNKNOWN"),
        },
    )

    return {
        "agent_rationale": rationale,
        "final_purchase_order": draft_po,
        "audit_report": audit_report,
    }


def human_approval_gate_node(state: RestockState) -> Dict[str, Any]:
    """
    Step 5: Human-in-the-Loop breakpoint. The graph pauses here for merchant sign-off.
    """
    return {}


def export_order_node(state: RestockState) -> Dict[str, Any]:
    """
    Step 6: Finalizes order status to APPROVED, persists to SQLite, records feedback outcomes, and produces final export.
    """
    po = dict(state.final_purchase_order or {})
    po["status"] = "APPROVED"
    logs = list(getattr(state, "logs", None) or [])
    try:
        save_purchase_order(po)
    except Exception as exc:
        logger.exception("Failed to persist purchase order %s to SQLite", po.get("po_id"))
        logs.append(f"Warning: failed to persist purchase order {po.get('po_id') or ''} to SQLite: {exc}")
        return {"final_purchase_order": po, "logs": logs}

    try:
        record_feedback_outcomes(
            po.get("po_id", ""),
            state.initial_optimized_items or state.optimized_items,
            po.get("items", []),
        )
    except Exception as exc:
        logger.exception("Failed to record feedback outcomes for PO %s", po.get("po_id"))
        logs.append(f"Warning: failed to record feedback outcomes for PO {po.get('po_id') or ''}: {exc}")
        return {"final_purchase_order": po, "logs": logs}

    return {"final_purchase_order": po}


def replan_node(state: RestockState) -> Dict[str, Any]:
    """
    Adaptive Replanning Node: Handles merchant modifications, optionally saves standing rules,
    and resets save_feedback_as_rule for subsequent cycles.
    """
    sanitized_ok, clean_reason = sanitize_merchant_input(state.rejection_reason or "")
    new_cycles = state.replanning_cycles + 1
    logs = list(getattr(state, "logs", None) or [])
    logs_updated = False

    if sanitized_ok and state.save_feedback_as_rule and clean_reason.strip():
        try:
            extracted_rules = extract_standing_rules_from_feedback(
                clean_reason,
                state.inventory_records,
                state.supplier_quotes,
            )
            existing_by_sku = {r["sku_id"]: r for r in list_merchant_rules(enabled_only=False)}
            for rule in extracted_rules:
                prev = existing_by_sku.get(rule["sku_id"])
                if prev:
                    merged = dict(prev)
                    merged["enabled"] = True
                    if rule.get("blocked_sku"):
                        merged["blocked_sku"] = True
                    if rule.get("max_order_qty") is not None:
                        merged["max_order_qty"] = rule["max_order_qty"]
                    if rule.get("preferred_supplier_id"):
                        merged["preferred_supplier_id"] = rule["preferred_supplier_id"]
                        if merged.get("blocked_supplier_id") == merged["preferred_supplier_id"]:
                            merged["blocked_supplier_id"] = None
                    if rule.get("blocked_supplier_id"):
                        merged["blocked_supplier_id"] = rule["blocked_supplier_id"]
                        if merged.get("preferred_supplier_id") == merged["blocked_supplier_id"]:
                            merged["preferred_supplier_id"] = None
                    if rule.get("notes"):
                        merged["notes"] = rule["notes"]
                    rule_to_save = merged
                else:
                    rule_to_save = rule
                upsert_merchant_rule(rule_to_save)
            if extracted_rules:
                logs.append(f"Saved {len(extracted_rules)} standing merchant rule(s) from feedback.")
                logs_updated = True
        except Exception as exc:
            logger.exception("Failed to extract or persist standing merchant rules from feedback")
            logs.append(f"Warning: failed to persist standing merchant rule(s): {exc}")
            logs_updated = True

    result: Dict[str, Any] = {
        "replanning_cycles": new_cycles,
        "rejection_reason": clean_reason if sanitized_ok else "Invalid feedback",
        "save_feedback_as_rule": False,
    }
    if logs_updated:
        result["logs"] = logs
    return result


# ---------------------------------------------------------
# Conditional Edge Router
# ---------------------------------------------------------

def route_after_approval(state: RestockState) -> Literal["export_order", "replan", "end"]:
    """
    Routes the execution based on human approval state.
    """
    if state.is_approved:
        return "export_order"
    elif state.replanning_cycles < state.max_replanning_cycles:
        return "replan"
    return "end"


# ---------------------------------------------------------
# Graph Construction & Compilation
# ---------------------------------------------------------

def create_stockwise_pipeline(checkpointer=None):
    """
    Builds and compiles the complete LangGraph StateGraph with interrupt checkpoints.
    """
    workflow = StateGraph(RestockState)

    # 1. Add all functional nodes
    workflow.add_node("analyze_stock", ingest_and_analyze_node)
    workflow.add_node("source_suppliers", source_suppliers_node)
    workflow.add_node("optimize_budget", optimize_budget_node)
    workflow.add_node("reason_and_draft", reason_and_draft_node)
    workflow.add_node("human_approval_gate", human_approval_gate_node)
    workflow.add_node("export_order", export_order_node)
    workflow.add_node("replan", replan_node)

    # 2. Add sequential execution edges
    workflow.set_entry_point("analyze_stock")
    workflow.add_edge("analyze_stock", "source_suppliers")
    workflow.add_edge("source_suppliers", "optimize_budget")
    workflow.add_edge("optimize_budget", "reason_and_draft")
    workflow.add_edge("reason_and_draft", "human_approval_gate")

    # 3. Add Human-in-the-Loop conditional edge
    workflow.add_conditional_edges(
        "human_approval_gate",
        route_after_approval,
        {
            "export_order": "export_order",
            "replan": "replan",
            "end": END
        }
    )

    # 4. Replanning loops back to supplier sourcing / knapsack optimization
    workflow.add_edge("replan", "optimize_budget")
    workflow.add_edge("export_order", END)

    # 5. Compile with a persistent SQLite checkpointer (falling back to MemorySaver)
    if checkpointer is not None:
        memory = checkpointer
    else:
        try:
            import os
            import sqlite3
            import tempfile
            from langgraph.checkpoint.sqlite import SqliteSaver

            db_path = Path(os.getenv("STOCKWISE_DB_PATH", str(ROOT_DIR / "data" / "stockwise.db"))).resolve()
            if db_path.is_relative_to(Path(tempfile.gettempdir()).resolve()):
                memory = MemorySaver()
            else:
                db_path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(str(db_path.parent / "checkpoints.db"), check_same_thread=False)
                memory = SqliteSaver(conn)
        except Exception:
            memory = MemorySaver()
    app = workflow.compile(
        checkpointer=memory,
        interrupt_before=["human_approval_gate"]
    )
    return app