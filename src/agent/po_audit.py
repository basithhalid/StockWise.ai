"""
src/agent/po_audit.py
Deterministic, zero-LLM pre-approval self-audit for draft Purchase Orders.
"""

import math
import re
from typing import Any, Dict, List, Optional

_RATIONALE_SPEND_PATTERN = re.compile(
    r"(?:total\s+(?:spend|spent|cost)|budget\s+used)[^0-9]{0,20}(?:rs\.?|lkr)\s*([\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)


def _to_float(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else default
    except (TypeError, ValueError):
        return default


def _to_int(value: Any, default: int) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = float(value)
        return int(parsed) if math.isfinite(parsed) else default
    except (TypeError, ValueError):
        return default


def _compute_budget_guidance(
    po: Dict[str, Any],
    state: Dict[str, Any],
    expiry_days_by_sku: Dict[str, int],
) -> tuple[Dict[str, Any], Dict[str, float]]:
    """
    Computes deterministic budget guidance:
    - Lean survival + MOQ spend for items already in the draft PO.
    - Minimum unlock budget (cheapest skipped MOQ) and full-horizon budget across feasible deficits.
    """
    total_spent_lkr = _to_float(po.get("total_spent_lkr"), 0.0)
    items: List[Dict[str, Any]] = [i for i in (po.get("items") or []) if isinstance(i, dict)]
    deficits: List[Dict[str, Any]] = [d for d in (state.get("deficits") or []) if isinstance(d, dict)]
    supplier_quotes: List[Dict[str, Any]] = [q for q in (state.get("supplier_quotes") or []) if isinstance(q, dict)]
    applied_rules: List[Dict[str, Any]] = [r for r in (state.get("applied_rules") or []) if isinstance(r, dict)]

    deficits_by_sku: Dict[str, Dict[str, Any]] = {}
    for d in deficits:
        d_sku = str(d.get("sku_id") or "")
        if d_sku and d_sku not in deficits_by_sku:
            deficits_by_sku[d_sku] = d

    quotes_by_sku: Dict[str, List[Dict[str, Any]]] = {}
    for q in supplier_quotes:
        q_sku = str(q.get("sku_id") or "")
        if q_sku:
            quotes_by_sku.setdefault(q_sku, []).append(q)

    rule_actions_by_sku: Dict[str, set[str]] = {}
    for r in applied_rules:
        r_sku = str(r.get("sku_id") or "")
        if r_sku:
            rule_actions_by_sku.setdefault(r_sku, set()).add(str(r.get("action") or ""))

    allocated_skus = set()
    lean_cost_by_sku: Dict[str, float] = {}
    recommended_item_budget = 0.0
    alloc_full_horizon_total = 0.0

    for item in items:
        sku_id = str(item.get("sku_id") or "")
        if sku_id:
            allocated_skus.add(sku_id)
        item_cost = _to_float(item.get("total_cost_lkr"), 0.0)
        units_ordered = max(0, _to_int(item.get("units_ordered"), 0))
        unit_price = _to_float(item.get("unit_price_lkr"), 0.0)
        if unit_price <= 0 and units_ordered > 0 and item_cost > 0:
            unit_price = item_cost / units_ordered
        moq_val = max(1, _to_int(item.get("moq"), 1))

        d_row = deficits_by_sku.get(sku_id)
        if d_row is not None and d_row.get("min_safety_stock") is not None:
            min_safe = max(0, _to_int(d_row.get("min_safety_stock"), 0))
            cur_stk = max(0, _to_int(d_row.get("current_stock"), 0))
            safety_gap = max(0, min_safe - cur_stk)
            lean_units = min(units_ordered, max(moq_val, safety_gap)) if units_ordered > 0 else 0
            lean_cost = round(lean_units * unit_price, 2)
        else:
            lean_cost = round(item_cost, 2)

        if d_row is not None and d_row.get("units_needed") is not None:
            alloc_needed = max(units_ordered, max(moq_val, _to_int(d_row.get("units_needed"), units_ordered)))
            alloc_full_cost = max(item_cost, round(alloc_needed * unit_price, 2))
        else:
            alloc_full_cost = item_cost

        if sku_id:
            lean_cost_by_sku[sku_id] = lean_cost_by_sku.get(sku_id, 0.0) + lean_cost
        recommended_item_budget += lean_cost
        alloc_full_horizon_total += alloc_full_cost

    unallocated_feasible_skus: List[Dict[str, Any]] = []
    for d in deficits:
        d_sku = str(d.get("sku_id") or "")
        if not d_sku or d_sku in allocated_skus:
            continue
        sku_rule_actions = rule_actions_by_sku.get(d_sku, set())
        if "blocked_sku" in sku_rule_actions or "blocked_supplier_no_alternative" in sku_rule_actions:
            continue

        cur_stk = max(0, _to_int(d.get("current_stock"), 0))
        min_safe = max(0, _to_int(d.get("min_safety_stock"), 0))
        if d_sku in expiry_days_by_sku and expiry_days_by_sku[d_sku] <= 3 and cur_stk >= min_safe > 0:
            continue

        units_needed = max(0, _to_int(d.get("units_needed"), 0))
        if units_needed <= 0:
            continue

        sku_quotes = quotes_by_sku.get(d_sku, [])
        if sku_quotes:
            in_stock_quotes = [q for q in sku_quotes if q.get("in_stock", True)]
            if not in_stock_quotes:
                continue
            feasible_quotes = [q for q in in_stock_quotes if max(1, _to_int(q.get("moq"), 1)) <= units_needed]
            if not feasible_quotes:
                continue
            best_q = min(feasible_quotes, key=lambda q: _to_float(q.get("unit_price_lkr"), 0.0))
            eff_moq = max(1, _to_int(best_q.get("moq"), 1))
            unit_price = _to_float(best_q.get("unit_price_lkr"), _to_float(d.get("unit_cost_lkr"), 0.0))
        else:
            eff_moq = max(1, _to_int(d.get("moq"), 1))
            unit_price = _to_float(d.get("unit_cost_lkr"), 0.0)

        moq_unlock_cost = round(eff_moq * unit_price, 2)
        full_horizon_cost = round(max(eff_moq, units_needed) * unit_price, 2)
        unallocated_feasible_skus.append({
            "sku_id": d_sku,
            "product_name": str(d.get("product_name") or d_sku),
            "moq_unlock_cost_lkr": moq_unlock_cost,
            "full_horizon_cost_lkr": full_horizon_cost,
        })

    recommended_item_budget_lkr = round(recommended_item_budget, 2)
    if unallocated_feasible_skus:
        cheapest_unlock = min(u["moq_unlock_cost_lkr"] for u in unallocated_feasible_skus)
        min_unlock_next_budget_lkr = round(total_spent_lkr + cheapest_unlock, 2)
    else:
        min_unlock_next_budget_lkr = round(total_spent_lkr, 2)

    min_moq_all_deficits_budget_lkr = round(
        recommended_item_budget_lkr + sum(u["moq_unlock_cost_lkr"] for u in unallocated_feasible_skus),
        2,
    )
    full_horizon_budget_lkr = round(
        alloc_full_horizon_total + sum(u["full_horizon_cost_lkr"] for u in unallocated_feasible_skus),
        2,
    )

    guidance = {
        "recommended_item_budget_lkr": recommended_item_budget_lkr,
        "allocated_item_spend_lkr": round(total_spent_lkr, 2),
        "unallocated_feasible_count": len(unallocated_feasible_skus),
        "min_unlock_next_budget_lkr": min_unlock_next_budget_lkr,
        "min_moq_all_deficits_budget_lkr": min_moq_all_deficits_budget_lkr,
        "full_horizon_budget_lkr": full_horizon_budget_lkr,
        "unallocated_feasible_skus": unallocated_feasible_skus,
    }
    return guidance, lean_cost_by_sku


def audit_purchase_order(po_doc: Dict[str, Any], state_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Runs deterministic warn-only verification checks against a draft PO and pipeline state.
    Never modifies PO quantities or raises on missing/None fields.
    """
    po = po_doc or {}
    state = state_data or {}

    budget_limit_lkr = _to_float(po.get("budget_limit_lkr"), 0.0)
    total_spent_lkr = _to_float(po.get("total_spent_lkr"), 0.0)
    items: List[Dict[str, Any]] = list(po.get("items") or [])
    rationale = str(po.get("rationale") or "")

    deficits = list(state.get("deficits") or [])
    expiry_alerts = list(state.get("expiry_alerts") or [])
    overstock_items = list(state.get("overstock_items") or [])

    checks: List[Dict[str, Any]] = []

    if total_spent_lkr > budget_limit_lkr + 1e-6:
        checks.append({
            "code": "budget_overrun",
            "severity": "CRITICAL",
            "sku_id": None,
            "message": (
                f"Order total (LKR {total_spent_lkr:,.0f}) is over your LKR {budget_limit_lkr:,.0f} budget."
            ),
        })

    expiry_days_by_sku: Dict[str, int] = {}
    for alert in expiry_alerts:
        if not isinstance(alert, dict):
            continue
        sku_id = alert.get("sku_id")
        if not sku_id:
            continue
        days = _to_int(alert.get("days_to_expiry"), 999)
        if sku_id not in expiry_days_by_sku or days < expiry_days_by_sku[sku_id]:
            expiry_days_by_sku[sku_id] = days

    budget_guidance, lean_cost_by_sku = _compute_budget_guidance(po, state, expiry_days_by_sku)
    concentration_triggered = False

    overstock_skus = {
        ov.get("sku_id")
        for ov in overstock_items
        if isinstance(ov, dict) and ov.get("sku_id")
    }

    for item in items:
        if not isinstance(item, dict):
            continue
        sku_id: Optional[str] = item.get("sku_id")
        label = str(item.get("product_name") or sku_id or "Item")
        item_cost = _to_float(item.get("total_cost_lkr"), 0.0)
        share = (item_cost / total_spent_lkr) if total_spent_lkr > 0 else 0.0

        if sku_id and sku_id in expiry_days_by_sku and expiry_days_by_sku[sku_id] <= 3:
            days = expiry_days_by_sku[sku_id]
            checks.append({
                "code": "expiry_conflict",
                "severity": "CRITICAL",
                "sku_id": sku_id,
                "message": (
                    f"{label} expires in {days} day(s) — sell or discount current stock before restocking."
                ),
            })

        if sku_id and sku_id in overstock_skus:
            checks.append({
                "code": "overstock_conflict",
                "severity": "WARNING",
                "sku_id": sku_id,
                "message": f"{label} already has extra stock on the shelf.",
            })

        if len(deficits) >= 2 and total_spent_lkr > 0 and share > 0.70:
            concentration_triggered = True
            item_lean = lean_cost_by_sku.get(str(sku_id or ""), budget_guidance["recommended_item_budget_lkr"])
            parts = [f"{label} uses {share * 100:.0f}% of this order while {len(deficits)} items are low."]
            if item_lean < item_cost - 1e-6:
                parts.append(f"Minimum needed to stay safe is LKR {item_lean:,.0f}.")
            if budget_guidance["unallocated_feasible_count"] > 0:
                extra_needed = max(0.0, budget_guidance["min_unlock_next_budget_lkr"] - total_spent_lkr)
                parts.append(
                    f"Add LKR {extra_needed:,.0f} more (LKR {budget_guidance['min_unlock_next_budget_lkr']:,.0f} total) to fit another item."
                )
            elif item_lean < item_cost - 1e-6:
                parts.append("The extra stock covers upcoming days.")
            checks.append({
                "code": "budget_concentration",
                "severity": "WARNING",
                "sku_id": sku_id,
                "message": " ".join(parts),
            })

        confidence_level = str(item.get("confidence_level") or "").upper()
        if total_spent_lkr > 0 and confidence_level == "LOW" and share > 0.25:
            checks.append({
                "code": "low_confidence_spend",
                "severity": "WARNING",
                "sku_id": sku_id,
                "message": (
                    f"{label} has limited sales history yet uses {share * 100:.0f}% of this order."
                ),
            })

    if not concentration_triggered and budget_guidance["unallocated_feasible_count"] > 0:
        unalloc_cnt = budget_guidance["unallocated_feasible_count"]
        parts = [f"{unalloc_cnt} low-stock item(s) didn't fit in your LKR {budget_limit_lkr:,.0f} budget."]
        if items:
            if budget_guidance["recommended_item_budget_lkr"] < total_spent_lkr - 1e-6:
                parts.append(f"Minimum for these items is LKR {budget_guidance['recommended_item_budget_lkr']:,.0f}.")
            parts.append(f"Budget LKR {budget_guidance['min_unlock_next_budget_lkr']:,.0f} to add 1 more item.")
        else:
            parts.append(f"Need at least LKR {budget_guidance['min_unlock_next_budget_lkr']:,.0f} to meet the smallest supplier order.")
        checks.append({
            "code": "budget_shortfall",
            "severity": "WARNING",
            "sku_id": None,
            "message": " ".join(parts),
        })

    for match in _RATIONALE_SPEND_PATTERN.finditer(rationale):
        cited = _to_float(match.group(1).replace(",", ""), -1.0)
        if cited < 0:
            continue
        is_empty_mismatch = not items and cited > 0
        is_ratio_mismatch = total_spent_lkr > 0 and (abs(cited - total_spent_lkr) / total_spent_lkr) > 0.10
        if is_empty_mismatch or is_ratio_mismatch:
            checks.append({
                "code": "rationale_mismatch",
                "severity": "WARNING",
                "sku_id": None,
                "message": (
                    f"Summary mentions LKR {cited:,.0f}, while the order total is LKR {total_spent_lkr:,.0f}."
                ),
            })
            break

    critical_count = sum(1 for c in checks if c["severity"] == "CRITICAL")
    warning_count = sum(1 for c in checks if c["severity"] == "WARNING")
    if critical_count > 0:
        status = "CRITICAL_FLAGS"
    elif warning_count > 0:
        status = "WARNINGS"
    else:
        status = "CLEAN"

    return {
        "status": status,
        "critical_count": critical_count,
        "warning_count": warning_count,
        "checks": checks,
        "budget_guidance": budget_guidance,
    }
