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
                f"PO total spend LKR {total_spent_lkr:,.2f} exceeds budget limit "
                f"LKR {budget_limit_lkr:,.2f}."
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

    overstock_skus = {
        ov.get("sku_id")
        for ov in overstock_items
        if isinstance(ov, dict) and ov.get("sku_id")
    }

    for item in items:
        if not isinstance(item, dict):
            continue
        sku_id: Optional[str] = item.get("sku_id")
        label = str(item.get("product_name") or sku_id or "SKU")
        item_cost = _to_float(item.get("total_cost_lkr"), 0.0)
        share = (item_cost / total_spent_lkr) if total_spent_lkr > 0 else 0.0

        if sku_id and sku_id in expiry_days_by_sku and expiry_days_by_sku[sku_id] <= 3:
            days = expiry_days_by_sku[sku_id]
            checks.append({
                "code": "expiry_conflict",
                "severity": "CRITICAL",
                "sku_id": sku_id,
                "message": (
                    f"{label} ({sku_id}) has critical expiry risk "
                    f"({days} day(s) to expiry) while included in the PO."
                ),
            })

        if sku_id and sku_id in overstock_skus:
            checks.append({
                "code": "overstock_conflict",
                "severity": "WARNING",
                "sku_id": sku_id,
                "message": f"{label} ({sku_id}) is already flagged as overstocked.",
            })

        if len(deficits) >= 2 and total_spent_lkr > 0 and share > 0.70:
            checks.append({
                "code": "budget_concentration",
                "severity": "WARNING",
                "sku_id": sku_id,
                "message": (
                    f"{label} consumes {share * 100:.0f}% of total PO spend "
                    f"despite {len(deficits)} deficits."
                ),
            })

        confidence_level = str(item.get("confidence_level") or "").upper()
        if total_spent_lkr > 0 and confidence_level == "LOW" and share > 0.25:
            checks.append({
                "code": "low_confidence_spend",
                "severity": "WARNING",
                "sku_id": sku_id,
                "message": (
                    f"{label} has LOW demand confidence and accounts for "
                    f"{share * 100:.0f}% of total PO spend."
                ),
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
                    f"Rationale cites LKR {cited:,.2f}, which differs from "
                    f"PO total spent LKR {total_spent_lkr:,.2f}."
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
    }
