"""
src/forecasting/optimizer.py
Deterministic Bounded Knapsack Budget Optimizer using SciPy / PuLP logic.
Guarantees 0% budget overruns and supports exact unit adjustments (e.g., 'reduce sugar by 2 units',
'add 5 units of dhal', 'set milk to 4') during Human-in-the-Loop replanning.
"""

import re
from difflib import SequenceMatcher
from typing import List, Dict, Any, Optional, Tuple
from scipy.optimize import milp, LinearConstraint, Bounds
import numpy as np


def _token_matches_clause(product_tokens: List[str], clause: str) -> bool:
    """
    Matches product keywords against a user feedback clause, tolerating minor typos (e.g. 'whote sugar').
    """
    clause_words = [w for w in re.split(r"\W+", clause.lower()) if len(w) >= 3]
    for pt in product_tokens:
        if pt in clause:
            return True
        for cw in clause_words:
            if SequenceMatcher(None, pt, cw).ratio() >= 0.80:
                return True
    return False


def _apply_feedback_constraints(
    product_name: str,
    sku_id: str,
    base_weight: float,
    base_max_units: int,
    current_ordered_qty: int,
    feedback: Optional[str]
) -> Tuple[float, int, int]:
    """
    Translates natural-language merchant replanning instructions into MILP priority weights and
    exact (min_units, max_units) bounds:
    - 'reduce white sugar by 2 units' -> locks/caps sugar at max(0, current_ordered_qty - 2)
    - 'add 5 units of dhal' -> boosts weight and targets current_ordered_qty + 5
    - 'set sugar to 40 units' -> caps/targets 40 units
    - 'remove sugar' -> (0, 0)
    """
    if not feedback or feedback.strip().lower() in ("", "invalid feedback"):
        return base_weight, 0, base_max_units

    fb = feedback.lower()
    stop_words = {
        "full", "cream", "super", "gold", "care", "special", "mixed", "fruit",
        "400g", "1kg", "5kg", "500g", "300g", "100g", "200g", "100s", "units", "unit"
    }
    tokens = [t for t in re.split(r"\W+", product_name.lower()) if len(t) >= 3 and t not in stop_words]
    tokens.append(sku_id.lower())

    clauses = re.split(r"[,;]|(?:\band\b)|(?:\bbut\b)", fb)
    boost_verbs = ("add", "more", "prioritize", "increase", "include", "prefer", "focus", "extra", "boost", "buy", "plus")
    reduce_verbs = ("reduce", "less", "cut", "lower", "decrease", "minus", "subtract", "drop", "trim")
    set_verbs = ("set", "make", "limit", "cap", "only", "exactly")
    remove_verbs = ("remove", "exclude", "skip", "no ", "without", "cancel", "zero")

    weight = base_weight
    min_units = 0
    max_units = base_max_units
    ref_qty = current_ordered_qty if current_ordered_qty > 0 else base_max_units

    for clause in clauses:
        if not _token_matches_clause(tokens, clause):
            continue

        # Check for an explicit number in this clause (e.g., "by 2", "2 units", "to 40")
        num_match = re.search(r"\b(\d+)\b", clause)
        num_val = int(num_match.group(1)) if num_match else None

        # 1. Complete removal ('remove sugar', '0 sugar')
        if any(v in clause for v in remove_verbs) and (num_val is None or num_val == 0):
            return weight * 0.01, 0, 0

        # 2. Reduction ('reduce white sugar by 2 units' or 'reduce wheat flour')
        if any(v in clause for v in reduce_verbs):
            if num_val is not None:
                # Exact unit reduction from the currently ordered quantity
                target_qty = max(0, ref_qty - num_val)
                # Keep high priority weight on the remaining units so MILP keeps exactly target_qty
                return weight * 5.0, 0, target_qty
            else:
                # General reduction without a number -> cut current allocation in half
                target_qty = max(0, int(ref_qty * 0.5)) if current_ordered_qty > 0 else max(1, int(base_max_units * 0.35))
                return weight * 0.25, 0, target_qty

        # 3. Exact target ('set sugar to 40 units' or 'only 10 sugar')
        if any(v in clause for v in set_verbs) and num_val is not None:
            return weight * 8.0, 0, num_val

        # 4. Addition / Priority Boost ('add 5 units of dhal', 'increase dhal by 3', or 'add more dhal')
        if any(v in clause for v in boost_verbs):
            if num_val is not None:
                # If 'to N' was phrased as 'increase dhal to 20', set target to N; if 'by N' or 'add N', add N to current_ordered_qty
                if re.search(r"\bto\s+" + str(num_val) + r"\b", clause):
                    target_qty = num_val
                else:
                    target_qty = current_ordered_qty + num_val
                return weight * 10.0, 0, max(target_qty, 1)
            else:
                return weight * 8.0, 0, max(base_max_units, current_ordered_qty + 10)

        # 5. Fallback if product + number mentioned ('sugar 50')
        if num_val is not None:
            return weight * 8.0, 0, num_val

        weight *= 6.0

    return weight, min_units, max_units


def optimize_purchasing_plan(
        budget_lkr: float,
        deficits: List[Dict[str, Any]],
        supplier_quotes: List[Dict[str, Any]],
        merchant_feedback: Optional[str] = None,
        previous_allocations: Optional[List[Dict[str, Any]]] = None,
        expiry_alerts: Optional[List[Dict[str, Any]]] = None
) -> Dict[str, Any]:
    """
    Allocates units to restock strictly within budget_lkr using semi-continuous MOQ constraints
    (x_i == 0 or eff_moq_i <= x_i <= max_units_i) and perishability caps.
    """
    if not deficits or budget_lkr <= 0:
        return {
            "items": [],
            "total_spent": 0.0,
            "total_spent_lkr": 0.0,
            "remaining_budget": budget_lkr,
            "remaining_budget_lkr": budget_lkr,
            "budget_limit_lkr": budget_lkr,
        }

    prev_qty_map: Dict[str, int] = {}
    if previous_allocations:
        for pa in previous_allocations:
            prev_qty_map[str(pa.get("sku_id"))] = int(pa.get("units_ordered", 0))

    expiry_skip_skus = set()
    if expiry_alerts:
        for alert in expiry_alerts:
            if int(alert.get("days_to_expiry", 999)) <= 3:
                expiry_skip_skus.add(str(alert.get("sku_id")))

    candidates = []
    has_explicit_feedback = bool(
        merchant_feedback and merchant_feedback.strip().lower() not in ("", "invalid feedback")
    )

    for item in deficits:
        sku = str(item["sku_id"])
        # Perishability cap: do not stack fresh stock on items expiring in <=3d if safety stock is already met
        cur_stk = int(item.get("current_stock", 0))
        min_safe = int(item.get("min_safety_stock", 0))
        if sku in expiry_skip_skus and cur_stk >= min_safe and min_safe > 0:
            continue

        quotes = [q for q in supplier_quotes if str(q["sku_id"]) == sku and q.get("in_stock", True)]
        if not quotes:
            continue

        best_quote = sorted(quotes, key=lambda x: x["unit_price_lkr"])[0]
        weight = 100.0 if item.get("abc_tier") == "A" else 50.0 if item.get("abc_tier") == "B" else 20.0
        if item.get("urgency") == "CRITICAL":
            weight *= 2.0

        max_u = int(item["units_needed"])
        cur_ordered = prev_qty_map.get(sku, 0)
        moq_val = max(1, int(best_quote.get("moq", 1)))

        adj_weight, adj_min_units, adj_max_units = _apply_feedback_constraints(
            product_name=str(item["product_name"]),
            sku_id=sku,
            base_weight=weight,
            base_max_units=max_u,
            current_ordered_qty=cur_ordered,
            feedback=merchant_feedback
        )

        if adj_max_units <= 0:
            continue

        # Enforce MOQ unless explicit merchant feedback targeted a smaller quantity
        eff_moq = min(moq_val, adj_max_units) if (has_explicit_feedback and adj_weight != weight) else moq_val
        if adj_max_units < eff_moq:
            continue

        cand_entry: Dict[str, Any] = {
            "sku_id": sku,
            "product_name": item["product_name"],
            "unit_price": float(best_quote["unit_price_lkr"]),
            "moq": moq_val,
            "eff_moq": eff_moq,
            "min_units": int(adj_min_units),
            "max_units": int(adj_max_units),
            "supplier_id": best_quote["supplier_id"],
            "supplier_name": best_quote["supplier_name"],
            "priority_weight": adj_weight
        }
        if item.get("confidence_score") is not None:
            cand_entry["confidence_score"] = int(item["confidence_score"])
        if item.get("confidence_level") is not None:
            cand_entry["confidence_level"] = str(item["confidence_level"])
        if item.get("projected_7d_range") is not None:
            cand_entry["projected_7d_range"] = item["projected_7d_range"]
        candidates.append(cand_entry)

    if not candidates:
        return {
            "items": [],
            "total_spent": 0.0,
            "total_spent_lkr": 0.0,
            "remaining_budget": budget_lkr,
            "remaining_budget_lkr": budget_lkr,
            "budget_limit_lkr": budget_lkr,
        }

    n = len(candidates)
    # Decision vector: [x_0..x_{n-1}, y_0..y_{n-1}] where y_i in {0, 1}
    c_x = -np.array([cand["priority_weight"] for cand in candidates], dtype=float)
    c_y = np.full(n, 0.01, dtype=float)
    c = np.concatenate([c_x, c_y])

    # Constraint rows:
    # Row 0: Sum(price_i * x_i) <= budget_lkr
    # Rows 1..n: x_i - eff_moq_i * y_i >= 0
    # Rows n+1..2n: x_i - max_units_i * y_i <= 0
    A_rows = []
    lb_rows = []
    ub_rows = []

    budget_row = np.zeros(2 * n, dtype=float)
    budget_row[:n] = [cand["unit_price"] for cand in candidates]
    A_rows.append(budget_row)
    lb_rows.append(0.0)
    ub_rows.append(float(budget_lkr))

    for i, cand in enumerate(candidates):
        moq_row = np.zeros(2 * n, dtype=float)
        moq_row[i] = 1.0
        moq_row[n + i] = -float(cand["eff_moq"])
        A_rows.append(moq_row)
        lb_rows.append(0.0)
        ub_rows.append(np.inf)

        ub_link_row = np.zeros(2 * n, dtype=float)
        ub_link_row[i] = 1.0
        ub_link_row[n + i] = -float(cand["max_units"])
        A_rows.append(ub_link_row)
        lb_rows.append(-np.inf)
        ub_rows.append(0.0)

    constraints = LinearConstraint(np.vstack(A_rows), lb_rows, ub_rows)
    lb = np.concatenate([
        np.array([cand["min_units"] for cand in candidates], dtype=float),
        np.zeros(n, dtype=float),
    ])
    ub = np.concatenate([
        np.array([cand["max_units"] for cand in candidates], dtype=float),
        np.ones(n, dtype=float),
    ])
    bounds = Bounds(lb=lb, ub=ub)
    integrality = np.ones(2 * n)

    res = milp(c=c, constraints=constraints, bounds=bounds, integrality=integrality)

    allocated_items = []
    total_spent = 0.0

    if res.success:
        allocations = np.round(res.x[:n]).astype(int)
        for cand, qty in zip(candidates, allocations):
            qty_int = int(qty)
            if qty_int > 0:
                cost = float(round(qty_int * cand["unit_price"], 2))
                total_spent += cost
                alloc_entry: Dict[str, Any] = {
                    "sku_id": str(cand["sku_id"]),
                    "product_name": str(cand["product_name"]),
                    "units_ordered": int(qty_int),
                    "unit_price_lkr": float(cand["unit_price"]),
                    "total_cost_lkr": float(cost),
                    "supplier_id": str(cand["supplier_id"]),
                    "supplier_name": str(cand["supplier_name"]),
                    "moq": int(cand["moq"])
                }
                for conf_key in ("confidence_score", "confidence_level", "projected_7d_range"):
                    if conf_key in cand:
                        alloc_entry[conf_key] = cand[conf_key]
                allocated_items.append(alloc_entry)

    return {
        "items": allocated_items,
        "total_spent_lkr": float(round(total_spent, 2)),
        "remaining_budget_lkr": float(round(budget_lkr - total_spent, 2)),
        "budget_limit_lkr": float(budget_lkr)
    }
