"""
src/forecasting/optimizer.py
Deterministic Bounded Knapsack Budget Optimizer using SciPy / PuLP logic.
Guarantees 0% budget overruns.
"""

from typing import List, Dict, Any
from scipy.optimize import milp, LinearConstraint, Bounds
import numpy as np


def optimize_purchasing_plan(
        budget_lkr: float,
        deficits: List[Dict[str, Any]],
        supplier_quotes: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Allocates units to restock strictly within budget_lkr.
    Maximizes restock priority (ABC A items > B items > C items; Critical > High > Medium).
    """
    if not deficits or budget_lkr <= 0:
        return {"items": [], "total_spent": 0.0, "remaining_budget": budget_lkr}

    # Match each deficit item to the best available in-stock quote
    candidates = []
    for item in deficits:
        sku = item["sku_id"]
        # Find in-stock quotes for this sku
        quotes = [q for q in supplier_quotes if q["sku_id"] == sku and q.get("in_stock", True)]
        if not quotes:
            continue

        # Select cheapest in-stock quote
        best_quote = sorted(quotes, key=lambda x: x["unit_price_lkr"])[0]

        # Priority weight
        weight = 100.0 if item.get("abc_tier") == "A" else 50.0 if item.get("abc_tier") == "B" else 20.0
        if item.get("urgency") == "CRITICAL":
            weight *= 2.0

        candidates.append({
            "sku_id": sku,
            "product_name": item["product_name"],
            "unit_price": float(best_quote["unit_price_lkr"]),
            "moq": int(best_quote.get("moq", 1)),
            "max_units": int(item["units_needed"]),
            "supplier_id": best_quote["supplier_id"],
            "supplier_name": best_quote["supplier_name"],
            "priority_weight": weight
        })

    if not candidates:
        return {"items": [], "total_spent": 0.0, "remaining_budget": budget_lkr}

    n = len(candidates)
    c = -np.array([c["priority_weight"] for c in candidates])  # minimize negative weight
    costs = np.array([c["unit_price"] for c in candidates])

    # Constraint 1: Sum(cost_i * x_i) <= budget
    budget_constraint = LinearConstraint(costs, 0, budget_lkr)

    # Bounds: 0 <= x_i <= max_units
    ub = np.array([c["max_units"] for c in candidates])
    bounds = Bounds(lb=np.zeros(n), ub=ub)

    # Integrality = 1 (Integer decision variables)
    integrality = np.ones(n)

    res = milp(c=c, constraints=budget_constraint, bounds=bounds, integrality=integrality)

    allocated_items = []
    total_spent = 0.0

    if res.success:
        allocations = np.round(res.x).astype(int)
        for cand, qty in zip(candidates, allocations):
            qty_int = int(qty)
            if qty_int > 0:
                cost = float(round(qty_int * cand["unit_price"], 2))
                total_spent += cost
                allocated_items.append({
                    "sku_id": str(cand["sku_id"]),
                    "product_name": str(cand["product_name"]),
                    "units_ordered": int(qty_int),
                    "unit_price_lkr": float(cand["unit_price"]),
                    "total_cost_lkr": float(cost),
                    "supplier_id": str(cand["supplier_id"]),
                    "supplier_name": str(cand["supplier_name"]),
                    "moq": int(cand["moq"])
                })

    return {
        "items": allocated_items,
        "total_spent_lkr": float(round(total_spent, 2)),
        "remaining_budget_lkr": float(round(budget_lkr - total_spent, 2)),
        "budget_limit_lkr": float(budget_lkr)
    }