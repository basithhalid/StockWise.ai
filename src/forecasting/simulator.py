"""
src/forecasting/simulator.py
Deterministic, read-only What-If Business Simulator.
Never mutates production SQLite records.
"""

from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any, Dict, List, Optional

import pandas as pd

from src.forecasting.analyzer import calculate_inventory_deficits, detect_overstock_items
from src.forecasting.optimizer import optimize_purchasing_plan


def parse_simulation_parameters(message: str, default_budget_lkr: float = 30000.0) -> Dict[str, Any]:
    """Extracts what-if parameters (budget, price_change_pct, demand_change_pct, exclude_slow_moving) from text."""
    ql = (message or "").lower()
    budget_lkr = float(default_budget_lkr or 30000.0)
    price_change_pct = 0.0
    demand_change_pct = 0.0
    exclude_slow_moving = any(k in ql for k in ("slow-moving", "slow moving", "overstock", "stop purchasing"))

    b_m = re.search(r"(?:budget|lkr|rs\.?)\s*(?:to|of|is|increase[sd]?\s+to|decrease[sd]?\s+to)?\s*([\d,]+(?:\.\d+)?)", ql)
    if b_m:
        try:
            cand = float(b_m.group(1).replace(",", ""))
            if cand >= 100.0:
                budget_lkr = cand
        except ValueError:
            pass

    p_m = re.search(r"(?:price|prices|supplier\s+prices?)\s*(?:increase|rise|up|grow|decrease|drop|fall|down)?\s*(?:by)?\s*([+-]?\d+(?:\.\d+)?)\s*%", ql)
    if p_m:
        val = float(p_m.group(1))
        if any(w in ql for w in ("decrease", "drop", "fall", "reduce", "down")) and val > 0:
            val = -val
        price_change_pct = val

    d_m = re.search(r"(?:demand|sales)\s*(?:increase|rise|up|grow|decrease|drop|fall|down)?\s*(?:by)?\s*([+-]?\d+(?:\.\d+)?)\s*%", ql)
    if d_m:
        val = float(d_m.group(1))
        if any(w in ql for w in ("decrease", "drop", "fall", "reduce", "down")) and val > 0:
            val = -val
        demand_change_pct = val

    return {
        "simulated_budget_lkr": budget_lkr,
        "price_change_pct": price_change_pct,
        "demand_change_pct": demand_change_pct,
        "exclude_slow_moving": exclude_slow_moving,
    }


def run_what_if_simulation(
    *,
    inventory_records: List[Dict[str, Any]],
    sales_records: List[Dict[str, Any]],
    supplier_quotes: List[Dict[str, Any]],
    current_budget_lkr: float = 30000.0,
    simulated_budget_lkr: Optional[float] = None,
    price_change_pct: float = 0.0,
    demand_change_pct: float = 0.0,
    exclude_slow_moving: bool = False,
    horizon_days: int = 7,
) -> Dict[str, Any]:
    """
    Runs a deterministic comparison between the current baseline plan and a simulated scenario
    without modifying any database tables.
    """
    inv_df = pd.DataFrame(inventory_records or [])
    sales_df = pd.DataFrame(sales_records or [])
    base_budget = float(current_budget_lkr or 30000.0)
    sim_budget = float(simulated_budget_lkr if simulated_budget_lkr is not None else base_budget)

    if inv_df.empty:
        return {
            "is_simulated": True,
            "error": "No inventory records available to simulate.",
            "data_timestamp": datetime.now(timezone.utc).isoformat(),
        }

    base_deficits = calculate_inventory_deficits(inv_df, sales_df, horizon_days=horizon_days)
    base_plan = optimize_purchasing_plan(
        budget_lkr=base_budget,
        deficits=base_deficits,
        supplier_quotes=supplier_quotes or [],
    )

    # Build simulated sales / quotes copies (never mutate caller objects)
    sim_sales_df = sales_df.copy()
    if not sim_sales_df.empty and demand_change_pct != 0.0 and "units_sold" in sim_sales_df.columns:
        factor = max(0.1, 1.0 + (float(demand_change_pct) / 100.0))
        sim_sales_df["units_sold"] = (pd.to_numeric(sim_sales_df["units_sold"], errors="coerce").fillna(0) * factor).round().astype(int)

    sim_quotes: List[Dict[str, Any]] = []
    price_factor = max(0.1, 1.0 + (float(price_change_pct) / 100.0))
    for q in (supplier_quotes or []):
        qc = dict(q)
        if "unit_price_lkr" in qc and qc["unit_price_lkr"] is not None:
            qc["unit_price_lkr"] = round(float(qc["unit_price_lkr"]) * price_factor, 2)
        sim_quotes.append(qc)

    sim_deficits = calculate_inventory_deficits(inv_df, sim_sales_df, horizon_days=horizon_days)
    if exclude_slow_moving:
        overstock = detect_overstock_items(inv_df, sim_sales_df, horizon_days=horizon_days)
        slow_skus = {str(o.get("sku_id")) for o in overstock}
        sim_deficits = [d for d in sim_deficits if str(d.get("sku_id")) not in slow_skus]

    sim_plan = optimize_purchasing_plan(
        budget_lkr=sim_budget,
        deficits=sim_deficits,
        supplier_quotes=sim_quotes,
    )

    base_skus = {str(i.get("sku_id")) for i in (base_plan.get("optimized_items") or [])}
    sim_skus = {str(i.get("sku_id")) for i in (sim_plan.get("optimized_items") or [])}
    newly_fulfilled = sorted(sim_skus - base_skus)
    remaining_deficits = [
        {
            "sku_id": d.get("sku_id"),
            "product_name": d.get("product_name"),
            "units_needed": d.get("units_needed"),
        }
        for d in sim_deficits
        if str(d.get("sku_id")) not in sim_skus
    ]

    base_spend = float(base_plan.get("total_allocated_cost") or 0.0)
    sim_spend = float(sim_plan.get("total_allocated_cost") or 0.0)
    risks: List[str] = []
    if price_change_pct > 0:
        risks.append(f"Supplier prices +{price_change_pct:.1f}% reduce purchasing power per LKR.")
    if demand_change_pct > 0 and remaining_deficits:
        risks.append(f"Demand +{demand_change_pct:.1f}% leaves {len(remaining_deficits)} SKU(s) unfulfilled under LKR {sim_budget:,.2f}.")
    if exclude_slow_moving:
        risks.append("Slow-moving/overstocked SKUs were excluded from restocking.")

    return {
        "is_simulated": True,
        "note": "Simulated scenario only — production store records were not modified.",
        "data_timestamp": datetime.now(timezone.utc).isoformat(),
        "parameters": {
            "current_budget_lkr": base_budget,
            "simulated_budget_lkr": sim_budget,
            "price_change_pct": price_change_pct,
            "demand_change_pct": demand_change_pct,
            "exclude_slow_moving": exclude_slow_moving,
        },
        "current_scenario": {
            "budget_lkr": base_budget,
            "allocated_cost_lkr": round(base_spend, 2),
            "fulfilled_skus_count": len(base_skus),
            "total_deficits_count": len(base_deficits),
        },
        "simulated_scenario": {
            "budget_lkr": sim_budget,
            "allocated_cost_lkr": round(sim_spend, 2),
            "fulfilled_skus_count": len(sim_skus),
            "total_deficits_count": len(sim_deficits),
            "allocated_items": sim_plan.get("optimized_items") or [],
        },
        "financial_deltas": {
            "budget_delta_lkr": round(sim_budget - base_budget, 2),
            "spend_delta_lkr": round(sim_spend - base_spend, 2),
            "additional_skus_fulfilled": len(newly_fulfilled),
        },
        "newly_fulfilled_skus": newly_fulfilled,
        "remaining_deficits": remaining_deficits,
        "risks": risks,
        "assumptions": [
            f"Planning horizon = {horizon_days} days.",
            "Uses current SQLite inventory snapshot and SciPy MILP MOQ constraints.",
        ],
    }
