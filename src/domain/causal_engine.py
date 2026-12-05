"""
src/domain/causal_engine.py
Deterministic Cross-Domain Causal Reasoning Engine:
joins inventory, expiry, demand trends, profitability, supplier quotes, and procurement constraints
to explain how operational decisions and constraints influence one another.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.backend import db as db_mod
from src.domain.analytics_service import AnalyticsService
from src.domain.types import BusinessResult, BusinessStatus
from src.forecasting.analyzer import (
    analyze_demand_trends_and_market_intelligence,
    analyze_expiry_and_waste_risk,
    analyze_profitability_and_pricing,
    calculate_inventory_deficits,
    detect_overstock_items,
)


class CausalReasoningEngine:
    """Computes ranked cross-domain causal trade-offs across the 5 retail domains."""

    def __init__(self, store_id: str = db_mod.DEFAULT_STORE_ID, db_path: Optional[str] = None) -> None:
        self.store_id = store_id
        self.db_path = db_path
        self.analytics = AnalyticsService(store_id=store_id, db_path=db_path)

    def analyze(
        self,
        store_state: Optional[Dict[str, Any]] = None,
        focus_skus: Optional[List[str]] = None,
    ) -> BusinessResult:
        inv_df, sales_df = self.analytics._load_dataframes()
        ts = datetime.now(timezone.utc).isoformat()
        if inv_df.empty:
            return BusinessResult(
                status=BusinessStatus.NO_INVENTORY_RECORD,
                entity_type="cross_domain_insights",
                data={},
                source="causal_engine",
                last_updated=ts,
            )

        state = store_state or {}
        deficits = calculate_inventory_deficits(inv_df, sales_df) if not sales_df.empty else []
        overstock = detect_overstock_items(inv_df, sales_df) if not sales_df.empty else []
        trends = analyze_demand_trends_and_market_intelligence(inv_df, sales_df) if not sales_df.empty else []
        expiry = analyze_expiry_and_waste_risk(inv_df, sales_df)
        profit = analyze_profitability_and_pricing(inv_df, sales_df)

        sku_ids = [str(s) for s in inv_df["sku_id"].tolist() if s]
        quotes = state.get("supplier_quotes") or db_mod.compare_suppliers_for_skus(sku_ids, db_path=self.db_path)
        rules = db_mod.list_merchant_rules(enabled_only=True, db_path=self.db_path)

        def_map = {str(d["sku_id"]): d for d in deficits}
        over_map = {str(o["sku_id"]): o for o in overstock}
        trend_map = {str(t["sku_id"]): t for t in trends}
        exp_map = {str(e["sku_id"]): e for e in expiry}
        prof_map = {str(p["sku_id"]): p for p in profit}
        rule_map = {str(r["sku_id"]): r for r in rules if r.get("sku_id")}
        quotes_by_sku: Dict[str, List[Dict[str, Any]]] = {}
        for q in quotes:
            quotes_by_sku.setdefault(str(q.get("sku_id") or ""), []).append(q)

        allocated_skus = {str(i.get("sku_id")) for i in (state.get("optimized_items") or []) if i.get("sku_id")}
        total_tied_overstock = round(sum(float(o.get("tied_up_capital_lkr") or 0.0) for o in overstock), 2)
        focus_set = {str(s).strip().upper() for s in (focus_skus or []) if s}

        insights: List[Dict[str, Any]] = []
        for _, row in inv_df.iterrows():
            sku = str(row["sku_id"])
            if focus_set and sku.upper() not in focus_set:
                continue
            name = str(row["product_name"])
            category = str(row.get("category") or "")
            d_info = def_map.get(sku)
            o_info = over_map.get(sku)
            t_info = trend_map.get(sku)
            e_info = exp_map.get(sku)
            p_info = prof_map.get(sku)
            sku_quotes = sorted(quotes_by_sku.get(sku, []), key=lambda x: float(x.get("unit_price_lkr") or 0.0))
            in_stk_q = [q for q in sku_quotes if q.get("in_stock", True)]
            oos_q = [q for q in sku_quotes if not q.get("in_stock", True)]

            # 1. Deficit + Near-Expiry Holdback (3-day perishability guard)
            if d_info and e_info and int(e_info.get("days_to_expiry") or 99) <= 3:
                insights.append({
                    "rule_code": "DEFICIT_EXPIRY_HOLD",
                    "severity": "HIGH",
                    "sku_id": sku,
                    "product_name": name,
                    "category": category,
                    "domains": ["inventory", "expiry", "procurement"],
                    "cause": f"Stock is low ({d_info['current_stock']} units), but {e_info['at_risk_units']} unit(s) expire in {e_info['days_to_expiry']} day(s).",
                    "constraint": "3-day perishability guard blocks fresh restocking until expiring shelf stock clears.",
                    "recommended_action": f"Apply a {e_info['recommended_discount_pct']}% clearance markdown first before placing a new PO.",
                    "impact_score": float(e_info.get("estimated_loss_lkr") or 0.0) + 500.0,
                })

            # 2. Deficit + Low Margin (<10%) -> Reprice or Switch Supplier before Restocking
            if d_info and p_info and p_info.get("is_low_profitability"):
                insights.append({
                    "rule_code": "DEFICIT_LOW_MARGIN",
                    "severity": "HIGH",
                    "sku_id": sku,
                    "product_name": name,
                    "category": category,
                    "domains": ["inventory", "profitability", "procurement"],
                    "cause": f"Needs {d_info['units_needed']} units ({d_info['days_left']}d left), but gross margin is only {p_info['profit_margin_pct']}%.",
                    "constraint": "Restocking at current price locks working capital into sub-10% margin inventory.",
                    "recommended_action": f"Reprice toward 15% target margin (LKR {p_info['recommended_selling_price_lkr']:,.2f}) or source a lower-cost supplier before ordering.",
                    "impact_score": float(d_info.get("estimated_cost_lkr") or 0.0) + 400.0,
                })

            # 3. Deficit + Supplier Stockout / Failover Cost
            if d_info and sku_quotes and (not in_stk_q or (oos_q and float(oos_q[0].get("unit_price_lkr") or 0) <= float(in_stk_q[0].get("unit_price_lkr") or 0))):
                if not in_stk_q:
                    insights.append({
                        "rule_code": "DEFICIT_SUPPLIER_OOS",
                        "severity": "CRITICAL",
                        "sku_id": sku,
                        "product_name": name,
                        "category": category,
                        "domains": ["inventory", "suppliers", "procurement"],
                        "cause": f"Needs {d_info['units_needed']} units ({d_info['days_left']}d left), and all mapped suppliers are out of stock.",
                        "constraint": "MILP optimizer cannot allocate unstocked vendor lines.",
                        "recommended_action": "Source an alternate vendor or update supplier availability before next PO run.",
                        "impact_score": 1500.0,
                    })
                else:
                    cheapest_oos, next_sup = oos_q[0], in_stk_q[0]
                    spread_pct = round(
                        ((float(next_sup["unit_price_lkr"]) - float(cheapest_oos["unit_price_lkr"])) / max(1.0, float(cheapest_oos["unit_price_lkr"]))) * 100.0,
                        1,
                    )
                    insights.append({
                        "rule_code": "DEFICIT_SUPPLIER_FAILOVER",
                        "severity": "MEDIUM",
                        "sku_id": sku,
                        "product_name": name,
                        "category": category,
                        "domains": ["inventory", "suppliers", "profitability"],
                        "cause": f"Cheapest vendor {cheapest_oos['supplier_name']} is out of stock; failover goes to {next_sup['supplier_name']} (+{spread_pct}% unit cost).",
                        "constraint": f"Failover MOQ is {next_sup.get('moq', 1)} units ({next_sup.get('lead_time_days', 1)}d lead time).",
                        "recommended_action": "Approve failover vendor or adjust selling price if higher cost compresses margin.",
                        "impact_score": float(d_info.get("estimated_cost_lkr") or 0.0) + 200.0,
                    })

            # 4. Class-A Budget Squeeze (high-value deficit unallocated while capital is tied up elsewhere)
            if d_info and d_info.get("abc_tier") == "A" and allocated_skus and sku not in allocated_skus and sku not in rule_map:
                insights.append({
                    "rule_code": "CLASS_A_BUDGET_SQUEEZE",
                    "severity": "HIGH",
                    "sku_id": sku,
                    "product_name": name,
                    "category": category,
                    "domains": ["demand", "inventory", "procurement"],
                    "cause": f"Class-A revenue driver ({d_info['days_left']}d left) was skipped under current budget constraints.",
                    "constraint": f"Budget cap vs. MOQ trade-off while LKR {total_tied_overstock:,.2f} is tied up in overstock.",
                    "recommended_action": "Pause slow-moving overstock reorders or raise budget to unlock this Class-A SKU.",
                    "impact_score": float(p_info.get("weekly_profit_contribution_lkr") or 0.0) + 600.0,
                })

            # 5. Overstock + Declining Demand Capital Trap
            if o_info and t_info and t_info.get("trend_direction") == "DECREASING":
                insights.append({
                    "rule_code": "OVERSTOCK_DECLINING_TRAP",
                    "severity": "MEDIUM",
                    "sku_id": sku,
                    "product_name": name,
                    "category": category,
                    "domains": ["inventory", "demand", "procurement"],
                    "cause": f"{o_info['days_of_supply']} days of stock on hand while demand dropped {t_info['wow_change_pct']}% WoW.",
                    "constraint": f"LKR {o_info['tied_up_capital_lkr']:,.2f} in working capital is trapped in slowing stock.",
                    "recommended_action": "Pause reorders and run a combo/discount promo to free cash for Class-A deficits.",
                    "impact_score": float(o_info.get("tied_up_capital_lkr") or 0.0),
                })

        sev_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
        insights.sort(key=lambda x: (sev_order.get(x["severity"], 9), -float(x.get("impact_score") or 0.0)))

        return BusinessResult(
            status=BusinessStatus.FOUND,
            entity_type="cross_domain_insights",
            data={
                "metric": "Cross-Domain Causal & Constraint Insights",
                "value": insights[:10],
                "total_conflicts_detected": len(insights),
                "total_overstock_capital_lkr": total_tied_overstock,
                "calculation_method": "Deterministic 5-domain join (inventory, expiry, demand, profitability, suppliers/MOQ)",
                "source_records": f"inventory_items ({len(inv_df)} SKUs), sales_records ({len(sales_df)} rows), supplier_items ({len(quotes)} quotes)",
                "data_timestamp": ts,
                "assumptions": ["Evaluates live SQLite stock, 14-day sales velocity, supplier stock flags, and active merchant rules."],
            },
            source="causal_engine",
            last_updated=ts,
            confidence=1.0,
        )
