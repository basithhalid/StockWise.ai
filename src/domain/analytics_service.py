"""
src/domain/analytics_service.py
Store-scoped analytics: sales trends, velocity, ABC classification, profitability, expiry risk, and procurement performance.
"""

from __future__ import annotations

import contextlib
from datetime import datetime, timezone
import sqlite3
from typing import Any, Dict, List, Optional

import pandas as pd

from src.backend import db as db_mod
from src.domain.types import BusinessResult, BusinessStatus
from src.forecasting.analyzer import (
    analyze_demand_trends_and_market_intelligence,
    analyze_expiry_and_waste_risk,
    analyze_profitability_and_pricing,
    calculate_inventory_deficits,
    compute_sales_velocity,
    detect_overstock_items,
)


class AnalyticsService:
    """Store-scoped retail analytics domain service."""

    def __init__(self, store_id: str = db_mod.DEFAULT_STORE_ID, db_path: Optional[str] = None) -> None:
        self.store_id = store_id
        self.db_path = db_path

    def _load_dataframes(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        resolved_path = db_mod._resolve_db_path(self.db_path)
        db_mod.init_db(resolved_path)
        with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
            conn.row_factory = sqlite3.Row
            inv = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM inventory_items WHERE store_id = ? ORDER BY sku_id ASC",
                    (self.store_id,),
                ).fetchall()
            ]
            sales = [
                dict(r)
                for r in conn.execute(
                    "SELECT date, sku_id, units_sold FROM sales_records WHERE store_id = ? ORDER BY date ASC, sku_id ASC",
                    (self.store_id,),
                ).fetchall()
            ]
        return pd.DataFrame(inv), pd.DataFrame(sales)

    def get_sales_trends(self, horizon_days: int = 7) -> BusinessResult:
        inv_df, sales_df = self._load_dataframes()
        if inv_df.empty:
            return BusinessResult(status=BusinessStatus.NO_INVENTORY_RECORD, entity_type="demand_trends", data=[], source="analytics")
        trends = analyze_demand_trends_and_market_intelligence(inv_df, sales_df, horizon_days=horizon_days)
        return BusinessResult(
            status=BusinessStatus.FOUND if trends else BusinessStatus.NOT_FOUND,
            entity_type="demand_trends",
            data=trends,
            source="analytics",
            confidence=1.0,
        )

    def get_velocity(self) -> BusinessResult:
        inv_df, sales_df = self._load_dataframes()
        if inv_df.empty or sales_df.empty:
            return BusinessResult(status=BusinessStatus.NOT_FOUND, entity_type="sales_velocity", data=[], source="analytics")
        vel_df = compute_sales_velocity(sales_df, inventory_df=inv_df)
        return BusinessResult(
            status=BusinessStatus.FOUND,
            entity_type="sales_velocity",
            data=vel_df.to_dict(orient="records"),
            source="analytics",
            confidence=1.0,
        )

    def get_profit_analysis(self) -> BusinessResult:
        inv_df, sales_df = self._load_dataframes()
        if inv_df.empty:
            return BusinessResult(status=BusinessStatus.NO_INVENTORY_RECORD, entity_type="profitability", data=[], source="analytics")
        report = analyze_profitability_and_pricing(inv_df, sales_df)
        return BusinessResult(
            status=BusinessStatus.FOUND if report else BusinessStatus.NOT_FOUND,
            entity_type="profitability",
            data=report,
            source="analytics",
            confidence=1.0,
        )

    def get_abc_classification(self) -> BusinessResult:
        """Classifies inventory SKUs into Pareto A (top 80% revenue/profit), B (next 15%), C (bottom 5%)."""
        inv_df, sales_df = self._load_dataframes()
        if inv_df.empty:
            return BusinessResult(status=BusinessStatus.NO_INVENTORY_RECORD, entity_type="abc_classification", data=[], source="analytics")

        vel_map: Dict[str, float] = {}
        if not sales_df.empty:
            vel_df = compute_sales_velocity(sales_df, inventory_df=inv_df)
            vel_map = vel_df.set_index("sku_id")["daily_velocity"].to_dict()

        rows: List[Dict[str, Any]] = []
        for _, r in inv_df.iterrows():
            sku = str(r["sku_id"])
            vel = float(vel_map.get(sku, 0.0))
            weekly_rev = round(vel * 7.0 * float(r["selling_price_lkr"]), 2)
            rows.append({
                "sku_id": sku,
                "product_name": str(r["product_name"]),
                "category": str(r.get("category") or ""),
                "weekly_revenue_lkr": weekly_rev,
            })

        rows.sort(key=lambda x: (-x["weekly_revenue_lkr"], x["sku_id"]))
        total_rev = sum(x["weekly_revenue_lkr"] for x in rows)
        cum = 0.0
        for x in rows:
            share = (x["weekly_revenue_lkr"] / total_rev) if total_rev > 0 else 0.0
            cum += share
            x["revenue_share_pct"] = round(share * 100.0, 2)
            x["cumulative_share_pct"] = round(cum * 100.0, 2)
            x["abc_class"] = "A" if cum <= 0.80 else "B" if cum <= 0.95 else "C"
        if rows and all(x["abc_class"] != "A" for x in rows):
            rows[0]["abc_class"] = "A"

        return BusinessResult(
            status=BusinessStatus.FOUND,
            entity_type="abc_classification",
            data=rows,
            source="analytics",
            confidence=1.0,
        )

    def get_expiry_analysis(self) -> BusinessResult:
        inv_df, sales_df = self._load_dataframes()
        if inv_df.empty:
            return BusinessResult(status=BusinessStatus.NO_INVENTORY_RECORD, entity_type="expiry_alerts", data=[], source="analytics")
        alerts = analyze_expiry_and_waste_risk(inv_df, sales_df)
        return BusinessResult(
            status=BusinessStatus.FOUND if alerts else BusinessStatus.NOT_FOUND,
            entity_type="expiry_alerts",
            data=alerts,
            source="analytics",
            confidence=1.0,
        )

    def get_procurement_performance(self) -> BusinessResult:
        """Summarizes PO approval/receipt rates and merchant override deltas."""
        orders = db_mod.list_purchase_orders(limit=100, db_path=self.db_path)
        outcomes = db_mod.list_feedback_outcomes(limit_per_sku=20, db_path=self.db_path)
        received = sum(1 for o in orders if o.get("status") == "RECEIVED")
        approved = sum(1 for o in orders if o.get("status") == "APPROVED")
        total_spent = round(sum(float(o.get("total_spent_lkr") or 0.0) for o in orders), 2)
        return BusinessResult(
            status=BusinessStatus.FOUND,
            entity_type="procurement_performance",
            data={
                "total_orders": len(orders),
                "approved_orders": approved,
                "received_orders": received,
                "total_spent_lkr": total_spent,
                "feedback_outcomes_recorded": len(outcomes),
            },
            source="database",
            confidence=1.0,
        )

    def get_top_revenue_products(self, limit: int = 10) -> BusinessResult:
        """Returns top revenue-generating products with calculation method and source metadata."""
        inv_df, sales_df = self._load_dataframes()
        if inv_df.empty:
            return BusinessResult(status=BusinessStatus.NO_INVENTORY_RECORD, entity_type="top_revenue_products", data=[], source="analytics")
        vel_map: Dict[str, float] = {}
        if not sales_df.empty:
            vel_df = compute_sales_velocity(sales_df, inventory_df=inv_df)
            vel_map = vel_df.set_index("sku_id")["daily_velocity"].to_dict()
        rows: List[Dict[str, Any]] = []
        for _, r in inv_df.iterrows():
            sku = str(r["sku_id"])
            vel = float(vel_map.get(sku, 0.0))
            price = float(r.get("selling_price_lkr") or 0.0)
            weekly_rev = round(vel * 7.0 * price, 2)
            rows.append({
                "sku_id": sku,
                "product_name": str(r["product_name"]),
                "category": str(r.get("category") or ""),
                "daily_velocity": round(vel, 2),
                "weekly_revenue_lkr": weekly_rev,
            })
        rows.sort(key=lambda x: (-x["weekly_revenue_lkr"], x["sku_id"]))
        ts = datetime.now(timezone.utc).isoformat()
        return BusinessResult(
            status=BusinessStatus.FOUND,
            entity_type="top_revenue_products",
            data={
                "metric": "Top Revenue-Generating Products",
                "value": rows[:limit],
                "calculation_method": "daily_velocity * 7 * selling_price_lkr sorted descending",
                "source_records": f"inventory_items ({len(inv_df)} SKUs), sales_records ({len(sales_df)} rows)",
                "data_timestamp": ts,
                "assumptions": ["Uses 14-day observed sales velocity extrapolated over a 7-day window."],
            },
            source="analytics",
            last_updated=ts,
            confidence=1.0,
        )

    def get_declining_demand_products(self) -> BusinessResult:
        """Identifies products with negative week-over-week demand trends."""
        inv_df, sales_df = self._load_dataframes()
        if inv_df.empty:
            return BusinessResult(status=BusinessStatus.NO_INVENTORY_RECORD, entity_type="declining_demand", data=[], source="analytics")
        trends = analyze_demand_trends_and_market_intelligence(inv_df, sales_df)
        declining = [t for t in trends if t.get("trend_direction") == "DECREASING" or float(t.get("wow_change_pct") or 0.0) < 0]
        ts = datetime.now(timezone.utc).isoformat()
        return BusinessResult(
            status=BusinessStatus.FOUND,
            entity_type="declining_demand",
            data={
                "metric": "Declining-Demand Products",
                "value": declining,
                "calculation_method": "Week-over-week sales velocity comparison (wow_change_pct < 0)",
                "source_records": f"inventory_items ({len(inv_df)} SKUs), sales_records ({len(sales_df)} rows)",
                "data_timestamp": ts,
                "assumptions": ["Requires recent vs. prior 7-day sales windows in sales_records."],
            },
            source="analytics",
            last_updated=ts,
            confidence=1.0,
        )

    def get_inventory_valuation_and_turnover(self) -> BusinessResult:
        """Computes total inventory cost valuation, retail valuation, and estimated weekly turnover."""
        inv_df, sales_df = self._load_dataframes()
        if inv_df.empty:
            return BusinessResult(status=BusinessStatus.NO_INVENTORY_RECORD, entity_type="inventory_valuation", data={}, source="analytics")
        cost_val = float((pd.to_numeric(inv_df["current_stock"], errors="coerce").fillna(0) * pd.to_numeric(inv_df["unit_cost_lkr"], errors="coerce").fillna(0)).sum())
        retail_val = float((pd.to_numeric(inv_df["current_stock"], errors="coerce").fillna(0) * pd.to_numeric(inv_df["selling_price_lkr"], errors="coerce").fillna(0)).sum())
        weekly_cogs = 0.0
        if not sales_df.empty:
            vel_df = compute_sales_velocity(sales_df, inventory_df=inv_df)
            vel_map = vel_df.set_index("sku_id")["daily_velocity"].to_dict()
            for _, r in inv_df.iterrows():
                weekly_cogs += float(vel_map.get(str(r["sku_id"]), 0.0)) * 7.0 * float(r.get("unit_cost_lkr") or 0.0)
        turnover_ratio = round((weekly_cogs / cost_val), 3) if cost_val > 0 else 0.0
        ts = datetime.now(timezone.utc).isoformat()
        return BusinessResult(
            status=BusinessStatus.FOUND,
            entity_type="inventory_valuation",
            data={
                "metric": "Inventory Valuation & Weekly Turnover",
                "value": {
                    "total_skus": int(len(inv_df)),
                    "total_units": int(pd.to_numeric(inv_df["current_stock"], errors="coerce").fillna(0).sum()),
                    "cost_valuation_lkr": round(cost_val, 2),
                    "retail_valuation_lkr": round(retail_val, 2),
                    "weekly_cogs_lkr": round(weekly_cogs, 2),
                    "weekly_turnover_ratio": turnover_ratio,
                },
                "calculation_method": "SUM(current_stock * unit_cost_lkr) and weekly_cogs / cost_valuation",
                "source_records": f"inventory_items ({len(inv_df)} SKUs), sales_records ({len(sales_df)} rows)",
                "data_timestamp": ts,
                "assumptions": ["Valuation uses current SQLite unit_cost_lkr and selling_price_lkr."],
            },
            source="analytics",
            last_updated=ts,
            confidence=1.0,
        )

    def get_poor_profitability_products(self) -> BusinessResult:
        """Identifies products with negative or <10% profit margins."""
        inv_df, sales_df = self._load_dataframes()
        if inv_df.empty:
            return BusinessResult(status=BusinessStatus.NO_INVENTORY_RECORD, entity_type="poor_profitability", data=[], source="analytics")
        report = analyze_profitability_and_pricing(inv_df, sales_df)
        poor = [p for p in report if p.get("is_low_profitability") or float(p.get("profit_margin_pct") or 0.0) < 10.0]
        ts = datetime.now(timezone.utc).isoformat()
        return BusinessResult(
            status=BusinessStatus.FOUND,
            entity_type="poor_profitability",
            data={
                "metric": "Low & Negative Profitability Products",
                "value": poor,
                "calculation_method": "(selling_price_lkr - unit_cost_lkr) / selling_price_lkr * 100 < 10%",
                "source_records": f"inventory_items ({len(inv_df)} SKUs), sales_records ({len(sales_df)} rows)",
                "data_timestamp": ts,
                "assumptions": ["Flags items below 10% gross margin or losing money."],
            },
            source="analytics",
            last_updated=ts,
            confidence=1.0,
        )

    def get_proactive_alerts(self) -> BusinessResult:
        """Generates structured, non-repetitive proactive business alerts from live store records."""
        inv_df, sales_df = self._load_dataframes()
        ts = datetime.now(timezone.utc).isoformat()
        if inv_df.empty:
            return BusinessResult(status=BusinessStatus.NO_INVENTORY_RECORD, entity_type="proactive_alerts", data=[], source="analytics")

        alerts: List[Dict[str, Any]] = []
        low_stk = inv_df[pd.to_numeric(inv_df["current_stock"], errors="coerce").fillna(0) < pd.to_numeric(inv_df["min_safety_stock"], errors="coerce").fillna(0)]
        if not low_stk.empty:
            alerts.append({
                "alert_id": "ALT-STOCK-LOW",
                "category": "STOCKOUT_RISK",
                "severity": "HIGH" if len(low_stk) >= 3 else "MEDIUM",
                "description": f"{len(low_stk)} product(s) are below minimum safety stock.",
                "affected_products": [str(x) for x in low_stk["product_name"].tolist()[:5]],
                "supporting_evidence": f"current_stock < min_safety_stock across {len(low_stk)} SKUs",
                "recommended_action": "Run budget-safe procurement optimization to prioritize critical deficits.",
                "created_at": ts,
                "resolution_status": "OPEN",
            })

        expiry = analyze_expiry_and_waste_risk(inv_df, sales_df)
        if expiry:
            exposure = round(sum(float(e.get("at_risk_units") or 0) * float(e.get("unit_cost_lkr") or 0) for e in expiry), 2)
            alerts.append({
                "alert_id": "ALT-EXPIRY-RISK",
                "category": "EXPIRY_EXPOSURE",
                "severity": "HIGH",
                "description": f"{len(expiry)} product(s) have near-term expiry exposure.",
                "affected_products": [str(e.get("product_name")) for e in expiry[:5]],
                "supporting_evidence": f"Estimated potential exposure: LKR {exposure:,.2f} (not realized loss)",
                "recommended_action": "Apply recommended clearance discounts and hold back fresh reorders.",
                "created_at": ts,
                "resolution_status": "OPEN",
            })

        profit = analyze_profitability_and_pricing(inv_df, sales_df)
        poor = [p for p in profit if p.get("is_low_profitability")]
        if poor:
            alerts.append({
                "alert_id": "ALT-MARGIN-LOW",
                "category": "LOW_MARGIN",
                "severity": "MEDIUM",
                "description": f"{len(poor)} product(s) have gross margin below 10%.",
                "affected_products": [str(p.get("product_name")) for p in poor[:5]],
                "supporting_evidence": "selling_price_lkr vs. unit_cost_lkr margin < 10%",
                "recommended_action": "Review target 15% selling prices or compare lower-cost suppliers.",
                "created_at": ts,
                "resolution_status": "OPEN",
            })

        return BusinessResult(
            status=BusinessStatus.FOUND,
            entity_type="proactive_alerts",
            data=alerts,
            source="analytics",
            last_updated=ts,
            confidence=1.0,
        )

    def get_sales_velocity_ranking(self, limit: int = 10) -> BusinessResult:
        """Returns fastest-selling and slowest-selling SKUs with daily velocity and units sold."""
        inv_df, sales_df = self._load_dataframes()
        if inv_df.empty:
            return BusinessResult(status=BusinessStatus.NO_INVENTORY_RECORD, entity_type="sales_velocity_ranking", data={}, source="analytics")
        ts = datetime.now(timezone.utc).isoformat()
        vel_map: Dict[str, Dict[str, Any]] = {}
        if not sales_df.empty:
            vel_df = compute_sales_velocity(sales_df, inventory_df=inv_df)
            vel_map = vel_df.set_index("sku_id").to_dict(orient="index")

        rows: List[Dict[str, Any]] = []
        for _, r in inv_df.iterrows():
            sku = str(r["sku_id"])
            v = vel_map.get(sku, {})
            daily_vel = round(float(v.get("daily_velocity") or 0.0), 2)
            total_units = int(v.get("total_units_sold") or 0)
            total_rev = round(float(v.get("total_revenue_lkr") or 0.0), 2)
            rows.append({
                "sku_id": sku,
                "product_name": str(r["product_name"]),
                "category": str(r.get("category") or ""),
                "current_stock": int(r.get("current_stock") or 0),
                "daily_velocity": daily_vel,
                "total_units_sold": total_units,
                "total_revenue_lkr": total_rev,
                "active_days": int(v.get("active_days") or 0),
                "observed_days": int(v.get("observed_days") or 0),
            })

        fastest = sorted(rows, key=lambda x: (-x["daily_velocity"], -x["total_units_sold"], x["sku_id"]))[:limit]
        slowest = sorted(rows, key=lambda x: (x["daily_velocity"], x["total_units_sold"], x["sku_id"]))[:limit]
        return BusinessResult(
            status=BusinessStatus.FOUND,
            entity_type="sales_velocity_ranking",
            data={
                "metric": "Sales Velocity Ranking (Fastest & Slowest Moving)",
                "value": fastest,
                "fastest_selling": fastest,
                "slowest_selling": slowest,
                "calculation_method": "total_units_sold / effective_observed_days over 14-day window",
                "source_records": f"inventory_items ({len(inv_df)} SKUs), sales_records ({len(sales_df)} rows)",
                "data_timestamp": ts,
                "assumptions": ["Includes all store SKUs; SKUs with no recent sales have 0.0 units/day velocity."],
            },
            source="analytics",
            last_updated=ts,
            confidence=1.0,
        )

    def get_inventory_health_summary(self, horizon_days: int = 7) -> BusinessResult:
        """Computes live low-stock deficits, zero-stock items, and overstocked items from SQLite."""
        inv_df, sales_df = self._load_dataframes()
        if inv_df.empty:
            return BusinessResult(status=BusinessStatus.NO_INVENTORY_RECORD, entity_type="inventory_health", data={}, source="analytics")
        ts = datetime.now(timezone.utc).isoformat()
        deficits = calculate_inventory_deficits(inv_df, sales_df, horizon_days=horizon_days) if not sales_df.empty else []
        overstock = detect_overstock_items(inv_df, sales_df, horizon_days=horizon_days) if not sales_df.empty else []
        below_safety = [
            {
                "sku_id": str(r["sku_id"]),
                "product_name": str(r["product_name"]),
                "category": str(r.get("category") or ""),
                "current_stock": int(r.get("current_stock") or 0),
                "min_safety_stock": int(r.get("min_safety_stock") or 0),
                "shortfall": max(0, int(r.get("min_safety_stock") or 0) - int(r.get("current_stock") or 0)),
            }
            for _, r in inv_df.iterrows()
            if int(r.get("current_stock") or 0) <= int(r.get("min_safety_stock") or 0)
        ]
        zero_stock = [x for x in below_safety if x["current_stock"] == 0]
        return BusinessResult(
            status=BusinessStatus.FOUND,
            entity_type="inventory_health",
            data={
                "metric": "Store Inventory Health & Reorder Deficits",
                "value": deficits or below_safety,
                "deficits": deficits,
                "overstock_items": overstock,
                "below_safety_stock": below_safety,
                "zero_stock_items": zero_stock,
                "total_skus": int(len(inv_df)),
                "calculation_method": "max(0, (min_safety_stock + daily_velocity * horizon_days) - current_stock)",
                "source_records": f"inventory_items ({len(inv_df)} SKUs), sales_records ({len(sales_df)} rows)",
                "data_timestamp": ts,
                "assumptions": [f"Projected demand uses {horizon_days}-day horizon based on 14-day sales velocity."],
            },
            source="analytics",
            last_updated=ts,
            confidence=1.0,
        )
