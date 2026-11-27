"""
src/domain/analytics_service.py
Store-scoped analytics: sales trends, velocity, ABC classification, profitability, expiry risk, and procurement performance.
"""

from __future__ import annotations

import contextlib
import sqlite3
from typing import Any, Dict, List, Optional

import pandas as pd

from src.backend import db as db_mod
from src.domain.types import BusinessResult, BusinessStatus
from src.forecasting.analyzer import (
    analyze_demand_trends_and_market_intelligence,
    analyze_expiry_and_waste_risk,
    analyze_profitability_and_pricing,
    compute_sales_velocity,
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
