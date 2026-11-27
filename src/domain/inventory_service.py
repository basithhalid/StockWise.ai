"""
src/domain/inventory_service.py
Store-scoped inventory lookup, transactional stock updates, movement ledger, reorder deficits, and expiry tracking.
"""

from __future__ import annotations

import contextlib
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd

from src.backend import db as db_mod
from src.domain.entity_resolution import EntityResolutionService
from src.domain.types import BusinessResult, BusinessStatus
from src.forecasting.analyzer import (
    analyze_expiry_and_waste_risk,
    calculate_inventory_deficits,
)


class InventoryService:
    """Store-scoped inventory domain service."""

    def __init__(self, store_id: str = db_mod.DEFAULT_STORE_ID, db_path: Optional[str] = None) -> None:
        self.store_id = store_id
        self.db_path = db_path
        self.resolver = EntityResolutionService(store_id=store_id, db_path=db_path)

    def get_stock(self, query: str, stale_after_hours: Optional[float] = None) -> BusinessResult:
        """
        Retrieves live stock for a SKU or product query.
        Never coerces missing inventory rows to 0: returns NO_INVENTORY_RECORD vs ZERO_STOCK vs FOUND.
        """
        resolved_path = db_mod._resolve_db_path(self.db_path)
        db_mod.init_db(resolved_path)

        res = self.resolver.resolve_product(query)
        if res.status in (BusinessStatus.VALIDATION_ERROR, BusinessStatus.NOT_FOUND, BusinessStatus.AMBIGUOUS):
            if res.status == BusinessStatus.NOT_FOUND:
                return BusinessResult(
                    status=BusinessStatus.NO_INVENTORY_RECORD,
                    entity_type="inventory",
                    data=None,
                    source="database",
                    confidence=0.0,
                    message=f"No inventory record found for '{query}'.",
                )
            return res

        sku_id = res.data["sku_id"]
        with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                """
                SELECT sku_id, product_name, category, current_stock, min_safety_stock,
                       unit_cost_lkr, selling_price_lkr, expiry_date, updated_at, store_id
                FROM inventory_items
                WHERE store_id = ? AND sku_id = ?
                """,
                (self.store_id, sku_id),
            ).fetchone()

        if row is None:
            return BusinessResult(
                status=BusinessStatus.NO_INVENTORY_RECORD,
                entity_type="inventory",
                data={"sku_id": sku_id, "product_name": res.data.get("product_name")},
                source="database",
                confidence=res.confidence,
                message=f"Product '{sku_id}' exists in catalog but has no inventory record in store '{self.store_id}'.",
            )

        item = dict(row)
        updated_at = item.get("updated_at")
        if stale_after_hours is not None and updated_at:
            try:
                parsed_ts = datetime.strptime(str(updated_at)[:19], "%Y-%m-%d %H:%M:%S")
                age_hours = (datetime.now() - parsed_ts).total_seconds() / 3600.0
                if age_hours > stale_after_hours:
                    return BusinessResult(
                        status=BusinessStatus.STALE_DATA,
                        entity_type="inventory",
                        data=item,
                        source="database",
                        last_updated=updated_at,
                        confidence=res.confidence,
                        message=f"Inventory record for '{sku_id}' is older than {stale_after_hours:.1f}h.",
                    )
            except ValueError:
                pass

        status = BusinessStatus.ZERO_STOCK if int(item["current_stock"]) == 0 else BusinessStatus.FOUND
        return BusinessResult(
            status=status,
            entity_type="inventory",
            data=item,
            source="database",
            last_updated=updated_at,
            confidence=res.confidence,
        )

    def update_stock(
        self,
        sku_id: str,
        *,
        new_stock: Optional[int] = None,
        qty_delta: Optional[int] = None,
        movement_type: str = "MANUAL_ADJUSTMENT",
        reference_id: Optional[str] = None,
        notes: Optional[str] = None,
        actor: str = "merchant",
    ) -> BusinessResult:
        """Atomically updates stock for an existing inventory SKU and logs stock_movements + audit_logs."""
        cleaned_sku = str(sku_id or "").strip()
        if not cleaned_sku or (new_stock is None and qty_delta is None):
            return BusinessResult(
                status=BusinessStatus.VALIDATION_ERROR,
                entity_type="inventory",
                confidence=0.0,
                message="sku_id and either new_stock or qty_delta are required.",
            )
        if new_stock is not None and (isinstance(new_stock, bool) or int(new_stock) < 0):
            return BusinessResult(
                status=BusinessStatus.VALIDATION_ERROR,
                entity_type="inventory",
                confidence=0.0,
                message="new_stock must be a non-negative integer.",
            )

        resolved_path = db_mod._resolve_db_path(self.db_path)
        db_mod.init_db(resolved_path)
        now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with contextlib.closing(sqlite3.connect(resolved_path, timeout=10.0, isolation_level=None)) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("BEGIN IMMEDIATE")
            try:
                row = cursor.execute(
                    "SELECT sku_id, product_name, current_stock FROM inventory_items WHERE store_id = ? AND sku_id = ?",
                    (self.store_id, cleaned_sku),
                ).fetchone()
                if row is None:
                    conn.rollback()
                    return BusinessResult(
                        status=BusinessStatus.NO_INVENTORY_RECORD,
                        entity_type="inventory",
                        confidence=0.0,
                        message=f"No inventory record for '{cleaned_sku}' in store '{self.store_id}'.",
                    )

                before_stock = int(row["current_stock"])
                if new_stock is not None:
                    after_stock = int(new_stock)
                    delta = after_stock - before_stock
                else:
                    delta = int(qty_delta or 0)
                    after_stock = before_stock + delta
                    if after_stock < 0:
                        conn.rollback()
                        return BusinessResult(
                            status=BusinessStatus.VALIDATION_ERROR,
                            entity_type="inventory",
                            confidence=0.0,
                            message=f"Insufficient stock for {cleaned_sku}: {before_stock} + ({delta}) < 0.",
                        )

                cursor.execute(
                    "UPDATE inventory_items SET current_stock = ?, updated_at = ? WHERE store_id = ? AND sku_id = ?",
                    (after_stock, now_ts, self.store_id, cleaned_sku),
                )
                cursor.execute(
                    """
                    INSERT INTO stock_movements (
                        store_id, sku_id, movement_type, qty_delta,
                        before_stock, after_stock, reference_id, notes, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        self.store_id,
                        cleaned_sku,
                        movement_type,
                        delta,
                        before_stock,
                        after_stock,
                        reference_id,
                        notes,
                        now_ts,
                    ),
                )
                conn.commit()
            except BaseException:
                if conn.in_transaction:
                    conn.rollback()
                raise

        db_mod.record_audit_log(
            actor=actor,
            action="UPDATE_STOCK",
            entity_type="inventory",
            entity_id=cleaned_sku,
            status="SUCCESS",
            details={"before_stock": before_stock, "after_stock": after_stock, "delta": delta},
            store_id=self.store_id,
            db_path=resolved_path,
        )

        return BusinessResult(
            status=BusinessStatus.ZERO_STOCK if after_stock == 0 else BusinessStatus.FOUND,
            entity_type="inventory",
            data={
                "sku_id": cleaned_sku,
                "product_name": str(row["product_name"]),
                "before_stock": before_stock,
                "after_stock": after_stock,
                "qty_delta": delta,
                "updated_at": now_ts,
            },
            source="database",
            last_updated=now_ts,
            confidence=1.0,
        )

    def get_stock_movements(self, sku_id: Optional[str] = None, limit: int = 50) -> BusinessResult:
        """Returns stock movement ledger entries for the store."""
        rows = db_mod.list_stock_movements(
            sku_id=sku_id,
            limit=limit,
            store_id=self.store_id,
            db_path=self.db_path,
        )
        return BusinessResult(
            status=BusinessStatus.FOUND if rows else BusinessStatus.NOT_FOUND,
            entity_type="stock_movement",
            data=rows,
            source="database",
            last_updated=rows[0]["created_at"] if rows else None,
            confidence=1.0,
        )

    def _load_store_dataframes(self) -> tuple[pd.DataFrame, pd.DataFrame]:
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

    def calculate_reorder_requirements(self, horizon_days: int = 7) -> BusinessResult:
        """Calculates deterministic reorder deficits using existing analyzer engine."""
        inv_df, sales_df = self._load_store_dataframes()
        if inv_df.empty:
            return BusinessResult(
                status=BusinessStatus.NO_INVENTORY_RECORD,
                entity_type="inventory_deficits",
                data=[],
                source="analytics",
                confidence=1.0,
                message=f"No inventory records available for store '{self.store_id}'.",
            )
        deficits = calculate_inventory_deficits(inv_df, sales_df, horizon_days=horizon_days)
        return BusinessResult(
            status=BusinessStatus.FOUND if deficits else BusinessStatus.NOT_FOUND,
            entity_type="inventory_deficits",
            data=deficits,
            source="analytics",
            confidence=1.0,
        )

    def track_expiry(self) -> BusinessResult:
        """Returns expiry & clearance risk alerts using existing analyzer engine."""
        inv_df, sales_df = self._load_store_dataframes()
        if inv_df.empty:
            return BusinessResult(
                status=BusinessStatus.NO_INVENTORY_RECORD,
                entity_type="expiry_alerts",
                data=[],
                source="analytics",
                confidence=1.0,
            )
        alerts = analyze_expiry_and_waste_risk(inv_df, sales_df)
        return BusinessResult(
            status=BusinessStatus.FOUND if alerts else BusinessStatus.NOT_FOUND,
            entity_type="expiry_alerts",
            data=alerts,
            source="analytics",
            confidence=1.0,
        )
