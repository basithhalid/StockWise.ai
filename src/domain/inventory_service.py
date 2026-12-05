"""
src/domain/inventory_service.py
Store-scoped inventory lookup, transactional stock updates, movement ledger, reorder deficits, and expiry tracking.
"""

from __future__ import annotations

import contextlib
import math
import sqlite3
from datetime import date, datetime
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

    def update_price(
        self,
        sku_id: str,
        *,
        new_price: float,
        notes: Optional[str] = None,
        actor: str = "merchant",
    ) -> BusinessResult:
        """Atomically updates selling_price_lkr for an inventory SKU and logs an audit entry."""
        cleaned_sku = str(sku_id or "").strip()
        if not cleaned_sku or isinstance(new_price, bool) or float(new_price) <= 0:
            return BusinessResult(
                status=BusinessStatus.VALIDATION_ERROR,
                entity_type="inventory",
                confidence=0.0,
                message="sku_id and a positive new_price are required.",
            )
        target_price = round(float(new_price), 2)
        resolved_path = db_mod._resolve_db_path(self.db_path)
        db_mod.init_db(resolved_path)
        now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with contextlib.closing(sqlite3.connect(resolved_path, timeout=10.0)) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT sku_id, product_name, unit_cost_lkr, selling_price_lkr FROM inventory_items WHERE store_id = ? AND sku_id = ?",
                (self.store_id, cleaned_sku),
            ).fetchone()
            if row is None:
                return BusinessResult(
                    status=BusinessStatus.NO_INVENTORY_RECORD,
                    entity_type="inventory",
                    confidence=0.0,
                    message=f"No inventory record for '{cleaned_sku}' in store '{self.store_id}'.",
                )
            before_price = float(row["selling_price_lkr"] or 0.0)
            conn.execute(
                "UPDATE inventory_items SET selling_price_lkr = ?, updated_at = ? WHERE store_id = ? AND sku_id = ?",
                (target_price, now_ts, self.store_id, cleaned_sku),
            )
            conn.commit()

        db_mod.record_audit_log(
            actor=actor,
            action="UPDATE_PRICE",
            entity_type="inventory",
            entity_id=cleaned_sku,
            status="SUCCESS",
            details={"before_price_lkr": before_price, "after_price_lkr": target_price, "notes": notes or ""},
            store_id=self.store_id,
            db_path=resolved_path,
        )
        return BusinessResult(
            status=BusinessStatus.FOUND,
            entity_type="inventory",
            data={
                "sku_id": cleaned_sku,
                "product_name": str(row["product_name"]),
                "before_price_lkr": before_price,
                "after_price_lkr": target_price,
            },
            source="database",
            last_updated=now_ts,
            confidence=1.0,
            message=f"Updated **{row['product_name']} ({cleaned_sku})** selling price from LKR {before_price:,.2f} to **LKR {target_price:,.2f}**.",
        )

    def _next_sku_id(self, cursor: sqlite3.Cursor) -> str:
        """Generates the next sequential SKU-XXX identifier not present in products or inventory_items."""
        existing = set()
        for table in ("inventory_items", "products"):
            for (sku,) in cursor.execute(
                f"SELECT sku_id FROM {table} WHERE store_id = ?",
                (self.store_id,),
            ).fetchall():
                existing.add(str(sku).upper())
        max_num = 0
        for sku in existing:
            if sku.startswith("SKU-") and sku[4:].isdigit():
                max_num = max(max_num, int(sku[4:]))
        candidate = f"SKU-{max_num + 1:03d}"
        while candidate in existing:
            max_num += 1
            candidate = f"SKU-{max_num + 1:03d}"
        return candidate

    def add_inventory_item(
        self,
        *,
        product_name: str,
        sku_id: Optional[str] = None,
        category: Optional[str] = "Groceries",
        current_stock: int = 0,
        min_safety_stock: int = 10,
        unit_cost_lkr: float = 0.0,
        selling_price_lkr: float = 0.0,
        expiry_date: Optional[str] = None,
        supplier_assignment: Optional[Dict[str, Any]] = None,
        actor: str = "merchant",
    ) -> BusinessResult:
        """Atomically registers a new product (if needed), inserts into inventory_items, and optionally links a supplier."""
        cleaned_name = str(product_name or "").strip()
        if not cleaned_name:
            return BusinessResult(
                status=BusinessStatus.VALIDATION_ERROR,
                entity_type="inventory",
                confidence=0.0,
                message="product_name is required to add an inventory item.",
            )
        for fname, val in (
            ("current_stock", current_stock),
            ("min_safety_stock", min_safety_stock),
            ("unit_cost_lkr", unit_cost_lkr),
            ("selling_price_lkr", selling_price_lkr),
        ):
            if isinstance(val, bool) or not math.isfinite(float(val)) or float(val) < 0:
                return BusinessResult(
                    status=BusinessStatus.VALIDATION_ERROR,
                    entity_type="inventory",
                    confidence=0.0,
                    message=f"{fname} must be a non-negative finite number.",
                )

        final_exp = (str(expiry_date or "").strip() or None)
        if final_exp is not None:
            try:
                parsed_exp = datetime.strptime(final_exp, "%Y-%m-%d").date()
            except ValueError:
                return BusinessResult(
                    status=BusinessStatus.VALIDATION_ERROR,
                    entity_type="inventory",
                    confidence=0.0,
                    message="expiry_date must be a valid YYYY-MM-DD date.",
                )
            if parsed_exp < date.today():
                return BusinessResult(
                    status=BusinessStatus.VALIDATION_ERROR,
                    entity_type="inventory",
                    confidence=0.0,
                    message=f"expiry_date ({final_exp}) cannot be in the past.",
                )

        # Validate optional supplier assignment upfront before opening write transaction
        valid_days = {"Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"}
        sup_mode = "none"
        sup_id = ""
        sup_name = ""
        sup_days: List[str] = []
        sup_lead = 1
        sup_price = 0.0
        sup_moq = 1
        sup_in_stock = True
        if supplier_assignment and str(supplier_assignment.get("mode") or "none").strip().lower() != "none":
            sup_mode = str(supplier_assignment.get("mode") or "").strip().lower()
            if sup_mode not in ("existing", "new"):
                return BusinessResult(
                    status=BusinessStatus.VALIDATION_ERROR,
                    entity_type="supplier",
                    confidence=0.0,
                    message="supplier_assignment.mode must be 'none', 'existing', or 'new'.",
                )
            sup_id = str(supplier_assignment.get("supplier_id") or "").strip().upper()
            if not sup_id:
                return BusinessResult(
                    status=BusinessStatus.VALIDATION_ERROR,
                    entity_type="supplier",
                    confidence=0.0,
                    message="supplier_id is required when assigning a supplier.",
                )
            raw_price = supplier_assignment.get("unit_price_lkr")
            raw_moq = supplier_assignment.get("moq")
            if raw_price is None or isinstance(raw_price, bool) or float(raw_price) <= 0.0:
                return BusinessResult(
                    status=BusinessStatus.VALIDATION_ERROR,
                    entity_type="supplier",
                    confidence=0.0,
                    message="Supplier unit_price_lkr must be greater than 0.",
                )
            if raw_moq is None or isinstance(raw_moq, bool) or int(raw_moq) < 1:
                return BusinessResult(
                    status=BusinessStatus.VALIDATION_ERROR,
                    entity_type="supplier",
                    confidence=0.0,
                    message="Supplier moq must be an integer >= 1.",
                )
            sup_price = float(raw_price)
            sup_moq = int(raw_moq)
            sup_in_stock = bool(supplier_assignment.get("in_stock", True))

            if sup_mode == "new":
                sup_name = str(supplier_assignment.get("supplier_name") or "").strip()
                if not sup_name:
                    return BusinessResult(
                        status=BusinessStatus.VALIDATION_ERROR,
                        entity_type="supplier",
                        confidence=0.0,
                        message="supplier_name is required when adding a new supplier.",
                    )
                raw_days = supplier_assignment.get("delivery_days")
                if isinstance(raw_days, str):
                    raw_days = [d.strip() for d in raw_days.split(",") if d.strip()]
                if not isinstance(raw_days, list) or not raw_days:
                    return BusinessResult(
                        status=BusinessStatus.VALIDATION_ERROR,
                        entity_type="supplier",
                        confidence=0.0,
                        message="delivery_days must be a non-empty list of weekdays (e.g. Monday, Thursday).",
                    )
                norm_days = [d.strip().capitalize() for d in raw_days if str(d).strip()]
                invalid_days = [d for d in norm_days if d not in valid_days]
                if invalid_days:
                    return BusinessResult(
                        status=BusinessStatus.VALIDATION_ERROR,
                        entity_type="supplier",
                        confidence=0.0,
                        message=f"Invalid delivery_days: {', '.join(invalid_days)}.",
                    )
                sup_days = list(dict.fromkeys(norm_days))
                raw_lead = supplier_assignment.get("lead_time_days")
                if raw_lead is None or isinstance(raw_lead, bool) or int(raw_lead) < 0:
                    return BusinessResult(
                        status=BusinessStatus.VALIDATION_ERROR,
                        entity_type="supplier",
                        confidence=0.0,
                        message="lead_time_days must be an integer >= 0.",
                    )
                sup_lead = int(raw_lead)

        norm_name = db_mod.normalize_entity_text(cleaned_name)
        brand, size_unit = db_mod.parse_product_metadata(cleaned_name)
        final_cat = (str(category or "").strip() or "Groceries")
        now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        resolved_path = db_mod._resolve_db_path(self.db_path)
        db_mod.init_db(resolved_path)

        with contextlib.closing(sqlite3.connect(resolved_path, timeout=10.0, isolation_level=None)) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("BEGIN IMMEDIATE")
            try:
                cleaned_sku = str(sku_id or "").strip().upper() or self._next_sku_id(cursor)
                existing_inv = cursor.execute(
                    "SELECT sku_id, product_name FROM inventory_items WHERE store_id = ? AND sku_id = ?",
                    (self.store_id, cleaned_sku),
                ).fetchone()
                if existing_inv is not None:
                    conn.rollback()
                    return BusinessResult(
                        status=BusinessStatus.VALIDATION_ERROR,
                        entity_type="inventory",
                        candidates=[dict(existing_inv)],
                        confidence=1.0,
                        message=f"SKU '{cleaned_sku}' already exists in inventory.",
                    )

                for row in cursor.execute(
                    "SELECT sku_id, product_name FROM inventory_items WHERE store_id = ?",
                    (self.store_id,),
                ).fetchall():
                    if db_mod.normalize_entity_text(row["product_name"]) == norm_name:
                        conn.rollback()
                        return BusinessResult(
                            status=BusinessStatus.VALIDATION_ERROR,
                            entity_type="inventory",
                            candidates=[dict(row)],
                            confidence=1.0,
                            message=f"Product '{row['product_name']}' ({row['sku_id']}) already exists in inventory.",
                        )

                cursor.execute(
                    """
                    INSERT INTO products (
                        store_id, sku_id, product_name, brand, category, size_unit,
                        normalized_name, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(store_id, sku_id) DO UPDATE SET
                        product_name = excluded.product_name,
                        brand = COALESCE(products.brand, excluded.brand),
                        category = COALESCE(excluded.category, products.category),
                        size_unit = COALESCE(products.size_unit, excluded.size_unit),
                        normalized_name = excluded.normalized_name,
                        updated_at = excluded.updated_at
                    """,
                    (
                        self.store_id,
                        cleaned_sku,
                        cleaned_name,
                        brand,
                        final_cat,
                        size_unit,
                        norm_name,
                        now_ts,
                        now_ts,
                    ),
                )
                stk = int(current_stock)
                safe_stk = int(min_safety_stock)
                u_cost = float(unit_cost_lkr)
                s_price = float(selling_price_lkr)
                cursor.execute(
                    """
                    INSERT INTO inventory_items (
                        sku_id, product_name, category, current_stock, min_safety_stock,
                        unit_cost_lkr, selling_price_lkr, expiry_date, updated_at, store_id
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cleaned_sku,
                        cleaned_name,
                        final_cat,
                        stk,
                        safe_stk,
                        u_cost,
                        s_price,
                        final_exp,
                        now_ts,
                        self.store_id,
                    ),
                )
                if stk > 0:
                    cursor.execute(
                        """
                        INSERT INTO stock_movements (
                            store_id, sku_id, movement_type, qty_delta,
                            before_stock, after_stock, reference_id, notes, created_at
                        )
                        VALUES (?, ?, 'INITIAL_STOCK', ?, 0, ?, ?, ?, ?)
                        """,
                        (
                            self.store_id,
                            cleaned_sku,
                            stk,
                            stk,
                            cleaned_sku,
                            "Initial stock added via inventory service",
                            now_ts,
                        ),
                    )
                if sup_mode == "existing":
                    sup_row = cursor.execute(
                        "SELECT supplier_id FROM suppliers WHERE store_id = ? AND supplier_id = ?",
                        (self.store_id, sup_id),
                    ).fetchone()
                    if sup_row is None:
                        conn.rollback()
                        return BusinessResult(
                            status=BusinessStatus.NOT_FOUND,
                            entity_type="supplier",
                            confidence=0.0,
                            message=f"Supplier '{sup_id}' does not exist.",
                        )
                    cursor.execute(
                        """
                        INSERT INTO supplier_items (
                            supplier_id, sku_id, unit_price_lkr, moq, in_stock, store_id, supplier_product_name
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(supplier_id, sku_id) DO UPDATE SET
                            unit_price_lkr = excluded.unit_price_lkr,
                            moq = excluded.moq,
                            in_stock = excluded.in_stock,
                            store_id = excluded.store_id,
                            supplier_product_name = excluded.supplier_product_name
                        """,
                        (sup_id, cleaned_sku, sup_price, sup_moq, 1 if sup_in_stock else 0, self.store_id, cleaned_name),
                    )
                elif sup_mode == "new":
                    dup_sup = cursor.execute(
                        "SELECT supplier_id FROM suppliers WHERE store_id = ? AND supplier_id = ?",
                        (self.store_id, sup_id),
                    ).fetchone()
                    if dup_sup is not None:
                        conn.rollback()
                        return BusinessResult(
                            status=BusinessStatus.VALIDATION_ERROR,
                            entity_type="supplier",
                            confidence=0.0,
                            message=f"Supplier ID '{sup_id}' already exists. Choose 'existing' or a new supplier_id.",
                        )
                    cursor.execute(
                        """
                        INSERT INTO suppliers (supplier_id, supplier_name, delivery_days, lead_time_days, store_id)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (sup_id, sup_name, ",".join(sup_days), sup_lead, self.store_id),
                    )
                    cursor.execute(
                        """
                        INSERT INTO supplier_items (
                            supplier_id, sku_id, unit_price_lkr, moq, in_stock, store_id, supplier_product_name
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (sup_id, cleaned_sku, sup_price, sup_moq, 1 if sup_in_stock else 0, self.store_id, cleaned_name),
                    )
                conn.commit()
            except BaseException:
                if conn.in_transaction:
                    conn.rollback()
                raise

        db_mod.record_audit_log(
            actor=actor,
            action="ADD_INVENTORY_ITEM",
            entity_type="inventory",
            entity_id=cleaned_sku,
            status="SUCCESS",
            details={"product_name": cleaned_name, "current_stock": stk, "unit_cost_lkr": u_cost, "selling_price_lkr": s_price},
            store_id=self.store_id,
            db_path=resolved_path,
        )

        warnings_list: List[str] = []
        if s_price < u_cost:
            warnings_list.append(
                f"Selling price (LKR {s_price:,.2f}) is lower than unit cost (LKR {u_cost:,.2f}) — negative margin."
            )
        if sup_mode in ("existing", "new") and s_price < sup_price:
            warnings_list.append(
                f"Selling price (LKR {s_price:,.2f}) is lower than supplier wholesale price (LKR {sup_price:,.2f})."
            )

        record = {
            "sku_id": cleaned_sku,
            "product_name": cleaned_name,
            "category": final_cat,
            "current_stock": stk,
            "min_safety_stock": safe_stk,
            "unit_cost_lkr": u_cost,
            "selling_price_lkr": s_price,
            "expiry_date": final_exp,
            "updated_at": now_ts,
            "store_id": self.store_id,
            "warnings": warnings_list,
        }
        warn_suffix = (" Warning: " + " ".join(warnings_list)) if warnings_list else ""
        return BusinessResult(
            status=BusinessStatus.ZERO_STOCK if stk == 0 else BusinessStatus.FOUND,
            entity_type="inventory",
            data=record,
            source="database",
            last_updated=now_ts,
            confidence=1.0,
            message=f"Added {cleaned_name} ({cleaned_sku}) to inventory with {stk} units.{warn_suffix}",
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
