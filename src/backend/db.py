"""
src/backend/db.py
SQLite catalog storage & multi-vendor quote comparator (stockwise.db).
"""

import contextlib
import json
import math
import os
import sqlite3
from datetime import datetime
from typing import List, Dict, Any, Optional

DB_PATH = "stockwise.db"


def _resolve_db_path(db_path: Optional[str]) -> str:
    """Resolves runtime DB_PATH so test monkeypatching of db.DB_PATH or STOCKWISE_DB_PATH takes effect."""
    if db_path is not None:
        return db_path
    return os.getenv("STOCKWISE_DB_PATH") or DB_PATH


def init_db(db_path: Optional[str] = None):
    """Initializes the SQLite schema."""
    resolved_path = _resolve_db_path(db_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        cursor = conn.cursor()

        cursor.execute("""
                       CREATE TABLE IF NOT EXISTS suppliers
                       (
                           supplier_id
                           TEXT
                           PRIMARY
                           KEY,
                           supplier_name
                           TEXT
                           NOT
                           NULL,
                           delivery_days
                           TEXT,
                           lead_time_days
                           INTEGER
                       );
                       """)

        cursor.execute("""
                       CREATE TABLE IF NOT EXISTS supplier_items
                       (
                           id
                           INTEGER
                           PRIMARY
                           KEY
                           AUTOINCREMENT,
                           supplier_id
                           TEXT,
                           sku_id
                           TEXT,
                           unit_price_lkr
                           REAL,
                           moq
                           INTEGER,
                           in_stock
                           BOOLEAN,
                           UNIQUE (supplier_id, sku_id),
                           FOREIGN
                           KEY
                       (
                           supplier_id
                       ) REFERENCES suppliers
                       (
                           supplier_id
                       )
                           );
                       """)

        # Deduplicate legacy rows (if any) and guarantee UNIQUE(supplier_id, sku_id) on existing DBs
        cursor.execute("""
                       DELETE FROM supplier_items
                       WHERE id NOT IN (
                           SELECT MAX(id) FROM supplier_items GROUP BY supplier_id, sku_id
                       )
                       """)
        cursor.execute("""
                       CREATE UNIQUE INDEX IF NOT EXISTS idx_supplier_items_unique
                       ON supplier_items(supplier_id, sku_id)
                       """)

        cursor.execute("""
                       CREATE TABLE IF NOT EXISTS purchase_orders
                       (
                           po_id TEXT PRIMARY KEY,
                           created_at TEXT,
                           budget_lkr REAL,
                           total_spent_lkr REAL,
                           status TEXT,
                           rationale TEXT,
                           items_json TEXT
                       );
                       """)
        try:
            cursor.execute("ALTER TABLE purchase_orders ADD COLUMN items_json TEXT;")
        except sqlite3.OperationalError:
            pass

        cursor.execute("""
                       CREATE TABLE IF NOT EXISTS merchant_rules
                       (
                           sku_id TEXT PRIMARY KEY,
                           max_order_qty INTEGER,
                           blocked_sku INTEGER NOT NULL DEFAULT 0,
                           preferred_supplier_id TEXT,
                           blocked_supplier_id TEXT,
                           notes TEXT,
                           enabled INTEGER NOT NULL DEFAULT 1,
                           updated_at TEXT NOT NULL
                       );
                       """)

        cursor.execute("""
                       CREATE TABLE IF NOT EXISTS order_feedback_outcomes
                       (
                           id INTEGER PRIMARY KEY AUTOINCREMENT,
                           po_id TEXT NOT NULL,
                           sku_id TEXT NOT NULL,
                           suggested_qty INTEGER NOT NULL,
                           approved_qty INTEGER NOT NULL,
                           created_at TEXT NOT NULL
                       );
                       """)

        cursor.execute("""
                       CREATE INDEX IF NOT EXISTS idx_feedback_outcomes_sku_created
                       ON order_feedback_outcomes(sku_id, created_at DESC, id DESC);
                       """)

        conn.commit()


def seed_suppliers_from_json(json_path: str, db_path: Optional[str] = None):
    """Seeds supplier catalogs from sample_suppliers.json."""
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        cursor = conn.cursor()

        for supp in data.get("suppliers", []):
            cursor.execute("""
            INSERT OR REPLACE INTO suppliers (supplier_id, supplier_name, delivery_days, lead_time_days)
            VALUES (?, ?, ?, ?)
            """, (
                supp["supplier_id"],
                supp["supplier_name"],
                ",".join(supp.get("delivery_days", [])),
                supp.get("lead_time_days", 2)
            ))

            for sku_id, item_info in supp.get("items", {}).items():
                cursor.execute("""
                INSERT INTO supplier_items (supplier_id, sku_id, unit_price_lkr, moq, in_stock)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(supplier_id, sku_id) DO UPDATE SET
                    unit_price_lkr = excluded.unit_price_lkr,
                    moq = excluded.moq,
                    in_stock = excluded.in_stock
                """, (
                    supp["supplier_id"],
                    sku_id,
                    item_info["unit_price_lkr"],
                    item_info["moq"],
                    1 if item_info.get("in_stock", True) else 0
                ))

        conn.commit()


def ensure_suppliers_seeded(json_path: str, db_path: Optional[str] = None) -> None:
    """Initializes schema and seeds supplier_items only if the catalog is currently empty."""
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        count = conn.execute("SELECT COUNT(*) FROM supplier_items").fetchone()[0]
    if count == 0 and os.path.exists(json_path):
        seed_suppliers_from_json(json_path, resolved_path)


def compare_suppliers_for_skus(sku_ids: List[str], db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Retrieves all supplier quotes for the requested SKUs, marking best available in-stock quotes.
    Automatically initializes schema if not already created.
    """
    if not sku_ids:
        return []

    resolved_path = _resolve_db_path(db_path)
    ensure_suppliers_seeded("data/sample_suppliers.json", resolved_path)

    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        placeholders = ",".join(["?"] * len(sku_ids))
        query = f"""
        SELECT 
            s.supplier_id,
            s.supplier_name,
            s.lead_time_days,
            si.sku_id,
            si.unit_price_lkr,
            si.moq,
            si.in_stock
        FROM supplier_items si
        JOIN suppliers s ON si.supplier_id = s.supplier_id
        WHERE si.sku_id IN ({placeholders})
        ORDER BY si.sku_id, si.in_stock DESC, si.unit_price_lkr ASC
        """

        cursor.execute(query, sku_ids)
        return [dict(row) for row in cursor.fetchall()]


def save_purchase_order(po_doc: Dict[str, Any], db_path: Optional[str] = None) -> None:
    """Persists an approved Purchase Order to SQLite."""
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT OR REPLACE INTO purchase_orders
                (po_id, created_at, budget_lkr, total_spent_lkr, status, rationale, items_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(po_doc.get("po_id", "")),
                str(po_doc.get("created_at", "")),
                float(po_doc.get("budget_limit_lkr") or 0.0),
                float(po_doc.get("total_spent_lkr") or 0.0),
                str(po_doc.get("status", "APPROVED")),
                str(po_doc.get("rationale", "")),
                json.dumps(po_doc.get("items", []))
            )
        )
        conn.commit()


def list_purchase_orders(limit: int = 20, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieves saved Purchase Orders from SQLite ordered newest first."""
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT po_id, created_at, budget_lkr, total_spent_lkr, status, rationale, items_json
            FROM purchase_orders
            ORDER BY created_at DESC, rowid DESC
            LIMIT ?
            """,
            (limit,)
        )
        rows = []
        for row in cursor.fetchall():
            d = dict(row)
            raw_items = d.pop("items_json", None)
            d["items"] = json.loads(raw_items) if raw_items else []
            rows.append(d)
        return rows


def _normalize_merchant_rule_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Converts a raw SQLite merchant_rules row into typed Python values."""
    raw_max = row.get("max_order_qty")
    return {
        "sku_id": str(row["sku_id"]),
        "max_order_qty": int(raw_max) if raw_max is not None else None,
        "blocked_sku": bool(row.get("blocked_sku", 0)),
        "preferred_supplier_id": row.get("preferred_supplier_id") or None,
        "blocked_supplier_id": row.get("blocked_supplier_id") or None,
        "notes": row.get("notes") or None,
        "enabled": bool(row.get("enabled", 1)),
        "updated_at": str(row.get("updated_at", "")),
    }


def upsert_merchant_rule(rule: Dict[str, Any], db_path: Optional[str] = None) -> Dict[str, Any]:
    """Validates and inserts or updates a standing per-SKU procurement rule."""
    sku_id = str(rule.get("sku_id") or "").strip()
    if not sku_id:
        raise ValueError("sku_id must be a non-empty string.")

    raw_max = rule.get("max_order_qty")
    if raw_max is None or raw_max == "":
        max_order_qty: Optional[int] = None
    else:
        if isinstance(raw_max, (bool, float)):
            raise ValueError("max_order_qty must be a positive integer.")
        if isinstance(raw_max, str):
            cleaned_max = raw_max.strip()
            if not cleaned_max.isdigit():
                raise ValueError("max_order_qty must be a positive integer.")
            raw_max = cleaned_max
        try:
            max_order_qty = int(raw_max)
        except (TypeError, ValueError) as exc:
            raise ValueError("max_order_qty must be a positive integer.") from exc
        if max_order_qty <= 0:
            raise ValueError("max_order_qty must be greater than 0.")

    pref_raw = rule.get("preferred_supplier_id")
    preferred_supplier_id = str(pref_raw).strip() if pref_raw is not None and str(pref_raw).strip() else None

    blk_raw = rule.get("blocked_supplier_id")
    blocked_supplier_id = str(blk_raw).strip() if blk_raw is not None and str(blk_raw).strip() else None

    if preferred_supplier_id and blocked_supplier_id and preferred_supplier_id == blocked_supplier_id:
        raise ValueError("preferred_supplier_id and blocked_supplier_id cannot be the same supplier.")

    blocked_sku = bool(rule.get("blocked_sku", False))
    enabled = bool(rule.get("enabled", True))
    notes_raw = rule.get("notes")
    notes = str(notes_raw).strip() if notes_raw is not None and str(notes_raw).strip() else None
    updated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO merchant_rules (
                sku_id, max_order_qty, blocked_sku, preferred_supplier_id,
                blocked_supplier_id, notes, enabled, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(sku_id) DO UPDATE SET
                max_order_qty = excluded.max_order_qty,
                blocked_sku = excluded.blocked_sku,
                preferred_supplier_id = excluded.preferred_supplier_id,
                blocked_supplier_id = excluded.blocked_supplier_id,
                notes = excluded.notes,
                enabled = excluded.enabled,
                updated_at = excluded.updated_at
            """,
            (
                sku_id,
                max_order_qty,
                1 if blocked_sku else 0,
                preferred_supplier_id,
                blocked_supplier_id,
                notes,
                1 if enabled else 0,
                updated_at,
            ),
        )
        conn.commit()

    return {
        "sku_id": sku_id,
        "max_order_qty": max_order_qty,
        "blocked_sku": blocked_sku,
        "preferred_supplier_id": preferred_supplier_id,
        "blocked_supplier_id": blocked_supplier_id,
        "notes": notes,
        "enabled": enabled,
        "updated_at": updated_at,
    }


def list_merchant_rules(enabled_only: bool = False, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Lists standing merchant rules ordered newest-updated first."""
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        where_clause = "WHERE enabled = 1" if enabled_only else ""
        cursor.execute(
            f"""
            SELECT sku_id, max_order_qty, blocked_sku, preferred_supplier_id,
                   blocked_supplier_id, notes, enabled, updated_at
            FROM merchant_rules
            {where_clause}
            ORDER BY updated_at DESC, sku_id ASC
            """
        )
        return [_normalize_merchant_rule_row(dict(row)) for row in cursor.fetchall()]


def delete_merchant_rule(sku_id: str, db_path: Optional[str] = None) -> bool:
    """Deletes a standing merchant rule by sku_id, returning True if a row was removed."""
    cleaned = str(sku_id or "").strip()
    if not cleaned:
        return False
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM merchant_rules WHERE sku_id = ?", (cleaned,))
        deleted = cursor.rowcount > 0
        conn.commit()
        return deleted


def _parse_non_negative_qty(value: Any, sku_id: str) -> int:
    """Strictly parses a non-negative integer quantity, rejecting bool, None, and non-finite values."""
    if value is None or isinstance(value, bool):
        raise ValueError(f"Invalid units_ordered for {sku_id}: {value!r}")
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite units_ordered for {sku_id}: {value!r}")
        return max(0, int(value))
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid units_ordered for {sku_id}: {value!r}") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"Non-finite units_ordered for {sku_id}: {value!r}")
    return max(0, int(numeric))


def _aggregate_item_quantities(items: Optional[List[Dict[str, Any]]]) -> Dict[str, int]:
    """Sums non-negative item quantities per non-empty sku_id."""
    totals: Dict[str, int] = {}
    for item in items or []:
        if not isinstance(item, dict):
            raise ValueError(f"Invalid item payload: {item!r}")
        sku_id = str(item.get("sku_id") or "").strip()
        if not sku_id:
            continue
        qty = _parse_non_negative_qty(item.get("units_ordered"), sku_id)
        totals[sku_id] = totals.get(sku_id, 0) + qty
    return totals


def record_feedback_outcomes(
    po_id: str,
    initial_items: List[Dict[str, Any]],
    approved_items: List[Dict[str, Any]],
    created_at: Optional[str] = None,
    db_path: Optional[str] = None,
) -> int:
    """Idempotently records suggested vs. approved quantities per SKU for a PO."""
    cleaned_po_id = str(po_id or "").strip()
    if not cleaned_po_id:
        return 0

    resolved_created_at = created_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    initial_map = _aggregate_item_quantities(initial_items)
    approved_map = _aggregate_item_quantities(approved_items)
    all_skus = sorted(set(initial_map.keys()) | set(approved_map.keys()))

    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM order_feedback_outcomes WHERE po_id = ?", (cleaned_po_id,))
        if all_skus:
            rows = [
                (
                    cleaned_po_id,
                    sku_id,
                    initial_map.get(sku_id, 0),
                    approved_map.get(sku_id, 0),
                    resolved_created_at,
                )
                for sku_id in all_skus
            ]
            cursor.executemany(
                """
                INSERT INTO order_feedback_outcomes
                    (po_id, sku_id, suggested_qty, approved_qty, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                rows,
            )
        conn.commit()
    return len(all_skus)


def list_feedback_outcomes(
    sku_ids: Optional[List[str]] = None,
    limit_per_sku: int = 10,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Returns newest-first feedback outcome rows sliced up to limit_per_sku per SKU."""
    cleaned_skus: Optional[List[str]] = None
    if sku_ids is not None:
        cleaned_skus = list(
            dict.fromkeys(cleaned for s in sku_ids if (cleaned := str(s or "").strip()))
        )
        if not cleaned_skus:
            return []

    per_sku_limit = max(1, int(limit_per_sku))
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        if cleaned_skus is not None:
            placeholders = ",".join(["?"] * len(cleaned_skus))
            cursor.execute(
                f"""
                SELECT id, po_id, sku_id, suggested_qty, approved_qty, created_at
                FROM order_feedback_outcomes
                WHERE sku_id IN ({placeholders})
                ORDER BY created_at DESC, id DESC
                """,
                cleaned_skus,
            )
        else:
            cursor.execute(
                """
                SELECT id, po_id, sku_id, suggested_qty, approved_qty, created_at
                FROM order_feedback_outcomes
                ORDER BY created_at DESC, id DESC
                """
            )

        counts: Dict[str, int] = {}
        results: List[Dict[str, Any]] = []
        for row in cursor.fetchall():
            item = dict(row)
            sku = item["sku_id"]
            seen = counts.get(sku, 0)
            if seen < per_sku_limit:
                counts[sku] = seen + 1
                results.append(item)
        return results
