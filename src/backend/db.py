"""
src/backend/db.py
SQLite catalog storage & multi-vendor quote comparator (stockwise.db).
"""

import contextlib
import os
import sqlite3
import json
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