"""
src/backend/db.py
SQLite catalog storage & multi-vendor quote comparator (stockwise.db).
"""

import sqlite3
import json
from typing import List, Dict, Any, Optional

DB_PATH = "stockwise.db"


def init_db(db_path: str = DB_PATH):
    """Initializes the SQLite schema."""
    conn = sqlite3.connect(db_path)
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

    cursor.execute("""
                   CREATE TABLE IF NOT EXISTS purchase_orders
                   (
                       po_id
                       TEXT
                       PRIMARY
                       KEY,
                       created_at
                       TEXT,
                       budget_lkr
                       REAL,
                       total_spent_lkr
                       REAL,
                       status
                       TEXT,
                       rationale
                       TEXT
                   );
                   """)

    conn.commit()
    conn.close()


def seed_suppliers_from_json(json_path: str, db_path: str = DB_PATH):
    """Seeds supplier catalogs from sample_suppliers.json."""
    init_db(db_path)
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    conn = sqlite3.connect(db_path)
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
            INSERT OR REPLACE INTO supplier_items (supplier_id, sku_id, unit_price_lkr, moq, in_stock)
            VALUES (?, ?, ?, ?, ?)
            """, (
                supp["supplier_id"],
                sku_id,
                item_info["unit_price_lkr"],
                item_info["moq"],
                1 if item_info.get("in_stock", True) else 0
            ))

    conn.commit()
    conn.close()


def compare_suppliers_for_skus(sku_ids: List[str], db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    """
    Retrieves all supplier quotes for the requested SKUs, marking best available in-stock quotes.
    Automatically initializes schema if not already created.
    """
    if not sku_ids:
        return []

    init_db(db_path)

    import os
    if os.path.exists("data/sample_suppliers.json"):
        # Check if table has data
        check_conn = sqlite3.connect(db_path)
        c = check_conn.cursor()
        c.execute("SELECT COUNT(*) FROM supplier_items")
        count = c.fetchone()[0]
        check_conn.close()
        if count == 0:
            seed_suppliers_from_json("data/sample_suppliers.json", db_path)

    conn = sqlite3.connect(db_path)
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
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows