"""
src/backend/db.py
SQLite catalog storage & multi-vendor quote comparator (stockwise.db).
"""

import contextlib
import json
import math
import numbers
import os
import re
import sqlite3
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional, Tuple

DB_PATH = "stockwise.db"
DEFAULT_STORE_ID = "default_store"

_SIZE_UNIT_PATTERN = re.compile(
    r"\b(\d+(?:\.\d+)?\s*(?:kg|g|ml|l|ltr|pcs|packs?|units?|s))\b",
    re.IGNORECASE,
)


def normalize_entity_text(text: str) -> str:
    """Normalizes product/supplier/alias text for deterministic matching."""
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", str(text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def parse_product_metadata(product_name: str) -> Tuple[Optional[str], Optional[str]]:
    """Extracts leading brand token and size/unit suffix without hardcoded brand lists."""
    name = str(product_name or "").strip()
    if not name:
        return None, None
    size_matches = _SIZE_UNIT_PATTERN.findall(name)
    size_unit = re.sub(r"\s+", "", size_matches[-1].lower()) if size_matches else None
    words = [w for w in re.split(r"\s+", name) if w]
    brand: Optional[str] = None
    if words:
        first_clean = re.sub(r"[^A-Za-z0-9&'-]", "", words[0])
        if first_clean and not _SIZE_UNIT_PATTERN.fullmatch(first_clean):
            brand = first_clean
    return brand, size_unit


class OrderConflictError(ValueError):
    """Raised when a purchase order cannot transition to RECEIVED due to a status conflict."""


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
                           received_at TEXT,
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
        try:
            cursor.execute("ALTER TABLE purchase_orders ADD COLUMN received_at TEXT;")
        except sqlite3.OperationalError:
            pass

        cursor.execute("""
                       CREATE TABLE IF NOT EXISTS inventory_items
                       (
                           sku_id TEXT PRIMARY KEY,
                           product_name TEXT NOT NULL,
                           category TEXT,
                           current_stock INTEGER NOT NULL,
                           min_safety_stock INTEGER NOT NULL,
                           unit_cost_lkr REAL NOT NULL,
                           selling_price_lkr REAL NOT NULL,
                           expiry_date TEXT,
                           updated_at TEXT NOT NULL
                       );
                       """)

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

        cursor.execute("""
                       CREATE TABLE IF NOT EXISTS app_metadata
                       (
                           key TEXT PRIMARY KEY,
                           value TEXT NOT NULL
                       );
                       """)

        cursor.execute("""
                       CREATE TABLE IF NOT EXISTS sales_records
                       (
                           date TEXT NOT NULL,
                           sku_id TEXT NOT NULL,
                           units_sold INTEGER NOT NULL CHECK(units_sold >= 0),
                           PRIMARY KEY (date, sku_id)
                       );
                       """)

        cursor.execute("""
                       CREATE INDEX IF NOT EXISTS idx_sales_records_date
                       ON sales_records(date ASC, sku_id ASC);
                       """)

        # Backward-compatible additive store_id isolation across existing tables
        for table_name in (
            "inventory_items",
            "sales_records",
            "suppliers",
            "supplier_items",
            "purchase_orders",
            "merchant_rules",
            "order_feedback_outcomes",
        ):
            try:
                cursor.execute(
                    f"ALTER TABLE {table_name} ADD COLUMN store_id TEXT NOT NULL DEFAULT '{DEFAULT_STORE_ID}';"
                )
            except sqlite3.OperationalError:
                pass

        cursor.execute("""
                       CREATE TABLE IF NOT EXISTS products
                       (
                           store_id TEXT NOT NULL DEFAULT 'default_store',
                           sku_id TEXT NOT NULL,
                           product_name TEXT NOT NULL,
                           brand TEXT,
                           category TEXT,
                           size_unit TEXT,
                           normalized_name TEXT NOT NULL,
                           created_at TEXT NOT NULL,
                           updated_at TEXT NOT NULL,
                           PRIMARY KEY (store_id, sku_id)
                       );
                       """)

        cursor.execute("""
                       CREATE TABLE IF NOT EXISTS product_aliases
                       (
                           id INTEGER PRIMARY KEY AUTOINCREMENT,
                           store_id TEXT NOT NULL DEFAULT 'default_store',
                           sku_id TEXT NOT NULL,
                           alias TEXT NOT NULL,
                           normalized_alias TEXT NOT NULL,
                           UNIQUE (store_id, sku_id, normalized_alias)
                       );
                       """)

        cursor.execute("""
                       CREATE TABLE IF NOT EXISTS stock_movements
                       (
                           id INTEGER PRIMARY KEY AUTOINCREMENT,
                           store_id TEXT NOT NULL DEFAULT 'default_store',
                           sku_id TEXT NOT NULL,
                           movement_type TEXT NOT NULL,
                           qty_delta INTEGER NOT NULL,
                           before_stock INTEGER NOT NULL,
                           after_stock INTEGER NOT NULL,
                           reference_id TEXT,
                           notes TEXT,
                           created_at TEXT NOT NULL
                       );
                       """)

        cursor.execute("""
                       CREATE TABLE IF NOT EXISTS audit_logs
                       (
                           id INTEGER PRIMARY KEY AUTOINCREMENT,
                           store_id TEXT NOT NULL DEFAULT 'default_store',
                           actor TEXT NOT NULL,
                           action TEXT NOT NULL,
                           entity_type TEXT NOT NULL,
                           entity_id TEXT,
                           status TEXT NOT NULL,
                           details_json TEXT,
                           created_at TEXT NOT NULL
                       );
                       """)

        cursor.execute("""
                       CREATE TABLE IF NOT EXISTS business_preferences
                       (
                           id INTEGER PRIMARY KEY AUTOINCREMENT,
                           store_id TEXT NOT NULL DEFAULT 'default_store',
                           category TEXT NOT NULL DEFAULT 'general',
                           pref_key TEXT NOT NULL,
                           pref_value TEXT NOT NULL,
                           updated_at TEXT NOT NULL,
                           UNIQUE(store_id, pref_key)
                       );
                       """)

        cursor.execute("""
                       CREATE TABLE IF NOT EXISTS copilot_sessions
                       (
                           store_id TEXT NOT NULL DEFAULT 'default_store',
                           thread_id TEXT NOT NULL,
                           session_context_json TEXT NOT NULL,
                           updated_at TEXT NOT NULL,
                           PRIMARY KEY (store_id, thread_id)
                       );
                       """)

        cursor.execute("CREATE INDEX IF NOT EXISTS idx_inventory_store_sku ON inventory_items(store_id, sku_id);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_sales_store_date ON sales_records(store_id, date ASC, sku_id ASC);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_suppliers_store ON suppliers(store_id, supplier_id);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_supplier_items_store_sku ON supplier_items(store_id, sku_id);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_po_store_id ON purchase_orders(store_id, po_id);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_rules_store_sku ON merchant_rules(store_id, sku_id);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_products_store_norm ON products(store_id, normalized_name);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_aliases_store_norm ON product_aliases(store_id, normalized_alias);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_stock_movements_store_sku ON stock_movements(store_id, sku_id, created_at DESC, id DESC);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_audit_logs_store_created ON audit_logs(store_id, created_at DESC, id DESC);")
        try:
            cursor.execute("ALTER TABLE supplier_items ADD COLUMN supplier_product_name TEXT;")
        except sqlite3.OperationalError:
            pass

        _backfill_products_from_inventory(cursor)

        conn.commit()


def seed_suppliers_from_data(
    data: Dict[str, Any],
    *,
    replace: bool = False,
    store_id: str = DEFAULT_STORE_ID,
    db_path: Optional[str] = None,
) -> int:
    """Validates and seeds suppliers + supplier_items from an in-memory dict."""
    suppliers_list = data.get("suppliers")
    if not isinstance(suppliers_list, list):
        raise ValueError("Suppliers JSON must contain a 'suppliers' list.")

    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    item_count = 0
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        with conn:
            cursor = conn.cursor()
            if replace:
                cursor.execute("DELETE FROM supplier_items WHERE store_id = ?", (store_id,))
                cursor.execute("DELETE FROM suppliers WHERE store_id = ?", (store_id,))

            for supp in suppliers_list:
                sup_id = str(supp.get("supplier_id") or "").strip()
                sup_name = str(supp.get("supplier_name") or "").strip()
                if not sup_id or not sup_name:
                    raise ValueError("Each supplier requires 'supplier_id' and 'supplier_name'.")
                cursor.execute(
                    """
                    INSERT OR REPLACE INTO suppliers (supplier_id, supplier_name, delivery_days, lead_time_days, store_id)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        sup_id,
                        sup_name,
                        ",".join(supp.get("delivery_days", [])),
                        int(supp.get("lead_time_days", 2)),
                        store_id,
                    ),
                )

                for sku_id, item_info in (supp.get("items") or {}).items():
                    sup_prod_name = _normalize_optional_text(item_info.get("product_name"))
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
                            supplier_product_name = COALESCE(excluded.supplier_product_name, supplier_items.supplier_product_name)
                        """,
                        (
                            sup_id,
                            str(sku_id).strip(),
                            float(item_info["unit_price_lkr"]),
                            int(item_info["moq"]),
                            1 if item_info.get("in_stock", True) else 0,
                            store_id,
                            sup_prod_name,
                        ),
                    )
                    item_count += 1
    return item_count


def seed_suppliers_from_json(json_path: str, db_path: Optional[str] = None):
    """Seeds supplier catalogs from sample_suppliers.json."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    seed_suppliers_from_data(data, replace=False, db_path=db_path)


def list_all_supplier_items(
    store_id: str = DEFAULT_STORE_ID,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Lists all supplier_items joined with supplier_name for reconciliation."""
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT si.supplier_id, s.supplier_name, si.sku_id, si.unit_price_lkr,
                   si.moq, si.in_stock, si.supplier_product_name
            FROM supplier_items si
            LEFT JOIN suppliers s ON s.supplier_id = si.supplier_id
            WHERE si.store_id = ?
            ORDER BY si.sku_id ASC, si.supplier_id ASC
            """,
            (store_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def ensure_suppliers_seeded(json_path: str, db_path: Optional[str] = None) -> None:
    """Initializes schema and seeds supplier_items when empty or when json_path content hash changes."""
    import hashlib

    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    if not json_path or not os.path.exists(json_path):
        return

    with open(json_path, "rb") as f:
        file_hash = hashlib.sha256(f.read()).hexdigest()

    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        count = conn.execute("SELECT COUNT(*) FROM supplier_items").fetchone()[0]
        row = conn.execute("SELECT value FROM app_metadata WHERE key = 'suppliers_seed_hash'").fetchone()
        prev_hash = str(row[0]) if row else None

    if count == 0 or (prev_hash is not None and prev_hash != file_hash):
        if count > 0 and prev_hash != file_hash:
            with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
                with conn:
                    conn.execute("DELETE FROM supplier_items WHERE store_id = ?", (DEFAULT_STORE_ID,))
                    conn.execute("DELETE FROM suppliers WHERE store_id = ?", (DEFAULT_STORE_ID,))
        seed_suppliers_from_json(json_path, resolved_path)
        with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
            with conn:
                _upsert_metadata_value(conn.cursor(), "suppliers_seed_hash", file_hash)
    elif prev_hash is None:
        with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
            with conn:
                _upsert_metadata_value(conn.cursor(), "suppliers_seed_hash", file_hash)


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


def _normalize_optional_text(value: Any) -> Optional[str]:
    """Converts None, NaN, NaT, or blank strings into None; strips non-empty strings."""
    if value is None:
        return None
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        if math.isnan(float(value)):
            return None
    text = str(value).strip()
    if text.lower() in {"", "nan", "nat", "none", "<na>"}:
        return None
    return text


def _coerce_non_negative_int(value: Any, field_name: str, sku_id: str) -> int:
    """Coerces an integer-valued non-negative quantity, rejecting bool, NaN, and negatives."""
    if value is None or isinstance(value, bool):
        raise ValueError(f"Invalid {field_name} for {sku_id}: {value!r}")
    if isinstance(value, numbers.Integral):
        result = int(value)
    elif isinstance(value, numbers.Real):
        numeric = float(value)
        if not math.isfinite(numeric) or not numeric.is_integer():
            raise ValueError(f"Invalid {field_name} for {sku_id}: {value!r}")
        result = int(numeric)
    elif isinstance(value, str):
        cleaned = value.strip()
        if not cleaned or not cleaned.isdigit():
            raise ValueError(f"Invalid {field_name} for {sku_id}: {value!r}")
        result = int(cleaned)
    else:
        raise ValueError(f"Invalid {field_name} for {sku_id}: {value!r}")
    if result < 0:
        raise ValueError(f"Negative {field_name} for {sku_id}: {value!r}")
    return result


def _coerce_non_negative_float(value: Any, field_name: str, sku_id: str) -> float:
    """Coerces a finite non-negative float, rejecting bool, None, NaN, and negatives."""
    if value is None or isinstance(value, bool):
        raise ValueError(f"Invalid {field_name} for {sku_id}: {value!r}")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {field_name} for {sku_id}: {value!r}") from exc
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ValueError(f"Invalid {field_name} for {sku_id}: {value!r}")
    return numeric


def _parse_strict_non_negative_int(value: Any, field_name: str, sku_id: str) -> int:
    """Strictly validates a non-boolean non-negative integer for PO receipt adjustments."""
    if value is None or isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"Invalid {field_name} for {sku_id}: {value!r}")
    result = int(value)
    if result < 0:
        raise ValueError(f"Negative {field_name} for {sku_id}: {value!r}")
    return result


def _validate_source_label(source: str, label_kind: str) -> str:
    """Validates and normalizes a data source label ('sample' or 'custom')."""
    cleaned = str(source or "").strip().lower()
    if cleaned not in {"sample", "custom"}:
        raise ValueError(f"Invalid {label_kind} source: {source!r}")
    return cleaned


def _get_metadata_value(key: str, db_path: Optional[str] = None) -> Optional[str]:
    """Fetches a string metadata value from app_metadata by key, or None if unset."""
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        row = conn.execute(
            "SELECT value FROM app_metadata WHERE key = ?",
            (key,),
        ).fetchone()
        return str(row[0]) if row else None


def _upsert_metadata_value(cursor: sqlite3.Cursor, key: str, value: str) -> None:
    """Upserts a key/value pair into app_metadata using an open cursor."""
    cursor.execute(
        """
        INSERT INTO app_metadata (key, value)
        VALUES (?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value
        """,
        (key, value),
    )


def _set_metadata_source(key: str, source: str, label_kind: str, db_path: Optional[str] = None) -> None:
    """Validates and persists a source label in app_metadata."""
    cleaned = _validate_source_label(source, label_kind)
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        with conn:
            _upsert_metadata_value(conn.cursor(), key, cleaned)


def get_inventory_source(db_path: Optional[str] = None) -> Optional[str]:
    """Returns the active inventory source ('sample' or 'custom'), or None if unset."""
    return _get_metadata_value("inventory_source", db_path=db_path)


def set_inventory_source(source: str, db_path: Optional[str] = None) -> None:
    """Persists the active inventory source ('sample' or 'custom') in app_metadata."""
    _set_metadata_source("inventory_source", source, "inventory", db_path=db_path)


def get_sales_source(db_path: Optional[str] = None) -> Optional[str]:
    """Returns the active sales source ('sample' or 'custom'), or None if unset."""
    return _get_metadata_value("sales_source", db_path=db_path)


def set_sales_source(source: str, db_path: Optional[str] = None) -> None:
    """Persists the active sales source ('sample' or 'custom') in app_metadata."""
    _set_metadata_source("sales_source", source, "sales", db_path=db_path)


INVENTORY_EXPORT_COLUMNS = [
    "sku_id",
    "product_name",
    "category",
    "current_stock",
    "min_safety_stock",
    "unit_cost_lkr",
    "selling_price_lkr",
    "expiry_date",
]
SALES_EXPORT_COLUMNS = ["date", "sku_id", "units_sold"]


def serialize_csv_records(rows: List[Dict[str, Any]], columns: List[str]) -> str:
    """Serializes SQLite records into a formula-sanitized CSV string with exact column ordering."""
    import pandas as pd

    try:
        from src.agent.guardrails import sanitize_csv_dataframe
    except ImportError:
        from agent.guardrails import sanitize_csv_dataframe

    df = pd.DataFrame(rows).reindex(columns=columns)
    for col in ("category", "expiry_date"):
        if col in df.columns:
            df[col] = df[col].fillna("")
    df = sanitize_csv_dataframe(df)
    return df.to_csv(index=False)


def prepare_inventory_rows(records: List[Dict[str, Any]], now_ts: Optional[str] = None) -> List[Tuple[Any, ...]]:
    """Validates and normalizes inventory record dicts into SQLite insert tuples."""
    ts = now_ts or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    sanitized_rows: List[Tuple[Any, ...]] = []
    for rec in records:
        if not isinstance(rec, dict):
            raise ValueError(f"Invalid inventory record: {rec!r}")
        sku_id = _normalize_optional_text(rec.get("sku_id"))
        if not sku_id:
            raise ValueError("Inventory record missing required sku_id.")
        product_name = _normalize_optional_text(rec.get("product_name"))
        if not product_name:
            raise ValueError(f"Inventory record {sku_id} missing required product_name.")
        category = _normalize_optional_text(rec.get("category"))
        current_stock = _coerce_non_negative_int(rec.get("current_stock"), "current_stock", sku_id)
        min_safety_stock = _coerce_non_negative_int(rec.get("min_safety_stock"), "min_safety_stock", sku_id)
        unit_cost_lkr = _coerce_non_negative_float(rec.get("unit_cost_lkr"), "unit_cost_lkr", sku_id)
        selling_price_lkr = _coerce_non_negative_float(rec.get("selling_price_lkr"), "selling_price_lkr", sku_id)
        expiry_date = _normalize_optional_text(rec.get("expiry_date"))
        sanitized_rows.append(
            (
                sku_id,
                product_name,
                category,
                current_stock,
                min_safety_stock,
                unit_cost_lkr,
                selling_price_lkr,
                expiry_date,
                ts,
            )
        )
    return sanitized_rows


def prepare_sales_rows(records: List[Dict[str, Any]]) -> List[Tuple[str, str, int]]:
    """Validates and aggregates sales record dicts into sorted (date, sku_id, units_sold) tuples."""
    aggregated: Dict[Tuple[str, str], int] = {}
    for rec in records:
        if not isinstance(rec, dict):
            raise ValueError(f"Invalid sales record: {rec!r}")
        raw_date = rec.get("date")
        if isinstance(raw_date, bool):
            raise ValueError(f"Invalid sales record date: {raw_date!r}")
        date_str = _normalize_optional_text(raw_date)
        if not date_str:
            raise ValueError("Sales record missing required date.")
        raw_sku = rec.get("sku_id")
        if isinstance(raw_sku, bool):
            raise ValueError(f"Invalid sales record sku_id: {raw_sku!r}")
        sku_id = _normalize_optional_text(raw_sku)
        if not sku_id:
            raise ValueError("Sales record missing required sku_id.")
        units_sold = _coerce_non_negative_int(
            rec.get("units_sold"), "units_sold", f"{date_str}/{sku_id}"
        )
        key = (date_str, sku_id)
        aggregated[key] = aggregated.get(key, 0) + units_sold
    return [(d, s, aggregated[(d, s)]) for (d, s) in sorted(aggregated.keys())]


def _backfill_products_from_inventory(cursor: sqlite3.Cursor) -> None:
    """Idempotently backfills normalized product catalog rows from existing inventory_items."""
    rows = cursor.execute(
        """
        SELECT COALESCE(store_id, ?) AS store_id, sku_id, product_name, category, updated_at
        FROM inventory_items
        """,
        (DEFAULT_STORE_ID,),
    ).fetchall()
    now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for store_id, sku_id, product_name, category, updated_at in rows:
        brand, size_unit = parse_product_metadata(product_name)
        norm_name = normalize_entity_text(product_name)
        ts = updated_at or now_ts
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
                store_id or DEFAULT_STORE_ID,
                sku_id,
                product_name,
                brand,
                category,
                size_unit,
                norm_name,
                ts,
                ts,
            ),
        )


def _write_inventory_rows(
    cursor: sqlite3.Cursor,
    sanitized_rows: List[Tuple[Any, ...]],
    normalized_source: Optional[str],
    store_id: str = DEFAULT_STORE_ID,
) -> None:
    """Replaces inventory_items rows for store_id, syncs products catalog, and updates metadata."""
    cursor.execute("DELETE FROM inventory_items WHERE store_id = ?", (store_id,))
    if sanitized_rows:
        cursor.executemany(
            """
            INSERT INTO inventory_items (
                sku_id, product_name, category, current_stock,
                min_safety_stock, unit_cost_lkr, selling_price_lkr,
                expiry_date, updated_at, store_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [(*row, store_id) for row in sanitized_rows],
        )
    _backfill_products_from_inventory(cursor)
    if normalized_source is not None:
        _upsert_metadata_value(cursor, "inventory_source", normalized_source)


def _write_sales_rows(
    cursor: sqlite3.Cursor,
    sorted_rows: List[Tuple[str, str, int]],
    normalized_source: Optional[str],
) -> None:
    """Replaces sales_records rows and optional sales_source metadata using an open cursor."""
    cursor.execute("DELETE FROM sales_records")
    if sorted_rows:
        cursor.executemany(
            """
            INSERT INTO sales_records (date, sku_id, units_sold)
            VALUES (?, ?, ?)
            """,
            sorted_rows,
        )
    if normalized_source is not None:
        _upsert_metadata_value(cursor, "sales_source", normalized_source)


def sync_inventory_and_sales_from_records(
    inventory_records: Optional[List[Dict[str, Any]]] = None,
    sales_records: Optional[List[Dict[str, Any]]] = None,
    inventory_source: Optional[str] = None,
    sales_source: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Tuple[int, int]:
    """Validates both record sets upfront and updates SQLite inventory & sales in one transaction."""
    norm_inv_source = (
        _validate_source_label(inventory_source, "inventory") if inventory_source is not None else None
    )
    norm_sales_source = (
        _validate_source_label(sales_source, "sales") if sales_source is not None else None
    )
    inv_rows = prepare_inventory_rows(inventory_records) if inventory_records is not None else None
    sales_rows = prepare_sales_rows(sales_records) if sales_records is not None else None

    if inv_rows is None and sales_rows is None:
        return 0, 0

    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        with conn:
            cursor = conn.cursor()
            if inv_rows is not None:
                _write_inventory_rows(cursor, inv_rows, norm_inv_source)
            if sales_rows is not None:
                _write_sales_rows(cursor, sales_rows, norm_sales_source)
    return (len(inv_rows) if inv_rows is not None else 0, len(sales_rows) if sales_rows is not None else 0)


def sync_inventory_from_records(
    records: List[Dict[str, Any]],
    db_path: Optional[str] = None,
    source: Optional[str] = None,
) -> int:
    """Replaces all inventory_items rows atomically from sanitized inventory record dicts."""
    normalized_source = _validate_source_label(source, "inventory") if source is not None else None
    sanitized_rows = prepare_inventory_rows(records)
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        with conn:
            _write_inventory_rows(conn.cursor(), sanitized_rows, normalized_source)
    return len(sanitized_rows)


def ensure_inventory_seeded(csv_path: str, db_path: Optional[str] = None) -> None:
    """Initializes schema and seeds inventory_items once from csv_path if the table is empty."""
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        count = conn.execute("SELECT COUNT(*) FROM inventory_items").fetchone()[0]
    if count == 0 and csv_path and os.path.exists(csv_path):
        import pandas as pd
        from src.agent.guardrails import sanitize_csv_dataframe

        inv_df = sanitize_csv_dataframe(pd.read_csv(csv_path))
        sync_inventory_from_records(inv_df.to_dict(orient="records"), db_path=resolved_path, source="sample")


def list_inventory_items(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieves live inventory items ordered by sku_id ASC."""
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT sku_id, product_name, category, current_stock,
                   min_safety_stock, unit_cost_lkr, selling_price_lkr,
                   expiry_date, updated_at
            FROM inventory_items
            ORDER BY sku_id ASC
            """
        )
        return [dict(row) for row in cursor.fetchall()]


def sync_sales_from_records(
    records: List[Dict[str, Any]],
    db_path: Optional[str] = None,
    source: Optional[str] = None,
) -> int:
    """Replaces all sales_records rows atomically, aggregating duplicate (date, sku_id) entries."""
    normalized_source = _validate_source_label(source, "sales") if source is not None else None
    sorted_rows = prepare_sales_rows(records)
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        with conn:
            _write_sales_rows(conn.cursor(), sorted_rows, normalized_source)
    return len(sorted_rows)


def ensure_sales_seeded(csv_path: str, db_path: Optional[str] = None) -> None:
    """Initializes schema and seeds sales_records once from csv_path if the table is empty."""
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        count = conn.execute("SELECT COUNT(*) FROM sales_records").fetchone()[0]
    if count == 0 and csv_path and os.path.exists(csv_path):
        import pandas as pd

        try:
            from src.agent.guardrails import sanitize_csv_dataframe
        except ImportError:
            def sanitize_csv_dataframe(df):
                return df

        sales_df = sanitize_csv_dataframe(pd.read_csv(csv_path))
        sync_sales_from_records(
            sales_df.to_dict(orient="records"),
            db_path=resolved_path,
            source="sample",
        )


def list_sales_records(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieves live sales records ordered by date ASC, sku_id ASC."""
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT date, sku_id, units_sold
            FROM sales_records
            ORDER BY date ASC, sku_id ASC
            """
        )
        return [dict(row) for row in cursor.fetchall()]


def _deserialize_purchase_order_row(row: sqlite3.Row) -> Dict[str, Any]:
    """Converts a SQLite purchase_orders row into a PO dictionary with parsed items."""
    d = dict(row)
    raw_items = d.pop("items_json", None)
    d["items"] = json.loads(raw_items) if raw_items else []
    return d


def save_purchase_order(po_doc: Dict[str, Any], db_path: Optional[str] = None) -> None:
    """Persists an approved Purchase Order to SQLite."""
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO purchase_orders
                (po_id, created_at, received_at, budget_lkr, total_spent_lkr, status, rationale, items_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(po_id) DO UPDATE SET
                created_at = excluded.created_at,
                budget_lkr = excluded.budget_lkr,
                total_spent_lkr = excluded.total_spent_lkr,
                status = excluded.status,
                rationale = excluded.rationale,
                items_json = excluded.items_json,
                received_at = COALESCE(excluded.received_at, purchase_orders.received_at)
            """,
            (
                str(po_doc.get("po_id", "")),
                str(po_doc.get("created_at", "")),
                po_doc.get("received_at"),
                float(po_doc.get("budget_limit_lkr") or 0.0),
                float(po_doc.get("total_spent_lkr") or 0.0),
                str(po_doc.get("status", "APPROVED")),
                str(po_doc.get("rationale", "")),
                json.dumps(po_doc.get("items", []))
            )
        )
        conn.commit()


def get_purchase_order(po_id: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Fetches a single Purchase Order by po_id, or None if not found."""
    cleaned_po_id = str(po_id or "").strip()
    if not cleaned_po_id:
        return None
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT po_id, created_at, received_at, budget_lkr, total_spent_lkr, status, rationale, items_json
            FROM purchase_orders
            WHERE po_id = ?
            """,
            (cleaned_po_id,),
        )
        row = cursor.fetchone()
        return _deserialize_purchase_order_row(row) if row is not None else None


def list_purchase_orders(limit: int = 20, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieves saved Purchase Orders from SQLite ordered newest first."""
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT po_id, created_at, received_at, budget_lkr, total_spent_lkr, status, rationale, items_json
            FROM purchase_orders
            ORDER BY created_at DESC, rowid DESC
            LIMIT ?
            """,
            (limit,)
        )
        return [_deserialize_purchase_order_row(row) for row in cursor.fetchall()]


def receive_purchase_order(
    po_id: str,
    adjustments: Optional[List[Dict[str, Any]]] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Atomically transitions an APPROVED PO to RECEIVED and updates inventory_items stock."""
    cleaned_po_id = str(po_id or "").strip()
    if not cleaned_po_id:
        raise KeyError(po_id)

    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path, timeout=10.0, isolation_level=None)) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("BEGIN IMMEDIATE")
        try:
            cursor.execute(
                """
                SELECT po_id, created_at, received_at, budget_lkr, total_spent_lkr, status, rationale, items_json
                FROM purchase_orders
                WHERE po_id = ?
                """,
                (cleaned_po_id,),
            )
            po_row = cursor.fetchone()
            if po_row is None:
                raise KeyError(cleaned_po_id)

            po = _deserialize_purchase_order_row(po_row)
            if po.get("status") != "APPROVED":
                raise OrderConflictError(
                    f"Purchase order {cleaned_po_id} has status '{po.get('status')}' and cannot be received."
                )

            adj_map: Dict[str, Tuple[Optional[int], Optional[int]]] = {}
            for entry in adjustments or []:
                if not isinstance(entry, dict):
                    raise ValueError(f"Invalid adjustment payload: {entry!r}")
                adj_sku = str(entry.get("sku_id") or "").strip()
                if not adj_sku:
                    raise ValueError("Adjustment entry missing required sku_id.")
                if adj_sku in adj_map:
                    raise ValueError(f"Duplicate adjustment entry for {adj_sku}.")
                sold_val = (
                    _parse_strict_non_negative_int(entry["sold_since_order"], "sold_since_order", adj_sku)
                    if "sold_since_order" in entry
                    else None
                )
                recv_val = (
                    _parse_strict_non_negative_int(entry["received_qty"], "received_qty", adj_sku)
                    if "received_qty" in entry
                    else None
                )
                adj_map[adj_sku] = (sold_val, recv_val)

            aggregated_qty_by_sku = _aggregate_item_quantities(
                [
                    dict(item, units_ordered=0 if item.get("units_ordered") is None else item.get("units_ordered"))
                    for item in po.get("items", [])
                    if isinstance(item, dict)
                ]
            )

            received_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            receipt_date = received_at[:10]
            cursor.execute(
                """
                UPDATE purchase_orders
                SET status = 'RECEIVED', received_at = ?
                WHERE po_id = ? AND status = 'APPROVED'
                """,
                (received_at, cleaned_po_id),
            )
            if cursor.rowcount != 1:
                raise OrderConflictError(
                    f"Purchase order {cleaned_po_id} was already processed or is no longer APPROVED."
                )

            updated_items: List[Dict[str, Any]] = []
            skipped_skus: List[str] = []
            sales_rows_written = 0
            for sku_id, units_ordered in aggregated_qty_by_sku.items():
                sold_opt, recv_opt = adj_map.get(sku_id, (None, None))
                sold_since_order = 0 if sold_opt is None else sold_opt
                received_qty = units_ordered if recv_opt is None else recv_opt

                cursor.execute(
                    "SELECT sku_id, product_name, current_stock FROM inventory_items WHERE sku_id = ?",
                    (sku_id,),
                )
                inv_row = cursor.fetchone()
                if inv_row is None:
                    skipped_skus.append(sku_id)
                    continue

                before_stock = int(inv_row["current_stock"])
                after_stock = max(0, before_stock - sold_since_order + received_qty)
                cursor.execute(
                    "UPDATE inventory_items SET current_stock = ?, updated_at = ? WHERE sku_id = ?",
                    (after_stock, received_at, sku_id),
                )
                if sold_since_order > 0:
                    cursor.execute(
                        """
                        INSERT INTO sales_records (date, sku_id, units_sold)
                        VALUES (?, ?, ?)
                        ON CONFLICT(date, sku_id) DO UPDATE SET units_sold = units_sold + excluded.units_sold
                        """,
                        (receipt_date, sku_id, sold_since_order),
                    )
                    sales_rows_written += 1
                    mid_stock = max(0, before_stock - sold_since_order)
                    cursor.execute(
                        """
                        INSERT INTO stock_movements (
                            store_id, sku_id, movement_type, qty_delta,
                            before_stock, after_stock, reference_id, notes, created_at
                        )
                        VALUES (?, ?, 'SALE', ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            DEFAULT_STORE_ID,
                            sku_id,
                            -sold_since_order,
                            before_stock,
                            mid_stock,
                            cleaned_po_id,
                            "Sold between PO approval and receipt",
                            received_at,
                        ),
                    )
                if received_qty > 0:
                    pre_recv_stock = max(0, before_stock - sold_since_order)
                    cursor.execute(
                        """
                        INSERT INTO stock_movements (
                            store_id, sku_id, movement_type, qty_delta,
                            before_stock, after_stock, reference_id, notes, created_at
                        )
                        VALUES (?, ?, 'RECEIPT', ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            DEFAULT_STORE_ID,
                            sku_id,
                            received_qty,
                            pre_recv_stock,
                            after_stock,
                            cleaned_po_id,
                            f"PO {cleaned_po_id} delivery received",
                            received_at,
                        ),
                    )
                updated_items.append(
                    {
                        "sku_id": sku_id,
                        "product_name": str(inv_row["product_name"]),
                        "before_stock": before_stock,
                        "sold_since_order": sold_since_order,
                        "received_qty": received_qty,
                        "after_stock": after_stock,
                    }
                )
            cursor.execute(
                """
                INSERT INTO audit_logs (
                    store_id, actor, action, entity_type, entity_id, status, details_json, created_at
                )
                VALUES (?, 'merchant', 'RECEIVE_PURCHASE_ORDER', 'purchase_order', ?, 'SUCCESS', ?, ?)
                """,
                (
                    DEFAULT_STORE_ID,
                    cleaned_po_id,
                    json.dumps({"updated_items": len(updated_items), "sales_rows_written": sales_rows_written}),
                    received_at,
                ),
            )
            conn.commit()
        except BaseException:
            if conn.in_transaction:
                conn.rollback()
            raise

    return {
        "po_id": cleaned_po_id,
        "status": "RECEIVED",
        "received_at": received_at,
        "updated_items": updated_items,
        "skipped_skus": skipped_skus,
        "sales_rows_written": sales_rows_written,
    }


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


def record_audit_log(
    *,
    action: str,
    entity_type: str,
    entity_id: Optional[str] = None,
    status: str = "SUCCESS",
    actor: str = "system",
    details: Optional[Dict[str, Any]] = None,
    store_id: str = DEFAULT_STORE_ID,
    db_path: Optional[str] = None,
) -> None:
    """Appends an immutable audit log entry for read/write accountability."""
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO audit_logs (
                    store_id, actor, action, entity_type, entity_id, status, details_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    store_id,
                    actor,
                    action,
                    entity_type,
                    entity_id,
                    status,
                    json.dumps(details or {}),
                    now_ts,
                ),
            )


def list_audit_logs(
    limit: int = 50,
    store_id: str = DEFAULT_STORE_ID,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Lists newest-first audit log entries for a store."""
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, store_id, actor, action, entity_type, entity_id, status, details_json, created_at
            FROM audit_logs
            WHERE store_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (store_id, max(1, int(limit))),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            raw_details = d.pop("details_json", None)
            d["details"] = json.loads(raw_details) if raw_details else {}
            out.append(d)
        return out


def list_products(
    store_id: str = DEFAULT_STORE_ID,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Lists all catalog products for a store ordered by sku_id ASC."""
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT store_id, sku_id, product_name, brand, category, size_unit,
                   normalized_name, created_at, updated_at
            FROM products
            WHERE store_id = ?
            ORDER BY sku_id ASC
            """,
            (store_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def list_product_aliases(
    sku_id: Optional[str] = None,
    store_id: str = DEFAULT_STORE_ID,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Lists product aliases for a store (optionally filtered by sku_id)."""
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        conn.row_factory = sqlite3.Row
        if sku_id:
            rows = conn.execute(
                """
                SELECT id, store_id, sku_id, alias, normalized_alias
                FROM product_aliases
                WHERE store_id = ? AND sku_id = ?
                ORDER BY id ASC
                """,
                (store_id, sku_id),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, store_id, sku_id, alias, normalized_alias
                FROM product_aliases
                WHERE store_id = ?
                ORDER BY sku_id ASC, id ASC
                """,
                (store_id,),
            ).fetchall()
        return [dict(r) for r in rows]


def add_product_alias(
    sku_id: str,
    alias: str,
    store_id: str = DEFAULT_STORE_ID,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Registers a normalized product alias for a SKU."""
    cleaned_sku = str(sku_id or "").strip()
    cleaned_alias = str(alias or "").strip()
    norm_alias = normalize_entity_text(cleaned_alias)
    if not cleaned_sku or not norm_alias:
        raise ValueError("sku_id and alias must be non-empty.")
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        with conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO product_aliases (store_id, sku_id, alias, normalized_alias)
                VALUES (?, ?, ?, ?)
                """,
                (store_id, cleaned_sku, cleaned_alias, norm_alias),
            )
    return {"store_id": store_id, "sku_id": cleaned_sku, "alias": cleaned_alias, "normalized_alias": norm_alias}


def list_stock_movements(
    sku_id: Optional[str] = None,
    limit: int = 50,
    store_id: str = DEFAULT_STORE_ID,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Lists newest-first stock movement ledger entries for a store."""
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        conn.row_factory = sqlite3.Row
        if sku_id:
            rows = conn.execute(
                """
                SELECT id, store_id, sku_id, movement_type, qty_delta,
                       before_stock, after_stock, reference_id, notes, created_at
                FROM stock_movements
                WHERE store_id = ? AND sku_id = ?
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (store_id, sku_id, max(1, int(limit))),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, store_id, sku_id, movement_type, qty_delta,
                       before_stock, after_stock, reference_id, notes, created_at
                FROM stock_movements
                WHERE store_id = ?
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (store_id, max(1, int(limit))),
            ).fetchall()
        return [dict(r) for r in rows]


def list_suppliers(
    store_id: str = DEFAULT_STORE_ID,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Lists all suppliers for a store."""
    resolved_path = _resolve_db_path(db_path)
    ensure_suppliers_seeded("data/sample_suppliers.json", resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT supplier_id, supplier_name, delivery_days, lead_time_days, store_id
            FROM suppliers
            WHERE store_id = ?
            ORDER BY supplier_id ASC
            """,
            (store_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def list_business_preferences(
    store_id: str = DEFAULT_STORE_ID,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Lists saved store business preferences."""
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT pref_key, pref_value, category, updated_at, store_id
            FROM business_preferences
            WHERE store_id = ?
            ORDER BY category ASC, pref_key ASC
            """,
            (store_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def upsert_business_preference(
    pref_key: str,
    pref_value: str,
    *,
    category: str = "general",
    store_id: str = DEFAULT_STORE_ID,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Saves or updates a store business preference."""
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    key_clean = str(pref_key or "").strip().lower()[:80]
    val_clean = str(pref_value or "").strip()[:300]
    cat_clean = str(category or "general").strip().lower()[:40]
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        conn.execute(
            """
            INSERT INTO business_preferences (store_id, category, pref_key, pref_value, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(store_id, pref_key) DO UPDATE SET
                category = excluded.category,
                pref_value = excluded.pref_value,
                updated_at = excluded.updated_at
            """,
            (store_id, cat_clean, key_clean, val_clean, now_iso),
        )
        conn.commit()
    return {
        "store_id": store_id,
        "category": cat_clean,
        "pref_key": key_clean,
        "pref_value": val_clean,
        "updated_at": now_iso,
    }


def delete_business_preference(
    pref_key: str,
    *,
    store_id: str = DEFAULT_STORE_ID,
    db_path: Optional[str] = None,
) -> bool:
    """Deletes a store business preference by key."""
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    key_clean = str(pref_key or "").strip().lower()
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        cur = conn.execute(
            "DELETE FROM business_preferences WHERE store_id = ? AND pref_key = ?",
            (store_id, key_clean),
        )
        conn.commit()
        return cur.rowcount > 0


def get_copilot_session(
    thread_id: str,
    *,
    store_id: str = DEFAULT_STORE_ID,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Loads persisted copilot session_context for a thread."""
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        row = conn.execute(
            "SELECT session_context_json FROM copilot_sessions WHERE store_id = ? AND thread_id = ?",
            (store_id, str(thread_id or "web_dashboard_session")),
        ).fetchone()
    if not row or not row[0]:
        return {}
    try:
        parsed = json.loads(row[0])
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def upsert_copilot_session(
    thread_id: str,
    session_context: Dict[str, Any],
    *,
    store_id: str = DEFAULT_STORE_ID,
    db_path: Optional[str] = None,
) -> None:
    """Persists copilot session_context to SQLite across server restarts."""
    if not isinstance(session_context, dict) or not session_context:
        return
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    payload = json.dumps(session_context, default=str)
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        conn.execute(
            """
            INSERT INTO copilot_sessions (store_id, thread_id, session_context_json, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(store_id, thread_id) DO UPDATE SET
                session_context_json = excluded.session_context_json,
                updated_at = excluded.updated_at
            """,
            (store_id, str(thread_id or "web_dashboard_session"), payload, now_iso),
        )
        conn.commit()


def record_daily_sale(
    sku_id: str,
    units_sold: int,
    *,
    sale_date: Optional[str] = None,
    store_id: str = DEFAULT_STORE_ID,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Upserts a daily POS sale into sales_records."""
    resolved_path = _resolve_db_path(db_path)
    init_db(resolved_path)
    day_str = str(sale_date or datetime.now().strftime("%Y-%m-%d")).strip()[:10]
    qty = max(1, int(units_sold))
    sku = str(sku_id or "").strip()
    with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
        conn.execute(
            """
            INSERT INTO sales_records (date, sku_id, units_sold, store_id)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(date, sku_id) DO UPDATE SET
                units_sold = sales_records.units_sold + excluded.units_sold
            """,
            (day_str, sku, qty, store_id),
        )
        conn.commit()
        row = conn.execute(
            "SELECT date, sku_id, units_sold FROM sales_records WHERE date = ? AND sku_id = ?",
            (day_str, sku),
        ).fetchone()
    return {"date": row[0], "sku_id": row[1], "units_sold": int(row[2])} if row else {"date": day_str, "sku_id": sku, "units_sold": qty}
