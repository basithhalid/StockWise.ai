"""
src/backend/whatsapp_parser.py
Deterministic WhatsApp supplier update parser with Human-in-the-Loop preview and SQLite application.
"""

import re
import sqlite3
from difflib import SequenceMatcher
from typing import List, Dict, Any, Optional, Tuple

from src.backend.db import DB_PATH, init_db
from src.agent.guardrails import sanitize_merchant_input

_SKU_STOP_WORDS = {
    "full", "cream", "super", "gold", "care", "special", "mixed", "fruit",
    "400g", "1kg", "5kg", "500g", "300g", "100g", "200g", "100s",
}
_OUT_OF_STOCK_PHRASES = ("out of stock", "no stock", "finished", "unavailable")
_IN_STOCK_PHRASES = ("back in stock", "in stock", "available")


def _identify_supplier(
    lower_text: str, suppliers: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Selects the supplier that best matches tokens or ID in the WhatsApp message."""
    best_sup = (
        suppliers[0]
        if suppliers
        else {"supplier_id": "SUP-01", "supplier_name": "Kumara Wholesale Distributors"}
    )
    best_score = 0.0
    for sup in suppliers:
        sname_tokens = [w for w in re.split(r"\W+", sup["supplier_name"].lower()) if len(w) >= 4]
        score = sum(1.0 for tok in sname_tokens if tok in lower_text)
        if sup["supplier_id"].lower() in lower_text:
            score += 2.0
        if score > best_score:
            best_score = score
            best_sup = sup
    return best_sup


def _build_sku_catalog(inventory_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extracts searchable product name tokens for each SKU in inventory."""
    catalog = []
    for rec in inventory_records:
        pname = str(rec.get("product_name", ""))
        tokens = [
            t for t in re.split(r"\W+", pname.lower())
            if len(t) >= 3 and t not in _SKU_STOP_WORDS
        ]
        catalog.append({
            "sku_id": str(rec["sku_id"]),
            "product_name": pname,
            "tokens": tokens,
        })
    return catalog


def _match_sku_in_clause(
    cl_low: str, sku_catalog: List[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    """Finds the best-matching SKU for a single clause via substring or fuzzy token match."""
    cl_words = [w for w in re.split(r"\W+", cl_low) if len(w) >= 3]
    matched_sku = None
    best_match_hits = 0

    for sku_info in sku_catalog:
        hits = 0
        for pt in sku_info["tokens"]:
            if pt in cl_low or any(SequenceMatcher(None, pt, cw).ratio() >= 0.80 for cw in cl_words):
                hits += 1
        if hits > best_match_hits:
            best_match_hits = hits
            matched_sku = sku_info

    return matched_sku


def _parse_clause_status_and_price(
    cl_low: str, old_price: float, old_in_stock: bool
) -> Tuple[bool, float]:
    """Determines updated availability and unit price from a single message clause."""
    if any(phrase in cl_low for phrase in _OUT_OF_STOCK_PHRASES):
        new_in_stock = False
    elif any(phrase in cl_low for phrase in _IN_STOCK_PHRASES):
        new_in_stock = True
    else:
        new_in_stock = True if re.search(r"\b\d+(?:\.\d+)?\b", cl_low) else old_in_stock

    price_match = re.search(r"(?:rs\.?|lkr)?\s*(\d+(?:\.\d+)?)\b", cl_low)
    new_price = float(price_match.group(1)) if price_match else old_price
    return new_in_stock, new_price


def parse_whatsapp_supplier_update(
    raw_text: str,
    inventory_records: List[Dict[str, Any]],
    db_path: str = DB_PATH,
) -> Dict[str, Any]:
    """
    Parses a messy WhatsApp supplier price/stock message into structured HITL update proposals.
    """
    is_safe, cleaned_text = sanitize_merchant_input(raw_text)
    if not is_safe:
        return {"guardrail_blocked": True, "error": cleaned_text, "proposed_updates": []}

    init_db(db_path)
    conn = sqlite3.connect(db_path)
    try:
        conn.row_factory = sqlite3.Row
        suppliers = [
            dict(r)
            for r in conn.execute("SELECT supplier_id, supplier_name FROM suppliers").fetchall()
        ]
        existing_items = [
            dict(r)
            for r in conn.execute(
                "SELECT supplier_id, sku_id, unit_price_lkr, in_stock FROM supplier_items"
            ).fetchall()
        ]
    finally:
        conn.close()

    best_sup = _identify_supplier(cleaned_text.lower(), suppliers)
    sup_id = best_sup["supplier_id"]
    existing_map = {
        row["sku_id"]: row for row in existing_items if row["supplier_id"] == sup_id
    }
    sku_catalog = _build_sku_catalog(inventory_records)

    clauses = re.split(r"[,;\n]+", cleaned_text)
    proposed = []
    seen_skus = set()

    for clause in clauses:
        cl_low = clause.lower().strip()
        if not cl_low:
            continue
        if ":" in cl_low:
            cl_low = cl_low.split(":", 1)[1].strip()

        matched_sku = _match_sku_in_clause(cl_low, sku_catalog)
        if not matched_sku or matched_sku["sku_id"] in seen_skus:
            continue

        sku_id = matched_sku["sku_id"]
        seen_skus.add(sku_id)
        old_row = existing_map.get(sku_id, {"unit_price_lkr": 0.0, "in_stock": 1})
        old_price = float(old_row["unit_price_lkr"])
        old_in_stock = bool(old_row["in_stock"])

        new_in_stock, new_price = _parse_clause_status_and_price(
            cl_low, old_price, old_in_stock
        )

        proposed.append({
            "supplier_id": sup_id,
            "supplier_name": best_sup["supplier_name"],
            "sku_id": sku_id,
            "product_name": matched_sku["product_name"],
            "old_price": old_price,
            "new_price": new_price,
            "old_in_stock": old_in_stock,
            "new_in_stock": new_in_stock,
        })

    return {
        "guardrail_blocked": False,
        "supplier_id": sup_id,
        "supplier_name": best_sup["supplier_name"],
        "proposed_updates": proposed,
    }


def apply_supplier_updates(updates: List[Dict[str, Any]], db_path: str = DB_PATH) -> int:
    """Persists merchant-approved supplier price and stock availability updates to SQLite."""
    if not updates:
        return 0

    init_db(db_path)
    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.cursor()
        count = 0
        for u in updates:
            cursor.execute(
                """
                UPDATE supplier_items
                SET unit_price_lkr = ?, in_stock = ?
                WHERE supplier_id = ? AND sku_id = ?
                """,
                (
                    float(u["new_price"]),
                    1 if u["new_in_stock"] else 0,
                    str(u["supplier_id"]),
                    str(u["sku_id"]),
                ),
            )
            count += cursor.rowcount
        conn.commit()
        return count
    finally:
        conn.close()
