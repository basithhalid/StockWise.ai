"""
src/domain/supplier_service.py
Store-scoped supplier discovery, brand-based supplier resolution, availability checks, and price comparison.
"""

from __future__ import annotations

import contextlib
import sqlite3
from typing import Any, Dict, List, Optional

from src.backend import db as db_mod
from src.backend.rag import SupplierRAG
from src.domain.entity_resolution import EntityResolutionService
from src.domain.types import BusinessResult, BusinessStatus


class SupplierService:
    """Store-scoped supplier domain service."""

    def __init__(self, store_id: str = db_mod.DEFAULT_STORE_ID, db_path: Optional[str] = None) -> None:
        self.store_id = store_id
        self.db_path = db_path
        self.resolver = EntityResolutionService(store_id=store_id, db_path=db_path)

    def resolve_supplier(self, query: str) -> BusinessResult:
        """Resolves a supplier query via EntityResolutionService."""
        return self.resolver.resolve_supplier(query)

    def search_suppliers(self, query: str = "") -> BusinessResult:
        """Searches suppliers by ID or name."""
        suppliers = db_mod.list_suppliers(store_id=self.store_id, db_path=self.db_path)
        if not query.strip():
            return BusinessResult(
                status=BusinessStatus.FOUND if suppliers else BusinessStatus.NOT_FOUND,
                entity_type="supplier",
                data=suppliers,
                source="database",
                confidence=1.0,
            )
        matches = []
        for s in suppliers:
            sc = self.resolver.score_supplier_candidate(query, s)
            if sc >= 0.45:
                matches.append({**s, "match_score": sc})
        matches.sort(key=lambda item: (-item["match_score"], item["supplier_id"]))
        return BusinessResult(
            status=BusinessStatus.FOUND if matches else BusinessStatus.NOT_FOUND,
            entity_type="supplier",
            data=matches,
            source="database",
            confidence=matches[0]["match_score"] if matches else 0.0,
        )

    def get_supplier_products(self, supplier_query: str) -> BusinessResult:
        """Returns all catalog items carried by a resolved supplier."""
        sup_res = self.resolver.resolve_supplier(supplier_query)
        if sup_res.status != BusinessStatus.FOUND:
            return sup_res

        sup_id = sup_res.data["supplier_id"]
        resolved_path = db_mod._resolve_db_path(self.db_path)
        db_mod.init_db(resolved_path)
        with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT si.supplier_id, si.sku_id, p.product_name, p.brand, p.category,
                       si.unit_price_lkr, si.moq, si.in_stock
                FROM supplier_items si
                LEFT JOIN products p ON p.store_id = si.store_id AND p.sku_id = si.sku_id
                WHERE si.store_id = ? AND si.supplier_id = ?
                ORDER BY si.sku_id ASC
                """,
                (self.store_id, sup_id),
            ).fetchall()
        items = [dict(r) for r in rows]
        return BusinessResult(
            status=BusinessStatus.FOUND if items else BusinessStatus.NOT_LISTED,
            entity_type="supplier_catalog",
            data={"supplier": sup_res.data, "items": items},
            source="database",
            confidence=sup_res.confidence,
        )

    def resolve_brand_suppliers(self, brand_or_product_query: str) -> BusinessResult:
        """Finds suppliers carrying products that match a brand or product query."""
        cleaned = str(brand_or_product_query or "").strip()
        if not cleaned:
            return BusinessResult(
                status=BusinessStatus.VALIDATION_ERROR,
                entity_type="supplier",
                confidence=0.0,
                message="Brand or product query cannot be empty.",
            )

        products = db_mod.list_products(store_id=self.store_id, db_path=self.db_path)
        norm_q = db_mod.normalize_entity_text(cleaned)
        matched_skus = [
            p["sku_id"]
            for p in products
            if (p.get("brand") and db_mod.normalize_entity_text(p["brand"]) == norm_q)
            or self.resolver.score_product_candidate(cleaned, p) >= 0.65
        ]
        if not matched_skus:
            return BusinessResult(
                status=BusinessStatus.NOT_FOUND,
                entity_type="supplier",
                data=[],
                source="database",
                confidence=0.0,
                message=f"No products matched brand/query '{cleaned}'.",
            )
        quotes = db_mod.compare_suppliers_for_skus(matched_skus, db_path=self.db_path)
        return BusinessResult(
            status=BusinessStatus.FOUND if quotes else BusinessStatus.NOT_LISTED,
            entity_type="supplier_quotes",
            data=quotes,
            source="database",
            confidence=1.0,
        )

    def check_availability(self, product_query: str, supplier_query: Optional[str] = None) -> BusinessResult:
        """Checks stock availability at suppliers, distinguishing NOT_LISTED from OUT_OF_STOCK."""
        prod_res = self.resolver.resolve_product(product_query)
        if prod_res.status != BusinessStatus.FOUND:
            return prod_res
        sku_id = prod_res.data["sku_id"]

        quotes = db_mod.compare_suppliers_for_skus([sku_id], db_path=self.db_path)
        if supplier_query:
            sup_res = self.resolver.resolve_supplier(supplier_query)
            if sup_res.status != BusinessStatus.FOUND:
                return sup_res
            sup_id = sup_res.data["supplier_id"]
            quotes = [q for q in quotes if q["supplier_id"] == sup_id]

        if not quotes:
            return BusinessResult(
                status=BusinessStatus.NOT_LISTED,
                entity_type="supplier_availability",
                data=[],
                source="database",
                confidence=1.0,
                message=f"SKU '{sku_id}' is not listed by the requested supplier(s).",
            )

        in_stock_quotes = [q for q in quotes if bool(q.get("in_stock"))]
        if not in_stock_quotes:
            return BusinessResult(
                status=BusinessStatus.OUT_OF_STOCK,
                entity_type="supplier_availability",
                data=quotes,
                source="database",
                confidence=1.0,
                message=f"All matching supplier listings for '{sku_id}' are currently out of stock.",
            )

        return BusinessResult(
            status=BusinessStatus.FOUND,
            entity_type="supplier_availability",
            data=quotes,
            source="database",
            confidence=1.0,
        )

    def compare_prices(self, sku_ids: List[str], policy_query: Optional[str] = None) -> BusinessResult:
        """Compares supplier quotes for SKUs and optionally retrieves ChromaDB policy terms."""
        if not sku_ids:
            return BusinessResult(
                status=BusinessStatus.VALIDATION_ERROR,
                entity_type="supplier_quotes",
                data=[],
                confidence=0.0,
                message="At least one sku_id is required.",
            )
        quotes = db_mod.compare_suppliers_for_skus(sku_ids, db_path=self.db_path)
        policy_terms: List[Dict[str, Any]] = []
        if policy_query:
            policy_terms = SupplierRAG().query_terms(policy_query, top_k=2)

        return BusinessResult(
            status=BusinessStatus.FOUND if quotes else BusinessStatus.NOT_LISTED,
            entity_type="supplier_quotes",
            data={"quotes": quotes, "policy_terms": policy_terms},
            source="database",
            confidence=1.0,
        )
