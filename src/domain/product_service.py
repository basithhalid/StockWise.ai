"""
src/domain/product_service.py
Product catalog management: search, resolution, registration, updates, duplicate detection, and aliases.
"""

from __future__ import annotations

import contextlib
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional

from src.backend import db as db_mod
from src.domain.entity_resolution import EntityResolutionService
from src.domain.types import BusinessResult, BusinessStatus


class ProductService:
    """Store-scoped product catalog service."""

    def __init__(self, store_id: str = db_mod.DEFAULT_STORE_ID, db_path: Optional[str] = None) -> None:
        self.store_id = store_id
        self.db_path = db_path
        self.resolver = EntityResolutionService(store_id=store_id, db_path=db_path)

    def resolve_product(self, query: str) -> BusinessResult:
        """Resolves a product query via centralized EntityResolutionService."""
        return self.resolver.resolve_product(query)

    def search_products(self, query: str = "", category: Optional[str] = None, limit: int = 20) -> BusinessResult:
        """Searches products in the store catalog by keyword and/or category."""
        resolved_path = db_mod._resolve_db_path(self.db_path)
        db_mod.init_db(resolved_path)
        products = db_mod.list_products(store_id=self.store_id, db_path=resolved_path)
        norm_q = db_mod.normalize_entity_text(query)
        cat_low = str(category or "").strip().lower()

        matches: List[Dict[str, Any]] = []
        for p in products:
            if cat_low and str(p.get("category") or "").strip().lower() != cat_low:
                continue
            if norm_q:
                score = self.resolver.score_product_candidate(query, p)
                if score < 0.45:
                    continue
                p = {**p, "match_score": score}
            matches.append(p)

        if norm_q:
            matches.sort(key=lambda item: (-float(item.get("match_score", 0.0)), item["sku_id"]))
        matches = matches[: max(1, int(limit))]

        if not matches:
            return BusinessResult(
                status=BusinessStatus.NOT_FOUND,
                entity_type="product",
                data=[],
                source="database",
                confidence=0.0,
                message=f"No products found matching '{query}'." if query else "No products registered in catalog.",
            )
        return BusinessResult(
            status=BusinessStatus.FOUND,
            entity_type="product",
            data=matches,
            source="database",
            last_updated=matches[0].get("updated_at"),
            confidence=1.0,
        )

    def detect_duplicates(self, product_name: str, sku_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Detects existing catalog entries with matching normalized name or SKU ID."""
        norm_name = db_mod.normalize_entity_text(product_name)
        products = db_mod.list_products(store_id=self.store_id, db_path=self.db_path)
        dups: List[Dict[str, Any]] = []
        for p in products:
            if sku_id and p["sku_id"].upper() == sku_id.strip().upper():
                dups.append(p)
            elif norm_name and p["normalized_name"] == norm_name:
                dups.append(p)
        return dups

    def register_product(
        self,
        *,
        sku_id: str,
        product_name: str,
        category: Optional[str] = None,
        brand: Optional[str] = None,
        size_unit: Optional[str] = None,
        aliases: Optional[List[str]] = None,
        actor: str = "merchant",
    ) -> BusinessResult:
        """Registers a new product in the store catalog while preventing duplicates."""
        cleaned_sku = str(sku_id or "").strip()
        cleaned_name = str(product_name or "").strip()
        if not cleaned_sku or not cleaned_name:
            return BusinessResult(
                status=BusinessStatus.VALIDATION_ERROR,
                entity_type="product",
                data=None,
                source="database",
                confidence=0.0,
                message="sku_id and product_name are required to register a product.",
            )

        resolved_path = db_mod._resolve_db_path(self.db_path)
        db_mod.init_db(resolved_path)

        duplicates = self.detect_duplicates(cleaned_name, sku_id=cleaned_sku)
        if duplicates:
            return BusinessResult(
                status=BusinessStatus.VALIDATION_ERROR,
                entity_type="product",
                data=None,
                source="database",
                confidence=1.0,
                candidates=duplicates,
                message=f"Duplicate product detected for '{cleaned_sku}' / '{cleaned_name}'.",
            )

        parsed_brand, parsed_size = db_mod.parse_product_metadata(cleaned_name)
        final_brand = (brand or parsed_brand or "").strip() or None
        final_size = (size_unit or parsed_size or "").strip() or None
        final_cat = (category or "").strip() or None
        norm_name = db_mod.normalize_entity_text(cleaned_name)
        now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO products (
                        store_id, sku_id, product_name, brand, category, size_unit,
                        normalized_name, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        self.store_id,
                        cleaned_sku,
                        cleaned_name,
                        final_brand,
                        final_cat,
                        final_size,
                        norm_name,
                        now_ts,
                        now_ts,
                    ),
                )
                for alias in aliases or []:
                    norm_alias = db_mod.normalize_entity_text(alias)
                    if norm_alias:
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO product_aliases (store_id, sku_id, alias, normalized_alias)
                            VALUES (?, ?, ?, ?)
                            """,
                            (self.store_id, cleaned_sku, alias.strip(), norm_alias),
                        )

        db_mod.record_audit_log(
            actor=actor,
            action="REGISTER_PRODUCT",
            entity_type="product",
            entity_id=cleaned_sku,
            status="SUCCESS",
            details={"product_name": cleaned_name, "brand": final_brand, "category": final_cat},
            store_id=self.store_id,
            db_path=resolved_path,
        )

        record = {
            "store_id": self.store_id,
            "sku_id": cleaned_sku,
            "product_name": cleaned_name,
            "brand": final_brand,
            "category": final_cat,
            "size_unit": final_size,
            "normalized_name": norm_name,
            "created_at": now_ts,
            "updated_at": now_ts,
        }
        return BusinessResult(
            status=BusinessStatus.FOUND,
            entity_type="product",
            data=record,
            source="database",
            last_updated=now_ts,
            confidence=1.0,
            message=f"Registered product {cleaned_sku} ({cleaned_name}).",
        )

    def update_product(
        self,
        sku_id: str,
        *,
        product_name: Optional[str] = None,
        brand: Optional[str] = None,
        category: Optional[str] = None,
        size_unit: Optional[str] = None,
        actor: str = "merchant",
    ) -> BusinessResult:
        """Updates metadata for an existing catalog product."""
        cleaned_sku = str(sku_id or "").strip()
        if not cleaned_sku:
            return BusinessResult(
                status=BusinessStatus.VALIDATION_ERROR,
                entity_type="product",
                confidence=0.0,
                message="sku_id is required.",
            )

        resolved_path = db_mod._resolve_db_path(self.db_path)
        db_mod.init_db(resolved_path)
        with contextlib.closing(sqlite3.connect(resolved_path)) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM products WHERE store_id = ? AND sku_id = ?",
                (self.store_id, cleaned_sku),
            ).fetchone()
            if row is None:
                return BusinessResult(
                    status=BusinessStatus.NOT_FOUND,
                    entity_type="product",
                    confidence=0.0,
                    message=f"Product '{cleaned_sku}' not found in store '{self.store_id}'.",
                )
            existing = dict(row)
            new_name = (product_name or existing["product_name"]).strip()
            new_brand = brand.strip() if brand is not None else existing["brand"]
            new_cat = category.strip() if category is not None else existing["category"]
            new_size = size_unit.strip() if size_unit is not None else existing["size_unit"]
            new_norm = db_mod.normalize_entity_text(new_name)
            now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with conn:
                conn.execute(
                    """
                    UPDATE products
                    SET product_name = ?, brand = ?, category = ?, size_unit = ?,
                        normalized_name = ?, updated_at = ?
                    WHERE store_id = ? AND sku_id = ?
                    """,
                    (new_name, new_brand, new_cat, new_size, new_norm, now_ts, self.store_id, cleaned_sku),
                )

        db_mod.record_audit_log(
            actor=actor,
            action="UPDATE_PRODUCT",
            entity_type="product",
            entity_id=cleaned_sku,
            status="SUCCESS",
            details={"product_name": new_name, "brand": new_brand, "category": new_cat},
            store_id=self.store_id,
            db_path=resolved_path,
        )
        return BusinessResult(
            status=BusinessStatus.FOUND,
            entity_type="product",
            data={
                "store_id": self.store_id,
                "sku_id": cleaned_sku,
                "product_name": new_name,
                "brand": new_brand,
                "category": new_cat,
                "size_unit": new_size,
                "updated_at": now_ts,
            },
            source="database",
            last_updated=now_ts,
            confidence=1.0,
        )

    def add_alias(self, sku_id: str, alias: str) -> BusinessResult:
        """Adds an alias for an existing product SKU."""
        resolved_path = db_mod._resolve_db_path(self.db_path)
        db_mod.init_db(resolved_path)
        products = {p["sku_id"]: p for p in db_mod.list_products(store_id=self.store_id, db_path=resolved_path)}
        if sku_id not in products:
            return BusinessResult(
                status=BusinessStatus.NOT_FOUND,
                entity_type="product",
                confidence=0.0,
                message=f"Product '{sku_id}' not found.",
            )
        try:
            saved = db_mod.add_product_alias(sku_id, alias, store_id=self.store_id, db_path=resolved_path)
        except ValueError as exc:
            return BusinessResult(
                status=BusinessStatus.VALIDATION_ERROR,
                entity_type="product",
                confidence=0.0,
                message=str(exc),
            )
        return BusinessResult(
            status=BusinessStatus.FOUND,
            entity_type="product_alias",
            data=saved,
            source="database",
            confidence=1.0,
        )
