"""
src/domain/entity_resolution.py
Centralized deterministic entity-resolution service for products, brands, categories,
sizes, aliases, SKUs, and suppliers — with zero hardcoded brand or supplier names.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

from src.backend import db as db_mod
from src.domain.types import BusinessResult, BusinessStatus

_GENERIC_SUPPLIER_TOKENS = {
    "wholesale", "distributors", "distributor", "commercial", "traders",
    "trader", "colombo", "ltd", "pvt", "inc", "supplies", "supply", "co",
}

_PRODUCT_FILLER_TOKENS = {
    "full", "cream", "super", "gold", "care", "special", "mixed", "fruit",
    "units", "unit", "pack", "packs", "pcs", "item", "product",
}

_SIZE_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(kg|g|ml|l|ltr|pcs|packs?|units?|s)\b", re.IGNORECASE)


def _extract_size_unit(text: str) -> Optional[str]:
    matches = _SIZE_RE.findall(str(text or ""))
    if not matches:
        return None
    num, unit = matches[-1]
    return f"{num}{unit.lower()}"


def _tokenize(text: str, drop_fillers: bool = False) -> List[str]:
    norm = db_mod.normalize_entity_text(text)
    tokens = [t for t in norm.split() if len(t) >= 2]
    if drop_fillers:
        filtered = [t for t in tokens if t not in _PRODUCT_FILLER_TOKENS]
        return filtered or tokens
    return tokens


class EntityResolutionService:
    """
    Deterministic backend entity resolver backed by SQLite catalog, aliases, inventory, and suppliers.
    """

    def __init__(self, store_id: str = db_mod.DEFAULT_STORE_ID, db_path: Optional[str] = None) -> None:
        self.store_id = store_id
        self.db_path = db_path

    def _load_product_catalog(self) -> List[Dict[str, Any]]:
        """Loads unified product + inventory + alias records for self.store_id."""
        inv_rows = {
            r["sku_id"]: r
            for r in db_mod.list_inventory_items(db_path=self.db_path)
            if (r.get("store_id") or db_mod.DEFAULT_STORE_ID) == self.store_id
        }
        # Note: list_inventory_items returns rows without store_id column unless selected;
        # products table is always store_id-scoped and backfilled from inventory_items.
        products = db_mod.list_products(store_id=self.store_id, db_path=self.db_path)
        aliases_by_sku: Dict[str, List[str]] = {}
        for a in db_mod.list_product_aliases(store_id=self.store_id, db_path=self.db_path):
            aliases_by_sku.setdefault(a["sku_id"], []).append(a["alias"])

        catalog: List[Dict[str, Any]] = []
        seen_skus = set()
        for p in products:
            sku = str(p["sku_id"])
            seen_skus.add(sku)
            inv = inv_rows.get(sku)
            catalog.append({
                "sku_id": sku,
                "product_name": p["product_name"],
                "brand": p.get("brand"),
                "category": p.get("category") or (inv.get("category") if inv else None),
                "size_unit": p.get("size_unit"),
                "normalized_name": p.get("normalized_name") or db_mod.normalize_entity_text(p["product_name"]),
                "aliases": aliases_by_sku.get(sku, []),
                "updated_at": (inv.get("updated_at") if inv else None) or p.get("updated_at"),
                "has_inventory_record": inv is not None,
            })

        # Fallback if any inventory row wasn't in products yet
        for sku, inv in inv_rows.items():
            if sku in seen_skus:
                continue
            brand, size_unit = db_mod.parse_product_metadata(inv["product_name"])
            catalog.append({
                "sku_id": sku,
                "product_name": inv["product_name"],
                "brand": brand,
                "category": inv.get("category"),
                "size_unit": size_unit,
                "normalized_name": db_mod.normalize_entity_text(inv["product_name"]),
                "aliases": aliases_by_sku.get(sku, []),
                "updated_at": inv.get("updated_at"),
                "has_inventory_record": True,
            })
        return catalog

    @staticmethod
    def score_product_candidate(query: str, candidate: Dict[str, Any]) -> float:
        """Computes a deterministic [0.0, 1.0] match score for a single product candidate."""
        raw_q = str(query or "").strip()
        norm_q = db_mod.normalize_entity_text(raw_q)
        if not norm_q:
            return 0.0

        sku = str(candidate.get("sku_id") or "")
        sku_norm = db_mod.normalize_entity_text(sku)
        name_norm = candidate.get("normalized_name") or db_mod.normalize_entity_text(candidate.get("product_name", ""))
        aliases = [db_mod.normalize_entity_text(a) for a in (candidate.get("aliases") or [])]

        # 1. Exact SKU or exact name / alias
        if sku and (raw_q.lower() == sku.lower() or re.search(rf"\b{re.escape(sku.lower())}\b", raw_q.lower())):
            return 1.0
        if norm_q == sku_norm or norm_q == name_norm or norm_q in aliases:
            return 1.0

        # 2. Substring match on normalized name or alias
        if len(norm_q) >= 3 and (norm_q in name_norm or any(norm_q in a for a in aliases if a)):
            coverage = len(norm_q) / max(len(name_norm), 1)
            return round(min(0.96, 0.80 + 0.16 * coverage), 4)

        # 3. Token, brand, category, size-unit, and fuzzy token matching
        q_tokens = _tokenize(raw_q, drop_fillers=True)
        if not q_tokens:
            q_tokens = _tokenize(raw_q, drop_fillers=False)
        cand_tokens = _tokenize(candidate.get("product_name", ""), drop_fillers=True)
        for a in candidate.get("aliases") or []:
            cand_tokens.extend(_tokenize(a, drop_fillers=True))
        cand_tokens = list(dict.fromkeys(cand_tokens))

        brand_norm = db_mod.normalize_entity_text(candidate.get("brand") or "")
        cat_norm = db_mod.normalize_entity_text(candidate.get("category") or "")
        cand_size = (candidate.get("size_unit") or _extract_size_unit(candidate.get("product_name", "")) or "").lower()
        q_size = _extract_size_unit(raw_q)

        matched_q = 0.0
        for qt in q_tokens:
            if qt in cand_tokens or (brand_norm and qt == brand_norm) or (cat_norm and qt == cat_norm):
                matched_q += 1.0
            elif len(qt) >= 4:
                best_ratio = max((SequenceMatcher(None, qt, ct).ratio() for ct in cand_tokens if len(ct) >= 4), default=0.0)
                if best_ratio >= 0.78:
                    matched_q += best_ratio * 0.9

        matched_cand = 0.0
        for ct in cand_tokens:
            if ct in q_tokens:
                matched_cand += 1.0
            elif len(ct) >= 4:
                best_ratio = max((SequenceMatcher(None, ct, qt).ratio() for qt in q_tokens if len(qt) >= 4), default=0.0)
                if best_ratio >= 0.78:
                    matched_cand += best_ratio * 0.9

        token_recall = matched_q / max(len(q_tokens), 1)
        cand_recall = matched_cand / max(len(cand_tokens), 1)
        effective_recall = max(token_recall, cand_recall) if len(q_tokens) > len(cand_tokens) else token_recall
        seq_ratio = SequenceMatcher(None, norm_q, name_norm).ratio()

        score = max(effective_recall * 0.88, seq_ratio * 0.82)

        q_non_size = [qt for qt in q_tokens if not _SIZE_RE.fullmatch(qt)]
        non_size_matched = sum(
            1 for qt in q_non_size
            if qt in cand_tokens
            or (brand_norm and qt == brand_norm)
            or (cat_norm and qt == cat_norm)
            or (len(qt) >= 4 and max((SequenceMatcher(None, qt, ct).ratio() for ct in cand_tokens if len(ct) >= 4), default=0.0) >= 0.78)
        )

        # Brand / category / size boosts & size mismatch penalty
        if brand_norm and brand_norm in q_tokens:
            score = min(0.95, score + 0.08)
        if cat_norm and cat_norm in q_tokens:
            score = min(0.92, score + 0.05)
        if q_size and cand_size:
            if q_size == cand_size:
                if non_size_matched > 0 or not q_non_size:
                    score = min(0.98, score + 0.12)
            else:
                score = max(0.0, score - 0.18)
        if q_non_size and non_size_matched == 0:
            score = min(score, 0.35)

        return round(score, 4)

    def resolve_product(
        self,
        query: str,
        records: Optional[List[Dict[str, Any]]] = None,
        min_confidence: float = 0.55,
    ) -> BusinessResult:
        """
        Resolves a product query by SKU, name, brand, category, size, alias, or fuzzy match.
        Returns FOUND, AMBIGUOUS (with candidates), NOT_FOUND, or VALIDATION_ERROR.
        """
        raw_q = str(query or "").strip()
        if not raw_q:
            return BusinessResult(
                status=BusinessStatus.VALIDATION_ERROR,
                entity_type="product",
                data=None,
                source="database",
                confidence=0.0,
                message="Product query cannot be empty.",
            )

        if records is not None:
            catalog = []
            for rec in records:
                pname = str(rec.get("product_name") or "")
                brand, size_unit = db_mod.parse_product_metadata(pname)
                catalog.append({
                    "sku_id": str(rec.get("sku_id") or ""),
                    "product_name": pname,
                    "brand": rec.get("brand") or brand,
                    "category": rec.get("category"),
                    "size_unit": rec.get("size_unit") or size_unit,
                    "normalized_name": db_mod.normalize_entity_text(pname),
                    "aliases": rec.get("aliases") or [],
                    "updated_at": rec.get("updated_at"),
                })
        else:
            catalog = self._load_product_catalog()

        scored: List[Tuple[float, Dict[str, Any]]] = []
        for item in catalog:
            sc = self.score_product_candidate(raw_q, item)
            if sc >= min_confidence:
                scored.append((sc, item))

        if not scored:
            return BusinessResult(
                status=BusinessStatus.NOT_FOUND,
                entity_type="product",
                data=None,
                source="database",
                confidence=0.0,
                message=f"No product matched '{raw_q}'.",
            )

        scored.sort(key=lambda pair: (-pair[0], pair[1]["sku_id"]))
        top_score, top_item = scored[0]

        # Detect ambiguity when multiple distinct products score closely below exact match
        if top_score < 0.99 and len(scored) > 1:
            close = [
                {**item, "score": sc}
                for sc, item in scored[:5]
                if (top_score - sc) <= 0.08
            ]
            if len(close) > 1:
                return BusinessResult(
                    status=BusinessStatus.AMBIGUOUS,
                    entity_type="product",
                    data=None,
                    source="database",
                    confidence=top_score,
                    candidates=close,
                    message=f"Multiple products matched '{raw_q}'. Please clarify which SKU you mean.",
                )

        return BusinessResult(
            status=BusinessStatus.FOUND,
            entity_type="product",
            data=top_item,
            source="database",
            last_updated=top_item.get("updated_at"),
            confidence=min(1.0, top_score),
        )

    @staticmethod
    def score_supplier_candidate(query: str, supplier: Dict[str, Any]) -> float:
        """Computes a deterministic [0.0, 1.0] match score for a supplier record."""
        raw_q = str(query or "").strip()
        norm_q = db_mod.normalize_entity_text(raw_q)
        if not norm_q:
            return 0.0

        sup_id = str(supplier.get("supplier_id") or "")
        sup_name = str(supplier.get("supplier_name") or "")
        sup_norm = db_mod.normalize_entity_text(sup_name)

        if sup_id and (raw_q.lower() == sup_id.lower() or re.search(rf"\b{re.escape(sup_id.lower())}\b", raw_q.lower())):
            return 1.0
        if norm_q == sup_norm:
            return 0.99
        if len(norm_q) >= 3 and norm_q in sup_norm:
            return round(min(0.95, 0.78 + 0.17 * (len(norm_q) / max(len(sup_norm), 1))), 4)

        q_words = [w for w in norm_q.split() if len(w) >= 3]
        raw_sup_words = [w for w in sup_norm.split() if len(w) >= 3]
        specific_words = [w for w in raw_sup_words if w not in _GENERIC_SUPPLIER_TOKENS] or raw_sup_words

        hits = 0.0
        for sw in specific_words:
            if sw in q_words:
                hits += 1.0
            elif len(sw) >= 4 and any(SequenceMatcher(None, sw, qw).ratio() >= 0.78 for qw in q_words if len(qw) >= 4):
                hits += 0.85

        for gw in raw_sup_words:
            if gw in _GENERIC_SUPPLIER_TOKENS and gw in q_words:
                hits += 0.2

        if hits == 0.0:
            return 0.0
        recall = hits / max(len(specific_words), 1)
        return round(min(0.94, recall * 0.90), 4)

    def resolve_supplier(
        self,
        query: str,
        suppliers: Optional[List[Dict[str, Any]]] = None,
        min_confidence: float = 0.50,
    ) -> BusinessResult:
        """Resolves a supplier by ID, full/partial name, or fuzzy token match."""
        raw_q = str(query or "").strip()
        if not raw_q:
            return BusinessResult(
                status=BusinessStatus.VALIDATION_ERROR,
                entity_type="supplier",
                data=None,
                source="database",
                confidence=0.0,
                message="Supplier query cannot be empty.",
            )

        sup_list = suppliers if suppliers is not None else db_mod.list_suppliers(store_id=self.store_id, db_path=self.db_path)
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for sup in sup_list:
            sc = self.score_supplier_candidate(raw_q, sup)
            if sc >= min_confidence:
                scored.append((sc, sup))

        if not scored:
            return BusinessResult(
                status=BusinessStatus.NOT_FOUND,
                entity_type="supplier",
                data=None,
                source="database",
                confidence=0.0,
                message=f"No supplier matched '{raw_q}'.",
            )

        scored.sort(key=lambda pair: (-pair[0], pair[1]["supplier_id"]))
        top_score, top_sup = scored[0]

        if top_score < 0.99 and len(scored) > 1:
            close = [
                {**sup, "score": sc}
                for sc, sup in scored[:5]
                if (top_score - sc) <= 0.08
            ]
            if len(close) > 1:
                return BusinessResult(
                    status=BusinessStatus.AMBIGUOUS,
                    entity_type="supplier",
                    data=None,
                    source="database",
                    confidence=top_score,
                    candidates=close,
                    message=f"Multiple suppliers matched '{raw_q}'. Please clarify.",
                )

        return BusinessResult(
            status=BusinessStatus.FOUND,
            entity_type="supplier",
            data=top_sup,
            source="database",
            confidence=min(1.0, top_score),
        )
