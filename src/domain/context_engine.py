"""
src/domain/context_engine.py
Centralized Business Context Engine: resolves cross-entity retail relationships across
products, brands, categories, suppliers, inventory, sales, purchase orders, and stock movements.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.backend import db as db_mod
from src.domain.analytics_service import AnalyticsService
from src.domain.entity_resolution import EntityResolutionService
from src.domain.inventory_service import InventoryService
from src.domain.procurement_service import ProcurementService
from src.domain.product_service import ProductService
from src.domain.supplier_service import SupplierService
from src.domain.types import BusinessResult, BusinessStatus


class BusinessContextEngine:
    """Shared business context facade used by LangGraph nodes, tools, and UI endpoints."""

    def __init__(self, store_id: str = db_mod.DEFAULT_STORE_ID, db_path: Optional[str] = None) -> None:
        self.store_id = store_id
        self.db_path = db_path
        self.entities = EntityResolutionService(store_id=store_id, db_path=db_path)
        self.products = ProductService(store_id=store_id, db_path=db_path)
        self.inventory = InventoryService(store_id=store_id, db_path=db_path)
        self.suppliers = SupplierService(store_id=store_id, db_path=db_path)
        self.procurement = ProcurementService(store_id=store_id, db_path=db_path)
        self.analytics = AnalyticsService(store_id=store_id, db_path=db_path)

    def get_product_context(self, query: str, stale_after_hours: Optional[float] = None) -> BusinessResult:
        """
        Resolves a product query and gathers its unified cross-entity context:
        catalog metadata, live stock status, supplier quotes, and recent stock movements.
        """
        prod_res = self.products.resolve_product(query)
        if prod_res.status != BusinessStatus.FOUND:
            return prod_res

        product = prod_res.data
        sku_id = product["sku_id"]
        stock_res = self.inventory.get_stock(sku_id, stale_after_hours=stale_after_hours)
        avail_res = self.suppliers.check_availability(sku_id)
        movements_res = self.inventory.get_stock_movements(sku_id=sku_id, limit=5)

        context_payload: Dict[str, Any] = {
            "product": product,
            "inventory_status": stock_res.status.value,
            "inventory": stock_res.data,
            "supplier_status": avail_res.status.value,
            "supplier_quotes": avail_res.data if isinstance(avail_res.data, list) else [],
            "recent_movements": movements_res.data if isinstance(movements_res.data, list) else [],
        }
        return BusinessResult(
            status=stock_res.status if stock_res.status == BusinessStatus.STALE_DATA else BusinessStatus.FOUND,
            entity_type="product_context",
            data=context_payload,
            source="context_engine",
            last_updated=stock_res.last_updated or product.get("updated_at"),
            confidence=prod_res.confidence,
        )

    def reconcile_inventory_and_suppliers(
        self,
        inventory_records: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Cross-checks inventory items against supplier_items and flags:
        - NO_SUPPLIER_FOUND: SKU in inventory has zero supplier listings
        - NOT_IN_INVENTORY: SKU in supplier_items has no inventory record
        - POSSIBLE_SKU_MISMATCH: supplier_product_name conflicts with inventory SKU or matches a different inventory SKU
        """
        inv_list = (
            list(inventory_records)
            if inventory_records is not None
            else db_mod.list_inventory_items(db_path=self.db_path)
        )
        inv_by_sku = {str(r.get("sku_id") or "").strip(): r for r in inv_list if r.get("sku_id")}
        sup_items = db_mod.list_all_supplier_items(store_id=self.store_id, db_path=self.db_path)
        sup_skus = {str(s.get("sku_id") or "").strip() for s in sup_items if s.get("sku_id")}

        flags: List[Dict[str, Any]] = []
        counts = {"NO_SUPPLIER_FOUND": 0, "NOT_IN_INVENTORY": 0, "POSSIBLE_SKU_MISMATCH": 0}

        # 1. Inventory SKUs missing from supplier_items
        for sku_id, inv_row in sorted(inv_by_sku.items()):
            if sku_id not in sup_skus:
                counts["NO_SUPPLIER_FOUND"] += 1
                flags.append({
                    "flag": "NO_SUPPLIER_FOUND",
                    "sku_id": sku_id,
                    "product_name": inv_row.get("product_name"),
                    "message": f"{sku_id} ({inv_row.get('product_name')}) exists in inventory but has no supplier listing.",
                })

        # 2. Supplier SKUs missing from inventory + optional product_name SKU mismatch checks
        seen_extra = set()
        for s_item in sup_items:
            s_sku = str(s_item.get("sku_id") or "").strip()
            if not s_sku:
                continue
            sup_pname = str(s_item.get("supplier_product_name") or "").strip()
            sup_label = s_item.get("supplier_name") or s_item.get("supplier_id")

            if s_sku not in inv_by_sku:
                if sup_pname and inv_list:
                    match_res = self.entities.resolve_product(sup_pname, records=inv_list)
                    if match_res.status == BusinessStatus.FOUND and str(match_res.data.get("sku_id")) != s_sku:
                        counts["POSSIBLE_SKU_MISMATCH"] += 1
                        flags.append({
                            "flag": "POSSIBLE_SKU_MISMATCH",
                            "sku_id": s_sku,
                            "inventory_sku_id": match_res.data.get("sku_id"),
                            "product_name": sup_pname,
                            "supplier_id": s_item.get("supplier_id"),
                            "message": (
                                f"Supplier {sup_label} lists '{sup_pname}' as {s_sku}, "
                                f"which matches inventory {match_res.data.get('sku_id')} ({match_res.data.get('product_name')})."
                            ),
                        })
                        continue
                if s_sku not in seen_extra:
                    seen_extra.add(s_sku)
                    counts["NOT_IN_INVENTORY"] += 1
                    flags.append({
                        "flag": "NOT_IN_INVENTORY",
                        "sku_id": s_sku,
                        "product_name": sup_pname or None,
                        "supplier_id": s_item.get("supplier_id"),
                        "message": f"Supplier {sup_label} lists {s_sku}" + (f" ({sup_pname})" if sup_pname else "") + ", which is not in inventory.",
                    })
            elif sup_pname:
                inv_row = inv_by_sku[s_sku]
                score = self.entities.score_product_candidate(sup_pname, {
                    "sku_id": "",
                    "product_name": inv_row.get("product_name", ""),
                    "normalized_name": db_mod.normalize_entity_text(inv_row.get("product_name", "")),
                    "aliases": [],
                })
                if score < 0.45:
                    counts["POSSIBLE_SKU_MISMATCH"] += 1
                    flags.append({
                        "flag": "POSSIBLE_SKU_MISMATCH",
                        "sku_id": s_sku,
                        "product_name": sup_pname,
                        "inventory_product_name": inv_row.get("product_name"),
                        "supplier_id": s_item.get("supplier_id"),
                        "message": (
                            f"SKU {s_sku} is '{inv_row.get('product_name')}' in inventory, "
                            f"but supplier {sup_label} lists it as '{sup_pname}'."
                        ),
                    })

        return {
            "status": "MISMATCHES_FOUND" if flags else "CLEAN",
            "counts": counts,
            "flags": flags,
        }
