"""
src/domain/context_engine.py
Centralized Business Context Engine: resolves cross-entity retail relationships across
products, brands, categories, suppliers, inventory, sales, purchase orders, and stock movements.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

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
