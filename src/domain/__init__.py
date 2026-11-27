"""
src/domain/__init__.py
Shared domain layer: typed business states, entity resolution, domain services, and business context engine.
"""

from src.domain.types import BusinessStatus, BusinessResult
from src.domain.entity_resolution import EntityResolutionService
from src.domain.product_service import ProductService
from src.domain.inventory_service import InventoryService
from src.domain.supplier_service import SupplierService
from src.domain.procurement_service import ProcurementService
from src.domain.analytics_service import AnalyticsService
from src.domain.context_engine import BusinessContextEngine

__all__ = [
    "BusinessStatus",
    "BusinessResult",
    "EntityResolutionService",
    "ProductService",
    "InventoryService",
    "SupplierService",
    "ProcurementService",
    "AnalyticsService",
    "BusinessContextEngine",
]
