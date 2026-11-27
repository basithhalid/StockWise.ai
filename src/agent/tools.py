"""
src/agent/tools.py
LangChain tool wrappers that expose the Phase 4 deterministic engines to the Gemini agent.
"""

from typing import List, Dict, Any
import json
import pandas as pd
from langchain_core.tools import tool

from src.forecasting.analyzer import calculate_inventory_deficits
from src.backend.db import compare_suppliers_for_skus
from src.backend.rag import SupplierRAG
from src.forecasting.optimizer import optimize_purchasing_plan
from src.backend.po_generator import generate_purchase_order_document


@tool
def analyze_stock_and_deficits_tool(inventory_csv_path: str, sales_csv_path: str, horizon_days: int = 7) -> str:
    """
    Analyzes store sales velocity and calculates projected unit deficits for the next 7 days.
    """
    inv_df = pd.read_csv(inventory_csv_path)
    sales_df = pd.read_csv(sales_csv_path)
    deficits = calculate_inventory_deficits(inv_df, sales_df, horizon_days=horizon_days)
    return json.dumps(deficits, indent=2)


@tool
def compare_suppliers_tool(sku_list_json: str) -> str:
    """
    Queries wholesale catalogs in SQLite for given SKUs, identifying unit prices, MOQs, and stock availability.
    Input must be a JSON array of SKU strings, e.g., '["SKU-001", "SKU-002"]'.
    """
    sku_list = json.loads(sku_list_json)
    quotes = compare_suppliers_for_skus(sku_list)
    return json.dumps(quotes, indent=2)


@tool
def query_supplier_policy_tool(query: str) -> str:
    """
    Performs ChromaDB semantic RAG to find supplier delivery days, credit terms, and discount conditions.
    """
    rag = SupplierRAG()
    results = rag.query_terms(query, top_k=2)
    return json.dumps(results, indent=2)


@tool
def solve_budget_allocation_tool(budget_lkr: float, deficits_json: str, quotes_json: str) -> str:
    """
    Executes SciPy Knapsack Integer Linear Programming to allocate order quantities strictly within budget.
    """
    deficits = json.loads(deficits_json)
    quotes = json.loads(quotes_json)
    plan = optimize_purchasing_plan(budget_lkr, deficits, quotes)
    return json.dumps(plan, indent=2)


@tool
def create_purchase_order_tool(plan_json: str, rationale: str) -> str:
    """
    Formats the finalized purchase order into structured JSON and Markdown report.
    """
    plan = json.loads(plan_json)
    po_doc = generate_purchase_order_document(plan, rationale)
    return json.dumps(po_doc, indent=2)


ALL_AGENT_TOOLS = [
    analyze_stock_and_deficits_tool,
    compare_suppliers_tool,
    query_supplier_policy_tool,
    solve_budget_allocation_tool,
    create_purchase_order_tool,
]


# ---------------------------------------------------------------------------
# Milestone 2: Typed Business-Context Read & Write Tools (store_id-isolated)
# ---------------------------------------------------------------------------


@tool
def lookup_inventory_tool(query: str, store_id: str = "default_store") -> str:
    """
    Resolves a product by SKU, name, brand, size, or alias and returns its live inventory status,
    supplier availability, and recent stock movements as a typed BusinessResult JSON.
    """
    from src.domain.context_engine import BusinessContextEngine

    engine = BusinessContextEngine(store_id=store_id)
    res = engine.get_product_context(query)
    return json.dumps(res.model_dump(), indent=2, default=str)


@tool
def search_products_tool(query: str = "", category: str = "", store_id: str = "default_store") -> str:
    """
    Searches the store product catalog by keyword and/or category, returning typed BusinessResult JSON.
    """
    from src.domain.product_service import ProductService

    svc = ProductService(store_id=store_id)
    res = svc.search_products(query=query, category=category or None)
    return json.dumps(res.model_dump(), indent=2, default=str)


@tool
def lookup_supplier_tool(query: str, product_query: str = "", store_id: str = "default_store") -> str:
    """
    Resolves supplier availability, brand-based supplier quotes, or supplier catalog items.
    """
    from src.domain.supplier_service import SupplierService

    svc = SupplierService(store_id=store_id)
    if product_query:
        res = svc.check_availability(product_query, supplier_query=query or None)
    elif query:
        sup_res = svc.get_supplier_products(query)
        res = sup_res if sup_res.status.value == "FOUND" else svc.resolve_brand_suppliers(query)
    else:
        res = svc.search_suppliers("")
    return json.dumps(res.model_dump(), indent=2, default=str)


@tool
def get_analytics_tool(metric_type: str = "trends", horizon_days: int = 7, store_id: str = "default_store") -> str:
    """
    Retrieves store analytics: 'trends', 'profit', 'abc', 'expiry', or 'procurement'.
    """
    from src.domain.analytics_service import AnalyticsService

    svc = AnalyticsService(store_id=store_id)
    mt = (metric_type or "trends").strip().lower()
    if mt == "profit":
        res = svc.get_profit_analysis()
    elif mt == "abc":
        res = svc.get_abc_classification()
    elif mt == "expiry":
        res = svc.get_expiry_analysis()
    elif mt == "procurement":
        res = svc.get_procurement_performance()
    else:
        res = svc.get_sales_trends(horizon_days=horizon_days)
    return json.dumps(res.model_dump(), indent=2, default=str)


@tool
def get_procurement_status_tool(po_id: str = "", store_id: str = "default_store") -> str:
    """
    Retrieves purchase order approval and receipt status from SQLite.
    """
    from src.domain.procurement_service import ProcurementService

    svc = ProcurementService(store_id=store_id)
    res = svc.track_approvals(po_id=po_id or None)
    return json.dumps(res.model_dump(), indent=2, default=str)


@tool
def register_product_tool(
    sku_id: str,
    product_name: str,
    category: str = "",
    brand: str = "",
    size_unit: str = "",
    store_id: str = "default_store",
) -> str:
    """
    Registers a new product in the store catalog with duplicate prevention and audit logging.
    Write operation: must only execute after explicit human confirmation.
    """
    from src.domain.product_service import ProductService

    svc = ProductService(store_id=store_id)
    res = svc.register_product(
        sku_id=sku_id,
        product_name=product_name,
        category=category or None,
        brand=brand or None,
        size_unit=size_unit or None,
        actor="copilot_hitl",
    )
    return json.dumps(res.model_dump(), indent=2, default=str)


@tool
def update_stock_tool(
    sku_id: str,
    new_stock: int,
    notes: str = "Copilot confirmed stock update",
    store_id: str = "default_store",
) -> str:
    """
    Atomically updates current stock for a SKU and records stock_movements + audit_logs.
    Write operation: must only execute after explicit human confirmation.
    """
    from src.domain.inventory_service import InventoryService

    svc = InventoryService(store_id=store_id)
    res = svc.update_stock(
        sku_id=sku_id,
        new_stock=new_stock,
        notes=notes,
        actor="copilot_hitl",
    )
    return json.dumps(res.model_dump(), indent=2, default=str)


@tool
def add_inventory_item_tool(
    product_name: str,
    current_stock: int = 0,
    min_safety_stock: int = 10,
    unit_cost_lkr: float = 0.0,
    selling_price_lkr: float = 0.0,
    category: str = "Groceries",
    sku_id: str = "",
    expiry_date: str = "",
    store_id: str = "default_store",
) -> str:
    """
    Adds a new item to both the product catalog and live inventory_items table.
    Write operation: must only execute after explicit human confirmation.
    """
    from src.domain.inventory_service import InventoryService

    svc = InventoryService(store_id=store_id)
    res = svc.add_inventory_item(
        product_name=product_name,
        sku_id=sku_id or None,
        category=category or "Groceries",
        current_stock=current_stock,
        min_safety_stock=min_safety_stock,
        unit_cost_lkr=unit_cost_lkr,
        selling_price_lkr=selling_price_lkr,
        expiry_date=expiry_date or None,
        actor="copilot_hitl",
    )
    return json.dumps(res.model_dump(), indent=2, default=str)


COPILOT_READ_TOOLS = [
    lookup_inventory_tool,
    search_products_tool,
    lookup_supplier_tool,
    get_analytics_tool,
    get_procurement_status_tool,
]

COPILOT_WRITE_TOOLS = [
    register_product_tool,
    update_stock_tool,
    add_inventory_item_tool,
]