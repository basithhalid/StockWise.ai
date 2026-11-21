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