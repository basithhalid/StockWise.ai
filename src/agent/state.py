"""
src/agent/state.py
Defines the Pydantic data models and the central LangGraph state schema for StockWise AI.
"""

from typing import List, Dict, Optional, Any
from pydantic import BaseModel, ConfigDict, Field


class InventoryItem(BaseModel):
    sku_id: str
    product_name: str
    category: str
    current_stock: int
    min_safety_stock: int
    unit_cost_lkr: float
    selling_price_lkr: float
    expiry_date: Optional[str] = None


class DeficitItem(BaseModel):
    sku_id: str
    product_name: str
    current_stock: int
    min_safety_stock: int
    daily_run_rate: float
    projected_7d_demand: float
    units_needed: int
    unit_cost_lkr: float
    estimated_cost_lkr: float


class SupplierQuote(BaseModel):
    supplier_id: str
    supplier_name: str
    sku_id: str
    product_name: str
    wholesale_price_lkr: float
    moq: int
    lead_time_days: int
    in_stock: bool
    notes: Optional[str] = None


class RestockItemAllocation(BaseModel):
    sku_id: str
    product_name: str
    units_to_order: int
    unit_price_lkr: float
    total_cost_lkr: float
    selected_supplier: str


class PurchaseOrderDraft(BaseModel):
    po_id: str
    generated_at: str
    total_budget_lkr: float
    total_spent_lkr: float
    remaining_budget_lkr: float
    items: List[RestockItemAllocation]
    explanation_rationale: str
    status: str = "PENDING_APPROVAL"  # PENDING_APPROVAL, APPROVED, REJECTED


class RestockState(BaseModel):
    """
    Central state container passed between LangGraph nodes.
    """
    model_config = ConfigDict(extra="allow")

    # 1. Inputs & Guardrail State
    budget_lkr: float = Field(default=0.0, description="Available cash budget in LKR")
    planning_horizon_days: int = Field(default=7)
    strict_offline_mode: bool = False
    inventory_records: List[Dict[str, Any]] = Field(default_factory=list)
    sales_records: List[Dict[str, Any]] = Field(default_factory=list)

    # 2. Analytics & Sourcing Outputs
    deficits: List[Dict[str, Any]] = Field(default_factory=list)
    overstock_items: List[Dict[str, Any]] = Field(default_factory=list)
    demand_trends: List[Dict[str, Any]] = Field(default_factory=list)
    expiry_alerts: List[Dict[str, Any]] = Field(default_factory=list)
    profitability_report: List[Dict[str, Any]] = Field(default_factory=list)
    supplier_quotes: List[Dict[str, Any]] = Field(default_factory=list)
    supplier_pdf_terms: List[str] = Field(default_factory=list)

    # 3. Optimization & Reasoning State
    optimized_items: List[Dict[str, Any]] = Field(default_factory=list)
    initial_optimized_items: List[Dict[str, Any]] = Field(default_factory=list)
    total_allocated_cost: float = 0.0
    applied_rules: List[Dict[str, Any]] = Field(default_factory=list)
    calibration_notes: List[Dict[str, Any]] = Field(default_factory=list)
    agent_rationale: str = ""
    replanning_cycles: int = 0
    max_replanning_cycles: int = 3

    # 4. Human-in-the-Loop & Final PO
    is_approved: bool = False
    rejection_reason: Optional[str] = None
    save_feedback_as_rule: bool = False
    audit_report: Optional[Dict[str, Any]] = None
    final_purchase_order: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None
    logs: List[str] = Field(default_factory=list)