"""
src/agent/copilot_graph.py
Intent-routed, tool-driven LangGraph StateGraph for the StockWise AI Retail Copilot.
Enforces:
- Input guardrail screening & prompt-injection isolation
- Deterministic intent classification & entity extraction before DB queries
- Dynamic BusinessContextEngine retrieval (no full-DB dumps or [:8] blind spots)
- Ambiguity detection -> clarification prompt
- Read/write tool separation with HITL confirmation for write operations
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field
from langgraph.graph import END, StateGraph

from src.agent.guardrails import sanitize_merchant_input
from src.agent.telemetry import track_tool_step
from src.backend import db as db_mod
from src.domain.context_engine import BusinessContextEngine
from src.domain.types import BusinessStatus


class CopilotState(BaseModel):
    """Typed LangGraph state for conversational retail copilot turns."""

    model_config = ConfigDict(extra="allow")

    message: str
    store_id: str = db_mod.DEFAULT_STORE_ID
    db_path: Optional[str] = None
    store_state: Dict[str, Any] = Field(default_factory=dict)
    history: List[Dict[str, str]] = Field(default_factory=list)
    strict_offline_mode: bool = False
    confirmed_write: bool = False

    # Guardrail & Routing
    is_safe: bool = True
    cleaned_message: str = ""
    guardrail_error: Optional[str] = None
    intent: str = "general_business"
    extracted_entity: Optional[str] = None
    extracted_sku: Optional[str] = None
    extracted_qty: Optional[int] = None

    # Dynamic Tool Retrieval & HITL
    tool_results: List[Dict[str, Any]] = Field(default_factory=list)
    ambiguous_candidates: List[Dict[str, Any]] = Field(default_factory=list)
    pending_action: Optional[Dict[str, Any]] = None
    pending_receipt: Optional[Dict[str, Any]] = None
    csv_export: Optional[Dict[str, Any]] = None
    tools_executed: List[Dict[str, Any]] = Field(default_factory=list)

    # Final Response
    direct_reply: Optional[str] = None
    response_payload: Optional[Dict[str, Any]] = None


_SKU_RE = re.compile(r"\b(SKU-[0-9A-Za-z-]+)\b", re.IGNORECASE)
_SUP_RE = re.compile(r"\b(SUP-[0-9A-Za-z-]+)\b", re.IGNORECASE)
_QTY_RE = re.compile(r"\b(?:to|by|at|qty|quantity|stock)?\s*(\d+)\s*(?:units?|pcs|packs?)?\b", re.IGNORECASE)


def classify_intent_and_extract(message: str) -> tuple[str, Optional[str], Optional[str], Optional[int]]:
    """
    Deterministically classifies merchant intent across the 8+ retail workflows
    and extracts candidate SKU/entity/quantity before database lookups.
    """
    q = (message or "").strip()
    ql = q.lower()

    sku_m = _SKU_RE.search(q)
    extracted_sku = sku_m.group(1).upper() if sku_m else None

    if any(k in ql for k in ("register product", "add new product", "create product", "new sku")):
        return "product_registration", q, extracted_sku, None

    if any(k in ql for k in ("add to inventory", "to inventory", "add item", "add new item")) or (
        re.search(r"\badd\b.+\b(?:inventory|stock)\b", ql)
    ):
        return "inventory_add", q, extracted_sku, None

    if any(k in ql for k in ("update stock", "set stock", "adjust stock", "stock count")):
        qty_matches = re.findall(r"(?<!SKU-)(?<!SUP-)\b(\d+)\b", q, re.IGNORECASE)
        qty_val = int(qty_matches[-1]) if qty_matches else None
        return "inventory_update", q, extracted_sku, qty_val

    if any(k in ql for k in ("supplier", "vendor", "who supplies", "carry", "brand", "kumara", "pettah", "moq", "lead time")):
        sup_m = _SUP_RE.search(q)
        return "supplier_discovery", (sup_m.group(1).upper() if sup_m else q), extracted_sku, None

    if any(k in ql for k in ("purchase order", "po-", "budget", "allocate", "reorder", "restock", "shopping list", "order")):
        return "procurement_request", q, extracted_sku, None

    if any(k in ql for k in ("abc", "trend", "velocity", "forecast", "profit", "margin", "selling faster", "demand", "overstock")):
        return "sales_analysis", q, extracted_sku, None

    if any(k in ql for k in ("find product", "search product", "catalog", "do we sell", "list products", "which products")):
        return "product_discovery", q, extracted_sku, None

    if any(k in ql for k in ("stock", "how many", "left", "expir", "waste", "discount", "inventory")) or extracted_sku:
        return "inventory_query", q, extracted_sku, None

    return "general_business", q, extracted_sku, None


def _extract_entity_phrase(message: str) -> str:
    """Strips common question framing words so EntityResolutionService sees the core entity phrase."""
    cleaned = re.sub(
        r"\b(?:what|which|who|how\s+many|do\s+we\s+have|do\s+we\s+sell|in\s+stock|out\s+of\s+stock|stock\s+of|check\s+stock\s+for|"
        r"search|find|lookup|catalog|list|products?|items?|stock|update|set|adjust|register|create|new|add|"
        r"suppliers?|vendors?|carry|ones?|out|and|or|should|could|would|i|we|you|use|pick|choose|recommend|best|compare|prices?|"
        r"is|are|there|any|for|of|the|a|an|about|tell\s+me|show\s+me|units?|left|remaining|"
        r"supplies|supplier\s+for|suppliers\s+for|price\s+of|available|availability)\b",
        " ",
        message,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"[?!.,'\"]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def guardrail_node(state: CopilotState) -> Dict[str, Any]:
    tools_exec = list(state.tools_executed)
    with track_tool_step(
        "input_guardrail",
        "sanitize_merchant_input",
        "Security & Guardrail Check",
        "Screening merchant input for prompt injection and unsafe instructions",
        detail_fn=lambda: "Blocked by safety guardrail" if not is_safe else "Input passed safety guardrail",
        collector=tools_exec,
    ):
        is_safe, cleaned_or_err = sanitize_merchant_input(state.message)

    if not is_safe and tools_exec:
        tools_exec[-1]["status"] = "blocked"
        db_mod.record_audit_log(
            actor="merchant",
            action="COPILOT_INPUT_BLOCKED",
            entity_type="copilot",
            status="BLOCKED",
            details={"reason": cleaned_or_err},
            store_id=state.store_id,
            db_path=state.db_path,
        )
    return {
        "is_safe": is_safe,
        "cleaned_message": cleaned_or_err if is_safe else "",
        "guardrail_error": None if is_safe else cleaned_or_err,
        "tools_executed": tools_exec,
    }


def classify_node(state: CopilotState) -> Dict[str, Any]:
    intent, entity_raw, sku_id, qty = classify_intent_and_extract(state.cleaned_message)
    phrase = sku_id or _extract_entity_phrase(entity_raw or state.cleaned_message)
    return {
        "intent": intent,
        "extracted_entity": phrase or None,
        "extracted_sku": sku_id,
        "extracted_qty": qty,
    }


def retrieve_context_node(state: CopilotState) -> Dict[str, Any]:
    """
    Dynamically queries BusinessContextEngine for the extracted intent & entity,
    populating structured BusinessResult payloads and ambiguity candidates.
    """
    engine = BusinessContextEngine(store_id=state.store_id, db_path=state.db_path)
    tools_exec = list(state.tools_executed)
    results: List[Dict[str, Any]] = []
    ambiguous_candidates: List[Dict[str, Any]] = []
    query_phrase = state.extracted_sku or state.extracted_entity or state.cleaned_message

    if state.intent in ("inventory_query", "inventory_update") and query_phrase:
        try:
            with track_tool_step(
                "context_inventory_lookup",
                "BusinessContextEngine.get_product_context",
                "Resolving Product & Inventory",
                f"Resolving '{query_phrase}' and checking live stock and supplier status",
                detail_fn=lambda: f"Status: {ctx_res.status.value}",
                collector=tools_exec,
            ):
                ctx_res = engine.get_product_context(query_phrase)
            results.append(ctx_res.model_dump())
            if ctx_res.status == BusinessStatus.AMBIGUOUS:
                ambiguous_candidates = ctx_res.candidates
        except Exception as exc:
            results.append({"status": BusinessStatus.VALIDATION_ERROR.value, "entity_type": "inventory", "message": str(exc)})

    elif state.intent == "product_discovery":
        with track_tool_step(
            "context_product_search",
            "ProductService.search_products",
            "Searching Product Catalog",
            "Searching store catalog for matching products",
            detail_fn=lambda: f"Status: {search_res.status.value}",
            collector=tools_exec,
        ):
            search_res = engine.products.search_products(query=query_phrase)
        results.append(search_res.model_dump())

    elif state.intent == "supplier_discovery":
        with track_tool_step(
            "context_supplier_lookup",
            "SupplierService.resolve_brand_suppliers",
            "Resolving Supplier Intelligence",
            "Checking suppliers, brand availability, and price quotes",
            detail_fn=lambda: f"Status: {sup_res.status.value}",
            collector=tools_exec,
        ):
            prod_res = engine.products.resolve_product(query_phrase)
            if prod_res.status == BusinessStatus.FOUND:
                sup_res = engine.suppliers.check_availability(prod_res.data["sku_id"])
            elif prod_res.status == BusinessStatus.AMBIGUOUS:
                sup_res = prod_res
                ambiguous_candidates = prod_res.candidates
            else:
                sup_res = engine.suppliers.resolve_supplier(query_phrase)
                if sup_res.status == BusinessStatus.FOUND:
                    sup_res = engine.suppliers.get_supplier_products(sup_res.data["supplier_id"])
                elif sup_res.status == BusinessStatus.AMBIGUOUS:
                    ambiguous_candidates = sup_res.candidates
                else:
                    sup_res = engine.suppliers.resolve_brand_suppliers(query_phrase)
        results.append(sup_res.model_dump())

    elif state.intent == "sales_analysis":
        with track_tool_step(
            "context_analytics_lookup",
            "AnalyticsService",
            "Computing Retail Analytics",
            "Fetching demand trends, ABC classification, and profitability",
            detail_fn=lambda: "Analytics retrieved",
            collector=tools_exec,
        ):
            ql = state.cleaned_message.lower()
            if "abc" in ql:
                a_res = engine.analytics.get_abc_classification()
            elif any(k in ql for k in ("profit", "margin", "pric")):
                a_res = engine.analytics.get_profit_analysis()
            else:
                a_res = engine.analytics.get_sales_trends()
        results.append(a_res.model_dump())

    elif state.intent == "procurement_request":
        with track_tool_step(
            "context_procurement_lookup",
            "ProcurementService.track_approvals",
            "Checking Purchase Orders",
            "Retrieving purchase order status and procurement history",
            detail_fn=lambda: f"Status: {po_res.status.value}",
            collector=tools_exec,
        ):
            po_res = engine.procurement.track_approvals()
        results.append(po_res.model_dump())

    elif state.intent == "general_business":
        ql = state.cleaned_message.lower().strip()
        broad_patterns = (
            r"\bwhat\s+should\s+i\s+do\b",
            r"\bwhat\s+next\b",
            r"\bhelp\s+me\s+with\s+(?:my\s+)?(?:shop|store|inventory|business)\b",
            r"\boptimize\s+my\s+shop\b",
            r"\banything\s+i\s+should\s+know\b",
        )
        if any(re.search(p, ql) for p in broad_patterns):
            return {
                "tool_results": results,
                "ambiguous_candidates": ambiguous_candidates,
                "tools_executed": tools_exec,
                "direct_reply": (
                    "I can help with several areas — which one would you like to focus on first?\n"
                    "- **Restocking & Budget:** What to order next or why an item was skipped\n"
                    "- **Expiring Stock:** Items nearing expiry and suggested clearance discounts\n"
                    "- **Suppliers & Stockouts:** Vendor availability, lead times, or switches\n"
                    "- **Profit & Pricing:** Low-margin items and suggested selling prices"
                ),
            }

    return {
        "tool_results": results,
        "ambiguous_candidates": ambiguous_candidates,
        "tools_executed": tools_exec,
    }


def ambiguity_clarify_node(state: CopilotState) -> Dict[str, Any]:
    first = state.ambiguous_candidates[0] if state.ambiguous_candidates else {}
    if "supplier_id" in first and "sku_id" not in first:
        lines = ["I found multiple matching suppliers. Please clarify which supplier you mean:"]
        for c in state.ambiguous_candidates[:5]:
            lines.append(f"- **{c.get('supplier_name')} ({c.get('supplier_id')})**")
    else:
        lines = ["I found multiple matching products. Please clarify which exact SKU you mean:"]
        for c in state.ambiguous_candidates[:5]:
            lines.append(f"- **{c.get('product_name')} ({c.get('sku_id')})**")
    return {"direct_reply": "\n".join(lines)}


def _extract_inventory_add_fields(message: str, extracted_sku: Optional[str] = None) -> Dict[str, Any]:
    """Extracts structured inventory item fields from a natural-language add-item request."""
    raw = str(message or "").strip()

    def _num(pattern: str, default: float = 0.0) -> float:
        m = re.search(pattern, raw, re.IGNORECASE)
        if not m:
            return default
        try:
            return float(m.group(1).replace(",", ""))
        except ValueError:
            return default

    stock_val = int(_num(r"\b(?:stock|qty|quantity)\s*[:=]?\s*(\d+)\b", 0))
    safety_val = int(_num(r"\b(?:safety(?:\s+stock)?|min(?:\s+stock)?)\s*[:=]?\s*(\d+)\b", 10))
    cost_val = _num(r"\b(?:cost|buying(?:\s+cost)?|unit\s+cost)\s*[:=]?\s*(?:rs\.?|lkr)?\s*([\d,]+(?:\.\d+)?)\b", 0.0)
    price_val = _num(r"\b(?:price|selling(?:\s+price)?|sell)\s*[:=]?\s*(?:rs\.?|lkr)?\s*([\d,]+(?:\.\d+)?)\b", 0.0)
    cat_m = re.search(r"\bcategory\s*[:=]?\s*([A-Za-z][A-Za-z &/-]{1,30})(?:,|;|$)", raw, re.IGNORECASE)
    exp_m = re.search(r"\b(?:expiry|exp(?:ires)?)\s*[:=]?\s*(\d{4}-\d{2}-\d{2})\b", raw, re.IGNORECASE)

    # Extract product name before comma/field markers
    head = re.split(
        r"[,;\n]|\b(?:stock|qty|quantity|safety|min\s+stock|cost|buying|price|selling|category|expiry|exp)\b",
        raw,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    head = re.sub(
        r"\b(?:please|can\s+you|add|new|register|create|item|product|sku|to\s+inventory|in\s+inventory|into\s+inventory|to\s+stock|for)\b",
        " ",
        head,
        flags=re.IGNORECASE,
    )
    if extracted_sku:
        head = re.sub(rf"\b{re.escape(extracted_sku)}\b", " ", head, flags=re.IGNORECASE)
    product_name = re.sub(r"\s+", " ", head).strip(" :-'\"")

    return {
        "sku_id": extracted_sku or "",
        "product_name": product_name,
        "category": cat_m.group(1).strip() if cat_m else "Groceries",
        "current_stock": max(0, stock_val),
        "min_safety_stock": max(0, safety_val),
        "unit_cost_lkr": max(0.0, cost_val),
        "selling_price_lkr": max(0.0, price_val),
        "expiry_date": exp_m.group(1) if exp_m else "",
    }


def write_approval_gate_node(state: CopilotState) -> Dict[str, Any]:
    """
    Enforces read/write separation: write intents (inventory_add, product_registration, inventory_update)
    require explicit confirmation (`confirmed_write=True`) before mutating SQLite.
    """
    if state.intent in ("inventory_add", "product_registration"):
        fields = _extract_inventory_add_fields(state.cleaned_message, state.extracted_sku)
        if not fields["product_name"]:
            return {
                "direct_reply": (
                    "What is the **product name** you would like to add to inventory? "
                    "You can also include starting stock, safety stock, unit cost, and selling price "
                    "(for example: *Add Milo 400g to inventory, stock 20, safety 10, cost 950, price 1100*)."
                )
            }
        if state.confirmed_write and fields["product_name"]:
            engine = BusinessContextEngine(store_id=state.store_id, db_path=state.db_path)
            res = engine.inventory.add_inventory_item(
                product_name=fields["product_name"],
                sku_id=fields["sku_id"] or None,
                category=fields["category"],
                current_stock=fields["current_stock"],
                min_safety_stock=fields["min_safety_stock"],
                unit_cost_lkr=fields["unit_cost_lkr"],
                selling_price_lkr=fields["selling_price_lkr"],
                expiry_date=fields["expiry_date"] or None,
                actor="copilot_hitl",
            )
            return {
                "direct_reply": res.message or f"Added **{fields['product_name']}** to inventory (`{res.status.value}`).",
                "tool_results": state.tool_results + [res.model_dump()],
            }

        pending = {
            "action_type": "add_inventory_item",
            "intent": state.intent,
            "requires_approval": True,
            "item": fields,
            "message": state.cleaned_message,
        }
        item_label = fields["product_name"] or "New Product"
        return {
            "pending_action": pending,
            "direct_reply": (
                f"**Confirmation Required:** Review and edit the details for **{item_label}** below, "
                f"then click **Confirm & Add to Inventory** to save it."
            ),
        }

    target_sku = state.extracted_sku
    if state.intent == "inventory_update" and not target_sku and state.extracted_entity:
        engine = BusinessContextEngine(store_id=state.store_id, db_path=state.db_path)
        prod_res = engine.products.resolve_product(state.extracted_entity)
        if prod_res.status == BusinessStatus.FOUND:
            target_sku = prod_res.data.get("sku_id")

    if state.intent == "inventory_update" and (not target_sku or state.extracted_qty is None):
        if not target_sku and state.extracted_qty is not None:
            return {
                "direct_reply": (
                    f"Which **product or SKU** should I update to **{state.extracted_qty} units**? "
                    f"(For example: *Update stock for SKU-001 to {state.extracted_qty}*.)"
                )
            }
        if target_sku and state.extracted_qty is None:
            return {
                "direct_reply": (
                    f"What **new stock quantity** should I set for **{target_sku}**? "
                    f"(For example: *Update stock for {target_sku} to 25*.)"
                )
            }
        return {
            "direct_reply": (
                "Which **product/SKU** and **new stock quantity** would you like to update? "
                "(For example: *Update stock for SKU-001 to 25*.)"
            )
        }

    if state.confirmed_write:
        engine = BusinessContextEngine(store_id=state.store_id, db_path=state.db_path)
        if state.intent == "inventory_update" and target_sku and state.extracted_qty is not None:
            res = engine.inventory.update_stock(
                target_sku,
                new_stock=state.extracted_qty,
                notes="Confirmed via Copilot HITL gate",
                actor="copilot_hitl",
            )
            return {
                "direct_reply": f"Updated **{target_sku}** stock to **{state.extracted_qty}** (status: `{res.status.value}`).",
                "tool_results": state.tool_results + [res.model_dump()],
            }
        return {"direct_reply": "Write action confirmed, but required parameters (SKU and quantity) were incomplete."}

    pending = {
        "action_type": state.intent,
        "intent": state.intent,
        "sku_id": target_sku,
        "quantity": state.extracted_qty,
        "requires_approval": True,
        "message": state.cleaned_message,
    }
    return {
        "pending_action": pending,
        "direct_reply": (
            f"**Confirmation Required:** Your request (`{state.intent}`) modifies store records. "
            f"Please confirm updating **{target_sku or 'the selected SKU'}** to **{state.extracted_qty} units**."
        ),
    }


def _route_after_guardrail(state: CopilotState) -> Literal["classify", "end"]:
    return "classify" if state.is_safe else "end"


def _route_after_retrieve(state: CopilotState) -> Literal["clarify", "write_gate", "end"]:
    if state.ambiguous_candidates:
        return "clarify"
    if state.intent in ("inventory_add", "product_registration", "inventory_update"):
        return "write_gate"
    return "end"


def build_copilot_graph():
    """Builds and compiles the tool-driven LangGraph StateGraph for the StockWise Copilot."""
    workflow = StateGraph(CopilotState)
    workflow.add_node("guardrail_check", guardrail_node)
    workflow.add_node("classify", classify_node)
    workflow.add_node("retrieve_context", retrieve_context_node)
    workflow.add_node("clarify", ambiguity_clarify_node)
    workflow.add_node("write_gate", write_approval_gate_node)

    workflow.set_entry_point("guardrail_check")
    workflow.add_conditional_edges(
        "guardrail_check",
        _route_after_guardrail,
        {"classify": "classify", "end": END},
    )
    workflow.add_edge("classify", "retrieve_context")
    workflow.add_conditional_edges(
        "retrieve_context",
        _route_after_retrieve,
        {"clarify": "clarify", "write_gate": "write_gate", "end": END},
    )
    workflow.add_edge("clarify", END)
    workflow.add_edge("write_gate", END)
    return workflow.compile()


_COPILOT_GRAPH = build_copilot_graph()


def run_copilot_routing(
    message: str,
    *,
    store_id: str = db_mod.DEFAULT_STORE_ID,
    db_path: Optional[str] = None,
    store_state: Optional[Dict[str, Any]] = None,
    history: Optional[List[Dict[str, str]]] = None,
    strict_offline_mode: bool = False,
    confirmed_write: bool = False,
) -> Dict[str, Any]:
    """Executes the compiled LangGraph copilot routing & dynamic retrieval pipeline."""
    initial = CopilotState(
        message=message,
        store_id=store_id,
        db_path=db_path,
        store_state=store_state or {},
        history=history or [],
        strict_offline_mode=strict_offline_mode,
        confirmed_write=confirmed_write,
    )
    return _COPILOT_GRAPH.invoke(initial.model_dump())
