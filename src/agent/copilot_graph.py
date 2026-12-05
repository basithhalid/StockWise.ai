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

from datetime import datetime, timezone
import json
import os
import re
from typing import Any, Callable, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field
from langgraph.graph import END, StateGraph

from src.agent.guardrails import sanitize_merchant_input
from src.agent.telemetry import track_tool_step
from src.backend import db as db_mod
from src.domain.context_engine import BusinessContextEngine
from src.domain.types import BusinessStatus


CopilotIntentType = Literal[
    "GENERAL_CHAT",
    "INVENTORY_ANALYSIS",
    "PROCUREMENT",
    "SUPPLIER_ANALYSIS",
    "EXPIRY_MANAGEMENT",
    "SALES_ANALYSIS",
    "PROFIT_ANALYSIS",
    "BUSINESS_INSIGHTS",
    "WHAT_IF_SIMULATION",
    "SHOPPING_LIST_CREATION",
    "BUSINESS_PREFERENCES",
    "HELP",
]


class IntentClassification(BaseModel):
    """Structured Pydantic classification output for the hybrid intent classifier."""

    intent: CopilotIntentType = "GENERAL_CHAT"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    required_data: List[str] = Field(default_factory=list)
    required_tools: List[str] = Field(default_factory=list)
    requires_approval: bool = False
    reasoning_summary: str = ""
    classification_source: Literal["deterministic", "gemini_structured", "offline_fallback"] = "deterministic"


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

    # Guardrail, Context & Hybrid Routing
    is_safe: bool = True
    cleaned_message: str = ""
    guardrail_error: Optional[str] = None
    intent: str = "general_business"
    intent_classification: Optional[Dict[str, Any]] = None
    supervisor_branch: str = "GENERAL"
    extracted_entity: Optional[str] = None
    extracted_sku: Optional[str] = None
    extracted_qty: Optional[int] = None
    session_context: Dict[str, Any] = Field(default_factory=dict)

    # Dynamic Tool Retrieval, Validation & HITL
    tool_results: List[Dict[str, Any]] = Field(default_factory=list)
    validation_report: Dict[str, Any] = Field(default_factory=dict)
    ambiguous_candidates: List[Dict[str, Any]] = Field(default_factory=list)
    pending_action: Optional[Dict[str, Any]] = None
    pending_receipt: Optional[Dict[str, Any]] = None
    csv_export: Optional[Dict[str, Any]] = None
    tools_executed: List[Dict[str, Any]] = Field(default_factory=list)
    audit_logged: bool = False

    # Final Response
    direct_reply: Optional[str] = None
    response_payload: Optional[Dict[str, Any]] = None


_SKU_RE = re.compile(r"\b(SKU-[0-9A-Za-z-]+)\b", re.IGNORECASE)
_SUP_RE = re.compile(r"\b(SUP-[0-9A-Za-z-]+)\b", re.IGNORECASE)
_QTY_RE = re.compile(r"\b(?:to|by|at|qty|quantity|stock)?\s*(\d+)\s*(?:units?|pcs|packs?)?\b", re.IGNORECASE)
_WRITE_INTENTS = ("inventory_add", "product_registration", "inventory_update", "price_update")

_CAUSAL_KEYWORDS = (
    "fix first", "trade-off", "tradeoff", "influence", "affect", "interconnect",
    "why is my profit", "reprice or restock", "stop ordering", "cross-domain",
    "what should i focus on", "optimize my store", "biggest risk",
)

_VELOCITY_KEYWORDS = ("fastest", "slowest", "velocity", "units sold", "units per day", "sales rate", "fast moving", "slow moving", "selling faster")
_SALES_KEYWORDS = _VELOCITY_KEYWORDS + (
    "abc", "trend", "forecast", "profit", "margin", "top selling", "best selling",
    "top revenue", "declining", "decreasing demand", "sales spike", "demand",
    "overstock", "excess stock", "tied up", "valuation", "turnover",
    "losing money", "negative margin", "reprice",
)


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

    if any(k in ql for k in ("update price", "set price", "change price", "update selling price", "apply 15%")) or (
        "reprice" in ql and (extracted_sku is not None or re.search(r"\b(?:to|at|lkr|rs\.?)\s*\d+", ql))
    ):
        price_matches = re.findall(r"(?<!SKU-)(?<!SUP-)\b(\d+(?:\.\d+)?)\b(?!\s*%)", q, re.IGNORECASE)
        price_val = int(round(float(price_matches[-1]))) if price_matches else None
        return "price_update", q, extracted_sku, price_val

    if any(k in ql for k in ("supplier", "vendor", "who supplies", "carry", "brand", "kumara", "pettah", "moq", "lead time")):
        sup_m = _SUP_RE.search(q)
        return "supplier_discovery", (sup_m.group(1).upper() if sup_m else q), extracted_sku, None

    if any(k in ql for k in ("purchase order", "po-", "budget", "allocate", "reorder", "restock", "shopping list", "order")):
        return "procurement_request", q, extracted_sku, None

    if any(k in ql for k in _CAUSAL_KEYWORDS):
        return "causal_reasoning", q, extracted_sku, None

    if any(k in ql for k in _SALES_KEYWORDS):
        return "sales_analysis", q, extracted_sku, None

    if any(k in ql for k in ("find product", "search product", "catalog", "do we sell", "list products", "which products")):
        return "product_discovery", q, extracted_sku, None

    if any(k in ql for k in ("stock", "how many", "left", "expir", "waste", "spoil", "clearance", "discount", "inventory", "shortage", "deficit")) or extracted_sku:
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


_CANONICAL_TO_LEGACY = {
    "GENERAL_CHAT": "general_business",
    "HELP": "general_business",
    "INVENTORY_ANALYSIS": "inventory_query",
    "EXPIRY_MANAGEMENT": "inventory_query",
    "PROCUREMENT": "procurement_request",
    "SHOPPING_LIST_CREATION": "procurement_request",
    "SUPPLIER_ANALYSIS": "supplier_discovery",
    "SALES_ANALYSIS": "sales_analysis",
    "PROFIT_ANALYSIS": "sales_analysis",
    "BUSINESS_INSIGHTS": "sales_analysis",
    "WHAT_IF_SIMULATION": "what_if_simulation",
    "BUSINESS_PREFERENCES": "business_preferences",
}


def _score_deterministic_classification(
    message: str,
    legacy_intent: str,
) -> IntentClassification:
    """Builds a structured Pydantic IntentClassification with confidence scoring."""
    ql = (message or "").lower().strip()

    if any(k in ql for k in ("what if", "simulate", "simulation", "scenario", "if my budget", "if supplier prices", "if demand")):
        return IntentClassification(
            intent="WHAT_IF_SIMULATION",
            confidence=0.92,
            required_data=["inventory_records", "sales_records", "supplier_quotes"],
            required_tools=["SimulatorService.run_simulation"],
            requires_approval=False,
            reasoning_summary="Detected what-if simulation parameters.",
            classification_source="deterministic",
        )

    if any(k in ql for k in ("prefer", "preference", "remember that", "always buy from", "favorite supplier", "forget preference", "delete preference")):
        is_write = any(k in ql for k in ("remember", "save", "set", "update", "delete", "forget", "always"))
        return IntentClassification(
            intent="BUSINESS_PREFERENCES",
            confidence=0.88,
            required_data=["business_preferences"],
            required_tools=["PreferenceService"],
            requires_approval=is_write,
            reasoning_summary="Detected business preference query or update.",
            classification_source="deterministic",
        )

    if ql in {"help", "what can you do", "commands"} or any(k in ql for k in ("how do i use", "help me")):
        return IntentClassification(
            intent="HELP",
            confidence=0.90,
            required_data=[],
            required_tools=[],
            requires_approval=False,
            reasoning_summary="Detected copilot help request.",
            classification_source="deterministic",
        )

    if any(k in ql for k in ("expir", "waste", "spoil", "clearance")):
        return IntentClassification(
            intent="EXPIRY_MANAGEMENT",
            confidence=0.90,
            required_data=["inventory_records", "sales_records", "expiry_alerts"],
            required_tools=["AnalyticsService.get_expiry_analysis"],
            requires_approval=False,
            reasoning_summary="Detected expiry and waste exposure query.",
            classification_source="deterministic",
        )

    if any(k in ql for k in ("profit", "margin", "losing money", "negative margin", "reprice")):
        return IntentClassification(
            intent="PROFIT_ANALYSIS",
            confidence=0.90,
            required_data=["inventory_records", "sales_records", "profitability_report"],
            required_tools=["AnalyticsService.get_profit_analysis", "AnalyticsService.get_poor_profitability_products"],
            requires_approval=False,
            reasoning_summary="Detected margin and profitability query.",
            classification_source="deterministic",
        )

    if legacy_intent == "causal_reasoning":
        return IntentClassification(
            intent="BUSINESS_INSIGHTS",
            confidence=0.90,
            required_data=["inventory_records", "sales_records", "supplier_quotes", "profitability_report"],
            required_tools=["CausalReasoningEngine.analyze"],
            requires_approval=False,
            reasoning_summary="Detected cross-domain causal reasoning query.",
            classification_source="deterministic",
        )

    if any(k in ql for k in _VELOCITY_KEYWORDS):
        return IntentClassification(
            intent="SALES_ANALYSIS",
            confidence=0.90,
            required_data=["sales_records", "inventory_records"],
            required_tools=["AnalyticsService.get_sales_velocity_ranking"],
            requires_approval=False,
            reasoning_summary="Detected sales velocity / fastest- or slowest-selling query.",
            classification_source="deterministic",
        )

    if any(k in ql for k in ("top revenue", "top 10", "top selling", "best selling", "valuation", "turnover", "tied up", "healthy is my inventory", "business insights", "analyse my business", "analyze my business")):
        return IntentClassification(
            intent="BUSINESS_INSIGHTS",
            confidence=0.88,
            required_data=["inventory_records", "sales_records"],
            required_tools=["AnalyticsService.get_top_revenue_products", "AnalyticsService.get_inventory_valuation_and_turnover"],
            requires_approval=False,
            reasoning_summary="Detected executive business intelligence query.",
            classification_source="deterministic",
        )

    if any(k in ql for k in ("shopping list", "create a shopping list", "restock everything", "next seven days", "next 7 days")):
        return IntentClassification(
            intent="SHOPPING_LIST_CREATION",
            confidence=0.90,
            required_data=["inventory_records", "sales_records", "supplier_quotes", "budget_lkr"],
            required_tools=["ProcurementService.optimize_allocation"],
            requires_approval=True,
            reasoning_summary="Detected budget-constrained shopping list request.",
            classification_source="deterministic",
        )

    if legacy_intent in _WRITE_INTENTS:
        return IntentClassification(
            intent="INVENTORY_ANALYSIS",
            confidence=0.92,
            required_data=["inventory_records"],
            required_tools=["InventoryService"],
            requires_approval=True,
            reasoning_summary=f"Detected state-mutating inventory request ({legacy_intent}).",
            classification_source="deterministic",
        )

    if legacy_intent == "inventory_query" or legacy_intent == "product_discovery":
        return IntentClassification(
            intent="INVENTORY_ANALYSIS",
            confidence=0.86,
            required_data=["inventory_records"],
            required_tools=["BusinessContextEngine.get_product_context"],
            requires_approval=False,
            reasoning_summary=f"Detected inventory/catalog query ({legacy_intent}).",
            classification_source="deterministic",
        )

    if legacy_intent == "supplier_discovery":
        return IntentClassification(
            intent="SUPPLIER_ANALYSIS",
            confidence=0.88,
            required_data=["supplier_quotes", "supplier_policies"],
            required_tools=["SupplierService"],
            requires_approval=False,
            reasoning_summary="Detected supplier comparison or availability query.",
            classification_source="deterministic",
        )

    if legacy_intent == "procurement_request":
        return IntentClassification(
            intent="PROCUREMENT",
            confidence=0.88,
            required_data=["purchase_orders", "deficits", "budget_guidance"],
            required_tools=["ProcurementService.track_approvals"],
            requires_approval=False,
            reasoning_summary="Detected procurement / purchase order query.",
            classification_source="deterministic",
        )

    if legacy_intent == "sales_analysis":
        return IntentClassification(
            intent="SALES_ANALYSIS",
            confidence=0.86,
            required_data=["sales_records", "demand_trends"],
            required_tools=["AnalyticsService.get_sales_trends", "AnalyticsService.get_abc_classification"],
            requires_approval=False,
            reasoning_summary="Detected sales velocity, ABC, or demand trend query.",
            classification_source="deterministic",
        )

    # Low-confidence general fallback -> candidate for optional Gemini structured classification
    return IntentClassification(
        intent="GENERAL_CHAT",
        confidence=0.55,
        required_data=[],
        required_tools=[],
        requires_approval=False,
        reasoning_summary="No high-confidence deterministic retail keyword matched.",
        classification_source="deterministic",
    )


def _try_gemini_structured_classification(message: str) -> Optional[IntentClassification]:
    """Optional structured Gemini classification used ONLY when online and deterministic confidence is low."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    primary = (os.getenv("GEMINI_MODEL") or os.getenv("LLM_MODEL") or "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    candidates = list(dict.fromkeys([primary, "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash"]))
    prompt = (
        "Classify the retail store owner's message into one of: "
        "GENERAL_CHAT, INVENTORY_ANALYSIS, PROCUREMENT, SUPPLIER_ANALYSIS, EXPIRY_MANAGEMENT, "
        "SALES_ANALYSIS, PROFIT_ANALYSIS, BUSINESS_INSIGHTS, WHAT_IF_SIMULATION, "
        "SHOPPING_LIST_CREATION, BUSINESS_PREFERENCES, HELP. "
        "Return ONLY valid JSON matching: "
        '{"intent":"...","confidence":0.0,"required_data":[],"required_tools":[],"requires_approval":false,"reasoning_summary":"..."}.\n'
        f"Message: {message}"
    )
    try:
        from google import genai
        client = genai.Client(api_key=api_key)
    except Exception:
        return None
    try:
        from google.genai import types as genai_types
    except Exception:
        genai_types = None

    for model_name in candidates:
        try:
            if genai_types is not None and hasattr(genai_types, "GenerateContentConfig"):
                try:
                    cfg_kw: Dict[str, Any] = {
                        "response_mime_type": "application/json",
                        "response_schema": IntentClassification,
                        "temperature": 0.1,
                    }
                    thinking_cls = getattr(genai_types, "ThinkingConfig", None)
                    if thinking_cls is not None:
                        cfg_kw["thinking_config"] = thinking_cls(thinking_budget=0)
                    res = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=genai_types.GenerateContentConfig(**cfg_kw),
                    )
                except TypeError:
                    res = client.models.generate_content(model=model_name, contents=prompt)
            else:
                res = client.models.generate_content(model=model_name, contents=prompt)
            raw = (getattr(res, "text", "") or "").strip()
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL).strip()
            parsed = IntentClassification.model_validate_json(raw)
            parsed.classification_source = "gemini_structured"
            return parsed
        except Exception:
            continue
    return None


def classify_intent_hybrid(
    message: str,
    *,
    strict_offline_mode: bool = False,
) -> tuple[str, IntentClassification]:
    """
    Hybrid Pydantic classifier:
    1. Deterministic classification + confidence evaluation
    2. Optional structured Gemini classification when online and uncertain (< 0.72)
    3. Offline fallback when Gemini is unavailable
    4. Low-confidence (< 0.65) never triggers sensitive write operations
    """
    legacy_intent, _, _, _ = classify_intent_and_extract(message)
    det = _score_deterministic_classification(message, legacy_intent)

    if det.confidence >= 0.72:
        if legacy_intent == "causal_reasoning":
            return "causal_reasoning", det
        if det.intent in ("WHAT_IF_SIMULATION", "BUSINESS_PREFERENCES", "BUSINESS_INSIGHTS", "PROFIT_ANALYSIS"):
            return _CANONICAL_TO_LEGACY[det.intent], det
        return legacy_intent, det

    if not strict_offline_mode:
        gem = _try_gemini_structured_classification(message)
        if gem is not None:
            mapped_legacy = _CANONICAL_TO_LEGACY.get(gem.intent, legacy_intent)
            if gem.confidence < 0.65:
                gem.requires_approval = False
            return mapped_legacy, gem

    det.classification_source = "offline_fallback" if strict_offline_mode or not os.getenv("GEMINI_API_KEY", "").strip() else "deterministic"
    if det.confidence < 0.65:
        det.requires_approval = False
    return legacy_intent, det


def context_loader_node(state: CopilotState) -> Dict[str, Any]:
    """Loads structured session references and store preferences before classification."""
    tools_exec = list(state.tools_executed)
    ctx = dict(state.session_context or {})
    with track_tool_step(
        "context_loader",
        "load_conversation_context",
        "Loading Business Context",
        "Loading conversation references and store preferences",
        detail_fn=lambda: f"History turns: {len(state.history or [])}",
        collector=tools_exec,
    ):
        if hasattr(db_mod, "list_merchant_rules"):
            try:
                rules = db_mod.list_merchant_rules(enabled_only=True, db_path=state.db_path)
            except Exception:
                rules = []
        else:
            rules = []
        ctx.setdefault("active_rules_count", len(rules))
        ctx.setdefault("history_turns", len(state.history or []))
    return {"session_context": ctx, "tools_executed": tools_exec}


def classify_node(state: CopilotState) -> Dict[str, Any]:
    legacy_intent, entity_raw, sku_id, qty = classify_intent_and_extract(state.cleaned_message)
    hybrid_legacy, classification = classify_intent_hybrid(
        state.cleaned_message,
        strict_offline_mode=state.strict_offline_mode,
    )
    # Preserve deterministic write intents; allow hybrid override only for read/general queries
    final_legacy = legacy_intent if legacy_intent in _WRITE_INTENTS else hybrid_legacy
    phrase = sku_id or _extract_entity_phrase(entity_raw or state.cleaned_message)
    return {
        "intent": final_legacy,
        "intent_classification": classification.model_dump(),
        "extracted_entity": phrase or None,
        "extracted_sku": sku_id,
        "extracted_qty": qty,
    }


def supervisor_node(state: CopilotState) -> Dict[str, Any]:
    """Routes the classified intent to the appropriate specialized capability branch."""
    cls_dict = state.intent_classification or {}
    c_intent = str(cls_dict.get("intent") or "GENERAL_CHAT")
    confidence = float(cls_dict.get("confidence") or 0.5)

    if state.intent in _WRITE_INTENTS:
        # Low-confidence requests must not trigger sensitive write operations
        branch = "CLARIFY" if confidence < 0.65 else "WRITE_GATE"
    elif c_intent == "WHAT_IF_SIMULATION" or state.intent == "what_if_simulation":
        branch = "WHAT_IF_SIMULATION"
    elif c_intent in ("PROCUREMENT", "SHOPPING_LIST_CREATION") or state.intent == "procurement_request":
        branch = "PROCUREMENT_INTELLIGENCE"
    elif c_intent == "SUPPLIER_ANALYSIS" or state.intent == "supplier_discovery":
        branch = "SUPPLIER_INTELLIGENCE"
    elif c_intent == "EXPIRY_MANAGEMENT":
        branch = "EXPIRY_WASTE"
    elif c_intent == "BUSINESS_PREFERENCES" or state.intent == "business_preferences":
        branch = "BUSINESS_PREFERENCES"
    elif c_intent in ("INVENTORY_ANALYSIS", "SALES_ANALYSIS", "PROFIT_ANALYSIS", "BUSINESS_INSIGHTS"):
        branch = "BUSINESS_INTELLIGENCE"
    else:
        branch = "GENERAL"

    return {"supervisor_branch": branch}


def retrieve_context_node(state: CopilotState) -> Dict[str, Any]:
    """
    Dynamically queries BusinessContextEngine for the extracted intent & entity,
    populating structured BusinessResult payloads and ambiguity candidates.
    """
    engine = BusinessContextEngine(store_id=state.store_id, db_path=state.db_path)
    tools_exec = list(state.tools_executed)
    results: List[Dict[str, Any]] = []
    ambiguous_candidates: List[Dict[str, Any]] = []
    ql = state.cleaned_message.lower().strip()
    query_phrase = state.extracted_sku or state.extracted_entity or state.cleaned_message

    # Multi-turn pronoun/reference resolution against session_context
    if not state.extracted_sku and re.search(r"\b(?:it|them|those|that product|that item|this item|same product)\b", ql):
        sess = state.session_context or {}
        if sess.get("selected_product"):
            query_phrase = str(sess["selected_product"])
        elif sess.get("last_analyzed_products"):
            first_prod = sess["last_analyzed_products"][0]
            if isinstance(first_prod, dict) and first_prod.get("sku_id"):
                query_phrase = str(first_prod["sku_id"])

    if state.intent in ("inventory_query", "inventory_update") and query_phrase:
        is_expiry_query = (
            state.supervisor_branch == "EXPIRY_WASTE"
            or any(k in ql for k in ("expir", "waste", "spoil", "clearance", "shelf life"))
        ) and not state.extracted_sku
        is_storewide_inventory_query = (
            state.intent == "inventory_query"
            and not state.extracted_sku
            and (
                any(
                    k in ql
                    for k in (
                        "below safety",
                        "safety stock",
                        "low stock",
                        "out of stock",
                        "stockout",
                        "deficit",
                        "shortage",
                        "running low",
                        "all stock",
                        "inventory health",
                        "inventory status",
                        "which items",
                        "what items",
                    )
                )
                or not _extract_entity_phrase(state.cleaned_message)
            )
        )
        if is_expiry_query:
            with track_tool_step(
                "context_expiry_analysis",
                "AnalyticsService.get_expiry_analysis",
                "Analyzing Expiry & Waste Risk",
                "Checking near-expiry and expired inventory with markdown recommendations",
                detail_fn=lambda: f"Status: {exp_res.status.value}",
                collector=tools_exec,
            ):
                exp_res = engine.analytics.get_expiry_analysis()
            results.append(exp_res.model_dump())
        elif is_storewide_inventory_query:
            with track_tool_step(
                "context_inventory_health",
                "AnalyticsService.get_inventory_health_summary",
                "Analyzing Store Inventory Health",
                "Checking safety-stock deficits, stockouts, and overstocked items",
                detail_fn=lambda: f"Status: {health_res.status.value}",
                collector=tools_exec,
            ):
                health_res = engine.analytics.get_inventory_health_summary()
            results.append(health_res.model_dump())
        else:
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
                    if sup_res.status == BusinessStatus.NOT_FOUND and any(
                        k in ql for k in ("all supplier", "list supplier", "who are my supplier", "our supplier", "my supplier", "suppliers")
                    ):
                        sup_res = engine.suppliers.search_suppliers("")
        results.append(sup_res.model_dump())
        if any(k in ql for k in ("policy", "policies", "credit", "discount", "volume", "term", "delivery", "lead time", "minimum", "return")):
            try:
                from src.backend.rag import SupplierRAG
                rag_hits = SupplierRAG().query_terms(state.cleaned_message, top_k=3)
                if rag_hits:
                    results.append({"status": BusinessStatus.FOUND.value, "entity_type": "supplier_policies", "data": rag_hits, "source": "chromadb"})
            except Exception:
                pass

    elif state.intent == "causal_reasoning":
        from src.domain.causal_engine import CausalReasoningEngine

        with track_tool_step(
            "context_causal_reasoning",
            "CausalReasoningEngine.analyze",
            "Cross-Domain Causal Analysis",
            "Analyzing how inventory, demand, margins, suppliers, and budget constraints interact",
            detail_fn=lambda: f"Detected {len((c_res.data or {}).get('value') or [])} cross-domain conflict(s)",
            collector=tools_exec,
        ):
            c_res = CausalReasoningEngine(store_id=state.store_id, db_path=state.db_path).analyze(
                store_state=state.store_state,
                focus_skus=[state.extracted_sku] if state.extracted_sku else None,
            )
        results.append(c_res.model_dump())

    elif state.intent == "sales_analysis":
        with track_tool_step(
            "context_analytics_lookup",
            "AnalyticsService",
            "Computing Retail Analytics",
            "Fetching sales velocity, demand trends, ABC classification, valuation, and profitability",
            detail_fn=lambda: "Analytics retrieved",
            collector=tools_exec,
        ):
            if any(k in ql for k in _VELOCITY_KEYWORDS):
                a_res = engine.analytics.get_sales_velocity_ranking()
            elif any(k in ql for k in ("valuation", "turnover", "healthy is my inventory")):
                a_res = engine.analytics.get_inventory_valuation_and_turnover()
            elif any(k in ql for k in ("overstock", "excess stock", "tied up")):
                a_res = engine.analytics.get_inventory_health_summary()
            elif any(k in ql for k in ("top revenue", "top 10", "best selling", "top selling")):
                a_res = engine.analytics.get_top_revenue_products()
            elif any(k in ql for k in ("declining", "decreasing demand", "stop purchasing")):
                a_res = engine.analytics.get_declining_demand_products()
            elif any(k in ql for k in ("losing money", "negative margin", "poor profit")):
                a_res = engine.analytics.get_poor_profitability_products()
            elif "abc" in ql:
                a_res = engine.analytics.get_abc_classification()
            elif any(k in ql for k in ("profit", "margin", "pric", "reprice")):
                a_res = engine.analytics.get_profit_analysis()
            else:
                a_res = engine.analytics.get_sales_trends()
        results.append(a_res.model_dump())

    elif state.intent == "what_if_simulation":
        from src.forecasting.simulator import parse_simulation_parameters, run_what_if_simulation

        with track_tool_step(
            "context_what_if_simulation",
            "SimulatorService.run_what_if_simulation",
            "Running What-If Simulation",
            "Simulating budget, price, or demand changes without modifying live records",
            detail_fn=lambda: "Read-only simulation completed",
            collector=tools_exec,
        ):
            inv_recs = state.store_state.get("inventory_records") or db_mod.list_inventory_items(db_path=state.db_path)
            sales_recs = state.store_state.get("sales_records") or db_mod.list_sales_records(db_path=state.db_path)
            quotes = state.store_state.get("supplier_quotes") or db_mod.compare_suppliers_for_skus(
                [str(r.get("sku_id")) for r in inv_recs if r.get("sku_id")],
                db_path=state.db_path,
            )
            base_budget = float(state.store_state.get("budget_lkr") or 30000.0)
            params = parse_simulation_parameters(state.cleaned_message, default_budget_lkr=base_budget)
            sim_out = run_what_if_simulation(
                inventory_records=inv_recs,
                sales_records=sales_recs,
                supplier_quotes=quotes,
                current_budget_lkr=base_budget,
                simulated_budget_lkr=params["simulated_budget_lkr"],
                price_change_pct=params["price_change_pct"],
                demand_change_pct=params["demand_change_pct"],
                exclude_slow_moving=params["exclude_slow_moving"],
            )
        results.append({"status": BusinessStatus.FOUND.value, "entity_type": "what_if_simulation", "data": sim_out, "source": "simulator"})

    elif state.intent == "business_preferences":
        with track_tool_step(
            "context_business_preferences",
            "BusinessPreferences.list",
            "Checking Business Preferences",
            "Loading remembered store preferences",
            detail_fn=lambda: f"Loaded {len(prefs)} preference(s)",
            collector=tools_exec,
        ):
            prefs = db_mod.list_business_preferences(store_id=state.store_id, db_path=state.db_path)
        results.append({"status": BusinessStatus.FOUND.value, "entity_type": "business_preferences", "data": prefs, "source": "database"})

    elif state.intent == "procurement_request":
        with track_tool_step(
            "context_procurement_lookup",
            "ProcurementService.track_approvals",
            "Checking Purchase Orders & Reorder Needs",
            "Retrieving purchase order status, procurement performance, and reorder deficits",
            detail_fn=lambda: f"Status: {po_res.status.value}",
            collector=tools_exec,
        ):
            po_res = engine.procurement.track_approvals()
            results.append(po_res.model_dump())
            if any(k in ql for k in ("performance", "approval rate", "how many orders", "total spent", "order history")):
                perf_res = engine.analytics.get_procurement_performance()
                results.append(perf_res.model_dump())
            if any(k in ql for k in ("reorder", "restock", "what to order", "what should i order", "need to buy", "shortfall", "deficit")):
                health_res = engine.analytics.get_inventory_health_summary()
                results.append(health_res.model_dump())
            if any(k in ql for k in ("policy", "policies", "credit", "discount", "volume", "term", "delivery")):
                try:
                    from src.backend.rag import SupplierRAG
                    rag_hits = SupplierRAG().query_terms(state.cleaned_message, top_k=3)
                    if rag_hits:
                        results.append({"status": BusinessStatus.FOUND.value, "entity_type": "supplier_policies", "data": rag_hits, "source": "chromadb"})
                except Exception:
                    pass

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
    if state.intent in ("inventory_update", "price_update") and not target_sku and state.extracted_entity:
        engine = BusinessContextEngine(store_id=state.store_id, db_path=state.db_path)
        prod_res = engine.products.resolve_product(state.extracted_entity)
        if prod_res.status == BusinessStatus.FOUND:
            target_sku = prod_res.data.get("sku_id")

    if state.intent == "price_update":
        if not target_sku:
            return {
                "direct_reply": (
                    "Which **product or SKU** would you like to reprice? "
                    "(For example: *Update price for SKU-002 to 310* or *Reprice SKU-002 to 15% margin*.)"
                )
            }
        engine = BusinessContextEngine(store_id=state.store_id, db_path=state.db_path)
        stk_res = engine.inventory.get_stock(target_sku)
        inv_item = stk_res.data if isinstance(stk_res.data, dict) else {}
        unit_cost = float(inv_item.get("unit_cost_lkr") or 0.0)
        current_price = float(inv_item.get("selling_price_lkr") or 0.0)
        target_price = float(state.extracted_qty) if state.extracted_qty else (round(unit_cost / 0.85, 2) if unit_cost > 0 else 0.0)
        if target_price <= 0:
            return {
                "direct_reply": f"What **new selling price (LKR)** should I set for **{target_sku}**?"
            }
        if state.confirmed_write:
            res = engine.inventory.update_price(
                target_sku,
                new_price=target_price,
                notes="Confirmed via Copilot HITL gate",
                actor="copilot_hitl",
            )
            return {
                "direct_reply": res.message or f"Updated **{target_sku}** selling price to **LKR {target_price:,.2f}**.",
                "tool_results": state.tool_results + [res.model_dump()],
            }
        pending = {
            "action_type": "price_update",
            "intent": "price_update",
            "sku_id": target_sku,
            "product_name": inv_item.get("product_name") or target_sku,
            "current_price_lkr": current_price,
            "new_price_lkr": target_price,
            "requires_approval": True,
            "message": state.cleaned_message,
        }
        return {
            "pending_action": pending,
            "direct_reply": (
                f"**Confirmation Required:** Reprice **{inv_item.get('product_name') or target_sku} ({target_sku})** "
                f"from LKR {current_price:,.2f} to **LKR {target_price:,.2f}**? Click **Confirm & Update Price** to apply."
            ),
        }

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


def result_validation_node(state: CopilotState) -> Dict[str, Any]:
    """Validates retrieved tool outputs and attaches data-grounding metadata."""
    tools_exec = list(state.tools_executed)
    validated_at = datetime.now(timezone.utc).isoformat()
    statuses = [str(r.get("status") or "") for r in (state.tool_results or []) if isinstance(r, dict)]
    has_error = any(s == BusinessStatus.VALIDATION_ERROR.value for s in statuses)
    report = {
        "validated": not has_error,
        "result_count": len(state.tool_results or []),
        "statuses": statuses,
        "validated_at": validated_at,
        "supervisor_branch": state.supervisor_branch,
    }
    return {"validation_report": report, "tools_executed": tools_exec}


def audit_memory_update_node(state: CopilotState) -> Dict[str, Any]:
    """Updates structured session context references for follow-up queries."""
    ctx = dict(state.session_context or {})
    cls_dict = state.intent_classification or {}
    ctx["last_intent"] = cls_dict.get("intent") or state.intent
    ctx["last_branch"] = state.supervisor_branch
    if state.extracted_sku:
        ctx["selected_product"] = state.extracted_sku
    if state.tool_results:
        ctx["last_tool_count"] = len(state.tool_results)
        analyzed: List[Dict[str, str]] = []
        for tr in state.tool_results:
            if not isinstance(tr, dict):
                continue
            etype = tr.get("entity_type")
            if etype:
                ctx["last_entity_type"] = etype
            data = tr.get("data")
            if isinstance(data, dict):
                if etype == "product_context" and isinstance(data.get("product"), dict):
                    p = data["product"]
                    if p.get("sku_id"):
                        ctx["selected_product"] = str(p["sku_id"])
                        analyzed.append({"sku_id": str(p["sku_id"]), "product_name": str(p.get("product_name") or "")})
                elif isinstance(data.get("value"), list):
                    for row in data["value"][:10]:
                        if isinstance(row, dict) and row.get("sku_id"):
                            analyzed.append({"sku_id": str(row["sku_id"]), "product_name": str(row.get("product_name") or "")})
            elif isinstance(data, list):
                for row in data[:10]:
                    if isinstance(row, dict) and row.get("sku_id"):
                        analyzed.append({"sku_id": str(row["sku_id"]), "product_name": str(row.get("product_name") or "")})
        if analyzed:
            ctx["last_analyzed_products"] = analyzed[:10]
    return {"session_context": ctx, "audit_logged": True}


def _route_after_guardrail(state: CopilotState) -> Literal["context_loader", "end"]:
    return "context_loader" if state.is_safe else "end"


def _route_after_validate(state: CopilotState) -> Literal["clarify", "write_gate", "audit_memory"]:
    if state.ambiguous_candidates or state.supervisor_branch == "CLARIFY":
        return "clarify"
    if state.intent in _WRITE_INTENTS:
        return "write_gate"
    return "audit_memory"


def build_copilot_graph():
    """Builds and compiles the supervisor-routed LangGraph StateGraph for the StockWise Copilot."""
    workflow = StateGraph(CopilotState)
    workflow.add_node("guardrail_check", guardrail_node)
    workflow.add_node("context_loader", context_loader_node)
    workflow.add_node("classify", classify_node)
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("retrieve_context", retrieve_context_node)
    workflow.add_node("result_validation", result_validation_node)
    workflow.add_node("clarify", ambiguity_clarify_node)
    workflow.add_node("write_gate", write_approval_gate_node)
    workflow.add_node("audit_memory", audit_memory_update_node)

    workflow.set_entry_point("guardrail_check")
    workflow.add_conditional_edges(
        "guardrail_check",
        _route_after_guardrail,
        {"context_loader": "context_loader", "end": END},
    )
    workflow.add_edge("context_loader", "classify")
    workflow.add_edge("classify", "supervisor")
    workflow.add_edge("supervisor", "retrieve_context")
    workflow.add_edge("retrieve_context", "result_validation")
    workflow.add_conditional_edges(
        "result_validation",
        _route_after_validate,
        {"clarify": "clarify", "write_gate": "write_gate", "audit_memory": "audit_memory"},
    )
    workflow.add_edge("clarify", "audit_memory")
    workflow.add_edge("write_gate", "audit_memory")
    workflow.add_edge("audit_memory", END)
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
    session_context: Optional[Dict[str, Any]] = None,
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
        session_context=session_context or {},
    )
    return _COPILOT_GRAPH.invoke(initial.model_dump())
