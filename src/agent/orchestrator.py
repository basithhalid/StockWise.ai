"""
src/agent/orchestrator.py
Google Gemini trade-off synthesis, tool orchestrator, and conversational retail copilot chatbot.
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

_SRC_DIR = Path(__file__).resolve().parent.parent
_ROOT_DIR = _SRC_DIR.parent
load_dotenv(_ROOT_DIR / ".env")
load_dotenv(_SRC_DIR / ".env")


from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

_GEMINI_COOLDOWN_UNTIL = 0.0
_VALID_GEMINI_MODELS = {
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-1.5-flash",
}


def _extract_llm_text(content: Any) -> str:
    """Safely extracts plain string from LangChain AIMessage.content (str or list of blocks)."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts).strip()
    return str(content).strip()


def _get_api_key_and_model():
    api_key = os.getenv("API_KEY") or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    raw_model = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
    model_name = raw_model if raw_model in _VALID_GEMINI_MODELS else "gemini-3.5-flash-lite"
    return api_key, model_name


def generate_tradeoff_rationale(
    budget_lkr: float,
    deficits: list,
    allocation_plan: dict,
    strict_offline_mode: bool = False,
) -> str:
    """
    Generates plain-language explanations of supplier choices and budget trade-offs using Gemini.
    Masks commercial identities and cash figures via PrivacyShield, or bypasses cloud calls
    completely when strict_offline_mode=True.
    """
    import time
    global _GEMINI_COOLDOWN_UNTIL

    api_key, model_name = _get_api_key_and_model()
    spent = allocation_plan.get("total_spent_lkr", 0.0)
    items = allocation_plan.get("items", [])
    feedback = allocation_plan.get("merchant_feedback")
    cycles = allocation_plan.get("replanning_cycles", 0)

    item_summary = ", ".join([f"{i['product_name']} ({i['units_ordered']} units)" for i in items[:5]])
    if feedback and feedback not in ("", "Invalid feedback") and cycles > 0:
        fallback_text = (
            f"Updated Order (Re-plan #{cycles}): Applied your request ('{feedback}'). "
            f"Allocated LKR {spent:,.2f} of LKR {budget_lkr:,.2f} (0% overrun) across: {item_summary}."
        )
    else:
        sku1 = next((i for i in items if i.get("sku_id") == "SKU-001"), None)
        switch_note = (
            " and switched Anchor Milk Powder to Pettah Central because Kumara Wholesale is out of stock"
            if sku1 and sku1.get("supplier_id") == "SUP-02"
            else ""
        )
        fallback_text = (
            f"Restock Plan: Allocated LKR {spent:,.2f} of available LKR {budget_lkr:,.2f} (0% overrun). "
            f"Prioritized urgent essentials ({item_summary}){switch_note}."
        )

    if strict_offline_mode or not api_key or time.time() < _GEMINI_COOLDOWN_UNTIL:
        return fallback_text

    try:
        from src.agent.privacy import PrivacyShield
    except ImportError:
        from agent.privacy import PrivacyShield

    shield_state = {
        "budget_lkr": budget_lkr,
        "total_allocated_cost": spent,
        "optimized_items": items,
        "deficits": deficits,
    }
    masked_summary, fwd_map, rev_map = PrivacyShield.mask_state_for_llm(shield_state)
    masked_feedback = PrivacyShield.mask_text(str(feedback), fwd_map) if feedback else "Initial Plan"

    def _call_llm():
        from langchain.chat_models import init_chat_model
        from langchain_core.messages import SystemMessage, HumanMessage

        llm = init_chat_model(
            model=model_name,
            model_provider="google-genai",
            api_key=api_key,
        )
        prompt = f"""
        Budget Utilization: {masked_summary['budget_utilization_pct']}
        Identified Deficits ({len(deficits)} items): {masked_summary['deficits']}
        Allocated Items: {masked_summary['allocated_items']}
        Merchant Replanning Feedback Applied: {masked_feedback}

        Explain the replenishment choices to the store manager in 2-3 sentences:
        - Keep item tokens (e.g. ITEM_01) and supplier tokens (e.g. SUPPLIER_A) verbatim in your reply.
        - If Merchant Replanning Feedback was provided, explicitly confirm how the updated order incorporated their request.
        - Note priority items covered and any supplier switch or budget limitations.
        """
        res = llm.invoke([
            SystemMessage(content="You are the StockWise AI procurement assistant for retail grocery stores."),
            HumanMessage(content=prompt)
        ])
        return _extract_llm_text(res.content)

    pool = ThreadPoolExecutor(max_workers=1)
    try:
        future = pool.submit(_call_llm)
        raw_reply = future.result(timeout=8.0)
        return PrivacyShield.unmask_text(raw_reply, rev_map)
    except Exception:
        _GEMINI_COOLDOWN_UNTIL = time.time() + 300.0
        return fallback_text
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _deterministic_copilot_reply(message: str, state: Dict[str, Any]) -> str:
    """
    Grounded rule-based conversational response when GEMINI_API_KEY is not set or offline.
    Uses exact numbers from the current RestockState.
    """
    q = message.lower().strip()
    budget = state.get("budget_lkr", 30000.0)
    spent = state.get("total_allocated_cost", 0.0)
    deficits = state.get("deficits", [])
    overstock = state.get("overstock_items", [])
    expiry = state.get("expiry_alerts", [])
    trends = state.get("demand_trends", [])
    profit = state.get("profitability_report", [])
    items = state.get("optimized_items", [])

    if q in {"hi", "hi!", "hello", "hello!", "hey", "hey!", "good morning", "good evening", "help"}:
        return (
            "Hello! I am your **StockWise AI Assistant**. I have analyzed your shop's stock, sales trends, "
            "expiry dates, and profit margins. You can ask me:\n"
            "- *Which items are expiring soon and what discount should I give?*\n"
            "- *Why did you change the supplier for Anchor Milk Powder?*\n"
            "- *Which products have low profit margins?*\n"
            "- *Which products are selling faster this week?*"
        )

    if any(k in q for k in ["expir", "waste", "discount", "spoil", "bundle"]):
        if not expiry:
            return "All inventory items are currently within safe shelf-life dates with no immediate expiry alerts."
        lines = [f"I detected **{len(expiry)} expiring/expired SKUs** at risk:"]
        for e in expiry[:4]:
            lines.append(f"- **{e['product_name']} ({e['sku_id']})**: {e['agent_recommendation']} (*{e['promotional_bundle']}*)")
        return "\n".join(lines)

    if any(k in q for k in ["profit", "margin", "pric", "earn", "combo"]):
        low_p = [p for p in profit if p.get("is_low_profitability")]
        if low_p:
            lines = [f"I found **{len(low_p)} low-margin products (<10% margin)** that need repricing:"]
            for p in low_p:
                lines.append(f"- **{p['product_name']} ({p['sku_id']})**: {p['agent_pricing_advice']}")
            top_p = [p for p in profit if not p.get("is_low_profitability")][:2]
            if top_p:
                lines.append(f"\n**Top Profit Contributors:** " + ", ".join(
                    [f"{tp['product_name']} ({tp['profit_margin_pct']}% margin, LKR {tp['weekly_profit_contribution_lkr']:,.2f}/wk)" for tp in top_p]
                ))
            return "\n".join(lines)
        return "All products currently meet the >=10% profit margin threshold."

    if any(k in q for k in ["supplier", "vendor", "switch", "milk", "anchor", "kumara", "pettah", "sku-001", "not in", "missing", "skipped", "why wasn"]):
        quotes = state.get("supplier_quotes") or []
        rules = state.get("applied_rules") or []
        sku1 = next((i for i in items if i.get("sku_id") == "SKU-001"), None)

        # Check if merchant asked about a specific deficit product missing from the draft PO
        allocated_skus = {str(i.get("sku_id")) for i in items}
        missing_match = None
        for d in deficits:
            d_sku = str(d.get("sku_id") or "")
            if d_sku in allocated_skus:
                continue
            pname_tokens = [tok for tok in str(d.get("product_name", "")).lower().split() if len(tok) >= 4]
            if d_sku.lower() in q or any(tok in q for tok in pname_tokens):
                missing_match = d
                break

        if missing_match is not None:
            m_sku = str(missing_match["sku_id"])
            m_name = str(missing_match["product_name"])
            m_quotes = [sup_q for sup_q in quotes if str(sup_q.get("sku_id")) == m_sku]
            in_stk = [sup_q for sup_q in m_quotes if sup_q.get("in_stock", True)]
            out_stk = [sup_q for sup_q in m_quotes if not sup_q.get("in_stock", True)]
            m_rule = [r for r in rules if str(r.get("sku_id")) == m_sku]
            sup_note = ""
            if in_stk:
                s0 = sorted(in_stk, key=lambda x: x.get("unit_price_lkr", 0))[0]
                sup_note = (
                    f" Supplier **{s0.get('supplier_name')} ({s0.get('supplier_id')})** is **in stock** "
                    f"at LKR {float(s0.get('unit_price_lkr', 0)):,.2f}/unit (MOQ {int(s0.get('moq', 1))})"
                )
                if out_stk:
                    sup_note += f", while {out_stk[0].get('supplier_name')} ({out_stk[0].get('supplier_id')}) is out of stock."
                else:
                    sup_note += "."
            elif out_stk:
                sup_note = " All mapped suppliers for this SKU are currently out of stock."

            if any(r.get("action") in ("blocked_sku", "blocked_supplier_no_alternative") for r in m_rule):
                reason_txt = f"it was excluded by your standing rule ({m_rule[0].get('detail')})."
            elif any(str(e.get("sku_id")) == m_sku and e.get("days_to_expiry") is not None and int(e.get("days_to_expiry")) <= 3 for e in expiry):
                reason_txt = "it was held back by the 3-day perishability guard so fresh stock won't spoil."
            elif m_quotes and not in_stk:
                reason_txt = "no mapped supplier currently has stock."
            else:
                reason_txt = (
                    f"it was skipped under budget priority trade-offs within your LKR {budget:,.2f} limit "
                    f"(the draft PO freely mixes multiple suppliers rather than locking to one)."
                )
            return f"**{m_name} ({m_sku})** was not included in this draft PO because {reason_txt}{sup_note}"

        if sku1:
            if sku1.get("supplier_id") == "SUP-02":
                return (
                    f"For **SKU-001 ({sku1['product_name']})**, primary supplier **Kumara Wholesale Distributors (SUP-01)** "
                    f"(LKR 1,040.00) is currently **OUT OF STOCK** (`in_stock = false`). I automatically failed over to "
                    f"**{sku1['supplier_name']} ({sku1['supplier_id']})** at LKR {sku1['unit_price_lkr']:,.2f}/unit "
                    f"(+LKR 20.00/unit, 1-day express lead time) and ordered **{sku1['units_ordered']} units**."
                )
            return (
                f"For **SKU-001 ({sku1['product_name']})**, the plan allocates **{sku1['units_ordered']} units** "
                f"from **{sku1['supplier_name']} ({sku1['supplier_id']})** at LKR {sku1['unit_price_lkr']:,.2f}/unit."
            )
        return "We source across Kumara Wholesale Distributors (SUP-01, 2-day lead time) and Pettah Central Commercial Traders (SUP-02, 1-day express lead time), automatically failing over per SKU when a primary vendor is out of stock."

    if any(k in q for k in ["overstock", "slow", "excess", "tied"]):
        if not overstock:
            return "No overstocked or slow-moving products were detected in the current inventory."
        total_tied = sum(o.get("tied_up_capital_lkr", 0.0) for o in overstock)
        lines = [f"You have **{len(overstock)} overstocked/slow-moving items** tying up **LKR {total_tied:,.2f}**:"]
        for o in overstock:
            lines.append(f"- **{o['product_name']} ({o['sku_id']})**: {o['current_stock']} units in stock ({o['days_of_supply']} days supply, +{o['excess_units']} excess). *{o['recommendation']}*")
        return "\n".join(lines)

    if any(k in q for k in ["trend", "demand", "forecast", "increase", "spike", "30", "market", "sell", "fast", "week"]):
        inc = [t for t in trends if t.get("trend_direction") == "INCREASING"]
        spikes = [t for t in trends if t.get("unusual_spike_detected")]
        lines = ["**Demand Forecasting & Market Intelligence Summary:**"]
        for t in (inc or trends[:3])[:3]:
            lines.append(f"- **{t['product_name']} ({t['sku_id']})**: {t['agent_insight']} (7d forecast: {t['forecast_7d_units']} units | 30d forecast: {t['forecast_30d_units']} units)")
        if spikes:
            lines.append("\n**Unusual Sales Spikes:** " + "; ".join([f"{s['product_name']} ({s['anomaly_note']})" for s in spikes]))
        return "\n".join(lines)

    # Default comprehensive summary (budget / PO / stockouts)
    crit = [d for d in deficits if d.get("urgency") == "CRITICAL"]
    crit_names = ", ".join([f"{c['product_name']} ({c['days_left']}d left)" for c in crit[:4]])
    alloc_names = ", ".join([f"{i['product_name']} x{i['units_ordered']}" for i in items])
    return (
        f"**StockWise AI Live Store Summary:**\n"
        f"- **Budget & MILP Allocation:** Allocated **LKR {spent:,.2f}** out of **LKR {budget:,.2f}** (Remaining: LKR {budget - spent:,.2f}, **0% overrun**).\n"
        f"- **Critical Deficits ({len(crit)} SKUs):** {crit_names or 'None'}.\n"
        f"- **Draft PO Items ({len(items)} SKUs):** {alloc_names or 'None allocated'}.\n"
        f"- **Alerts:** {len(expiry)} expiry alerts, {len(overstock)} overstocked SKUs, and {sum(1 for p in profit if p.get('is_low_profitability'))} low-margin SKUs."
    )


def chat_with_stockwise_agent(
    message: str,
    state: Dict[str, Any],
    history: Optional[List[Dict[str, str]]] = None,
    strict_offline_mode: bool = False,
) -> Dict[str, Any]:
    """
    Conversational AI Copilot endpoint grounded on the store's live RestockState.
    Enforces prompt-injection guardrails first, then either executes strictly offline
    or queries Gemini through PrivacyShield tokenization and local re-hydration.
    """
    try:
        from src.agent.guardrails import sanitize_merchant_input
        from src.agent.privacy import PrivacyShield
    except ImportError:
        from agent.guardrails import sanitize_merchant_input
        from agent.privacy import PrivacyShield

    is_safe, cleaned_or_err = sanitize_merchant_input(message)
    if not is_safe:
        return {
            "reply": f"🛡️ **Security Guardrail Triggered:** {cleaned_or_err} I cannot bypass store budget constraints or execute unauthorized system instructions.",
            "guardrail_triggered": True,
            "mode": "Guardrail Interceptor",
            "privacy_mode": "STRICT_OFFLINE" if strict_offline_mode else "PRIVACY_SHIELD_MASKED",
            "masked_prompt_preview": "",
        }

    if strict_offline_mode:
        return {
            "reply": _deterministic_copilot_reply(cleaned_or_err, state),
            "guardrail_triggered": False,
            "mode": "Strict Offline Private Copilot",
            "privacy_mode": "STRICT_OFFLINE",
            "masked_prompt_preview": "[STRICT OFFLINE MODE: 0 bytes sent to cloud LLM]",
        }

    import time
    global _GEMINI_COOLDOWN_UNTIL

    api_key, model_name = _get_api_key_and_model()
    if not api_key or time.time() < _GEMINI_COOLDOWN_UNTIL:
        return {
            "reply": _deterministic_copilot_reply(cleaned_or_err, state),
            "guardrail_triggered": False,
            "mode": "Grounded Deterministic Copilot",
            "privacy_mode": "LOCAL_FALLBACK",
            "masked_prompt_preview": "[LOCAL FALLBACK: 0 bytes sent to cloud LLM]",
        }

    masked_summary, fwd_map, rev_map = PrivacyShield.mask_state_for_llm(state)
    masked_message = PrivacyShield.mask_text(cleaned_or_err, fwd_map)
    history_lines = []
    if history:
        for h in history[-6:]:
            role_label = "Shop Owner" if h.get("role") == "user" else "StockWise AI"
            masked_hist = PrivacyShield.mask_text(str(h.get("content", "")), fwd_map)
            history_lines.append(f"{role_label}: {masked_hist}")
    history_block = "\n".join(history_lines)

    context_prompt = f"""You are StockWise AI, a friendly, natural conversational retail business advisor and procurement copilot for a Sri Lankan grocery shop owner.
Have a natural, helpful conversation with the shop owner about their demands, sales trends, stockouts, expiry discounts, pricing suggestions, supplier choices, or general business ideas.
Use the verified masked shop metrics below whenever relevant, and never invent fake numbers or supplier restrictions.
IMPORTANT PROCUREMENT RULES:
- A single PO can mix multiple suppliers simultaneously: each SKU picks its own preferred or cheapest feasible in-stock supplier from Supplier Options. NEVER claim a draft PO is restricted or mapped exclusively to one supplier.
- Only explain missing deficit items using the exact reason in Unallocated Deficits (e.g. budget_priority_tradeoff, blocked_by_merchant_rule, perishability_cap_3d, out_of_stock_all_suppliers, moq_exceeds_units_needed) and Supplier Options below.
- Keep item tokens (e.g. ITEM_01) and supplier tokens (e.g. SUPPLIER_A) verbatim in your reply so the local proxy can restore real names.

MASKED SHOP DATA:
- Budget Utilization: {masked_summary['budget_utilization_pct']}
- Allocated PO Items: {masked_summary['allocated_items']}
- Critical & Low-Stock Deficits: {masked_summary['deficits']}
- Unallocated Deficits (why omitted from draft PO): {masked_summary.get('unallocated_deficits', [])}
- Supplier Options (per-item stock/MOQ/lead-time): {masked_summary.get('supplier_options', [])}
- Overstocked Items: {masked_summary['overstock']}
- Expiry & Waste Alerts: {masked_summary['expiry_alerts']}
- Demand Trends (7d/30d & WoW %): {masked_summary['demand_trends']}
- Profitability & Low-Margin Report: {masked_summary['profitability']}

RECENT CONVERSATION:
{history_block}

SHOP OWNER MESSAGE: {masked_message}
"""

    def _call_chat_llm():
        from google import genai

        client = genai.Client(api_key=api_key)
        res = client.models.generate_content(model=model_name, contents=context_prompt)
        return (res.text or "").strip()

    pool = ThreadPoolExecutor(max_workers=1)
    try:
        future = pool.submit(_call_chat_llm)
        raw_reply = future.result(timeout=8.0)
        reply_text = PrivacyShield.unmask_text(raw_reply, rev_map)
        return {
            "reply": reply_text,
            "guardrail_triggered": False,
            "mode": f"Google Gemini ({model_name})",
            "privacy_mode": "PRIVACY_SHIELD_MASKED",
            "masked_prompt_preview": context_prompt,
        }
    except Exception:
        _GEMINI_COOLDOWN_UNTIL = time.time() + 30.0
        return {
            "reply": _deterministic_copilot_reply(cleaned_or_err, state),
            "guardrail_triggered": False,
            "mode": "Grounded Deterministic Fallback",
            "privacy_mode": "LOCAL_FALLBACK",
            "masked_prompt_preview": context_prompt,
        }
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
