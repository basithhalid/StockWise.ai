"""
src/agent/orchestrator.py
Google Gemini 1.5 Flash trade-off synthesis and tool orchestrator.
"""

import os
from dotenv import load_dotenv

load_dotenv()


def generate_tradeoff_rationale(budget_lkr: float, deficits: list, allocation_plan: dict) -> str:
    """
    Generates plain-language explanations of supplier choices and budget trade-offs using Gemini 1.5 Flash.
    Falls back gracefully if GEMINI_API_KEY is not configured.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    spent = allocation_plan.get("total_spent_lkr", 0.0)
    items = allocation_plan.get("items", [])

    if not api_key:
        return (
            f"Restock Plan: Allocated LKR {spent:,.2f} of available LKR {budget_lkr:,.2f}. "
            f"Optimized {len(items)} items using deterministic knapsack allocation strictly within budget."
        )

    try:
        from langchain.chat_models import init_chat_model
        from langchain_core.messages import SystemMessage, HumanMessage

        llm = init_chat_model(
            model="gemini-3.5-flash-lite",
            model_provider="google-genai",
            temperature=0,
        )

        prompt = f"""
        Store Purchasing Budget: LKR {budget_lkr:,.2f}
        Total Spent: LKR {spent:,.2f}
        Identified Deficits: {len(deficits)} items
        Allocated Items: {items}

        Explain the replenishment choices to the store manager in 2-3 sentences:
        - Note priority items covered.
        - Note any supplier switch or budget limitations.
        """

        res = llm.invoke([
            SystemMessage(content="You are the StockWise AI procurement assistant for retail grocery stores."),
            HumanMessage(content=prompt)
        ])
        return res.content.strip()

    except Exception as e:
        return f"Plan drafted: LKR {spent:,.2f} allocated within budget. (Synthesis note: {str(e)})"
