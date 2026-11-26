import os
from pathlib import Path
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage
from agent.tools import ALL_AGENT_TOOLS
from agent.prompts import SYSTEM_ORCHESTRATOR_PROMPT

_SRC_DIR = Path(__file__).resolve().parent
load_dotenv(_SRC_DIR.parent / ".env")
load_dotenv(_SRC_DIR / ".env")

def get_gemini_agent():
    """
    Initializes Gemini 1.5 Flash with tool-calling capabilities.
    """

    model_name = os.getenv("LLM_MODEL")
    model = init_chat_model(model_name=model_name,model_provider="google-genai",temperature=0)
    model_with_tools = model.bind(ALL_AGENT_TOOLS)
    return model_with_tools


def generate_tradeoff_rationale(
        budget_lkr: float,
        deficits: list,
        allocation_plan: dict
) -> str:
    """
    Uses Gemini to generate plain-language explanations of supplier trade-offs and prioritized items.
    """
    model_name = os.getenv("LLM_MODEL")
    model = init_chat_model(model_name=model_name, model_provider="google-genai", temperature=0)



    prompt = f"""
    Store Budget: LKR {budget_lkr:,.2f}
    Total Spent: LKR {allocation_plan.get('total_spent_lkr', 0):,.2f}
    Identified Deficits: {len(deficits)} items
    Allocated Items: {len(allocation_plan.get('items', []))} items

    Allocation Summary:
    {allocation_plan.get('items', [])}

    Task: Write a 2-3 sentence strategic rationale for the shop owner.
    - Mention which essential items were fully stocked.
    - Mention any supplier switches due to stockouts.
    - Mention if any low-priority items had to be postponed due to the budget cap.
    """

    response = model.invoke([
        SystemMessage(content=SYSTEM_ORCHESTRATOR_PROMPT),
        HumanMessage(content=prompt)
    ])

    return response.content
