"""
tests/test_chatbot_intelligence_evals.py
Comprehensive evaluation suite verifying that StockWise AI answers store business
questions using real SQLite/analytics tools rather than generic fallbacks.
"""

from pathlib import Path
import pandas as pd
import pytest

from src.agent.orchestrator import chat_with_stockwise_agent
from src.backend import db as db_mod


def _seed_store(tmp_path: Path) -> str:
    db_path = str(tmp_path / "intel_eval.db")
    root = Path(__file__).resolve().parent.parent
    inv_df = pd.read_csv(root / "data" / "sample_inventory.csv")
    sales_df = pd.read_csv(root / "data" / "sample_sales.csv")
    db_mod.init_db(db_path)
    db_mod.seed_suppliers_from_json(str(root / "data" / "sample_suppliers.json"), db_path=db_path)
    db_mod.sync_inventory_and_sales_from_records(
        inventory_records=inv_df.to_dict(orient="records"),
        sales_records=sales_df.to_dict(orient="records"),
        inventory_source="sample",
        sales_source="sample",
        db_path=db_path,
    )
    return db_path


_EMPTY_STATE = {
    "expiry_alerts": [],
    "deficits": [],
    "overstock_items": [],
    "demand_trends": [],
    "profitability_report": [],
    "optimized_items": [],
    "supplier_quotes": [],
}


@pytest.mark.parametrize(
    "question,expected_substr",
    [
        ("Which products are selling the fastest?", "Fastest-Selling Products"),
        ("What are my slowest-selling products?", "Slowest-Selling Products"),
        ("Show me units sold per day for my items", "units/day"),
        ("Show ABC classification of my inventory", "Class A"),
        ("Which products have declining demand?", "Declining-Demand"),
        ("Which are my top revenue products?", "Top Revenue-Generating"),
        ("Which items are below safety stock?", "Deficits"),
        ("Which items are overstocked?", "Overstocked"),
        ("What is my inventory valuation and turnover?", "Cost Valuation"),
        ("Which items are expiring soon and what discount should I give?", "Expiry"),
        ("Which products have low profit margins?", "margin"),
        ("List all my suppliers", "Store Suppliers"),
        ("Show my procurement performance and order history", "Procurement Performance"),
        ("What should I reorder right now?", "Deficits"),
    ],
)
def test_business_questions_return_grounded_data_not_generic_fallback(
    tmp_path: Path, monkeypatch, question: str, expected_substr: str
):
    db_path = _seed_store(tmp_path)
    monkeypatch.setenv("STOCKWISE_DB_PATH", db_path)

    res = chat_with_stockwise_agent(
        question,
        dict(_EMPTY_STATE),
        strict_offline_mode=True,
    )
    reply = res["reply"]
    assert res["guardrail_triggered"] is False
    assert "does not include information on which products are selling" not in reply.lower()
    assert expected_substr.lower() in reply.lower(), f"Question={question!r} got reply={reply!r}"
    assert len(res["tool_results"]) >= 1


def test_multiturn_followup_resolves_session_context(tmp_path: Path, monkeypatch):
    db_path = _seed_store(tmp_path)
    monkeypatch.setenv("STOCKWISE_DB_PATH", db_path)

    turn1 = chat_with_stockwise_agent(
        "How much SKU-001 stock is left?",
        dict(_EMPTY_STATE),
        strict_offline_mode=True,
    )
    assert "SKU-001" in turn1["reply"]
    sess = turn1.get("session_context") or {}
    assert sess.get("selected_product") == "SKU-001"

    turn2 = chat_with_stockwise_agent(
        "Which supplier carries it?",
        dict(_EMPTY_STATE),
        history=[
            {"role": "user", "content": "How much SKU-001 stock is left?"},
            {"role": "assistant", "content": turn1["reply"]},
        ],
        strict_offline_mode=True,
        session_context=sess,
    )
    assert turn2["guardrail_triggered"] is False
    assert "SKU-001" in turn2["reply"]


def test_privacy_shield_sanitize_tool_results_strips_prices_and_masks_names():
    from src.agent.privacy import PrivacyShield

    state = {
        "deficits": [{"sku_id": "SKU-001", "product_name": "Anchor Full Cream Milk Powder 400g", "unit_cost_lkr": 980.0}],
        "optimized_items": [],
        "overstock_items": [],
        "expiry_alerts": [],
        "demand_trends": [],
        "profitability_report": [],
        "supplier_quotes": [],
    }
    _, fwd_map, _ = PrivacyShield.mask_state_for_llm(state)
    raw_tools = [
        {
            "entity_type": "product_context",
            "status": "FOUND",
            "data": {
                "product": {"sku_id": "SKU-001", "product_name": "Anchor Full Cream Milk Powder 400g"},
                "inventory": {"current_stock": 5, "unit_cost_lkr": 980.0, "selling_price_lkr": 1150.0},
            },
        }
    ]
    sanitized = PrivacyShield.sanitize_tool_results(raw_tools, fwd_map)
    assert "ITEM_01" in sanitized
    assert "Anchor Full Cream" not in sanitized
    assert "980" not in sanitized
    assert "1150" not in sanitized
    assert "unit_cost_lkr" not in sanitized
    assert "selling_price_lkr" not in sanitized


def test_gemini_structured_classification_handles_schema_and_failover(monkeypatch):
    import sys
    import types
    from src.agent.copilot_graph import _try_gemini_structured_classification

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    calls = []

    class _FakeModels:
        def generate_content(self, model, contents, config=None):
            calls.append((model, config is not None))
            if model == "gemini-2.5-flash":
                raise RuntimeError("404 model not found")
            return types.SimpleNamespace(
                text='{"intent":"SALES_ANALYSIS","confidence":0.91,"required_data":["sales_records"],"required_tools":["AnalyticsService.get_sales_velocity_ranking"],"requires_approval":false,"reasoning_summary":"Velocity query"}'
            )

    class _FakeClient:
        def __init__(self, api_key=None):
            self.models = _FakeModels()

    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = _FakeClient
    fake_types = types.ModuleType("google.genai.types")
    fake_types.GenerateContentConfig = lambda **kw: kw
    fake_genai.types = fake_types
    fake_google = types.ModuleType("google")
    fake_google.genai = fake_genai
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)

    res = _try_gemini_structured_classification("how fast are my dairy items moving?")
    assert res is not None
    assert res.intent == "SALES_ANALYSIS"
    assert res.classification_source == "gemini_structured"
    assert calls[0] == ("gemini-2.5-flash", True)
    assert len(calls) >= 2


def test_supplier_rag_wired_into_copilot_chat(tmp_path: Path, monkeypatch):
    import sys
    import types

    db_path = _seed_store(tmp_path)
    monkeypatch.setenv("STOCKWISE_DB_PATH", db_path)

    class _FakeRAG:
        def query_terms(self, query: str, top_k: int = 3):
            return [{"supplier_id": "SUP-01", "content": "Net 14 credit terms on orders above LKR 25,000.", "score": 0.92}]

    fake_rag = types.ModuleType("src.backend.rag")
    fake_rag.SupplierRAG = _FakeRAG
    monkeypatch.setitem(sys.modules, "src.backend.rag", fake_rag)

    res = chat_with_stockwise_agent(
        "What are Kumara Wholesale's credit terms and volume discount policies?",
        dict(_EMPTY_STATE),
        strict_offline_mode=True,
    )
    assert "Net 14 credit terms" in res["reply"]
    assert any(tr.get("entity_type") == "supplier_policies" for tr in res["tool_results"])


def test_price_update_hitl_gate_and_endpoint(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient
    from src.ui.api import app

    db_path = _seed_store(tmp_path)
    monkeypatch.setenv("STOCKWISE_DB_PATH", db_path)

    preview = chat_with_stockwise_agent(
        "Update price for SKU-002 to 315",
        dict(_EMPTY_STATE),
        strict_offline_mode=True,
        confirmed_write=False,
    )
    pa = preview.get("pending_action") or {}
    assert pa.get("action_type") == "price_update"
    assert pa.get("sku_id") == "SKU-002"
    assert pa.get("new_price_lkr") == 315.0

    confirmed = chat_with_stockwise_agent(
        "Update price for SKU-002 to 315",
        dict(_EMPTY_STATE),
        strict_offline_mode=True,
        confirmed_write=True,
    )
    assert "315.00" in confirmed["reply"]

    client = TestClient(app)
    staff_resp = client.post(
        "/api/inventory/update-price",
        json={"sku_id": "SKU-002", "new_price_lkr": 320.0},
        headers={"X-StockWise-Role": "staff"},
    )
    assert staff_resp.status_code == 403

    owner_resp = client.post(
        "/api/inventory/update-price",
        json={"sku_id": "SKU-002", "new_price_lkr": 320.0},
    )
    assert owner_resp.status_code == 200
    assert owner_resp.json()["result"]["data"]["after_price_lkr"] == 320.0


def test_query_scoped_privacy_shield_slicing_at_scale():
    from src.agent.privacy import PrivacyShield

    deficits = [
        {"sku_id": f"SKU-{i:03d}", "product_name": f"Item {i:03d}", "category": "Groceries", "days_left": i, "units_needed": 5}
        for i in range(1, 25)
    ]
    state = {
        "deficits": deficits,
        "optimized_items": [],
        "overstock_items": [],
        "expiry_alerts": [],
        "demand_trends": [],
        "profitability_report": [],
        "supplier_quotes": [],
    }
    masked, fwd_map, _ = PrivacyShield.mask_state_for_llm(state, query_skus=["SKU-022"])
    target_tok = fwd_map["Item 022"]
    assert any(d["item"] == target_tok for d in masked["deficits"])


def test_persistent_session_pos_sale_and_expiry_promo(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient
    from src.agent.graph import create_stockwise_pipeline
    from src.ui import api as api_mod

    db_path = _seed_store(tmp_path)
    monkeypatch.setenv("STOCKWISE_DB_PATH", db_path)
    api_mod._LAST_ANALYZED_STATE.clear()

    db_mod.upsert_copilot_session("thread-persist", {"selected_product": "SKU-001"}, db_path=db_path)
    loaded = db_mod.get_copilot_session("thread-persist", db_path=db_path)
    assert loaded.get("selected_product") == "SKU-001"

    pipeline = create_stockwise_pipeline()
    assert pipeline is not None

    client = TestClient(api_mod.app)
    before = next(r for r in db_mod.list_inventory_items(db_path=db_path) if r["sku_id"] == "SKU-001")["current_stock"]
    sale_resp = client.post("/api/sales/record", json={"sku_id": "SKU-001", "units_sold": 2, "sale_date": "2026-12-04"})
    assert sale_resp.status_code == 200
    assert sale_resp.json()["inventory"]["after_stock"] == before - 2

    promo_resp = client.get("/api/expiry-promo")
    assert promo_resp.status_code == 200
    assert "promo_message" in promo_resp.json()


