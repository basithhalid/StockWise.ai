"""
tests/test_cross_domain_reasoning.py
Verifies the deterministic Cross-Domain Causal Reasoning Engine, PrivacyShield
sanitization of causal insights, and end-to-end offline + mocked cloud synthesis.
"""

from pathlib import Path
import pandas as pd

from src.agent.orchestrator import chat_with_stockwise_agent
from src.agent.privacy import PrivacyShield
from src.backend import db as db_mod
from src.domain.causal_engine import CausalReasoningEngine


def _seed_store(tmp_path: Path) -> str:
    db_path = str(tmp_path / "causal.db")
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


def test_causal_engine_detects_cross_domain_conflicts(tmp_path: Path):
    db_path = _seed_store(tmp_path)
    res = CausalReasoningEngine(db_path=db_path).analyze(
        store_state={"optimized_items": [{"sku_id": "SKU-002"}]}
    )
    assert res.entity_type == "cross_domain_insights"
    insights = res.data.get("value") or []
    assert len(insights) >= 1
    rule_codes = {i["rule_code"] for i in insights}
    assert any(
        code in rule_codes
        for code in (
            "DEFICIT_LOW_MARGIN",
            "DEFICIT_EXPIRY_HOLD",
            "DEFICIT_SUPPLIER_FAILOVER",
            "DEFICIT_SUPPLIER_OOS",
            "CLASS_A_BUDGET_SQUEEZE",
            "OVERSTOCK_DECLINING_TRAP",
        )
    )
    first = insights[0]
    assert first["cause"] and first["constraint"] and first["recommended_action"]


def test_causal_insights_sanitized_by_privacy_shield(tmp_path: Path):
    db_path = _seed_store(tmp_path)
    res = CausalReasoningEngine(db_path=db_path).analyze()
    state = {
        "deficits": [{"sku_id": "SKU-001", "product_name": "Anchor Full Cream Milk Powder 400g"}],
        "optimized_items": [],
        "overstock_items": [],
        "expiry_alerts": [],
        "demand_trends": [],
        "profitability_report": [],
        "supplier_quotes": [],
    }
    _, fwd_map, _ = PrivacyShield.mask_state_for_llm(state)
    sanitized = PrivacyShield.sanitize_tool_results([res.model_dump()], fwd_map)
    assert "impact_score" not in sanitized
    assert "total_overstock_capital_lkr" not in sanitized
    assert "Anchor Full Cream Milk Powder 400g" not in sanitized


def test_chat_cross_domain_reasoning_offline_and_cloud(tmp_path: Path, monkeypatch):
    import sys
    import types

    db_path = _seed_store(tmp_path)
    monkeypatch.setenv("STOCKWISE_DB_PATH", db_path)

    offline = chat_with_stockwise_agent(
        "What should I fix first across my store?",
        {"expiry_alerts": [], "deficits": [], "overstock_items": [], "demand_trends": [], "profitability_report": [], "optimized_items": []},
        strict_offline_mode=True,
    )
    assert offline["intent"] == "causal_reasoning"
    assert "Cross-Domain Causal Insights" in offline["reply"]
    assert "Constraint:" in offline["reply"]

    captured = []
    from src.agent import orchestrator
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setattr(orchestrator, "_GEMINI_COOLDOWN_UNTIL", 0.0)

    class _FakeModels:
        def generate_content(self, model, contents, config=None):
            captured.append(contents)
            return types.SimpleNamespace(text="Prioritize repricing low-margin deficits and clearing near-expiry stock first.")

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

    cloud = chat_with_stockwise_agent(
        "What should I fix first across my store?",
        {"expiry_alerts": [], "deficits": [], "overstock_items": [], "demand_trends": [], "profitability_report": [], "optimized_items": []},
        strict_offline_mode=False,
    )
    assert cloud["is_live"] is True
    assert "cross_domain_insights" in captured[0]
