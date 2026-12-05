"""
tests/test_copilot_v2_evals.py
Evaluations for Intelligent Business Copilot (Phases 2-5):
- Hybrid Pydantic intent classification & low-confidence safety
- Business Intelligence metrics & proactive alerts
- Read-only What-If Business Simulator
- 3-tier Business Preferences CRUD
- Evidence traceability, PrivacyShield, and FastAPI endpoints
"""

from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient

from src.agent.copilot_graph import IntentClassification, classify_intent_hybrid, run_copilot_routing
from src.agent.orchestrator import chat_with_stockwise_agent
from src.backend import db as db_mod
from src.domain.analytics_service import AnalyticsService
from src.forecasting.simulator import run_what_if_simulation
from src.ui.api import app


def _seed(tmp_path: Path) -> str:
    db_path = str(tmp_path / "v2_eval.db")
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


def test_hybrid_pydantic_intent_classifier_and_low_confidence_safety():
    legacy, cls = classify_intent_hybrid("What if my budget increases to LKR 40,000?", strict_offline_mode=True)
    assert isinstance(cls, IntentClassification)
    assert cls.intent == "WHAT_IF_SIMULATION"
    assert legacy == "what_if_simulation"
    assert cls.confidence >= 0.85

    _, cls_bi = classify_intent_hybrid("Which are my top 10 revenue-generating products?", strict_offline_mode=True)
    assert cls_bi.intent == "BUSINESS_INSIGHTS"

    _, cls_exp = classify_intent_hybrid("How can I reduce my expiry losses?", strict_offline_mode=True)
    assert cls_exp.intent == "EXPIRY_MANAGEMENT"

    _, cls_low = classify_intent_hybrid("hmm ok", strict_offline_mode=True)
    assert cls_low.confidence < 0.65
    assert cls_low.requires_approval is False


def test_business_intelligence_metrics_and_proactive_alerts(tmp_path: Path):
    db_path = _seed(tmp_path)
    svc = AnalyticsService(db_path=db_path)

    top_rev = svc.get_top_revenue_products(limit=5)
    assert top_rev.status.value == "FOUND"
    assert len(top_rev.data["value"]) == 5
    assert top_rev.data["calculation_method"]
    assert top_rev.data["data_timestamp"]

    val = svc.get_inventory_valuation_and_turnover()
    assert val.data["value"]["cost_valuation_lkr"] > 0
    assert val.data["value"]["retail_valuation_lkr"] >= val.data["value"]["cost_valuation_lkr"]

    poor = svc.get_poor_profitability_products()
    assert poor.status.value == "FOUND"
    assert len(poor.data["value"]) >= 1

    alerts = svc.get_proactive_alerts()
    assert alerts.status.value == "FOUND"
    assert any(a["category"] == "STOCKOUT_RISK" for a in alerts.data)


def test_what_if_simulator_is_read_only_and_computes_deltas(tmp_path: Path):
    db_path = _seed(tmp_path)
    inv = db_mod.list_inventory_items(db_path=db_path)
    sales = db_mod.list_sales_records(db_path=db_path)
    quotes = db_mod.compare_suppliers_for_skus([r["sku_id"] for r in inv], db_path=db_path)

    sim = run_what_if_simulation(
        inventory_records=inv,
        sales_records=sales,
        supplier_quotes=quotes,
        current_budget_lkr=15000.0,
        simulated_budget_lkr=40000.0,
        price_change_pct=10.0,
    )
    assert sim["is_simulated"] is True
    assert sim["simulated_scenario"]["allocated_cost_lkr"] <= 40000.0
    assert sim["financial_deltas"]["budget_delta_lkr"] == 25000.0
    # Verify live DB inventory was not modified
    assert db_mod.list_inventory_items(db_path=db_path) == inv


def test_business_preferences_crud_and_copilot_evidence(tmp_path: Path, monkeypatch):
    db_path = _seed(tmp_path)
    monkeypatch.setenv("STOCKWISE_DB_PATH", db_path)

    saved = db_mod.upsert_business_preference("preferred_milk_supplier", "SUP-02", category="supplier", db_path=db_path)
    assert saved["pref_key"] == "preferred_milk_supplier"
    prefs = db_mod.list_business_preferences(db_path=db_path)
    assert len(prefs) == 1
    assert db_mod.delete_business_preference("preferred_milk_supplier", db_path=db_path) is True

    routing = run_copilot_routing("What if my budget increases to LKR 40,000?", db_path=db_path, strict_offline_mode=True)
    assert routing["supervisor_branch"] == "WHAT_IF_SIMULATION"
    assert routing["audit_logged"] is True

    res = chat_with_stockwise_agent(
        "What is my inventory valuation?",
        {"deficits": [], "expiry_alerts": [], "overstock_items": [], "demand_trends": [], "profitability_report": [], "optimized_items": []},
        strict_offline_mode=True,
    )
    assert res["evidence_panel"]["calculation_summary"]
    assert res["ui_payload"]["kpis"]


def test_fastapi_alerts_and_preferences_endpoints(tmp_path: Path, monkeypatch):
    db_path = _seed(tmp_path)
    monkeypatch.setenv("STOCKWISE_DB_PATH", db_path)
    client = TestClient(app)

    r_alerts = client.get("/api/alerts")
    assert r_alerts.status_code == 200
    assert len(r_alerts.json()["alerts"]) >= 1

    r_save = client.post("/api/preferences", json={"pref_key": "budget_cap", "pref_value": "35000 LKR", "category": "budget"})
    assert r_save.status_code == 200
    assert client.get("/api/preferences").json()["preferences"][0]["pref_key"] == "budget_cap"
    assert client.delete("/api/preferences/budget_cap").json()["deleted"] is True
