"""
tests/test_token_savings.py
Verifies Phases 1-5 token-saving optimizations:
1. Zero-token local fast-path for simple factual lookups
2. Pipe-delimited compact slice encoding (_encode_slice_compact)
3. ThinkingConfig(thinking_budget=0) on routine calls vs causal_reasoning
4. Snapshot-keyed local response cache (_CHAT_RESPONSE_CACHE)
"""

import json
from pathlib import Path
import sys
import types
import pandas as pd

from src.agent import orchestrator
from src.agent.orchestrator import _encode_slice_compact, chat_with_stockwise_agent
from src.backend import db as db_mod


def _seed_store(tmp_path: Path) -> str:
    db_path = str(tmp_path / "token_save.db")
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


def test_encode_slice_compact_saves_tokens_over_json():
    rows = [
        {"item": f"ITEM_{i:02d}", "category": "Dairy", "days_left": 1.8, "units_needed": 12, "urgency": "CRITICAL"}
        for i in range(1, 10)
    ]
    compact = _encode_slice_compact(rows)
    as_json = json.dumps(rows, separators=(",", ":"))
    assert "item|category|days_left|units_needed|urgency;" in compact
    assert "ITEM_01|Dairy|1.8|12|CRITICAL" in compact
    assert len(compact) < len(as_json) * 0.65


def test_fast_path_skips_gemini_while_reasoning_uses_gemini(tmp_path: Path, monkeypatch):
    db_path = _seed_store(tmp_path)
    monkeypatch.setenv("STOCKWISE_DB_PATH", db_path)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(orchestrator, "_GEMINI_COOLDOWN_UNTIL", 0.0)
    orchestrator._CHAT_RESPONSE_CACHE.clear()

    calls = []

    class _FakeModels:
        def generate_content(self, model, contents, config=None):
            calls.append((model, config))
            return types.SimpleNamespace(
                text="Prioritize **ITEM_01** clearance.",
                usage_metadata={"prompt_token_count": 90, "candidates_token_count": 10, "total_token_count": 100},
            )

    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = lambda api_key=None: types.SimpleNamespace(models=_FakeModels())
    fake_types = types.ModuleType("google.genai.types")
    fake_types.GenerateContentConfig = lambda **kw: types.SimpleNamespace(**kw)
    fake_types.ThinkingConfig = lambda **kw: types.SimpleNamespace(**kw)
    fake_genai.types = fake_types
    fake_google = types.ModuleType("google")
    fake_google.genai = fake_genai
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)

    empty_state = {
        "expiry_alerts": [],
        "deficits": [],
        "overstock_items": [],
        "demand_trends": [],
        "profitability_report": [],
        "optimized_items": [],
        "supplier_quotes": [],
    }

    # 1. Factual lookups hit 0-token local fast-path
    for q in ("What is my inventory valuation?", "Which products are selling the fastest?", "List all my suppliers"):
        res = chat_with_stockwise_agent(q, dict(empty_state), strict_offline_mode=False)
        assert res["mode"] == "Local Deterministic Fast-Path"
        assert res["is_live"] is False
    assert len(calls) == 0

    # 2. Expiry query calls Gemini with thinking_budget=0, and 2nd identical call hits cache
    exp_state = dict(
        empty_state,
        expiry_alerts=[
            {
                "sku_id": "SKU-001",
                "product_name": "Anchor Full Cream Milk Powder 400g",
                "current_stock": 6,
                "at_risk_units": 2,
                "days_to_expiry": 3,
                "recommended_discount_pct": 20,
                "alert_level": "3-DAY HIGH ALERT",
            }
        ],
    )
    live1 = chat_with_stockwise_agent("Which items are expiring soon?", exp_state, strict_offline_mode=False)
    assert live1["is_live"] is True
    assert len(calls) == 1
    assert calls[0][1].thinking_config.thinking_budget == 0

    cached2 = chat_with_stockwise_agent("Which items are expiring soon?", exp_state, strict_offline_mode=False)
    assert cached2["mode"] == "Cached Copilot Response (0 tokens)"
    assert cached2["is_live"] is False
    assert len(calls) == 1

    # 3. Changing state invalidates cache
    changed_state = dict(exp_state, total_allocated_cost=5500.0)
    live3 = chat_with_stockwise_agent("Which items are expiring soon?", changed_state, strict_offline_mode=False)
    assert live3["is_live"] is True
    assert len(calls) == 2

    # 4. Causal reasoning omits thinking_budget=0 cap
    causal = chat_with_stockwise_agent("What should I fix first across my store?", exp_state, strict_offline_mode=False)
    assert causal["is_live"] is True
    assert not hasattr(calls[-1][1], "thinking_config")
