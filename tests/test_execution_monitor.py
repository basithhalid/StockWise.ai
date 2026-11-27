"""
tests/test_execution_monitor.py
Tests real SSE execution streams, honest model health checks, real token usage tracking,
and chat tool execution metadata.
"""

from __future__ import annotations

import json
import sys
import types
from fastapi.testclient import TestClient

from src.agent import orchestrator
from src.agent.telemetry import build_model_usage, extract_genai_usage
from src.backend import db as db_mod
from src.agent import runner as runner_mod
from src.ui import api as api_mod
from src.ui.api import app

client = TestClient(app)


def _parse_sse_events(raw_text: str) -> list[dict]:
    events = []
    for block in raw_text.strip().split("\n\n"):
        lines = [line[5:].strip() for line in block.splitlines() if line.startswith("data:")]
        if lines:
            events.append(json.loads("\n".join(lines)))
    return events


def test_analyze_stream_emits_real_pipeline_steps_and_final_result(tmp_path, monkeypatch):
    test_db = str(tmp_path / "stream_stockwise.db")
    test_ckpt = str(tmp_path / "stream_ckpt.db")
    monkeypatch.setenv("STOCKWISE_DB_PATH", test_db)
    monkeypatch.setenv("STOCKWISE_CHECKPOINT_DB_PATH", test_ckpt)
    monkeypatch.setattr(db_mod, "DB_PATH", test_db)
    runner_mod.reset_shared_pipeline(test_ckpt)
    api_mod._LAST_ANALYZED_STATE.clear()

    try:
        res = client.post(
            "/api/analyze/stream",
            data={
                "budget_lkr": 30000.0,
                "planning_horizon_days": 7,
                "use_sample_data": True,
                "strict_offline_mode": True,
                "thread_id": "sse_plan_test",
            },
        )
        assert res.status_code == 200
        assert res.headers["content-type"].startswith("text/event-stream")

        events = _parse_sse_events(res.text)
        exec_ids = {ev["execution_id"] for ev in events}
        assert len(exec_ids) == 1

        completed_steps = [ev["step_id"] for ev in events if ev.get("event_type") == "tool_completed"]
        expected_order = [
            "inventory_analysis",
            "sales_history_retrieval",
            "demand_forecasting",
            "supplier_availability",
            "moq_evaluation",
            "budget_constraints",
            "allocation_optimization",
            "shopping_list_generation",
            "recommendation_validation",
        ]
        assert completed_steps == expected_order

        summary = next(ev for ev in events if ev.get("event_type") == "execution_summary")
        assert summary["products_analyzed"] > 0
        assert summary["products_recommended"] > 0
        assert summary["validation_status"] in ("CLEAN", "WARNINGS", "CRITICAL_FLAGS")

        final_ev = events[-1]
        assert final_ev["event_type"] == "final_result"
        assert final_ev["payload"]["current_node"] == "human_approval_gate"
        assert final_ev["payload"]["state"]["total_allocated_cost"] <= 30000.0
    finally:
        conn = getattr(runner_mod._SHARED_CHECKPOINTER, "conn", None)
        if conn is not None:
            conn.close()


def test_model_health_endpoint_honest_offline_online_and_degraded(monkeypatch):
    with orchestrator._HEALTH_LOCK:
        orchestrator._HEALTH_CACHE = None
        orchestrator._HEALTH_CACHE_AT = 0.0
        orchestrator._LAST_LIVE_OBSERVATION.update(
            {"status": None, "active_model": None, "detail": None, "observed_at": None}
        )

    # 1. No API key -> offline (never assumed online)
    monkeypatch.setattr(orchestrator, "_get_api_key_and_model", lambda: (None, "gemini-3.5-flash-lite"))
    res_off = client.get("/api/model-health?force=true")
    assert res_off.status_code == 200
    assert res_off.json()["status"] == "offline"
    assert res_off.json()["model"] == "gemini-3.5-flash-lite"

    # 2. Live probe succeeds -> online + last_successful_check populated
    class _FakeModels:
        def get(self, model: str):
            return types.SimpleNamespace(name=model)

    class _FakeClient:
        def __init__(self, api_key: str):
            self.models = _FakeModels()

    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = _FakeClient
    fake_google = types.ModuleType("google")
    fake_google.genai = fake_genai
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setattr(orchestrator, "_get_api_key_and_model", lambda: ("fake-key", "gemini-3.1-flash-lite"))

    res_on = client.get("/api/model-health?force=true")
    assert res_on.status_code == 200
    on_data = res_on.json()
    assert on_data["status"] == "online"
    assert on_data["provider"] == "Google Gemini"
    assert on_data["model"] == "gemini-3.1-flash-lite"
    assert on_data["last_successful_check"] is not None

    # 3. Rate limit on probe -> degraded
    class _RateLimitedModels:
        def get(self, model: str):
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

    fake_genai.Client = lambda api_key: types.SimpleNamespace(models=_RateLimitedModels())
    res_deg = client.get("/api/model-health?force=true")
    assert res_deg.status_code == 200
    assert res_deg.json()["status"] == "degraded"


def test_chat_stream_and_token_usage_honesty(tmp_path, monkeypatch):
    test_db = str(tmp_path / "chat_stream.db")
    test_ckpt = str(tmp_path / "chat_ckpt.db")
    monkeypatch.setenv("STOCKWISE_DB_PATH", test_db)
    monkeypatch.setenv("STOCKWISE_CHECKPOINT_DB_PATH", test_ckpt)
    monkeypatch.setattr(db_mod, "DB_PATH", test_db)
    runner_mod.reset_shared_pipeline(test_ckpt)
    api_mod._LAST_ANALYZED_STATE.clear()

    try:
        # 1. Offline chat -> usage_available is False (tokens not invented), tools_executed present
        off_res = client.post(
            "/api/chat/stream",
            json={
                "thread_id": "chat_sse_off",
                "message": "Which items are expiring soon?",
                "strict_offline_mode": True,
            },
        )
        assert off_res.status_code == 200
        off_events = _parse_sse_events(off_res.text)
        off_final = off_events[-1]["payload"]
        assert off_final["is_live"] is False
        assert off_final["model_usage"]["usage_available"] is False
        assert off_final["model_usage"]["total_tokens"] is None
        assert len(off_final["tools_executed"]) >= 4

        # 2. Live mocked Gemini chat with real usage_metadata + configured pricing
        monkeypatch.setenv("LLM_INPUT_COST_PER_1M", "0.10")
        monkeypatch.setenv("LLM_OUTPUT_COST_PER_1M", "0.40")
        monkeypatch.setattr(orchestrator, "_get_api_key_and_model", lambda: ("fake-key", "gemini-3.1-flash-lite"))
        monkeypatch.setattr(orchestrator, "_GEMINI_COOLDOWN_UNTIL", 0.0)

        class _FakeLiveModels:
            def generate_content(self, model: str, contents: str):
                return types.SimpleNamespace(
                    text="Check **ITEM_01** stock soon.",
                    usage_metadata=types.SimpleNamespace(
                        prompt_token_count=1240,
                        candidates_token_count=380,
                        total_token_count=1620,
                    ),
                )

        fake_genai = types.ModuleType("google.genai")
        fake_genai.Client = lambda api_key: types.SimpleNamespace(models=_FakeLiveModels())
        fake_google = types.ModuleType("google")
        fake_google.genai = fake_genai
        monkeypatch.setitem(sys.modules, "google", fake_google)
        monkeypatch.setitem(sys.modules, "google.genai", fake_genai)

        live_res = client.post(
            "/api/chat/stream",
            json={
                "thread_id": "chat_sse_off",
                "message": "Which items are expiring soon?",
                "strict_offline_mode": False,
            },
        )
        assert live_res.status_code == 200
        live_events = _parse_sse_events(live_res.text)
        live_final = live_events[-1]["payload"]
        assert live_final["is_live"] is True
        assert live_final["model_name"] == "gemini-3.1-flash-lite"
        usage = live_final["model_usage"]
        assert usage["usage_available"] is True
        assert usage["input_tokens"] == 1240
        assert usage["output_tokens"] == 380
        assert usage["total_tokens"] == 1620
        assert usage["estimated_cost"] == round((1240 / 1_000_000) * 0.10 + (380 / 1_000_000) * 0.40, 6)
        assert any(t["tool_name"] == "gemini.generate_content" for t in live_final["tools_executed"])

        # 3. Missing usage_metadata -> never invented
        no_meta_usage = extract_genai_usage(types.SimpleNamespace(text="hi"), model="gemini-3.1-flash-lite")
        assert no_meta_usage == build_model_usage(provider="Google Gemini", model="gemini-3.1-flash-lite")
        assert no_meta_usage["usage_available"] is False
        assert no_meta_usage["total_tokens"] is None
    finally:
        conn = getattr(runner_mod._SHARED_CHECKPOINTER, "conn", None)
        if conn is not None:
            conn.close()
