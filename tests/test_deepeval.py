"""
tests/test_deepeval.py
Offline DeepEval BaseMetric tests, mocked GeminiDeepEvalJudge tests, and opt-in live Gemini judge tests.
"""

from __future__ import annotations

import os
import types
import pytest
from pydantic import BaseModel


def test_gemini_deepeval_judge_text_and_schema(monkeypatch):
    from evals.deepeval_judge import GeminiDeepEvalJudge, configure_deepeval_env

    configure_deepeval_env()
    assert os.environ.get("DEEPEVAL_TELEMETRY_OPT_OUT") == "YES"
    assert os.environ.get("CONFIDENT_METRIC_LOGGING_VERBOSE") == "0"

    class _ScoreSchema(BaseModel):
        score: float
        reason: str

    class _FakeLLM:
        def invoke(self, prompt):
            return types.SimpleNamespace(content="Plain judge response")

        async def ainvoke(self, prompt):
            return types.SimpleNamespace(content="Async plain judge response")

        def with_structured_output(self, schema):
            class _Structured:
                def invoke(self, prompt):
                    return schema(score=0.9, reason="Grounded in context")

                async def ainvoke(self, prompt):
                    return schema(score=0.85, reason="Async grounded")

            return _Structured()

    judge = GeminiDeepEvalJudge(model_name="gemini-2.5-flash", api_key="fake-test-key")
    monkeypatch.setattr(judge, "load_model", lambda: _FakeLLM())

    assert judge.get_model_name() == "gemini/gemini-2.5-flash"
    assert judge.generate("Evaluate this") == "Plain judge response"
    structured = judge.generate("Score this", schema=_ScoreSchema)
    assert isinstance(structured, _ScoreSchema)
    assert structured.score == 0.9


def test_gemini_deepeval_judge_requires_api_key(monkeypatch):
    from evals import deepeval_judge

    monkeypatch.setattr(
        deepeval_judge,
        "_resolve_default_key_and_model",
        lambda: (None, "gemini-3.5-flash-lite"),
    )
    judge = deepeval_judge.GeminiDeepEvalJudge(model_name="gemini-3.5-flash-lite", api_key=None)
    with pytest.raises(RuntimeError, match="API key"):
        judge.load_model()


@pytest.mark.asyncio
async def test_gemini_deepeval_judge_async_and_json_fallback(monkeypatch):
    from evals.deepeval_judge import GeminiDeepEvalJudge

    class _ScoreSchema(BaseModel):
        score: float
        reason: str

    class _FallbackLLM:
        def invoke(self, prompt):
            return types.SimpleNamespace(
                content='```json\n{"score": 0.75, "reason": "Fallback JSON"}\n```'
            )

        async def ainvoke(self, prompt):
            return types.SimpleNamespace(content="Async plain judge response")

        def with_structured_output(self, schema):
            class _Structured:
                def invoke(self, prompt):
                    raise ValueError("structured output unsupported")

                async def ainvoke(self, prompt):
                    return schema(score=0.85, reason="Async grounded")

            return _Structured()

    judge = GeminiDeepEvalJudge(model_name="gemini-2.5-flash", api_key="fake-test-key")
    monkeypatch.setattr(judge, "load_model", lambda: _FallbackLLM())

    assert await judge.a_generate("Evaluate async") == "Async plain judge response"
    async_structured = await judge.a_generate("Score async", schema=_ScoreSchema)
    assert isinstance(async_structured, _ScoreSchema)
    assert async_structured.score == 0.85

    fallback_structured = judge.generate("Score fallback", schema=_ScoreSchema)
    assert isinstance(fallback_structured, _ScoreSchema)
    assert fallback_structured.score == 0.75
    assert fallback_structured.reason == "Fallback JSON"
