"""
evals/deepeval_judge.py
Google Gemini DeepEvalBaseLLM adapter with offline telemetry opt-out.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Any, Optional, Tuple, Type

from pydantic import BaseModel


def configure_deepeval_env() -> None:
    """Disables DeepEval telemetry/network logging before importing deepeval."""
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    os.environ.setdefault("CONFIDENT_METRIC_LOGGING_VERBOSE", "0")


configure_deepeval_env()

from deepeval.models import DeepEvalBaseLLM  # noqa: E402


def _resolve_default_key_and_model() -> Tuple[Optional[str], str]:
    from src.agent.orchestrator import _get_api_key_and_model

    return _get_api_key_and_model()


def _extract_text(content: Any) -> str:
    from src.agent.orchestrator import _extract_llm_text

    return _extract_llm_text(content)


def _coerce_schema(raw: Any, schema: Type[BaseModel]) -> BaseModel:
    if isinstance(raw, schema):
        return raw
    if isinstance(raw, dict):
        return schema.model_validate(raw)
    text = _extract_text(getattr(raw, "content", raw))
    match = re.search(r"\{.*\}", text, re.DOTALL)
    payload = match.group(0) if match else text
    return schema.model_validate(json.loads(payload))


class GeminiDeepEvalJudge(DeepEvalBaseLLM):
    """DeepEvalBaseLLM wrapper backed by StockWise AI's configured Google Gemini model."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        default_key, default_model = _resolve_default_key_and_model()
        self.api_key = api_key if api_key is not None else default_key
        self.model_name = (
            model_name
            or os.getenv("DEEPEVAL_GEMINI_MODEL")
            or default_model
        )
        self._client: Any = None

    def load_model(self) -> Any:
        if not self.api_key:
            raise RuntimeError(
                "Gemini API key is required for live DeepEval LLM-judge metrics. "
                "Set GOOGLE_API_KEY or GEMINI_API_KEY in src/.env or environment."
            )
        if self._client is None:
            from langchain_google_genai import ChatGoogleGenerativeAI

            self._client = ChatGoogleGenerativeAI(
                model=self.model_name,
                google_api_key=self.api_key,
                temperature=0.0,
            )
        return self._client

    def generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None) -> Any:
        model = self.load_model()
        if schema is not None:
            try:
                structured = model.with_structured_output(schema)
                res = structured.invoke(prompt)
                return _coerce_schema(res, schema)
            except Exception:
                raw = model.invoke(
                    f"{prompt}\n\nRespond strictly with valid JSON matching schema {schema.__name__}."
                )
                return _coerce_schema(raw, schema)
        res = model.invoke(prompt)
        return _extract_text(getattr(res, "content", res))

    async def a_generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None) -> Any:
        model = self.load_model()
        if schema is not None:
            try:
                structured = model.with_structured_output(schema)
                res = await structured.ainvoke(prompt)
                return _coerce_schema(res, schema)
            except Exception:
                return await asyncio.to_thread(self.generate, prompt, schema)
        try:
            res = await model.ainvoke(prompt)
            return _extract_text(getattr(res, "content", res))
        except Exception:
            return await asyncio.to_thread(self.generate, prompt, None)

    def get_model_name(self) -> str:
        return f"gemini/{self.model_name}"
