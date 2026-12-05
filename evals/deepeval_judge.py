"""
evals/deepeval_judge.py
Google Gemini DeepEvalBaseLLM adapter with offline telemetry opt-out.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import warnings
from typing import Any, List, Optional, Tuple, Type

from pydantic import BaseModel

_FALLBACK_JUDGE_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
)


def configure_deepeval_env() -> None:
    """Disables DeepEval telemetry/network logging before importing deepeval."""
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    os.environ.setdefault("CONFIDENT_METRIC_LOGGING_VERBOSE", "0")
    warnings.filterwarnings(
        "ignore",
        message="There is no current event loop",
        category=DeprecationWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=".*fixed sampling defaults.*",
        category=UserWarning,
    )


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
        self._clients: dict[str, Any] = {}

    def _build_client(self, model_name: str) -> Any:
        if model_name in self._clients:
            return self._clients[model_name]
        from langchain_google_genai import ChatGoogleGenerativeAI

        kwargs: dict[str, Any] = {
            "model": model_name,
            "google_api_key": self.api_key,
            "max_retries": 1,
            "timeout": 25.0,
        }
        if "gemini-3" not in str(model_name):
            kwargs["temperature"] = 0.0
        client = ChatGoogleGenerativeAI(**kwargs)
        self._clients[model_name] = client
        return client

    def _candidate_models(self) -> List[str]:
        candidates = [self.model_name]
        for fallback in _FALLBACK_JUDGE_MODELS:
            if fallback not in candidates:
                candidates.append(fallback)
        return candidates

    def load_model(self) -> Any:
        if not self.api_key:
            raise RuntimeError(
                "Gemini API key is required for live DeepEval LLM-judge metrics. "
                "Set GOOGLE_API_KEY or GEMINI_API_KEY in src/.env or environment."
            )
        if self._client is None:
            self._client = self._build_client(self.model_name)
        return self._client

    @staticmethod
    def _is_retryable_quota_or_avail_error(exc: Exception) -> bool:
        err_text = str(exc)
        return any(tok in err_text for tok in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "404", "NOT_FOUND"))

    def _invoke_with_failover(
        self,
        prompt: str,
        schema: Optional[Type[BaseModel]] = None,
    ) -> Any:
        model = self.load_model()
        is_real_client = type(model).__module__.startswith("langchain_google_genai")
        candidates = self._candidate_models() if is_real_client else [self.model_name]
        last_err: Optional[Exception] = None

        for idx, candidate in enumerate(candidates):
            active_model = model if idx == 0 else self._build_client(candidate)
            try:
                if schema is not None:
                    try:
                        structured = active_model.with_structured_output(schema)
                        res = structured.invoke(prompt)
                        out = _coerce_schema(res, schema)
                    except Exception as inner_exc:
                        if is_real_client and self._is_retryable_quota_or_avail_error(inner_exc):
                            raise inner_exc
                        raw = active_model.invoke(
                            f"{prompt}\n\nRespond strictly with valid JSON matching schema {schema.__name__}."
                        )
                        out = _coerce_schema(raw, schema)
                else:
                    res = active_model.invoke(prompt)
                    out = _extract_text(getattr(res, "content", res))

                if idx > 0 and is_real_client:
                    self.model_name = candidate
                    self._client = active_model
                return out
            except Exception as exc:
                last_err = exc
                if not is_real_client:
                    raise
                continue
        if last_err is not None:
            raise last_err
        return ""

    def generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None) -> Any:
        return self._invoke_with_failover(prompt, schema=schema)

    async def a_generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None) -> Any:
        model = self.load_model()
        is_real_client = type(model).__module__.startswith("langchain_google_genai")
        candidates = self._candidate_models() if is_real_client else [self.model_name]
        last_err: Optional[Exception] = None

        for idx, candidate in enumerate(candidates):
            active_model = model if idx == 0 else self._build_client(candidate)
            try:
                if schema is not None:
                    try:
                        structured = active_model.with_structured_output(schema)
                        res = await structured.ainvoke(prompt)
                        out = _coerce_schema(res, schema)
                    except Exception as inner_exc:
                        if is_real_client and self._is_retryable_quota_or_avail_error(inner_exc):
                            raise inner_exc
                        return await asyncio.to_thread(self.generate, prompt, schema)
                else:
                    res = await active_model.ainvoke(prompt)
                    out = _extract_text(getattr(res, "content", res))

                if idx > 0 and is_real_client:
                    self.model_name = candidate
                    self._client = active_model
                return out
            except Exception as exc:
                last_err = exc
                if not is_real_client:
                    return await asyncio.to_thread(self.generate, prompt, schema)
                continue
        if last_err is not None:
            raise last_err
        return ""

    def get_model_name(self) -> str:
        return f"gemini/{self.model_name}"
