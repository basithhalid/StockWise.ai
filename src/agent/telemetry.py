"""
src/agent/telemetry.py
Request-scoped execution event bus, real token-usage extraction, and safe pricing calculation.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple


_EVENT_SINK: contextvars.ContextVar[Optional[Callable[[Dict[str, Any]], None]]] = (
    contextvars.ContextVar("stockwise_execution_event_sink", default=None)
)
_EXECUTION_ID: contextvars.ContextVar[Optional[str]] = (
    contextvars.ContextVar("stockwise_execution_id", default=None)
)

# Canonical ordered steps emitted by the shopping list pipeline.
PIPELINE_EXECUTION_STEPS: List[Dict[str, str]] = [
    {
        "step_id": "inventory_analysis",
        "title": "Analyzing inventory",
        "tool_name": "calculate_inventory_deficits",
        "description": "Scanning current SKU stock levels, safety thresholds, expiry risk, and margins",
    },
    {
        "step_id": "sales_history_retrieval",
        "title": "Retrieving sales history",
        "tool_name": "load_sales_records",
        "description": "Preparing historical daily sales records for velocity analysis",
    },
    {
        "step_id": "demand_forecasting",
        "title": "Calculating demand forecasts",
        "tool_name": "analyze_demand_trends",
        "description": "Computing 7-day and 30-day demand trends and spike anomalies",
    },
    {
        "step_id": "supplier_availability",
        "title": "Checking supplier availability",
        "tool_name": "compare_suppliers_for_skus",
        "description": "Querying vendor quotes, stock availability, and delivery policies",
    },
    {
        "step_id": "moq_evaluation",
        "title": "Evaluating minimum order quantities (MOQ)",
        "tool_name": "evaluate_supplier_moqs",
        "description": "Checking semi-continuous MOQ floors and lead times per SKU",
    },
    {
        "step_id": "budget_constraints",
        "title": "Checking budget constraints",
        "tool_name": "apply_rules_and_calibration",
        "description": "Loading standing merchant rules, demand calibration, and LKR budget bounds",
    },
    {
        "step_id": "allocation_optimization",
        "title": "Optimizing product allocation",
        "tool_name": "optimize_purchasing_plan",
        "description": "Solving MILP knapsack allocation within budget and MOQ constraints",
    },
    {
        "step_id": "shopping_list_generation",
        "title": "Generating the shopping list",
        "tool_name": "generate_purchase_order_document",
        "description": "Synthesizing supplier trade-off rationale and draft purchase order",
    },
    {
        "step_id": "recommendation_validation",
        "title": "Validating the final recommendations",
        "tool_name": "audit_purchase_order",
        "description": "Running deterministic PO self-audit for budget, expiry, and confidence checks",
    },
]


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def new_execution_id(prefix: str = "exec") -> str:
    """Generate a short unique execution ID scoped to a single request."""
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def current_execution_id() -> Optional[str]:
    """Return the active request-scoped execution_id, if inside execution_scope."""
    return _EXECUTION_ID.get()


@contextlib.contextmanager
def execution_scope(
    execution_id: str,
    sink: Callable[[Dict[str, Any]], None],
) -> Iterator[str]:
    """Bind an execution_id and event callback sink to the current execution context."""
    tok_id = _EXECUTION_ID.set(execution_id)
    tok_sink = _EVENT_SINK.set(sink)
    try:
        yield execution_id
    finally:
        _EVENT_SINK.reset(tok_sink)
        _EXECUTION_ID.reset(tok_id)


def emit_execution_event(
    event_type: str,
    *,
    step_id: Optional[str] = None,
    tool_name: Optional[str] = None,
    title: Optional[str] = None,
    description: Optional[str] = None,
    status: Optional[str] = None,
    duration_ms: Optional[float] = None,
    detail: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Emit a structured execution event to the active sink, if one is bound."""
    sink = _EVENT_SINK.get()
    if sink is None:
        return
    payload: Dict[str, Any] = {
        "event_type": event_type,
        "execution_id": _EXECUTION_ID.get() or "exec_unscoped",
        "timestamp": utc_now_iso(),
    }
    if step_id is not None:
        payload["step_id"] = step_id
    if tool_name is not None:
        payload["tool_name"] = tool_name
    if title is not None:
        payload["title"] = title
    if description is not None:
        payload["description"] = description
    if status is not None:
        payload["status"] = status
    if duration_ms is not None:
        payload["duration_ms"] = round(float(duration_ms), 2)
    if detail is not None:
        payload["detail"] = detail
    if extra:
        payload.update(extra)
    try:
        sink(payload)
    except Exception:
        pass


@contextlib.contextmanager
def track_tool_step(
    step_id: str,
    tool_name: str,
    title: str,
    description: str,
    detail_fn: Optional[Callable[[], str]] = None,
    collector: Optional[List[Dict[str, Any]]] = None,
) -> Iterator[None]:
    """
    Context manager that emits tool_started and tool_completed/tool_failed with real elapsed time
    and optionally records a compact step record for synchronous JSON responses.
    """
    started_at = utc_now_iso()
    t0 = time.perf_counter()
    emit_execution_event(
        "tool_started",
        step_id=step_id,
        tool_name=tool_name,
        title=title,
        description=description,
        status="running",
    )
    try:
        yield
    except Exception as exc:
        dur = round((time.perf_counter() - t0) * 1000.0, 2)
        err_detail = f"{type(exc).__name__}: {exc}"
        emit_execution_event(
            "tool_failed",
            step_id=step_id,
            tool_name=tool_name,
            title=title,
            description=description,
            status="failed",
            duration_ms=dur,
            detail=err_detail,
        )
        if collector is not None:
            collector.append(
                {
                    "step_id": step_id,
                    "tool_name": tool_name,
                    "title": title,
                    "description": description,
                    "status": "failed",
                    "duration_ms": dur,
                    "timestamp": started_at,
                    "detail": err_detail,
                }
            )
        raise

    dur = round((time.perf_counter() - t0) * 1000.0, 2)
    step_detail = None
    if detail_fn is not None:
        try:
            step_detail = detail_fn()
        except Exception:
            step_detail = None
    emit_execution_event(
        "tool_completed",
        step_id=step_id,
        tool_name=tool_name,
        title=title,
        description=description,
        status="completed",
        duration_ms=dur,
        detail=step_detail,
    )
    if collector is not None:
        entry: Dict[str, Any] = {
            "step_id": step_id,
            "tool_name": tool_name,
            "title": title,
            "description": description,
            "status": "completed",
            "duration_ms": dur,
            "timestamp": started_at,
        }
        if step_detail:
            entry["detail"] = step_detail
        collector.append(entry)


def _to_non_negative_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    try:
        parsed = int(value)
        return parsed if parsed >= 0 else None
    except (TypeError, ValueError):
        return None


def _resolve_configured_pricing(model_name: Optional[str]) -> Optional[Tuple[float, float]]:
    """
    Returns (input_usd_per_1m, output_usd_per_1m) ONLY when explicitly configured via env vars:
    - STOCKWISE_MODEL_PRICING_JSON='{"gemini-3.1-flash-lite": {"input": 0.1, "output": 0.4}}'
    - or LLM_INPUT_COST_PER_1M / LLM_OUTPUT_COST_PER_1M
    Never invents hardcoded pricing.
    """
    raw_json = os.getenv("STOCKWISE_MODEL_PRICING_JSON")
    if raw_json and model_name:
        try:
            mapping = json.loads(raw_json)
            if isinstance(mapping, dict) and model_name in mapping:
                entry = mapping[model_name]
                if isinstance(entry, dict):
                    in_rate = float(entry["input"])
                    out_rate = float(entry["output"])
                    if in_rate >= 0.0 and out_rate >= 0.0:
                        return in_rate, out_rate
        except Exception:
            pass

    raw_in = os.getenv("LLM_INPUT_COST_PER_1M")
    raw_out = os.getenv("LLM_OUTPUT_COST_PER_1M")
    if raw_in is not None and raw_out is not None:
        try:
            in_rate = float(raw_in)
            out_rate = float(raw_out)
            if in_rate >= 0.0 and out_rate >= 0.0:
                return in_rate, out_rate
        except ValueError:
            pass
    return None


def build_model_usage(
    *,
    provider: Optional[str],
    model: Optional[str],
    input_tokens: Optional[int] = None,
    output_tokens: Optional[int] = None,
    total_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Builds a strictly honest model_usage dict.
    Never estimates or invents token counts or costs when unavailable.
    """
    in_tok = _to_non_negative_int(input_tokens)
    out_tok = _to_non_negative_int(output_tokens)
    tot_tok = _to_non_negative_int(total_tokens)
    if tot_tok is None and in_tok is not None and out_tok is not None:
        tot_tok = in_tok + out_tok

    usage_available = in_tok is not None and out_tok is not None and tot_tok is not None

    estimated_cost: Optional[float] = None
    if usage_available:
        rates = _resolve_configured_pricing(model)
        if rates is not None:
            in_rate, out_rate = rates
            estimated_cost = round((in_tok / 1_000_000.0) * in_rate + (out_tok / 1_000_000.0) * out_rate, 6)

    return {
        "provider": provider,
        "model": model,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_tokens": tot_tok,
        "estimated_cost": estimated_cost,
        "usage_available": usage_available,
    }


def extract_genai_usage(
    response: Any,
    *,
    provider: str = "Google Gemini",
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Extracts real token counts from google.genai GenerateContentResponse.usage_metadata."""
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return build_model_usage(provider=provider, model=model)
    if isinstance(meta, dict):
        in_tok = meta.get("prompt_token_count", meta.get("input_tokens"))
        out_tok = meta.get("candidates_token_count", meta.get("output_tokens"))
        tot_tok = meta.get("total_token_count", meta.get("total_tokens"))
    else:
        in_tok = getattr(meta, "prompt_token_count", None)
        out_tok = getattr(meta, "candidates_token_count", None)
        tot_tok = getattr(meta, "total_token_count", None)
    return build_model_usage(
        provider=provider,
        model=model,
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=tot_tok,
    )


def extract_langchain_usage(
    response: Any,
    *,
    provider: str = "Google Gemini",
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Extracts real token counts from LangChain AIMessage.usage_metadata or response_metadata."""
    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict):
        return build_model_usage(
            provider=provider,
            model=model,
            input_tokens=usage.get("input_tokens", usage.get("prompt_token_count")),
            output_tokens=usage.get("output_tokens", usage.get("candidates_token_count")),
            total_tokens=usage.get("total_tokens", usage.get("total_token_count")),
        )
    resp_meta = getattr(response, "response_metadata", None)
    if isinstance(resp_meta, dict):
        um = resp_meta.get("usage_metadata") or resp_meta.get("token_usage")
        if isinstance(um, dict):
            return build_model_usage(
                provider=provider,
                model=model,
                input_tokens=um.get("prompt_token_count", um.get("input_tokens", um.get("prompt_tokens"))),
                output_tokens=um.get("candidates_token_count", um.get("output_tokens", um.get("completion_tokens"))),
                total_tokens=um.get("total_token_count", um.get("total_tokens")),
            )
    return build_model_usage(provider=provider, model=model)
