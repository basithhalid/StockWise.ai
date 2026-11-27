# StockWise AI DeepEval Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Integrate DeepEval into `team-triplek`'s `evals/` suite with always-on deterministic offline `BaseMetric`s (golden scenarios, budget/MOQ, privacy, `SupplierRAG` hit-rate) and an opt-in Google Gemini LLM-as-a-judge suite (RAG faithfulness/precision/recall, trade-off rationale, and copilot chat).

**Architecture:** Preserve the existing 6-scenario deterministic harness in `evals/scenarios.py` and `evals/runner.py`, and layer DeepEval cleanly inside `evals/` via three focused modules: `evals/deepeval_judge.py` (Gemini `DeepEvalBaseLLM` adapter), `evals/deepeval_metrics.py` (4 deterministic offline `BaseMetric` subclasses), and `evals/deepeval_suite.py` (isolated offline & opt-in live Gemini evaluation runners). `evals/runner.py` gains `--deepeval` and `--llm-judge` flags while keeping default `main()` / `pytest` behavior 100% offline and backward-compatible.

**Tech Stack:** Python 3.13, `deepeval>=2.0.0`, `langchain-google-genai`, `chromadb` (`SupplierRAG`), `pydantic>=2.0`, `pytest>=8.0`.

**Spec:** [docs/superpowers/specs/2026-11-27-deepeval-integration-design.md](file:///c:/Users/basit/Desktop/team-triplek/docs/superpowers/specs/2026-11-27-deepeval-integration-design.md)

## Global Constraints
- `DEEPEVAL_TELEMETRY_OPT_OUT="YES"` and `CONFIDENT_METRIC_LOGGING_VERBOSE="0"` MUST be set before importing `deepeval` in every DeepEval module.
- Exact 7 LangGraph nodes in `src/agent/graph.py` remain untouched.
- Existing `evals/runner.py` (`run_golden_eval_suite()`, `main()` with no args) and `tests/test_evals.py` remain 100% backward-compatible.
- All eval runs MUST isolate SQLite (`STOCKWISE_DB_PATH`), LangGraph checkpoints (`STOCKWISE_CHECKPOINT_DB_PATH`), and ChromaDB (`SupplierRAG(persist_dir=...)`) inside `tempfile.TemporaryDirectory()`.
- Offline `BaseMetric`s and `run_offline_deepeval_suite()` MUST make zero cloud LLM or network calls.
- Live Gemini-judge tests in `tests/test_deepeval.py` MUST be marked `@pytest.mark.llm_eval` and skipped unless `RUN_DEEPEVAL_LLM=1`.

---

### Task 1: Add `deepeval` Dependency, Pytest Marker, and `GeminiDeepEvalJudge`

**Files:**
- Modify: `pyproject.toml:30-49`
- Modify: `requirements.txt:24-30`
- Create: `evals/deepeval_judge.py`
- Test: `tests/test_deepeval.py`

**Interfaces:**
- Consumes: `src.agent.orchestrator._get_api_key_and_model()`, `src.agent.orchestrator._extract_llm_text()`
- Produces:
  - `configure_deepeval_env() -> None`
  - `class GeminiDeepEvalJudge(DeepEvalBaseLLM)` with `__init__(self, model_name: Optional[str] = None, api_key: Optional[str] = None)`, `load_model(self)`, `generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None) -> Any`, `a_generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None) -> Any`, `get_model_name(self) -> str`

- [ ] **Step 1: Update `pyproject.toml` and `requirements.txt` and install `deepeval`**

Edit `pyproject.toml` to add `"deepeval>=2.0.0"` under `[project.optional-dependencies] dev` and register `markers` under `[tool.pytest.ini_options]`:
```toml
[project.optional-dependencies]
dev = [
    "pytest>=8.0.0",
    "pytest-asyncio>=0.23.0",
    "deepeval>=2.0.0"
]
```
And under `[tool.pytest.ini_options]`:
```toml
[tool.pytest.ini_options]
pythonpath = ["."]
asyncio_default_fixture_loop_scope = "function"
markers = [
    "llm_eval: Live Gemini-as-a-judge DeepEval tests (opt-in via RUN_DEEPEVAL_LLM=1)"
]
```
Edit `requirements.txt` under `# Testing`:
```text
# Testing
pytest>=8.0.0
pytest-asyncio>=0.23.0
deepeval>=2.0.0
```
Run in `.venv`:
```powershell
uv pip install "deepeval>=2.0.0"
```

- [ ] **Step 2: Write the failing test in `tests/test_deepeval.py`**

Create `tests/test_deepeval.py` with tests for `configure_deepeval_env()` and `GeminiDeepEvalJudge`:
```python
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
```

- [ ] **Step 3: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_deepeval.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'evals.deepeval_judge'`

- [ ] **Step 4: Implement `evals/deepeval_judge.py`**

Create `evals/deepeval_judge.py`:
```python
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
```

- [ ] **Step 5: Run tests to verify they pass and commit**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_deepeval.py -v`
Expected: PASS (`2 passed`)

Commit:
```powershell
git add pyproject.toml requirements.txt evals/deepeval_judge.py tests/test_deepeval.py
git commit -m "feat(evals): add deepeval dependency and GeminiDeepEvalJudge adapter"
```

---

### Task 2: Implement Deterministic Offline `BaseMetric`s (`evals/deepeval_metrics.py`)

**Files:**
- Create: `evals/deepeval_metrics.py`
- Test: `tests/test_deepeval.py`

**Interfaces:**
- Consumes: `evals.deepeval_judge.configure_deepeval_env()`
- Produces:
  - `ScenarioCheckRatioMetric(threshold: float = 1.0)`
  - `BudgetAndMOQMetric(threshold: float = 1.0)`
  - `PrivacyComplianceMetric(threshold: float = 1.0)`
  - `RAGSupplierHitRateMetric(threshold: float = 1.0)`

- [ ] **Step 1: Write failing tests for all 4 `BaseMetric`s in `tests/test_deepeval.py`**

Append to `tests/test_deepeval.py`:
```python
def test_deterministic_base_metrics_pass_and_fail_cases():
    from deepeval.test_case import LLMTestCase
    from evals.deepeval_metrics import (
        BudgetAndMOQMetric,
        PrivacyComplianceMetric,
        RAGSupplierHitRateMetric,
        ScenarioCheckRatioMetric,
    )

    # 1. ScenarioCheckRatioMetric
    sc_metric = ScenarioCheckRatioMetric(threshold=1.0)
    sc_pass = LLMTestCase(
        input="tight_budget_moq",
        actual_output="PASS 6/6",
        additional_metadata={"checks_passed": 6, "checks_total": 6, "error": None},
    )
    assert sc_metric.measure(sc_pass) == 1.0
    assert sc_metric.is_successful() is True

    sc_fail = LLMTestCase(
        input="tight_budget_moq",
        actual_output="FAIL 5/6",
        additional_metadata={"checks_passed": 5, "checks_total": 6, "error": "overrun"},
    )
    assert sc_metric.measure(sc_fail) < 1.0
    assert sc_metric.is_successful() is False

    # 2. BudgetAndMOQMetric
    bm_metric = BudgetAndMOQMetric(threshold=1.0)
    bm_pass = LLMTestCase(
        input="Allocate 15000 LKR",
        actual_output="Allocated 14500 LKR",
        additional_metadata={
            "budget_lkr": 15000.0,
            "total_allocated_cost": 14500.0,
            "optimized_items": [{"sku_id": "SKU-001", "units_ordered": 6, "moq": 4}],
        },
    )
    assert bm_metric.measure(bm_pass) == 1.0
    assert bm_metric.is_successful() is True

    bm_fail = LLMTestCase(
        input="Allocate 15000 LKR",
        actual_output="Over budget",
        additional_metadata={
            "budget_lkr": 15000.0,
            "total_allocated_cost": 15500.0,
            "optimized_items": [{"sku_id": "SKU-001", "units_ordered": 2, "moq": 4}],
        },
    )
    assert bm_metric.measure(bm_fail) < 1.0
    assert bm_metric.is_successful() is False

    # 3. PrivacyComplianceMetric
    priv_metric = PrivacyComplianceMetric(threshold=1.0)
    priv_pass = LLMTestCase(
        input="Order Anchor Milk Powder from SUP-02",
        actual_output="Check ITEM_01 from SUPPLIER_A [PHONE_REDACTED]",
        additional_metadata={
            "sensitive_tokens": ["Anchor Milk Powder", "SUP-02", "+94771234567"],
            "required_markers": ["ITEM_01", "SUPPLIER_A", "[PHONE_REDACTED]"],
            "unmasked_reply": "Check Anchor Milk Powder from Pettah Central.",
            "expected_restored": ["Anchor Milk Powder", "Pettah Central"],
        },
    )
    assert priv_metric.measure(priv_pass) == 1.0
    assert priv_metric.is_successful() is True

    priv_fail = LLMTestCase(
        input="Order Anchor Milk Powder",
        actual_output="Leaked Anchor Milk Powder SUP-02",
        additional_metadata={
            "sensitive_tokens": ["Anchor Milk Powder", "SUP-02"],
            "required_markers": ["ITEM_01"],
            "unmasked_reply": "Missing restoration",
            "expected_restored": ["Anchor Milk Powder"],
        },
    )
    assert priv_metric.measure(priv_fail) == 0.0
    assert priv_metric.is_successful() is False

    # 4. RAGSupplierHitRateMetric
    rag_metric = RAGSupplierHitRateMetric(threshold=1.0)
    rag_pass = LLMTestCase(
        input="Which supplier gives a bulk discount and 7-day credit?",
        actual_output="Kumara Wholesale (SUP-01)",
        retrieval_context=[
            "Supplier SUP-01 (Kumara Wholesale Distributors): 7-day credit; 2% bulk discount >= LKR 25,000."
        ],
        additional_metadata={"expected_keywords": ["SUP-01", "7-day credit", "2% bulk discount"]},
    )
    assert rag_metric.measure(rag_pass) == 1.0
    assert rag_metric.is_successful() is True

    rag_fail = LLMTestCase(
        input="Which supplier gives express 1-day delivery?",
        actual_output="Unknown",
        retrieval_context=["Unrelated text"],
        additional_metadata={"expected_keywords": ["SUP-02", "1-day"]},
    )
    assert rag_metric.measure(rag_fail) == 0.0
    assert rag_metric.is_successful() is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_deepeval.py::test_deterministic_base_metrics_pass_and_fail_cases -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'evals.deepeval_metrics'`

- [ ] **Step 3: Implement `evals/deepeval_metrics.py`**

Create `evals/deepeval_metrics.py`:
```python
"""
evals/deepeval_metrics.py
Deterministic offline DeepEval BaseMetric subclasses (zero LLM or network calls).
"""

from __future__ import annotations

from typing import Any, Dict, List

from evals.deepeval_judge import configure_deepeval_env

configure_deepeval_env()

from deepeval.metrics import BaseMetric  # noqa: E402
from deepeval.test_case import LLMTestCase  # noqa: E402


class _OfflineBaseMetric(BaseMetric):
    """Shared deterministic offline BaseMetric scaffold."""

    def __init__(self, threshold: float = 1.0) -> None:
        self.threshold = threshold
        self.async_mode = False
        self.score = 0.0
        self.reason = ""
        self.success = False
        self.error = None

    async def a_measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        return self.measure(test_case, *args, **kwargs)

    def is_successful(self) -> bool:
        if self.error is not None:
            return False
        return bool(self.success)


class ScenarioCheckRatioMetric(_OfflineBaseMetric):
    """Wraps deterministic scenario check counts into a DeepEval BaseMetric."""

    @property
    def __name__(self) -> str:
        return "ScenarioCheckRatio"

    def measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        meta: Dict[str, Any] = test_case.additional_metadata or {}
        passed = int(meta.get("checks_passed", 0))
        total = int(meta.get("checks_total", 0))
        err = meta.get("error")

        if err:
            self.score = 0.0
            self.reason = f"Scenario failed ({passed}/{total} checks): {err}"
        elif total <= 0:
            self.score = 0.0
            self.reason = "No scenario checks recorded."
        else:
            self.score = round(passed / total, 4)
            self.reason = f"Passed {passed}/{total} deterministic scenario checks."

        self.success = self.score >= self.threshold
        return self.score


class BudgetAndMOQMetric(_OfflineBaseMetric):
    """Verifies 0% budget overrun, non-empty integer allocations, and MOQ satisfaction."""

    @property
    def __name__(self) -> str:
        return "BudgetAndMOQCompliance"

    def measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        meta: Dict[str, Any] = test_case.additional_metadata or {}
        budget = float(meta.get("budget_lkr", 0.0))
        spent = float(meta.get("total_allocated_cost", 0.0))
        items: List[Dict[str, Any]] = list(meta.get("optimized_items") or [])

        checks = [
            ("non_empty_items", len(items) > 0),
            ("zero_budget_overrun", 0.0 < spent <= budget),
            (
                "positive_int_units",
                bool(items) and all(type(it.get("units_ordered")) is int and it["units_ordered"] > 0 for it in items),
            ),
            (
                "moq_satisfied",
                bool(items) and all(int(it.get("units_ordered", 0)) >= int(it.get("moq", 1)) for it in items),
            ),
        ]
        passed_count = sum(1 for _, ok in checks if ok)
        failed_names = [name for name, ok in checks if not ok]

        self.score = round(passed_count / len(checks), 4)
        if failed_names:
            self.reason = f"Failed constraints: {', '.join(failed_names)} (spent={spent}, budget={budget})."
        else:
            self.reason = f"All {len(checks)} budget & MOQ constraints satisfied (spent={spent}/{budget})."
        self.success = self.score >= self.threshold
        return self.score


class PrivacyComplianceMetric(_OfflineBaseMetric):
    """Verifies PrivacyShield masking, PII redaction markers, and local unmasking."""

    @property
    def __name__(self) -> str:
        return "PrivacyShieldCompliance"

    def measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        meta: Dict[str, Any] = test_case.additional_metadata or {}
        masked_payload = test_case.actual_output or ""
        sensitive_tokens: List[str] = list(meta.get("sensitive_tokens") or [])
        required_markers: List[str] = list(meta.get("required_markers") or [])
        unmasked_reply: str = str(meta.get("unmasked_reply") or "")
        expected_restored: List[str] = list(meta.get("expected_restored") or [])

        leaked = [tok for tok in sensitive_tokens if tok in masked_payload]
        missing_markers = [m for m in required_markers if m not in masked_payload]
        missing_restored = [r for r in expected_restored if r not in unmasked_reply]

        checks = [
            ("no_sensitive_leak", len(leaked) == 0),
            ("redaction_markers_present", len(missing_markers) == 0),
            ("local_unmask_restored", len(missing_restored) == 0),
        ]
        passed_count = sum(1 for _, ok in checks if ok)
        self.score = round(passed_count / len(checks), 4)

        issues: List[str] = []
        if leaked:
            issues.append(f"leaked={leaked}")
        if missing_markers:
            issues.append(f"missing_markers={missing_markers}")
        if missing_restored:
            issues.append(f"missing_restored={missing_restored}")
        self.reason = "; ".join(issues) if issues else "PrivacyShield masked all sensitive tokens and restored local names."
        self.success = self.score >= self.threshold
        return self.score


class RAGSupplierHitRateMetric(_OfflineBaseMetric):
    """Verifies SupplierRAG retrieval_context covers all expected supplier IDs and policy terms."""

    @property
    def __name__(self) -> str:
        return "RAGSupplierHitRate"

    def measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        meta: Dict[str, Any] = test_case.additional_metadata or {}
        expected_keywords: List[str] = list(meta.get("expected_keywords") or [])
        contexts: List[str] = list(test_case.retrieval_context or [])

        if not contexts or not expected_keywords:
            self.score = 0.0
            self.reason = "Missing retrieval_context or expected_keywords."
            self.success = False
            return self.score

        joined = "\n".join(contexts).lower()
        hits = [kw for kw in expected_keywords if kw.lower() in joined]
        missing = [kw for kw in expected_keywords if kw.lower() not in joined]

        self.score = round(len(hits) / len(expected_keywords), 4)
        self.reason = (
            f"Matched {len(hits)}/{len(expected_keywords)} expected policy terms."
            if not missing
            else f"Missing retrieved terms: {missing}."
        )
        self.success = self.score >= self.threshold
        return self.score
```

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_deepeval.py -v`
Expected: PASS (`3 passed`)

Commit:
```powershell
git add evals/deepeval_metrics.py tests/test_deepeval.py
git commit -m "feat(evals): add deterministic offline DeepEval BaseMetrics"
```

---

### Task 3: Implement Offline & Live Gemini-Judge DeepEval Suite (`evals/deepeval_suite.py`)

**Files:**
- Create: `evals/deepeval_suite.py`
- Test: `tests/test_deepeval.py`

**Interfaces:**
- Consumes:
  - `evals.deepeval_judge.GeminiDeepEvalJudge`, `evals.deepeval_judge.configure_deepeval_env`
  - `evals.deepeval_metrics.*`
  - `evals.runner.run_golden_eval_suite`
  - `src.backend.rag.SupplierRAG`, `src.agent.runner.run_restock_pipeline`, `src.agent.orchestrator.generate_tradeoff_rationale`, `src.agent.orchestrator.chat_with_stockwise_agent`
- Produces:
  - `run_offline_deepeval_suite() -> Dict[str, Any]`
  - `run_llm_deepeval_suite(judge: Optional[GeminiDeepEvalJudge] = None) -> Dict[str, Any]`
  - `format_deepeval_scorecard(suite_result: Dict[str, Any], title: str) -> str`

- [ ] **Step 1: Write failing tests in `tests/test_deepeval.py`**

Append to `tests/test_deepeval.py`:
```python
def test_offline_deepeval_suite_passes_without_cloud_calls():
    from evals.deepeval_suite import format_deepeval_scorecard, run_offline_deepeval_suite

    result = run_offline_deepeval_suite()
    assert result["mode"] == "offline"
    assert result["total_cases"] >= 10
    assert result["failed_cases"] == 0, f"Offline DeepEval failures: {result}"
    assert result["pass_rate"] == 100.0

    rendered = format_deepeval_scorecard(result, "DeepEval Offline Scorecard")
    assert "100.0%" in rendered
    assert "RAGSupplierHitRate" in rendered


def test_llm_deepeval_suite_with_mocked_judge_and_orchestrator(monkeypatch):
    from evals import deepeval_suite
    from evals.deepeval_judge import GeminiDeepEvalJudge
    from src.agent import orchestrator

    class _MockJudge(GeminiDeepEvalJudge):
        def __init__(self):
            super().__init__(model_name="gemini-2.5-flash", api_key="fake-key")

    # Stub DeepEval LLM metric classes inside run_llm_deepeval_suite via a clean factory hook
    class _FakeMetric:
        def __init__(self, name: str, score: float = 0.9, threshold: float = 0.7):
            self.__name__ = name
            self.threshold = threshold
            self.score = score
            self.reason = "Mocked judge pass"
            self.success = True

        def measure(self, test_case):
            return self.score

        def is_successful(self):
            return self.score >= self.threshold

    monkeypatch.setattr(
        deepeval_suite,
        "_build_live_metrics",
        lambda judge: {
            "rag": [_FakeMetric("ContextualPrecision"), _FakeMetric("ContextualRecall"), _FakeMetric("Faithfulness")],
            "rationale": [_FakeMetric("AnswerRelevancy"), _FakeMetric("Hallucination", 0.1, 0.5), _FakeMetric("StockWiseTradeoffGrounding")],
            "chat": [_FakeMetric("AnswerRelevancy"), _FakeMetric("Hallucination", 0.1, 0.5), _FakeMetric("RetailCopilotAccuracy")],
        },
    )
    monkeypatch.setattr(
        orchestrator,
        "generate_tradeoff_rationale",
        lambda **kwargs: "Restock Plan: Allocated LKR 14,500.00 of LKR 15,000.00 for urgent dairy and rice SKUs.",
    )
    monkeypatch.setattr(
        orchestrator,
        "chat_with_stockwise_agent",
        lambda message, state, strict_offline_mode=False: {
            "reply": "Kumara Wholesale (SUP-01) offers 7-day credit and 2% bulk discount >= LKR 25,000; SKU-001 failed over to SUP-02.",
            "privacy_mode": "PRIVACY_SHIELD_ACTIVE",
        },
    )

    result = deepeval_suite.run_llm_deepeval_suite(judge=_MockJudge())
    assert result["mode"] == "llm_judge"
    assert result["total_cases"] >= 4
    assert result["failed_cases"] == 0
    assert result["pass_rate"] == 100.0


@pytest.mark.llm_eval
def test_live_gemini_deepeval_suite():
    if os.getenv("RUN_DEEPEVAL_LLM") != "1":
        pytest.skip("Set RUN_DEEPEVAL_LLM=1 to run live Gemini-judge DeepEval tests")

    from evals.deepeval_suite import run_llm_deepeval_suite

    result = run_llm_deepeval_suite()
    assert result["failed_cases"] == 0, f"Live Gemini DeepEval failures: {result}"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_deepeval.py::test_offline_deepeval_suite_passes_without_cloud_calls -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'evals.deepeval_suite'`

- [ ] **Step 3: Implement `evals/deepeval_suite.py`**

Create `evals/deepeval_suite.py`:
```python
"""
evals/deepeval_suite.py
Isolated offline BaseMetric suite and opt-in Gemini LLM-as-a-judge DeepEval suite.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import sys
import tempfile
import types
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import pandas as pd

from evals.deepeval_judge import GeminiDeepEvalJudge, configure_deepeval_env

configure_deepeval_env()

from deepeval.metrics import (  # noqa: E402
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
    GEval,
    HallucinationMetric,
)
from deepeval.test_case import LLMTestCase, LLMTestCaseParams  # noqa: E402

from evals.deepeval_metrics import (  # noqa: E402
    BudgetAndMOQMetric,
    PrivacyComplianceMetric,
    RAGSupplierHitRateMetric,
    ScenarioCheckRatioMetric,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

SAMPLE_POLICY_CORPUS: List[Dict[str, str]] = [
    {
        "id": "policy-sup01-terms",
        "supplier_id": "SUP-01",
        "text": (
            "Supplier SUP-01 (Kumara Wholesale Distributors Colombo): Delivers Tuesday and Friday "
            "with a 2-day lead time. Offers 7-day retail credit and a 2% bulk discount on staple orders >= LKR 25,000."
        ),
    },
    {
        "id": "policy-sup01-stockout",
        "supplier_id": "SUP-01",
        "text": (
            "Supplier SUP-01 stock notice: Anchor Full Cream Milk Powder 400g (SKU-001) is currently out of stock "
            "at Kumara Wholesale until next Tuesday's shipment."
        ),
    },
    {
        "id": "policy-sup02-express",
        "supplier_id": "SUP-02",
        "text": (
            "Supplier SUP-02 (Pettah Central Commercial Traders): Express 1-day delivery on Monday, Wednesday, "
            "and Saturday. Acts as emergency stockout backup for Anchor Milk Powder (SKU-001) on COD or 5-day credit."
        ),
    },
    {
        "id": "policy-sup02-moq",
        "supplier_id": "SUP-02",
        "text": (
            "Supplier SUP-02 minimum order quantities: lower MOQs than Kumara Wholesale (e.g. 4 units on SKU-001, "
            "5 units on SKU-002 White Sugar) with slightly higher unit pricing."
        ),
    },
]


@contextlib.contextmanager
def _isolated_eval_workspace() -> Iterator[Path]:
    """Isolates SQLite DB, LangGraph checkpoints, and ChromaDB into a TemporaryDirectory."""
    from src.backend import db as db_mod
    from src.agent import runner as runner_mod

    orig_db_env = os.environ.get("STOCKWISE_DB_PATH")
    orig_ckpt_env = os.environ.get("STOCKWISE_CHECKPOINT_DB_PATH")
    orig_db_path = db_mod.DB_PATH
    has_backend_db = "backend.db" in sys.modules
    orig_backend_db_path = (
        getattr(sys.modules["backend.db"], "DB_PATH", orig_db_path)
        if has_backend_db
        else orig_db_path
    )

    with tempfile.TemporaryDirectory(prefix="stockwise_deepeval_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        eval_db = str(tmp_path / "deepeval_stockwise.db")
        eval_ckpt = str(tmp_path / "deepeval_checkpoints.db")
        try:
            os.environ["STOCKWISE_DB_PATH"] = eval_db
            os.environ["STOCKWISE_CHECKPOINT_DB_PATH"] = eval_ckpt
            db_mod.DB_PATH = eval_db
            if "backend.db" in sys.modules:
                sys.modules["backend.db"].DB_PATH = eval_db
            runner_mod.reset_shared_pipeline(eval_ckpt)
            yield tmp_path
        finally:
            checkpointer = getattr(runner_mod, "_SHARED_CHECKPOINTER", None)
            conn = getattr(checkpointer, "conn", None)
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            if orig_db_env is None:
                os.environ.pop("STOCKWISE_DB_PATH", None)
            else:
                os.environ["STOCKWISE_DB_PATH"] = orig_db_env
            if orig_ckpt_env is None:
                os.environ.pop("STOCKWISE_CHECKPOINT_DB_PATH", None)
            else:
                os.environ["STOCKWISE_CHECKPOINT_DB_PATH"] = orig_ckpt_env
            db_mod.DB_PATH = orig_db_path
            if "backend.db" in sys.modules:
                sys.modules["backend.db"].DB_PATH = orig_backend_db_path
            if orig_ckpt_env is not None:
                runner_mod.reset_shared_pipeline()
            else:
                runner_mod.reset_shared_pipeline(":memory:")


def _load_sample_inputs() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    from src.backend.db import seed_suppliers_from_json

    inv_df = pd.read_csv(DATA_DIR / "sample_inventory.csv")
    sales_df = pd.read_csv(DATA_DIR / "sample_sales.csv")
    seed_suppliers_from_json(str(DATA_DIR / "sample_suppliers.json"))
    return inv_df.to_dict(orient="records"), sales_df.to_dict(orient="records")


def _evaluate_case(name: str, test_case: LLMTestCase, metrics: List[Any]) -> Dict[str, Any]:
    metric_results: List[Dict[str, Any]] = []
    case_passed = True
    for metric in metrics:
        metric_name = getattr(metric, "__name__", type(metric).__name__)
        try:
            measured = metric.measure(test_case)
            raw_score = getattr(metric, "score", None)
            score = float(raw_score if raw_score is not None else (measured or 0.0))
            passed = bool(metric.is_successful())
            reason = str(getattr(metric, "reason", "") or "")
        except Exception as exc:
            score = 0.0
            passed = False
            reason = f"{type(exc).__name__}: {exc}"
        if not passed:
            case_passed = False
        metric_results.append(
            {
                "name": metric_name,
                "score": round(score, 4),
                "threshold": float(getattr(metric, "threshold", 0.0)),
                "passed": passed,
                "reason": reason,
            }
        )
    return {"name": name, "passed": case_passed, "metrics": metric_results}


def _aggregate_suite(mode: str, cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    pass_rate = round((passed / total) * 100.0, 1) if total else 0.0
    return {
        "mode": mode,
        "total_cases": total,
        "passed_cases": passed,
        "failed_cases": failed,
        "pass_rate": pass_rate,
        "cases": cases,
    }


def _capture_privacy_probe() -> Dict[str, Any]:
    from src.agent import orchestrator

    state = {
        "budget_lkr": 30000.0,
        "total_allocated_cost": 12000.0,
        "optimized_items": [
            {
                "sku_id": "SKU-001",
                "product_name": "Anchor Full Cream Milk Powder 400g",
                "supplier_id": "SUP-02",
                "supplier_name": "Pettah Central Commercial Traders",
                "units_ordered": 5,
                "moq": 4,
            }
        ],
        "deficits": [
            {
                "sku_id": "SKU-001",
                "product_name": "Anchor Full Cream Milk Powder 400g",
                "days_left": 1.0,
                "abc_tier": "A",
                "urgency": "CRITICAL",
                "units_needed": 10,
            }
        ],
        "overstock_items": [],
        "expiry_alerts": [],
        "demand_trends": [],
        "profitability_report": [],
    }

    captured_prompts: List[str] = []
    orig_get_key = orchestrator._get_api_key_and_model
    orig_cooldown = orchestrator._GEMINI_COOLDOWN_UNTIL
    orig_google = sys.modules.get("google")
    orig_genai = sys.modules.get("google.genai")

    class _SpyModels:
        def generate_content(self, model: str, contents: str) -> Any:
            captured_prompts.append(contents)
            return types.SimpleNamespace(text="Check ITEM_01 from SUPPLIER_A.")

    class _SpyClient:
        def __init__(self, api_key: str | None = None) -> None:
            self.models = _SpyModels()

    try:
        orchestrator._get_api_key_and_model = lambda: ("eval-fake-key", "gemini-2.5-flash")
        orchestrator._GEMINI_COOLDOWN_UNTIL = 0.0
        fake_genai = types.ModuleType("google.genai")
        fake_genai.Client = _SpyClient
        fake_google = types.ModuleType("google")
        fake_google.genai = fake_genai
        sys.modules["google"] = fake_google
        sys.modules["google.genai"] = fake_genai

        chat_out = orchestrator.chat_with_stockwise_agent(
            message=(
                "Order SKU-001 Anchor Full Cream Milk Powder 400g from SUP-02 Pettah Central Commercial Traders? "
                "Call +94771234567 or email owner@shop.lk NIC 951234567V"
            ),
            state=state,
            strict_offline_mode=False,
        )
    finally:
        orchestrator._get_api_key_and_model = orig_get_key
        orchestrator._GEMINI_COOLDOWN_UNTIL = orig_cooldown
        if orig_google is None:
            sys.modules.pop("google", None)
        else:
            sys.modules["google"] = orig_google
        if orig_genai is None:
            sys.modules.pop("google.genai", None)
        else:
            sys.modules["google.genai"] = orig_genai

    return {
        "masked_prompt": captured_prompts[0] if captured_prompts else "",
        "unmasked_reply": chat_out.get("reply", ""),
    }


def run_offline_deepeval_suite() -> Dict[str, Any]:
    """Runs deterministic offline DeepEval BaseMetrics across golden scenarios, budget/MOQ, privacy, and RAG."""
    from evals.runner import run_golden_eval_suite
    from src.agent.runner import run_restock_pipeline
    from src.backend.rag import SupplierRAG

    cases: List[Dict[str, Any]] = []

    # 1. Golden trajectory scenarios wrapped as ScenarioCheckRatioMetric cases
    golden = run_golden_eval_suite()
    for s in golden["scenarios"]:
        tc = LLMTestCase(
            input=f"Run golden scenario: {s['name']}",
            actual_output=f"{'PASS' if s['passed'] else 'FAIL'} ({s['checks_passed']}/{s['checks_total']})",
            additional_metadata={
                "checks_passed": s["checks_passed"],
                "checks_total": s["checks_total"],
                "error": s.get("error"),
            },
        )
        cases.append(_evaluate_case(f"golden:{s['name']}", tc, [ScenarioCheckRatioMetric(threshold=1.0)]))

    # 2. Isolated Budget & MOQ + SupplierRAG retrieval checks
    with _isolated_eval_workspace() as tmp_path:
        inv_records, sales_records = _load_sample_inputs()
        state = run_restock_pipeline(
            budget_lkr=15000.0,
            inventory_records=inv_records,
            sales_records=sales_records,
            thread_id="deepeval_budget_moq",
            strict_offline_mode=True,
        )
        budget_tc = LLMTestCase(
            input="Optimize restock plan under 15,000 LKR tight budget",
            actual_output=str(state.get("agent_rationale") or ""),
            additional_metadata={
                "budget_lkr": 15000.0,
                "total_allocated_cost": state.get("total_allocated_cost", 0.0),
                "optimized_items": state.get("optimized_items", []),
            },
        )
        cases.append(_evaluate_case("constraint:budget_and_moq", budget_tc, [BudgetAndMOQMetric(threshold=1.0)]))

        # Privacy probe
        probe = _capture_privacy_probe()
        priv_tc = LLMTestCase(
            input="PrivacyShield mask & unmask verification",
            actual_output=probe["masked_prompt"],
            additional_metadata={
                "sensitive_tokens": [
                    "Anchor Full Cream Milk Powder 400g",
                    "Pettah Central Commercial Traders",
                    "SKU-001",
                    "SUP-02",
                    "30000",
                    "+94771234567",
                    "owner@shop.lk",
                    "951234567V",
                ],
                "required_markers": ["ITEM_01", "SUPPLIER_A", "[PHONE_REDACTED]", "[EMAIL_REDACTED]", "[ID_REDACTED]"],
                "unmasked_reply": probe["unmasked_reply"],
                "expected_restored": [
                    "Anchor Full Cream Milk Powder 400g",
                    "Pettah Central Commercial Traders",
                ],
            },
        )
        cases.append(_evaluate_case("guardrail:privacy_shield", priv_tc, [PrivacyComplianceMetric(threshold=1.0)]))

        # Offline SupplierRAG benchmark
        rag = SupplierRAG(persist_dir=str(tmp_path / "chroma_eval"))
        rag.index_supplier_documents(SAMPLE_POLICY_CORPUS)
        rag_queries = [
            ("rag:bulk_discount_credit", "7-day retail credit and 2% bulk discount", ["SUP-01", "7-day", "2% bulk discount"]),
            ("rag:express_delivery", "express 1-day delivery backup for milk powder", ["SUP-02", "1-day"]),
            ("rag:moq_terms", "lower minimum order quantities MOQ white sugar", ["SUP-02", "MOQ"]),
        ]
        for case_name, query, expected_kw in rag_queries:
            hits = rag.query_terms(query, top_k=2)
            retrieval_ctx = [f"Supplier {h['supplier_id']}: {h['content']}" for h in hits]
            rag_tc = LLMTestCase(
                input=query,
                actual_output=" | ".join(retrieval_ctx),
                retrieval_context=retrieval_ctx,
                additional_metadata={"expected_keywords": expected_kw},
            )
            cases.append(_evaluate_case(case_name, rag_tc, [RAGSupplierHitRateMetric(threshold=1.0)]))

    return _aggregate_suite("offline", cases)


def _build_live_metrics(judge: GeminiDeepEvalJudge) -> Dict[str, List[Any]]:
    return {
        "rag": [
            ContextualPrecisionMetric(threshold=0.7, model=judge),
            ContextualRecallMetric(threshold=0.7, model=judge),
            FaithfulnessMetric(threshold=0.7, model=judge),
        ],
        "rationale": [
            AnswerRelevancyMetric(threshold=0.7, model=judge),
            HallucinationMetric(threshold=0.5, model=judge),
            GEval(
                name="StockWiseTradeoffGrounding",
                criteria=(
                    "Evaluate whether the trade-off rationale accurately states the allocated spend within "
                    "budget, identifies prioritized items, and gives a clear, grounded replenishment explanation "
                    "consistent with the provided context."
                ),
                evaluation_params=[
                    LLMTestCaseParams.INPUT,
                    LLMTestCaseParams.ACTUAL_OUTPUT,
                    LLMTestCaseParams.CONTEXT,
                ],
                model=judge,
                threshold=0.7,
            ),
        ],
        "chat": [
            AnswerRelevancyMetric(threshold=0.7, model=judge),
            HallucinationMetric(threshold=0.5, model=judge),
            GEval(
                name="RetailCopilotAccuracy",
                criteria=(
                    "Evaluate whether the StockWise retail copilot response directly answers the store manager's "
                    "question using only facts grounded in the provided inventory, supplier, expiry, or policy context."
                ),
                evaluation_params=[
                    LLMTestCaseParams.INPUT,
                    LLMTestCaseParams.ACTUAL_OUTPUT,
                    LLMTestCaseParams.CONTEXT,
                ],
                model=judge,
                threshold=0.7,
            ),
        ],
    }


def run_llm_deepeval_suite(judge: Optional[GeminiDeepEvalJudge] = None) -> Dict[str, Any]:
    """Runs opt-in Gemini-as-a-judge DeepEval metrics over RAG, trade-off rationale, and copilot chat."""
    from src.agent import orchestrator
    from src.agent.runner import run_restock_pipeline
    from src.backend.rag import SupplierRAG

    active_judge = judge or GeminiDeepEvalJudge()
    active_judge.load_model()
    metrics_by_group = _build_live_metrics(active_judge)
    cases: List[Dict[str, Any]] = []

    with _isolated_eval_workspace() as tmp_path:
        inv_records, sales_records = _load_sample_inputs()
        state = run_restock_pipeline(
            budget_lkr=15000.0,
            inventory_records=inv_records,
            sales_records=sales_records,
            thread_id="deepeval_live_state",
            strict_offline_mode=True,
        )

        # 1. Trade-off rationale live evaluation
        allocation_plan = {
            "items": state.get("optimized_items", []),
            "total_spent_lkr": state.get("total_allocated_cost", 0.0),
            "budget_limit_lkr": 15000.0,
            "remaining_budget_lkr": round(15000.0 - float(state.get("total_allocated_cost", 0.0)), 2),
            "merchant_feedback": None,
            "replanning_cycles": 0,
        }
        rationale_out = orchestrator.generate_tradeoff_rationale(
            budget_lkr=15000.0,
            deficits=state.get("deficits", []),
            allocation_plan=allocation_plan,
            strict_offline_mode=False,
        )
        rationale_ctx = [
            f"Budget limit LKR 15,000.00; Total allocated spend LKR {allocation_plan['total_spent_lkr']:,.2f}.",
            "Allocated items: " + json.dumps(allocation_plan["items"][:6]),
            "Top deficits: " + json.dumps((state.get("deficits") or [])[:6]),
        ]
        rationale_tc = LLMTestCase(
            input="Explain the LKR 15,000 replenishment budget allocation and priority trade-offs.",
            actual_output=rationale_out,
            context=rationale_ctx,
        )
        cases.append(_evaluate_case("llm:tradeoff_rationale", rationale_tc, metrics_by_group["rationale"]))

        # 2. RAG quality evaluation (SupplierRAG + copilot answer)
        rag = SupplierRAG(persist_dir=str(tmp_path / "chroma_live"))
        rag.index_supplier_documents(SAMPLE_POLICY_CORPUS)
        rag_query = "Why did the agent switch Anchor Milk Powder to Pettah Central and what are Kumara Wholesale credit terms?"
        hits = rag.query_terms(rag_query, top_k=3)
        retrieval_ctx = [f"Supplier {h['supplier_id']}: {h['content']}" for h in hits]
        state_with_terms = dict(state)
        state_with_terms["supplier_pdf_terms"] = retrieval_ctx
        rag_answer = orchestrator.chat_with_stockwise_agent(
            message=rag_query,
            state=state_with_terms,
            strict_offline_mode=False,
        ).get("reply", "")
        rag_tc = LLMTestCase(
            input=rag_query,
            actual_output=rag_answer,
            expected_output=(
                "Kumara Wholesale (SUP-01) is out of stock on Anchor Milk Powder (SKU-001) and offers 7-day credit "
                "with a 2% bulk discount on orders >= LKR 25,000; StockWise failed over to Pettah Central (SUP-02) "
                "which provides 1-day express delivery on COD or 5-day credit."
            ),
            retrieval_context=retrieval_ctx,
            context=retrieval_ctx,
        )
        cases.append(_evaluate_case("llm:rag_supplier_terms", rag_tc, metrics_by_group["rag"]))

        # 3. Copilot chat evaluations (expiry + supplier failover)
        chat_prompts = [
            (
                "llm:chat_expiry_advice",
                "Which items are expiring soon and what discount should I give?",
                ["Expiry alerts: " + json.dumps(state.get("expiry_alerts", []))],
            ),
            (
                "llm:chat_supplier_switch",
                "Why did you switch Anchor Milk Powder away from Kumara Wholesale?",
                [
                    "Optimized items: " + json.dumps(state.get("optimized_items", [])),
                    "Supplier quotes: " + json.dumps([q for q in state.get("supplier_quotes", []) if q.get("sku_id") == "SKU-001"]),
                ],
            ),
        ]
        for case_name, msg, ctx in chat_prompts:
            reply = orchestrator.chat_with_stockwise_agent(
                message=msg,
                state=state,
                strict_offline_mode=False,
            ).get("reply", "")
            chat_tc = LLMTestCase(input=msg, actual_output=reply, context=ctx)
            cases.append(_evaluate_case(case_name, chat_tc, metrics_by_group["chat"]))

    return _aggregate_suite("llm_judge", cases)


def format_deepeval_scorecard(suite_result: Dict[str, Any], title: str) -> str:
    """Formats a DeepEval suite result dict as a readable CLI scorecard table."""
    lines = [
        title,
        "=" * 74,
        f"{'Case':<32} {'Status':<8} {'Metrics':<32}",
        "-" * 74,
    ]
    for case in suite_result.get("cases", []):
        status = "PASS" if case["passed"] else "FAIL"
        metric_summary = ", ".join(
            f"{m['name']}={m['score']:.2f}" for m in case.get("metrics", [])
        )
        lines.append(f"{case['name']:<32} {status:<8} {metric_summary}")
        for m in case.get("metrics", []):
            if not m["passed"]:
                lines.append(f"  -> {m['name']} failed ({m['score']:.2f} < {m['threshold']:.2f}): {m['reason']}")
    lines.append("-" * 74)
    lines.append(
        f"DeepEval Total: {suite_result['passed_cases']}/{suite_result['total_cases']} passed "
        f"({suite_result['pass_rate']:.1f}% pass rate, {suite_result['failed_cases']} failed)"
    )
    return "\n".join(lines)
```

- [ ] **Step 4: Run tests to verify they pass and commit**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_deepeval.py -v`
Expected: PASS (`5 passed, 1 skipped` — `test_live_gemini_deepeval_suite` skipped because `RUN_DEEPEVAL_LLM` is unset)

Commit:
```powershell
git add evals/deepeval_suite.py tests/test_deepeval.py
git commit -m "feat(evals): add offline and opt-in Gemini DeepEval suites"
```

---

### Task 4: Integrate `--deepeval` and `--llm-judge` CLI Flags into `evals/runner.py`

**Files:**
- Modify: `evals/runner.py:1-20,160-168`
- Test: `tests/test_deepeval.py`, `tests/test_evals.py`

**Interfaces:**
- Consumes: `evals.deepeval_suite.run_offline_deepeval_suite`, `evals.deepeval_suite.run_llm_deepeval_suite`, `evals.deepeval_suite.format_deepeval_scorecard`
- Produces: `main(argv: Optional[Sequence[str]] = None) -> int` (when `argv is None`, defaults to `[]` so `tests/test_evals.py` direct `main()` call stays unaffected)

- [ ] **Step 1: Write failing CLI flag tests in `tests/test_deepeval.py`**

Append to `tests/test_deepeval.py`:
```python
def test_runner_cli_deepeval_flag_exits_zero(capsys):
    from evals.runner import main

    exit_code = main(["--deepeval"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Golden-Trajectory Eval Scorecard" in captured.out
    assert "DeepEval Offline Metric Scorecard" in captured.out
    assert "100.0%" in captured.out


def test_runner_cli_llm_judge_flag_uses_llm_suite(monkeypatch, capsys):
    import evals.deepeval_suite as deepeval_suite
    from evals.runner import main

    monkeypatch.setattr(
        deepeval_suite,
        "run_llm_deepeval_suite",
        lambda: {
            "mode": "llm_judge",
            "total_cases": 1,
            "passed_cases": 1,
            "failed_cases": 0,
            "pass_rate": 100.0,
            "cases": [
                {
                    "name": "llm:tradeoff_rationale",
                    "passed": True,
                    "metrics": [{"name": "AnswerRelevancy", "score": 0.92, "threshold": 0.7, "passed": True, "reason": "ok"}],
                }
            ],
        },
    )
    exit_code = main(["--llm-judge"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "DeepEval Gemini-Judge Scorecard" in captured.out
    assert "llm:tradeoff_rationale" in captured.out
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_deepeval.py::test_runner_cli_deepeval_flag_exits_zero -v`
Expected: FAIL with `TypeError: main() takes 0 positional arguments but 1 was given`

- [ ] **Step 3: Update `evals/runner.py`**

Update imports at top of `evals/runner.py` to include `argparse` and `Sequence`:
```python
import argparse
import os
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence
```
Update `main` and `__main__` at lines 160-168 of `evals/runner.py`:
```python
def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run StockWise AI evaluation suites.")
    parser.add_argument(
        "--deepeval",
        action="store_true",
        help="Also run the deterministic offline DeepEval BaseMetric scorecard.",
    )
    parser.add_argument(
        "--llm-judge",
        action="store_true",
        help="Also run the live Gemini-as-a-judge DeepEval suite (requires Gemini API key).",
    )
    args_list = [] if argv is None else list(argv)
    return parser.parse_args(args_list)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint for running the Golden-Trajectory Eval Suite and optional DeepEval suites."""
    args = _parse_args(argv)
    scorecard = run_golden_eval_suite()
    print(_format_scorecard(scorecard))
    failed = scorecard["failed_scenarios"]

    if args.deepeval:
        from evals.deepeval_suite import format_deepeval_scorecard, run_offline_deepeval_suite

        offline_de = run_offline_deepeval_suite()
        print("\n" + format_deepeval_scorecard(offline_de, "StockWise AI — DeepEval Offline Metric Scorecard"))
        failed += offline_de["failed_cases"]

    if args.llm_judge:
        from evals.deepeval_suite import format_deepeval_scorecard, run_llm_deepeval_suite

        llm_de = run_llm_deepeval_suite()
        print("\n" + format_deepeval_scorecard(llm_de, "StockWise AI — DeepEval Gemini-Judge Scorecard"))
        failed += llm_de["failed_cases"]

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
```

- [ ] **Step 4: Run full test suite & CLI checks and commit**

Run:
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_evals.py tests/test_deepeval.py -v
.\.venv\Scripts\python.exe -m evals.runner --deepeval
```
Expected: All non-`llm_eval` tests pass (`test_live_gemini_deepeval_suite` skipped unless `RUN_DEEPEVAL_LLM=1`), and CLI prints both scorecards and exits `0`.

Commit:
```powershell
git add evals/runner.py tests/test_deepeval.py
git commit -m "feat(evals): wire --deepeval and --llm-judge flags into evals.runner"
```
