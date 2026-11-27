# StockWise AI — DeepEval Integration Design Spec

**Date:** 2026-11-27  
**Workspace:** `team-triplek`  
**Approach:** Approach A — Dual-Tier `evals/` + DeepEval Integration (Offline `BaseMetric`s Always-On + Opt-In Gemini Judge)

---

## 1. Goals & Preserved Invariants

Integrate the `deepeval` evaluation framework into `team-triplek`'s existing `evals/` harness across all four StockWise AI surfaces:
1. **Golden Scenarios (`evals/scenarios.py`)** — wrap and score the 6 existing golden scenarios with native DeepEval `BaseMetric`s without altering `_CheckRecorder` or breaking `tests/test_evals.py`.
2. **RAG Quality (`src/backend/rag.py`)** — evaluate `SupplierRAG.query_terms()` offline (retrieval hit-rate) and with live DeepEval RAG metrics (`ContextualPrecisionMetric`, `ContextualRecallMetric`, `FaithfulnessMetric`) over an isolated temporary ChromaDB corpus.
3. **Chatbot & Trade-off Rationale (`src/agent/orchestrator.py`)** — evaluate `generate_tradeoff_rationale()` and `chat_with_stockwise_agent()` using `AnswerRelevancyMetric`, `HallucinationMetric`, and domain-specific `GEval` rubrics backed by Google Gemini.
4. **Deterministic Offline `BaseMetric` Wrappers** — provide zero-LLM-call `deepeval.metrics.BaseMetric` implementations that verify budget safety, MOQ/integer constraints, `PrivacyShield` redaction, and retrieval hit-rate in every `pytest` run.

### Preserved Invariants
- Exact 7 LangGraph nodes in `src/agent/graph.py` remain untouched.
- Existing `evals/runner.py` API (`run_golden_eval_suite()`, `main()` exit code and table output when invoked with no flags) and `tests/test_evals.py` remain 100% backward-compatible.
- `DEEPEVAL_TELEMETRY_OPT_OUT="YES"` and `CONFIDENT_METRIC_LOGGING_VERBOSE="0"` are set before importing `deepeval` so offline runs emit zero external telemetry or network calls.
- All eval runs isolate SQLite (`STOCKWISE_DB_PATH`), LangGraph checkpoints (`STOCKWISE_CHECKPOINT_DB_PATH`), and ChromaDB (`SupplierRAG(persist_dir=...)`) inside `tempfile.TemporaryDirectory()`.

---

## 2. Dependencies & Judge Adapter

### Dependencies (`pyproject.toml`, `requirements.txt`)
- Add `"deepeval>=2.0.0"` to `[project.optional-dependencies] dev` in `pyproject.toml` and under `# Testing` in `requirements.txt`.
- Register `markers = ["llm_eval: Live Gemini-as-a-judge DeepEval tests (opt-in via RUN_DEEPEVAL_LLM=1)"]` under `[tool.pytest.ini_options]` in `pyproject.toml`.

### Gemini Judge Adapter (`evals/deepeval_judge.py`)
- Set `DEEPEVAL_TELEMETRY_OPT_OUT="YES"` and `CONFIDENT_METRIC_LOGGING_VERBOSE="0"` prior to importing `deepeval.models.DeepEvalBaseLLM`.
- Implement `GeminiDeepEvalJudge(DeepEvalBaseLLM)`:
  - `__init__(self, model_name: Optional[str] = None, api_key: Optional[str] = None)`:
    - Resolves `(default_key, default_model)` via `src.agent.orchestrator._get_api_key_and_model()` (which reads `API_KEY` / `GEMINI_API_KEY` / `GOOGLE_API_KEY` and `LLM_MODEL` from `.env` / `src/.env`).
    - Allows override via explicit arguments or `DEEPEVAL_GEMINI_MODEL`.
    - Raises a clear `RuntimeError` only when `generate()` / `a_generate()` or `load_model()` is called without an API key configured.
  - `load_model()`: lazily constructs `langchain_google_genai.ChatGoogleGenerativeAI(model=self.model_name, google_api_key=self.api_key, temperature=0.0)`.
  - `generate(prompt: str, schema: Optional[Type[BaseModel]] = None)`:
    - When `schema` is provided (used by DeepEval's JSON-structured metrics), invokes `model.with_structured_output(schema)` and falls back to parsing JSON into `schema.model_validate(...)` if structured output returns raw text.
    - When `schema` is `None`, extracts plain text via `orchestrator._extract_llm_text(response.content)`.
  - `a_generate(prompt: str, schema: Optional[Type[BaseModel]] = None)`: async delegate using `ainvoke` (with thread fallback if needed).
  - `get_model_name()`: returns `f"gemini/{self.model_name}"`.

---

## 3. Deterministic Offline `BaseMetric`s (`evals/deepeval_metrics.py`)

All classes inherit `deepeval.metrics.BaseMetric`, set `async_mode = False`, make zero LLM/network calls, populate `self.score`, `self.success = self.score >= self.threshold`, `self.reason`, and support both `measure(test_case)` and `a_measure(test_case)` (delegating to `measure`).

1. **`ScenarioCheckRatioMetric(threshold: float = 1.0)`**
   - Reads `checks_passed` and `checks_total` from `test_case.additional_metadata` (and optional `error` string).
   - Scores `checks_passed / checks_total` (`0.0` if `checks_total <= 0` or `error` is present).
   - `reason`: summarizes exact passed/total checks or failure error.

2. **`BudgetAndMOQMetric(threshold: float = 1.0)`**
   - Reads `budget_lkr`, `total_allocated_cost`, and `optimized_items` from `test_case.additional_metadata`.
   - Evaluates 4 deterministic checks:
     1. Non-empty `optimized_items` list.
     2. `0.0 < float(total_allocated_cost) <= float(budget_lkr)` (0% budget overrun).
     3. Every item has `type(it.get("units_ordered")) is int and it["units_ordered"] > 0`.
     4. Every item satisfies `it["units_ordered"] >= int(it.get("moq", 1))`.
   - `score = passed_checks / 4`.

3. **`PrivacyComplianceMetric(threshold: float = 1.0)`**
   - Reads `sensitive_tokens`, `required_markers`, `unmasked_reply`, and `expected_restored` from `test_case.additional_metadata`, and inspects `test_case.actual_output` (masked LLM payload).
   - Checks:
     1. Zero `sensitive_tokens` present in `test_case.actual_output`.
     2. All `required_markers` (e.g., `ITEM_01`, `SUPPLIER_A`, `[PHONE_REDACTED]`, `[EMAIL_REDACTED]`, `[ID_REDACTED]`) present in `test_case.actual_output`.
     3. All `expected_restored` real names present in `unmasked_reply`.
   - `score = passed_checks / 3`.

4. **`RAGSupplierHitRateMetric(threshold: float = 1.0)`**
   - Inspects `test_case.retrieval_context` (list of retrieved strings) against `expected_keywords` (list of required substrings/IDs) in `test_case.additional_metadata`.
   - Checks that `retrieval_context` is non-empty and computes fraction of `expected_keywords` matched (case-insensitive) across the retrieved chunks.

---

## 4. DeepEval Suite (`evals/deepeval_suite.py`)

### Temporary Isolation
- All suite functions run inside `tempfile.TemporaryDirectory()`:
  - Rebinds `STOCKWISE_DB_PATH`, `STOCKWISE_CHECKPOINT_DB_PATH`, `src.backend.db.DB_PATH`, and `src.agent.runner._SHARED_CHECKPOINTER` safely, restoring prior values in `finally`.
  - Instantiates `SupplierRAG(persist_dir=str(tmp_path / "chroma_eval"))` so `./chroma_db` in the workspace is never read or mutated.

### Offline Suite: `run_offline_deepeval_suite() -> Dict[str, Any]`
1. **Golden Scenario `LLMTestCase`s:**
   - Captures key artifacts from isolated runs (`tight_budget_moq`, `privacy_and_offline_parity`, plus `ScenarioCheckRatioMetric` across all 6 scenarios from `run_golden_eval_suite()`).
   - Evaluates with `ScenarioCheckRatioMetric`, `BudgetAndMOQMetric`, and `PrivacyComplianceMetric`.
2. **Offline `SupplierRAG` Retrieval Benchmark:**
   - Indexes 4 representative wholesale policy documents for `SUP-01` (Kumara Wholesale Distributors: Tuesday/Friday 2-day lead time, 7-day credit, 2% bulk discount >= LKR 25,000, dairy stockout rules) and `SUP-02` (Pettah Central Commercial Traders: Mon/Wed/Sat 1-day express delivery, emergency dairy backup, COD or 5-day credit, higher unit price).
   - Runs 3 targeted queries via `SupplierRAG.query_terms(query, top_k=2)` and evaluates each `LLMTestCase` with `RAGSupplierHitRateMetric(threshold=1.0)`.
3. **Return Structure:**
   ```python
   {
       "mode": "offline",
       "total_cases": int,
       "passed_cases": int,
       "failed_cases": int,
       "pass_rate": float,
       "cases": [
           {
               "name": str,
               "passed": bool,
               "metrics": [
                   {"name": str, "score": float, "threshold": float, "passed": bool, "reason": str}
               ],
           }
       ],
   }
   ```

### Opt-In Live Gemini Judge Suite: `run_llm_deepeval_suite(judge: Optional[GeminiDeepEvalJudge] = None) -> Dict[str, Any]`
Uses `judge or GeminiDeepEvalJudge()` (requires valid Gemini API key). Evaluates 3 categories of `LLMTestCase`s:
1. **RAG Quality (`SupplierRAG` + `chat_with_stockwise_agent`):**
   - Queries isolated `SupplierRAG` for supplier delivery/credit terms, passes retrieved chunks as `retrieval_context` and `context`, pairs with a reference `expected_output` ground-truth policy answer, generates a grounded answer via `chat_with_stockwise_agent(..., strict_offline_mode=False)`, and scores with:
     - `ContextualPrecisionMetric(threshold=0.7, model=judge)`
     - `ContextualRecallMetric(threshold=0.7, model=judge)`
     - `FaithfulnessMetric(threshold=0.7, model=judge)`
2. **Trade-off Rationale (`generate_tradeoff_rationale`):**
   - Runs the 15,000 LKR `tight_budget` state through `generate_tradeoff_rationale(..., strict_offline_mode=False)` (preserving `PrivacyShield` masking/unmasking).
   - Provides structured plan facts as `context` and scores with:
     - `AnswerRelevancyMetric(threshold=0.7, model=judge)`
     - `HallucinationMetric(threshold=0.5, model=judge)`
     - `GEval(name="StockWiseTradeoffGrounding", criteria="...", evaluation_params=[INPUT, ACTUAL_OUTPUT, CONTEXT], threshold=0.7, model=judge)` verifying accurate spend/budget figures, prioritized SKUs, and supplier choice explanation.
3. **Retail Copilot Chat (`chat_with_stockwise_agent`):**
   - Evaluates 2 realistic merchant queries (e.g., expiring SKU discount advice and supplier failover explanation for `SKU-001`) against serialized `state` `context` using `AnswerRelevancyMetric(threshold=0.7, model=judge)`, `HallucinationMetric(threshold=0.5, model=judge)`, and `GEval(name="RetailCopilotAccuracy", ..., threshold=0.7, model=judge)`.

---

## 5. CLI & Pytest Integration

### `evals/runner.py`
- Keep `run_golden_eval_suite()` signature and return structure unchanged.
- Update `main(argv: Optional[Sequence[str]] = None) -> int` using `argparse`:
  - Uses `args_list = [] if argv is None else list(argv)` so direct calls like `main()` from `tests/test_evals.py` never accidentally parse `pytest`'s `sys.argv`. The `__main__` entrypoint calls `sys.exit(main(sys.argv[1:]))`.
  - Default (`python -m evals.runner`, or `main()` with no args): runs only `run_golden_eval_suite()`, prints existing scorecard, exits `0` iff `failed_scenarios == 0`.
  - `--deepeval`: additionally runs `run_offline_deepeval_suite()` and prints a formatted `DeepEval Offline Metric Scorecard` table; exits `1` if either golden scenarios or DeepEval offline cases fail.
  - `--llm-judge`: additionally runs `run_llm_deepeval_suite()` and prints a `DeepEval Gemini-Judge Scorecard` table; exits `1` if API key is missing or any metric fails.

### `tests/test_deepeval.py`
- **Offline tests (always run in `pytest`):**
  - Test each deterministic `BaseMetric` (`ScenarioCheckRatioMetric`, `BudgetAndMOQMetric`, `PrivacyComplianceMetric`, `RAGSupplierHitRateMetric`) on passing and failing edge cases.
  - Test `run_offline_deepeval_suite()` passes 100% with 0 cloud calls.
  - Test `GeminiDeepEvalJudge` initialization, text generation, and Pydantic schema structured generation using a mocked `ChatGoogleGenerativeAI` model.
  - Test `evals.runner.main(["--deepeval"])` returns `0` and prints DeepEval scorecard output.
- **Opt-in live Gemini tests (`@pytest.mark.llm_eval`):**
  - Skipped unless `os.getenv("RUN_DEEPEVAL_LLM") == "1"`.
  - When enabled, runs `run_llm_deepeval_suite()` and asserts all RAG, rationale, and copilot cases pass.
