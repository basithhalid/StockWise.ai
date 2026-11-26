# Closed-Loop Calibration & Golden-Trajectory Evals Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add SQLite-backed closed-loop feedback calibration (`0.75x–1.15x` bounded multipliers from initial-vs-approved order deltas surfaced in state & UI) and a standalone 6-scenario offline Golden-Trajectory Eval Suite (`evals/` + `tests/test_evals.py`) without altering the 7-node LangGraph topology or 5 tools.

**Architecture:** `export_order_node` records `initial_optimized_items` vs. final `approved_items` into `order_feedback_outcomes` (`db.py`). Before solving, `optimize_budget_node` runs pure-Python `calibration.py` to compute bounded `0.75x–1.15x` SKU multipliers when `>= 2` consistent historical adjustments exist, passes calibrated copies into `optimize_purchasing_plan` (leaving raw `deficits` untouched and respecting standing `merchant_rules` & feedback), and exposes `calibration_notes` in UI. Separately, `evals/` replays 6 real-world retail trajectories using per-scenario `TemporaryDirectory` isolation and prints a structured pass/fail scorecard.

**Tech Stack:** Python 3.13 (`c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe`), SQLite (`sqlite3` + `contextlib.closing`), Pydantic, LangGraph, SciPy MILP, Tailwind/vanilla JS, Streamlit, Pytest.

**Spec:** `docs/superpowers/specs/2026-11-26-evals-and-calibration-design.md`

## Global Constraints
- Preserve all 7 LangGraph node names in `src/agent/graph.py` (`analyze_stock`, `source_suppliers`, `optimize_budget`, `reason_and_draft`, `human_approval_gate`, `export_order`, `replan`).
- Do NOT alter signatures or behavior of the 5 tools in `src/agent/tools.py`.
- Enforce zero budget overrun (`total_spent_lkr <= budget_lkr`), strictly integer quantities, semi-continuous MOQs, `PrivacyShield`, and `strict_offline_mode`.
- Zero cloud LLM calls in calibration or golden eval scenarios.
- Use `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest -v`; isolate all DB and checkpointer state in temporary directories (`*.db` never created or modified in workspace root).
- Never commit `*.db`, `.env`, or tracked `tests/__pycache__/*.pyc`.

---

### Task 1: Closed-Loop Calibration Storage & Deterministic Math

**Files:**
- Modify: `src/backend/db.py:106-122, 370-389`
- Create: `src/forecasting/calibration.py`
- Create: `tests/test_calibration.py`

**Interfaces:**
- Produces in `src/backend/db.py`:
  - SQLite table `order_feedback_outcomes (id INTEGER PRIMARY KEY AUTOINCREMENT, po_id TEXT NOT NULL, sku_id TEXT NOT NULL, suggested_qty INTEGER NOT NULL, approved_qty INTEGER NOT NULL, created_at TEXT NOT NULL)`
  - `record_feedback_outcomes(po_id: str, initial_items: List[Dict[str, Any]], approved_items: List[Dict[str, Any]], created_at: Optional[str] = None, db_path: Optional[str] = None) -> int`
  - `list_feedback_outcomes(sku_ids: Optional[List[str]] = None, limit_per_sku: int = 10, db_path: Optional[str] = None) -> List[Dict[str, Any]]`
- Produces in `src/forecasting/calibration.py`:
  - `compute_sku_calibration_factors(outcomes: List[Dict[str, Any]], min_samples: int = 2, min_multiplier: float = 0.75, max_multiplier: float = 1.15) -> Dict[str, Dict[str, Any]]`
  - `apply_calibration_to_deficits(deficits: List[Dict[str, Any]], factors_by_sku: Dict[str, Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]`

- [ ] **Step 1: Write failing tests in `tests/test_calibration.py`**

```python
import pytest
from src.backend.db import record_feedback_outcomes, list_feedback_outcomes
from src.forecasting.calibration import compute_sku_calibration_factors, apply_calibration_to_deficits


def test_record_and_list_feedback_outcomes_idempotent(tmp_path):
    db_file = str(tmp_path / "cal_test.db")
    initial = [{"sku_id": "SKU-001", "units_ordered": 20}, {"sku_id": "SKU-002", "units_ordered": 10}]
    approved = [{"sku_id": "SKU-001", "units_ordered": 15}]

    inserted = record_feedback_outcomes("PO-1", initial, approved, created_at="2026-11-26 10:00:00", db_path=db_file)
    assert inserted == 2
    # Idempotent re-write for same po_id must not duplicate
    assert record_feedback_outcomes("PO-1", initial, approved, created_at="2026-11-26 10:00:00", db_path=db_file) == 2

    rows = list_feedback_outcomes(["SKU-001", "SKU-002"], limit_per_sku=5, db_path=db_file)
    by_sku = {r["sku_id"]: r for r in rows}
    assert len(rows) == 2
    assert by_sku["SKU-001"]["suggested_qty"] == 20 and by_sku["SKU-001"]["approved_qty"] == 15
    assert by_sku["SKU-002"]["suggested_qty"] == 10 and by_sku["SKU-002"]["approved_qty"] == 0


def test_compute_calibration_factors_bounds_and_consistency():
    outcomes = [
        {"sku_id": "SKU-DOWN", "suggested_qty": 20, "approved_qty": 10},
        {"sku_id": "SKU-DOWN", "suggested_qty": 20, "approved_qty": 10},  # avg 0.50 -> clamped 0.75
        {"sku_id": "SKU-UP", "suggested_qty": 10, "approved_qty": 15},
        {"sku_id": "SKU-UP", "suggested_qty": 10, "approved_qty": 15},    # avg 1.50 -> clamped 1.15
        {"sku_id": "SKU-MIXED", "suggested_qty": 10, "approved_qty": 14},
        {"sku_id": "SKU-MIXED", "suggested_qty": 10, "approved_qty": 6},  # opposite directions -> 1.0
        {"sku_id": "SKU-SINGLE", "suggested_qty": 10, "approved_qty": 5}, # < 2 samples -> 1.0
    ]
    factors = compute_sku_calibration_factors(outcomes)
    assert factors["SKU-DOWN"]["multiplier"] == 0.75 and factors["SKU-DOWN"]["direction"] == "DECREASE"
    assert factors["SKU-UP"]["multiplier"] == 1.15 and factors["SKU-UP"]["direction"] == "INCREASE"
    assert factors["SKU-MIXED"]["multiplier"] == 1.0 and factors["SKU-MIXED"]["direction"] == "NEUTRAL"
    assert factors["SKU-SINGLE"]["multiplier"] == 1.0


def test_apply_calibration_to_deficits_does_not_mutate_raw_deficits():
    raw_deficits = [{"sku_id": "SKU-001", "product_name": "Milk", "units_needed": 20}]
    factors = {"SKU-001": {"sku_id": "SKU-001", "multiplier": 0.75, "samples": 3, "direction": "DECREASE", "reason": "3 past cuts"}}
    calibrated, notes = apply_calibration_to_deficits(raw_deficits, factors)
    assert raw_deficits[0]["units_needed"] == 20
    assert calibrated[0]["units_needed"] == 15
    assert len(notes) == 1
    assert notes[0]["multiplier"] == 0.75 and notes[0]["calibrated_units"] == 15
```

- [ ] **Step 2: Run test to verify it fails**

Run: `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest tests/test_calibration.py -v`
Expected: FAIL (`ImportError` / `ModuleNotFoundError`)

- [ ] **Step 3: Implement SQLite outcomes in `src/backend/db.py` and `src/forecasting/calibration.py`**

Implement `order_feedback_outcomes` table + `record_feedback_outcomes` + `list_feedback_outcomes` in `src/backend/db.py` using `contextlib.closing` and `_resolve_db_path`, and create `src/forecasting/calibration.py` matching exact spec signatures and bounds (`[0.75, 1.15]`, consistent direction guard, non-mutating copy).

- [ ] **Step 4: Run tests to verify they pass**

Run: `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest tests/test_calibration.py -v`
Expected: PASS

- [ ] **Step 5: Commit Task 1**

```bash
git add src/backend/db.py src/forecasting/calibration.py tests/test_calibration.py
git commit -m "feat: add SQLite feedback outcomes and bounded SKU calibration module"
```

---

### Task 2: Pipeline Snapshot, Export Outcomes Hook & UI Calibration Surface

**Files:**
- Modify: `src/agent/state.py:87-102`
- Modify: `src/agent/graph.py:39-55, 149-168, 211-225`
- Modify: `src/ui/static/index.html:237-245, 645-651`
- Modify: `src/ui/static/app.js:315-360`
- Modify: `src/ui/app.py:180-195`
- Modify: `tests/test_pipeline.py`
- Modify: `tests/test_api.py`

**Interfaces:**
- Consumes from Task 1: `record_feedback_outcomes`, `list_feedback_outcomes`, `compute_sku_calibration_factors`, `apply_calibration_to_deficits`.
- Produces on `RestockState`: `initial_optimized_items: List[Dict[str, Any]]`, `calibration_notes: List[Dict[str, Any]]`.
- Tailwind script version bumped to `/static/app.js?v=7`; `#calibration-notes-box` renders escaped calibration badges.

- [ ] **Step 1: Write failing pipeline & API tests in `tests/test_pipeline.py` and `tests/test_api.py`**

In `tests/test_pipeline.py`:
```python
def test_closed_loop_calibration_captures_initial_snapshot_and_adjusts_third_run():
    inv_df = pd.read_csv(ROOT_DIR / "data" / "sample_inventory.csv")
    sales_df = pd.read_csv(ROOT_DIR / "data" / "sample_sales.csv")
    seed_suppliers_from_json(str(ROOT_DIR / "data" / "sample_suppliers.json"))

    # Run 2 approval cycles cutting White Sugar (SKU-002) via replan
    base_sugar_units = None
    for idx in range(2):
        tid = f"cal_cycle_{idx}"
        s1 = run_restock_pipeline(
            budget_lkr=30000.0,
            inventory_records=inv_df.to_dict(orient="records"),
            sales_records=sales_df.to_dict(orient="records"),
            thread_id=tid,
            strict_offline_mode=True,
        )
        init_map = {it["sku_id"]: it["units_ordered"] for it in s1["initial_optimized_items"]}
        assert "SKU-002" in init_map
        base_sugar_units = base_sugar_units or init_map["SKU-002"]
        reduced_target = max(4, int(round(init_map["SKU-002"] * 0.75)))
        resume_pipeline_with_approval(
            approved=False,
            rejection_reason=f"set White Sugar to {reduced_target} units",
            thread_id=tid,
            save_as_rule=False,
        )
        resume_pipeline_with_approval(approved=True, thread_id=tid)

    # 3rd run should compute <= 0.80x calibration note on SKU-002 without any standing merchant_rules
    s3 = run_restock_pipeline(
        budget_lkr=30000.0,
        inventory_records=inv_df.to_dict(orient="records"),
        sales_records=sales_df.to_dict(orient="records"),
        thread_id="cal_cycle_3",
        strict_offline_mode=True,
    )
    cal_by_sku = {n["sku_id"]: n for n in s3["calibration_notes"]}
    assert "SKU-002" in cal_by_sku
    assert cal_by_sku["SKU-002"]["multiplier"] < 1.0
    assert cal_by_sku["SKU-002"]["calibrated_units"] < cal_by_sku["SKU-002"]["base_units"]
```
In `tests/test_api.py`: update `test_api_health_and_dashboard_html` for `/static/app.js?v=7` and assert `"calibration_notes"` presence on `/api/analyze` response!

- [ ] **Step 2: Run tests to verify they fail**

Run: `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest tests/test_pipeline.py -k calibration tests/test_api.py -k dashboard_html -v`
Expected: FAIL (`KeyError: 'initial_optimized_items'` / `AssertionError` on `app.js?v=7`)

- [ ] **Step 3: Wire calibration into `state.py`, `graph.py`, `index.html`, `app.js`, and `app.py`**

1. `src/agent/state.py`: add `initial_optimized_items: List[Dict[str, Any]] = Field(default_factory=list)` and `calibration_notes: List[Dict[str, Any]] = Field(default_factory=list)`.
2. `src/agent/graph.py`:
   - In `optimize_budget_node`: query `list_feedback_outcomes(...)`, compute factors & `(solver_deficits, calibration_notes)` (preserving raw `state.deficits`), pass `solver_deficits` into `optimize_purchasing_plan`, and capture `initial_optimized_items` when `state.replanning_cycles == 0 and not state.initial_optimized_items`.
   - In `export_order_node`: call `record_feedback_outcomes(po.get("po_id", ""), state.initial_optimized_items or state.optimized_items, po.get("items", []))` cleanly inside the persistence block (never failing order approval).
3. `src/ui/static/index.html` & `src/ui/static/app.js`:
   - Bump script tag to `/static/app.js?v=7`.
   - Add `#calibration-notes-box` beside `#applied-rules-box` and render escaped calibration pills (`renderCalibrationNotesBox(state.calibration_notes)`).
4. `src/ui/app.py`: display active `calibration_notes` caption/pills cleanly in Tab 1 right below applied rules.

- [ ] **Step 4: Run full test suite & `py_compile`**

Run: `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m py_compile src/agent/graph.py src/agent/state.py src/ui/app.py src/forecasting/calibration.py`
Run: `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest -v`
Expected: PASS

- [ ] **Step 5: Commit Task 2**

```bash
git add src/agent/state.py src/agent/graph.py src/ui/static/index.html src/ui/static/app.js src/ui/app.py tests/test_pipeline.py tests/test_api.py
git commit -m "feat: wire initial solver snapshot, calibration notes, and export outcomes into pipeline and UI"
```

---

### Task 3: Golden-Trajectory Eval Suite (`evals/` + `tests/test_evals.py`)

**Files:**
- Create: `evals/__init__.py`
- Create: `evals/scenarios.py`
- Create: `evals/runner.py`
- Create: `tests/test_evals.py`

**Interfaces:**
- Consumes full StockWise pipeline, `audit_purchase_order`, `parse_whatsapp_supplier_update`, `apply_supplier_updates`, `generate_expiry_promo_whatsapp`, `PrivacyShield`, `sanitize_csv_dataframe`, `chat_with_stockwise_agent`, and calibration helpers.
- Produces:
  - `evals.runner.run_golden_eval_suite() -> Dict[str, Any]` returning `{"total_scenarios": 6, "passed_scenarios": int, "failed_scenarios": int, "pass_rate": float, "scenarios": [...]}`.
  - `python -m evals.runner` CLI printing scorecard and returning exit `0` iff `failed_scenarios == 0`.

- [ ] **Step 1: Write failing eval integration test in `tests/test_evals.py`**

```python
from evals.runner import run_golden_eval_suite


def test_golden_trajectory_eval_suite_all_scenarios_pass():
    scorecard = run_golden_eval_suite()
    assert scorecard["total_scenarios"] == 6
    assert scorecard["failed_scenarios"] == 0, f"Failed eval scenarios: {[s for s in scorecard['scenarios'] if not s['passed']]}"
    assert scorecard["pass_rate"] == 100.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest tests/test_evals.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'evals'`)

- [ ] **Step 3: Implement `evals/__init__.py`, `evals/scenarios.py`, and `evals/runner.py`**

Implement all 6 isolated offline scenarios in `evals/scenarios.py`:
1. `tight_budget_moq` — budget `15,000 LKR` -> `0%` overrun, integer qty, MOQs satisfied, 7 LangGraph node names intact, `audit_report` attached.
2. `expiry_cap_and_audit` — expiring item (`days_to_expiry <= 3`) capped automatically when safe stock exists; forced override via feedback triggers `CRITICAL_FLAGS` (`expiry_conflict`); WhatsApp promo generated.
3. `whatsapp_quote_lifecycle` — parses `"Rs. 1,035"` / unit suffix / stock-flip quote, blocks prompt injection (`guardrail_blocked=True`), applies cleanly to temp SQLite, and drives supplier switch on re-solve.
4. `replan_and_standing_rules` — replan with `"no more than 8 White Sugar"` + `save_as_rule=True`, sequential partial merge `"prefer Pettah Central for White Sugar"`, enforced on subsequent run, and `"set White Sugar to 12 units"` single-run override.
5. `feedback_calibration_loop` — replays 2 consistent cuts on SQLite outcomes and verifies 3rd run computes `< 1.0x` calibration and populates `calibration_notes`.
6. `privacy_and_offline_parity` — verifies `PrivacyShield` masks product names, `SKU-*`, `SUP-*`, budgets, and PII across rationale/chat prompts, `sanitize_csv_dataframe` escapes `=CMD|...` and `\t` formulas, and `strict_offline_mode=True` performs `0` cloud LLM client calls.

In `evals/runner.py`, isolate each scenario inside `tempfile.TemporaryDirectory()` setting `STOCKWISE_DB_PATH` and `STOCKWISE_CHECKPOINT_DB_PATH`, calling `reset_shared_pipeline()` before/after, closing `_SHARED_CHECKPOINTER.conn` cleanly before deleting temp dirs, restoring prior environment variables, and exposing `run_golden_eval_suite()` + `main()`.

- [ ] **Step 4: Run CLI eval runner and full pytest suite**

Run:
- `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m evals.runner`
- `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest -v`
Check `git status --short` confirms zero `*.db` files left behind.

- [ ] **Step 5: Commit Task 3**

```bash
git add evals/__init__.py evals/scenarios.py evals/runner.py tests/test_evals.py
git commit -m "feat: add 6-scenario offline golden-trajectory eval suite and CLI scorecard"
```
