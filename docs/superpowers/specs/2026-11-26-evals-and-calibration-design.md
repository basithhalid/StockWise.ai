# StockWise AI — Closed-Loop Calibration & Golden-Trajectory Evals Design Spec

**Date:** 2026-11-26  
**Target Branch:** `rasindu` (after `4696dea`)  
**Approach:** Approach A — Initial Solver Snapshot + SQLite Feedback Outcomes + Standalone Offline `evals/` Harness

---

## 1. Goals & Preserved Invariants

Add two agent harness engineering upgrades while keeping StockWise AI's core execution model intact:
1. **Closed-Loop Feedback Calibration** — capture initial MILP suggestions vs. merchant-approved PO quantities in SQLite, compute bounded deterministic SKU multipliers (`0.75x–1.15x`) after consistent adjustments, apply them inside `optimize_budget_node`, and display active calibrations transparently in state and UI.
2. **Golden-Trajectory Eval Suite (`evals/`)** — run an offline, deterministic multi-scenario evaluation harness testing constraint safety, perishability & PO audit catch rates, WhatsApp quote lifecycle, standing rule precedence, feedback calibration, Privacy Shield masking, and strict offline parity, with a CLI scorecard and `pytest` integration.

### Preserved Invariants
- Exact 7 LangGraph nodes preserved in [src/agent/graph.py](src/agent/graph.py): `analyze_stock`, `source_suppliers`, `optimize_budget`, `reason_and_draft`, `human_approval_gate`, `export_order`, `replan`.
- All 5 tools in [src/agent/tools.py](src/agent/tools.py) remain untouched.
- Zero budget overrun (`total_spent_lkr <= budget_lkr`), strictly integer quantities, semi-continuous MOQs, `PrivacyShield`, and `strict_offline_mode` remain enforced.
- Full SQLite and LangGraph checkpointer isolation into temporary directories during evals and tests (`*.db` never created or modified in workspace root).

---

## 2. Capability 1: Closed-Loop Feedback Calibration

### SQLite Schema & Persistence ([src/backend/db.py](src/backend/db.py))
Add table `order_feedback_outcomes` in `init_db`:
```sql
CREATE TABLE IF NOT EXISTS order_feedback_outcomes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    po_id TEXT NOT NULL,
    sku_id TEXT NOT NULL,
    suggested_qty INTEGER NOT NULL,
    approved_qty INTEGER NOT NULL,
    created_at TEXT NOT NULL
)
```
Expose two functions using `_resolve_db_path` + `contextlib.closing`:
- `record_feedback_outcomes(po_id: str, initial_items: List[Dict[str, Any]], approved_items: List[Dict[str, Any]], created_at: Optional[str] = None, db_path: Optional[str] = None) -> int`
  - Skips if `not po_id`.
  - Deletes any existing rows for `po_id` within the transaction for idempotency, then aligns union of `sku_id`s across `initial_items` and `approved_items` (mapping missing initial qty to `0` and missing approved qty to `0`), inserts rows, commits, and returns inserted row count.
- `list_feedback_outcomes(sku_ids: Optional[List[str]] = None, limit_per_sku: int = 10, db_path: Optional[str] = None) -> List[Dict[str, Any]]`
  - Returns rows ordered newest first (`ORDER BY created_at DESC, id DESC`), sliced up to `limit_per_sku` rows per `sku_id`.

### Deterministic Calibration Engine ([src/forecasting/calibration.py](src/forecasting/calibration.py))
Create pure-Python module `src/forecasting/calibration.py`:
- `compute_sku_calibration_factors(outcomes: List[Dict[str, Any]], min_samples: int = 2, min_multiplier: float = 0.75, max_multiplier: float = 1.15) -> Dict[str, Dict[str, Any]]`
  - Groups outcomes by `sku_id` filtering only rows with `suggested_qty > 0`.
  - Requires `len(valid_rows) >= min_samples` (default `2`).
  - Computes per-row ratio `r = approved_qty / suggested_qty`, `down_count = sum(r < 0.95)`, `up_count = sum(r > 1.05)`, and weighted aggregate ratio `avg_ratio = sum(approved_qty) / sum(suggested_qty)`.
  - Clamps `raw_mult = max(min_multiplier, min(max_multiplier, round(avg_ratio, 2)))`.
  - Activates calibration (`multiplier != 1.0`) only when direction is consistent and magnitude is meaningful (`abs(raw_mult - 1.0) >= 0.05` and either `raw_mult < 1.0 and down_count >= min_samples and down_count > up_count` or `raw_mult > 1.0 and up_count >= min_samples and up_count > down_count`); otherwise returns `multiplier = 1.0`.
  - Returns per-SKU metadata: `{"sku_id": str, "multiplier": float, "samples": int, "direction": "DECREASE" | "INCREASE" | "NEUTRAL", "reason": str}`.
- `apply_calibration_to_deficits(deficits: List[Dict[str, Any]], factors_by_sku: Dict[str, Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]`
  - Returns `(calibrated_deficits_copy, calibration_notes)` leaving raw `deficits` untouched:
    - For any SKU with `multiplier != 1.0`, computes `calibrated_units = max(1, int(round(int(item["units_needed"]) * multiplier)))` (if `units_needed > 0`) and updates `units_needed = calibrated_units` on the copy passed into `optimize_purchasing_plan`.
    - Records clean metadata note in `calibration_notes`: `{"sku_id": str, "product_name": str, "base_units": int, "calibrated_units": int, "multiplier": float, "samples": int, "direction": str, "message": str}`.

### Pipeline Integration ([src/agent/state.py](src/agent/state.py), [src/agent/graph.py](src/agent/graph.py))
- Add to `RestockState`:
  - `initial_optimized_items: List[Dict[str, Any]] = Field(default_factory=list)`
  - `calibration_notes: List[Dict[str, Any]] = Field(default_factory=list)`
- In `optimize_budget_node`:
  - Load recent outcomes via `list_feedback_outcomes([d["sku_id"] for d in state.deficits])` (with safe try/except logging fallback), compute `factors = compute_sku_calibration_factors(outcomes)`, and build `(solver_deficits, calibration_notes) = apply_calibration_to_deficits(state.deficits, factors)`.
  - Pass `deficits=solver_deficits` into `optimize_purchasing_plan(...)` (raw `state.deficits` remains intact for analytics/UI). Standing `merchant_rules` and one-off `merchant_feedback` inside `optimize_purchasing_plan` remain authoritative on top of `solver_deficits`.
  - When `state.replanning_cycles == 0` and `not state.initial_optimized_items`, set `"initial_optimized_items": plan.get("items", [])` alongside `"optimized_items"`, `"total_allocated_cost"`, `"applied_rules"`, and `"calibration_notes"`.
- In `export_order_node`:
  - After `save_purchase_order(po)`, call `record_feedback_outcomes(po.get("po_id", ""), state.initial_optimized_items or state.optimized_items, po.get("items", []))` inside a logged `try/except` block (never crashing order approval).

### API & UI Surface ([src/ui/api.py](src/ui/api.py), [src/ui/static/index.html](src/ui/static/index.html), [src/ui/static/app.js](src/ui/static/app.js), [src/ui/app.py](src/ui/app.py))
- `calibration_notes` flows cleanly inside `state` returned by `/api/analyze` and `/api/decision`.
- Tailwind Tab 1 (`#calibration-notes-box`, cache-busted `/static/app.js?v=7`, all dynamic fields escaped via `escapedUserText`) and Streamlit Tab 1 render active calibration badges (e.g. `"White Sugar calibrated 0.75x from 2 past approvals: 20 -> 15 units"`).

---

## 3. Capability 2: Golden-Trajectory Eval Suite (`evals/`, `tests/test_evals.py`)

Create standalone package `evals/`:
- `evals/__init__.py`
- `evals/scenarios.py`: defines 6 deterministic offline scenarios executing real modules in isolated temp SQLite/checkpoint paths:
  1. `tight_budget_moq`: 15,000 LKR tight budget -> `0%` overrun, integer units, semi-continuous MOQs respected, 7 LangGraph node names intact, `audit_report` attached.
  2. `expiry_cap_and_audit`: expiring dairy item (`days_to_expiry <= 3`) skipped automatically when safe stock exists; forced override via feedback triggers `CRITICAL_FLAGS` (`expiry_conflict`) on `audit_report`; customer WhatsApp promo generated cleanly.
  3. `whatsapp_quote_lifecycle`: messy WhatsApp quote with `"Rs. 1,035"`, unit suffixes (`400 g`), and out-of-stock toggle parses accurately, blocks prompt-injection string (`guardrail_blocked=True`), applies to isolated SQLite, and drives supplier switch on subsequent pipeline run.
  4. `replan_and_standing_rules`: replan with `"cap White Sugar at 8"` + `save_as_rule=True`, sequential partial merge `"prefer Pettah Central for White Sugar"`, next run obeys both rules, and one-off `"set White Sugar to 12 units"` overrides for a single run.
  5. `feedback_calibration_loop`: replays 2 historical approvals where suggested qty (`20`) is cut to approved qty (`15`), verifies SQLite `order_feedback_outcomes` records both approvals cleanly, verifies 3rd pipeline run computes a `0.75x` calibration (`<= 15` target units) and populates `calibration_notes`.
  6. `privacy_and_offline_parity`: verifies `PrivacyShield` masks product names, `SKU-*`, `SUP-*`, exact budgets, and PII across rationale & chat payloads, `sanitize_csv_dataframe` prefixes `=CMD|...` / `\t...`, and `strict_offline_mode=True` invokes `0` cloud LLM client calls.
- `evals/runner.py`:
  - `run_golden_eval_suite() -> Dict[str, Any]`: sets per-scenario `tempfile.TemporaryDirectory()` for `STOCKWISE_DB_PATH` and `STOCKWISE_CHECKPOINT_DB_PATH` (restoring prior env vars and closing `_SHARED_CHECKPOINTER.conn` cleanly after each scenario), executes every scenario, records `{"name", "passed", "checks_passed", "checks_total", "duration_ms", "error"}`, and returns aggregate scorecard (`total_scenarios`, `passed_scenarios`, `failed_scenarios`, `pass_rate`, `scenarios`).
  - `main()` CLI entrypoint (`python -m evals.runner`) printing a concise formatted scorecard table and exiting `0` iff `failed_scenarios == 0` (else `1`).
- `tests/test_evals.py`: runs `run_golden_eval_suite()` inside `pytest` and asserts `scorecard["failed_scenarios"] == 0` and `scorecard["pass_rate"] == 100.0`.
