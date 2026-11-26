# StockWise AI — Smart Capabilities Design Spec

**Date:** 2026-11-26  
**Target Branch:** `rasindu` (after Option 2 baseline merge `2669a16`)  
**Approach:** Approach A — Deterministic In-Pipeline Enhancements (preserving all 7 LangGraph nodes and all 5 `tools.py` tools)

---

## 1. Goals & Non-Negotiable Invariants

Add three high-ROI shop-floor intelligence capabilities to StockWise AI:
1. **Confidence Scoring & Demand Uncertainty Bands** — surface demand reliability (`HIGH` / `MEDIUM` / `LOW`, `0–100` score) and min–max horizon demand bands using `active_days` and `daily_std` already computed in [analyzer.py](src/forecasting/analyzer.py).
2. **Persistent Shop-Owner Memory (`merchant_rules`)** — store per-SKU standing procurement rules in SQLite ([db.py](src/backend/db.py)), apply them deterministically in [optimizer.py](src/forecasting/optimizer.py), manage them via REST API & UI, and support one-click *"Save as standing rule"* from replanning feedback.
3. **Deterministic PO Self-Audit (`po_audit.py`)** — run fast, offline, zero-LLM verification checks inside `reason_and_draft_node` ([graph.py](src/agent/graph.py)) and attach structured warnings onto `final_purchase_order` before `human_approval_gate`.

### Preserved Invariants
- All 7 LangGraph node names remain unchanged: `analyze_stock`, `source_suppliers`, `optimize_budget`, `reason_and_draft`, `human_approval_gate`, `export_order`, `replan`.
- All 5 tools in [src/agent/tools.py](src/agent/tools.py) remain intact.
- MILP budget safety (`total_spent_lkr <= budget_lkr`), integer quantities, and semi-continuous MOQ constraints remain enforced.
- Zero-trust `PrivacyShield` and `strict_offline_mode` remain intact: none of the 3 new capabilities call cloud LLMs or weaken payload masking.
- Clean SQLite connection lifecycle (`contextlib.closing`) and full `tmp_path` DB isolation in `tests/`.

---

## 2. Capability 1: Confidence Scoring & Demand Uncertainty Bands

### Backend ([src/forecasting/analyzer.py](src/forecasting/analyzer.py))
- Keep `compute_sales_velocity` preserving existing columns and additionally exposing `observed_days` (`effective_window` or explicit scalar alongside `active_days`, `daily_std`, `daily_velocity`).
- Add helper `score_demand_confidence(active_days: int, observed_days: int, daily_velocity: float, daily_std: float, horizon_days: int = 7) -> Dict[str, Any]`:
  - If `active_days <= 0` or `daily_velocity <= 0`:
    - `confidence_score = 15`, `confidence_level = "LOW"`
    - `projected_7d_range = {"min": 0.0, "max": round(max(daily_std, 0.5) * horizon_days, 1)}`
  - Else:
    - `coverage = min(1.0, active_days / max(observed_days, 1))`
    - `cv = max(0.0, daily_std / daily_velocity)`
    - `stability = 1.0 / (1.0 + cv)`
    - `confidence_score = max(0, min(100, int(round(100.0 * (0.45 * coverage + 0.55 * stability)))))`
    - Short-history cap: if `active_days < 3`, clamp `confidence_score = min(confidence_score, 44)` and force `confidence_level = "LOW"`.
    - Otherwise map `confidence_level`: `"HIGH"` (`>= 75`), `"MEDIUM"` (`45–74`), `"LOW"` (`< 45`).
    - `projected_7d_range = {"min": max(0.0, round((daily_velocity - daily_std) * horizon_days, 1)), "max": round((daily_velocity + daily_std) * horizon_days, 1)}`.
- Attach `confidence_score`, `confidence_level`, and `projected_7d_range` to every dictionary returned by:
  - `calculate_inventory_deficits(...)`
  - `analyze_demand_trends_and_market_intelligence(...)`
- In `optimize_purchasing_plan(...)` ([src/forecasting/optimizer.py](src/forecasting/optimizer.py)), copy `confidence_score`, `confidence_level`, and `projected_7d_range` from the matched deficit entry onto each allocated PO line item so PO review, PO audit, and UI badges have direct access without altering MILP weights or bounds.

---

## 3. Capability 2: Persistent Merchant Rules

### SQLite Schema & CRUD ([src/backend/db.py](src/backend/db.py))
Add `merchant_rules` table inside `init_db`:
```sql
CREATE TABLE IF NOT EXISTS merchant_rules (
    sku_id TEXT PRIMARY KEY,
    max_order_qty INTEGER,
    blocked_sku INTEGER NOT NULL DEFAULT 0,
    preferred_supplier_id TEXT,
    blocked_supplier_id TEXT,
    notes TEXT,
    enabled INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL
)
```
Expose functions using `_resolve_db_path` + `contextlib.closing`:
- `upsert_merchant_rule(rule: Dict[str, Any], db_path: Optional[str] = None) -> Dict[str, Any]` — validates `sku_id` non-empty, `max_order_qty is None or int(max_order_qty) > 0`, `preferred_supplier_id != blocked_supplier_id` when both set; raises `ValueError` on invalid rule input.
- `list_merchant_rules(enabled_only: bool = False, db_path: Optional[str] = None) -> List[Dict[str, Any]]` — returns typed dicts ordered by `updated_at DESC, sku_id ASC`.
- `delete_merchant_rule(sku_id: str, db_path: Optional[str] = None) -> bool` — deletes rule by `sku_id` and returns whether a row was removed.

### Deterministic Rule Extraction & Optimizer Enforcement ([src/forecasting/optimizer.py](src/forecasting/optimizer.py), [src/agent/graph.py](src/agent/graph.py))
- Add `extract_standing_rules_from_feedback(feedback: str, inventory_records: List[Dict[str, Any]], supplier_quotes: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]`:
  - Clause-splits `feedback` deterministically (offline, zero LLM calls) and resolves mentioned products (`product_name` tokens / `sku_id`) against known SKUs:
    - Removal/block phrasing (`"never order"`, `"block"`, `"exclude"`, `"remove"`) -> `blocked_sku=True`
    - Cap phrasing (`"max N"`, `"cap ... at N"`, `"limit ... to N"`, `"no more than N"`) -> `max_order_qty=N`
    - Supplier preference phrasing (`"prefer <supplier>"`, `"always use <supplier>"`) -> matches `supplier_id`/`supplier_name` tokens -> `preferred_supplier_id`
    - Supplier avoidance phrasing (`"avoid <supplier>"`, `"never use <supplier>"`, `"block <supplier>"`) -> `blocked_supplier_id`
- Update `optimize_purchasing_plan(..., merchant_rules: Optional[List[Dict[str, Any]]] = None)`:
  - Index enabled rules by `sku_id`.
  - Precedence per SKU:
    1. If explicit one-off `merchant_feedback` targets this SKU directly (non-empty clause matching SKU tokens), feedback wins over standing `blocked_sku` / `max_order_qty` for this run.
    2. Otherwise, if `blocked_sku` is true, skip the SKU and record entry in `applied_rules`.
    3. Filter `quotes` to exclude `blocked_supplier_id` (if all quotes are excluded, skip SKU cleanly and record in `applied_rules`).
    4. Select quote: if `preferred_supplier_id` has an in-stock non-blocked quote and its `moq <= adj_max_units`, choose it; otherwise fall back to cheapest in-stock non-blocked quote (if `preferred_supplier_id` was skipped due to stockout/MOQ, record note in `applied_rules`).
    5. If `max_order_qty` is set (and not overridden by explicit feedback target on this SKU), clamp `adj_max_units = min(adj_max_units, int(max_order_qty))`.
  - Return `"applied_rules": List[Dict[str, Any]]` alongside `"items"` and budget totals.
- Wire `list_merchant_rules(enabled_only=True)` in `optimize_budget_node` ([src/agent/graph.py](src/agent/graph.py)) and store `applied_rules` on `RestockState`.

### Replan Save Hook & State ([src/agent/state.py](src/agent/state.py), [src/agent/runner.py](src/agent/runner.py), [src/agent/graph.py](src/agent/graph.py))
- Add fields to `RestockState`:
  - `save_feedback_as_rule: bool = False`
  - `applied_rules: List[Dict[str, Any]] = Field(default_factory=list)`
  - `audit_report: Optional[Dict[str, Any]] = None`
- Extend `resume_pipeline_with_approval(..., save_as_rule: bool = False)` in `runner.py` to pass `save_feedback_as_rule=save_as_rule` when resuming before `replan`.
- In `replan_node`: when `approved` is False, input passes `sanitize_merchant_input`, and `state.save_feedback_as_rule` is True, extract standing rules from `(clean_reason, state.inventory_records, state.supplier_quotes)` and persist via `upsert_merchant_rule`, then reset `save_feedback_as_rule: False` so future cycles don't re-save stale feedback.

---

## 4. Capability 3: Deterministic PO Self-Audit (`src/agent/po_audit.py`)

Create standalone pure-Python module `src/agent/po_audit.py` with `audit_purchase_order(po_doc: Dict[str, Any], state_data: Dict[str, Any]) -> Dict[str, Any]` executing 6 fast deterministic checks:
1. `budget_overrun` (`CRITICAL`) — `total_spent_lkr > budget_limit_lkr + 1e-6`.
2. `expiry_conflict` (`CRITICAL`) — any PO item `sku_id` present in `expiry_alerts` with `days_to_expiry <= 3`.
3. `overstock_conflict` (`WARNING`) — any PO item `sku_id` present in `overstock_items`.
4. `budget_concentration` (`WARNING`) — when `len(deficits) >= 2` and `total_spent_lkr > 0`, any single item's `total_cost_lkr / total_spent_lkr > 0.70`.
5. `low_confidence_spend` (`WARNING`) — any PO item with `confidence_level == "LOW"` where `total_cost_lkr / total_spent_lkr > 0.25`.
6. `rationale_mismatch` (`WARNING`) — if `rationale` cites explicit LKR totals (matching `(?:total\s+(?:spend|spent|cost)|budget\s+used)[^0-9]{0,20}(?:rs\.?|lkr)\s*([\d,]+(?:\.\d+)?)`), flag if value differs by `> 10%` from `total_spent_lkr` when `total_spent_lkr > 0`.

Return shape:
```python
{
    "status": "CLEAN" | "WARNINGS" | "CRITICAL_FLAGS",
    "critical_count": int,
    "warning_count": int,
    "checks": [
        {"code": str, "severity": "CRITICAL" | "WARNING", "sku_id": Optional[str], "message": str}
    ],
}
```
Invoke `audit_purchase_order(draft_po, state.model_dump())` inside `reason_and_draft_node` ([src/agent/graph.py](src/agent/graph.py)), embed `draft_po["audit_report"] = audit_report`, and return `"audit_report": audit_report` in `RestockState`.

---

## 5. API & UI Integration

### FastAPI ([src/ui/api.py](src/ui/api.py))
- Update `DecisionRequest` with `save_as_rule: bool = False` and pass `save_as_rule=req.save_as_rule` to `resume_pipeline_with_approval(...)`. Also return `saved_rules_count` (or active rules) in response metadata when convenient.
- Add REST endpoints:
  - `GET /api/rules` -> `{"rules": list_merchant_rules(enabled_only=False)}`
  - `POST /api/rules` -> Pydantic `MerchantRuleRequest` (`sku_id: str`, `max_order_qty: Optional[int]`, `blocked_sku: bool`, `preferred_supplier_id: Optional[str]`, `blocked_supplier_id: Optional[str]`, `notes: Optional[str]`, `enabled: bool = True`), returning HTTP `422` on invalid bounds/conflicting supplier IDs, persisting via `upsert_merchant_rule`.
  - `DELETE /api/rules/{sku_id}` -> calls `delete_merchant_rule(sku_id)` and returns `{"deleted": bool, "sku_id": sku_id}` (404 if absent).

### Tailwind Dashboard ([src/ui/static/index.html](src/ui/static/index.html), [src/ui/static/app.js](src/ui/static/app.js))
- Cache-bust `/static/app.js?v=6`.
- **Tab 1 (`1. Next Order`):**
  - Show Audit Banner above Approve/Replan showing `CLEAN` / `WARNINGS` / `CRITICAL_FLAGS` and itemized check messages (using `escapedUserText`).
  - Show Demand Confidence pill (`HIGH`/`MEDIUM`/`LOW` + score) on PO line items and active Standing Rules summary chip.
  - Add `"Save as standing rule"` checkbox beside the rejection feedback input (`#input-save-rule`) forwarded in `/api/decision`.
  - Add `"Standing Procurement Rules"` management card (`GET /api/rules`, quick Add/Update form -> `POST /api/rules`, Delete button -> `DELETE /api/rules/{sku_id}`).
- **Tab 3 (`3. Stock & Demand`):**
  - Show Confidence badge (`HIGH`/`MEDIUM`/`LOW` + `confidence_score%`) and `7d Range (min–max)` in the deficits/trends table.

### Streamlit UI ([src/ui/app.py](src/ui/app.py))
- Show Audit status banner/warnings in Tab 1 before Approve/Replan, Confidence pill/column in Tab 1 & Tab 3, `"Save as standing rule"` checkbox alongside replanning feedback, and a `"Standing Merchant Rules"` expander to view/add/delete rules.

---

## 6. Verification Strategy (TDD)

1. `tests/test_analyzer.py`: unit tests verifying `confidence_score`, `confidence_level` (`HIGH` / `MEDIUM` / `LOW`, `<3` active days cap), and `projected_7d_range` across steady, erratic (`high CV`), sparse, and zero-sales SKUs.
2. `tests/test_optimizer.py`: unit tests verifying `blocked_sku`, `max_order_qty`, `preferred_supplier_id` (and fallback when preferred supplier is out of stock), `blocked_supplier_id`, explicit feedback override precedence, and `extract_standing_rules_from_feedback`.
3. `tests/test_pipeline.py`: unit & integration tests verifying `merchant_rules` SQLite CRUD (`upsert`, `list`, `delete`, validation errors), `replan_node` persisting rules when `save_feedback_as_rule=True`, `po_audit.py` flagging all 6 check types accurately, and `reason_and_draft_node` attaching `audit_report` without adding extra graph nodes or LLM calls.
4. `tests/test_api.py`: integration tests (with `tmp_path` DB isolation) verifying `/api/rules` CRUD (`GET`, `POST`, `422`, `DELETE`, `404`), `POST /api/decision` with `save_as_rule=True` persisting and enforcing rules on the subsequent run, `/api/analyze` returning `confidence_level` / `projected_7d_range` / `audit_report`, and index HTML containing `/static/app.js?v=6`.
