# Smart Capabilities (Confidence Scoring, Persistent Merchant Rules, Deterministic PO Audit) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add deterministic demand confidence scoring & uncertainty bands, SQLite-backed persistent per-SKU merchant procurement rules with replan capture, and a deterministic pre-approval PO self-audit to StockWise AI across backend, pipeline, API, and UI.

**Architecture:** All three features extend StockWise AI deterministically without altering the 7 LangGraph node names (`analyze_stock`, `source_suppliers`, `optimize_budget`, `reason_and_draft`, `human_approval_gate`, `export_order`, `replan`), the 5 tools in `src/agent/tools.py`, or `PrivacyShield` / `strict_offline_mode` guarantees. Confidence scoring computes coverage + coefficient-of-variation scores in `analyzer.py`; standing rules live in a new SQLite `merchant_rules` table (`db.py`) enforced in `optimizer.py` with override precedence; and `po_audit.py` inspects the draft PO inside `reason_and_draft_node` right before `human_approval_gate`.

**Tech Stack:** Python 3.13 (`c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe`), Pandas, NumPy, SciPy MILP, SQLite (`sqlite3` + `contextlib.closing`), LangGraph, FastAPI/Pydantic, Tailwind + vanilla JS, Streamlit, Pytest.

**Spec:** `docs/superpowers/specs/2026-11-26-smart-capabilities-design.md`

## Global Constraints
- Preserve all 7 LangGraph node names in `src/agent/graph.py` (`analyze_stock`, `source_suppliers`, `optimize_budget`, `reason_and_draft`, `human_approval_gate`, `export_order`, `replan`).
- Do NOT alter signatures or behavior of the 5 tools in `src/agent/tools.py`.
- Enforce zero budget overrun (`total_spent_lkr <= budget_lkr`), strictly integer quantities, and semi-continuous MOQs in `src/forecasting/optimizer.py`.
- Zero cloud LLM calls inside confidence scoring, merchant rule extraction, or PO audit checks (`PrivacyShield` and `strict_offline_mode` must remain intact).
- All tests run with `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest -v`, and `tests/` must stay isolated via `tmp_path` (`STOCKWISE_DB_PATH` / `STOCKWISE_CHECKPOINT_DB_PATH`) so `*.db` files are never created or modified in the workspace.
- Never commit `*.db`, `.env`, or `__pycache__/*.pyc`.

---

### Task 1: Confidence Scoring & Demand Uncertainty Bands

**Files:**
- Modify: `src/forecasting/analyzer.py:12-140, 215-301`
- Modify: `src/forecasting/optimizer.py:190-285`
- Test: `tests/test_analyzer.py`

**Interfaces:**
- Produces in `src/forecasting/analyzer.py`:
  - `score_demand_confidence(active_days: int, observed_days: int, daily_velocity: float, daily_std: float, horizon_days: int = 7) -> Dict[str, Any]` returning `{"confidence_score": int, "confidence_level": "HIGH" | "MEDIUM" | "LOW", "projected_7d_range": {"min": float, "max": float}}`.
  - Adds `"confidence_score"`, `"confidence_level"`, and `"projected_7d_range"` to every dict in `calculate_inventory_deficits(...)` and `analyze_demand_trends_and_market_intelligence(...)`.
- Produces in `src/forecasting/optimizer.py`:
  - Allocated items in `optimize_purchasing_plan(...)` preserve `"confidence_score"`, `"confidence_level"`, and `"projected_7d_range"` (defaulting safely if absent on synthetic deficits).

- [ ] **Step 1: Write failing tests in `tests/test_analyzer.py`**

Read `tests/test_analyzer.py` first, then append tests verifying `HIGH`, `MEDIUM`, `LOW` (volatile vs `< 3` active days cap), zero-history fallback, and `projected_7d_range` ordering across `calculate_inventory_deficits` and `analyze_demand_trends_and_market_intelligence`:

```python
from src.forecasting.analyzer import (
    score_demand_confidence,
    calculate_inventory_deficits,
    analyze_demand_trends_and_market_intelligence,
)


def test_score_demand_confidence_levels_and_bounds():
    high = score_demand_confidence(active_days=14, observed_days=14, daily_velocity=5.0, daily_std=0.5, horizon_days=7)
    assert high["confidence_level"] == "HIGH"
    assert high["confidence_score"] >= 75
    assert high["projected_7d_range"] == {"min": 31.5, "max": 38.5}

    short_hist = score_demand_confidence(active_days=2, observed_days=14, daily_velocity=5.0, daily_std=0.0, horizon_days=7)
    assert short_hist["confidence_level"] == "LOW"
    assert short_hist["confidence_score"] <= 44

    volatile = score_demand_confidence(active_days=10, observed_days=14, daily_velocity=2.0, daily_std=4.0, horizon_days=7)
    assert volatile["confidence_level"] in ("LOW", "MEDIUM")
    assert volatile["projected_7d_range"]["min"] == 0.0
    assert volatile["projected_7d_range"]["max"] == 42.0

    no_sales = score_demand_confidence(active_days=0, observed_days=14, daily_velocity=0.0, daily_std=0.0, horizon_days=7)
    assert no_sales["confidence_level"] == "LOW"
    assert no_sales["confidence_score"] == 15


def test_deficits_and_trends_include_confidence_fields():
    inv = pd.DataFrame([
        {
            "sku_id": "SKU-STEADY",
            "product_name": "Steady Rice",
            "category": "Staples",
            "current_stock": 5,
            "min_safety_stock": 15,
            "unit_cost_lkr": 200.0,
            "selling_price_lkr": 240.0,
        },
        {
            "sku_id": "SKU-SPARSE",
            "product_name": "Sparse Spice",
            "category": "Spices",
            "current_stock": 2,
            "min_safety_stock": 10,
            "unit_cost_lkr": 100.0,
            "selling_price_lkr": 130.0,
        },
    ])
    dates = pd.date_range("2026-11-01", periods=10, freq="D")
    rows = [{"sku_id": "SKU-STEADY", "sale_date": d.strftime("%Y-%m-%d"), "units_sold": 4} for d in dates]
    rows.append({"sku_id": "SKU-SPARSE", "sale_date": "2026-11-10", "units_sold": 8})
    sales = pd.DataFrame(rows)

    deficits = calculate_inventory_deficits(inv, sales, horizon_days=7)
    by_sku = {d["sku_id"]: d for d in deficits}
    assert by_sku["SKU-STEADY"]["confidence_level"] == "HIGH"
    assert by_sku["SKU-STEADY"]["confidence_score"] >= 75
    assert by_sku["SKU-SPARSE"]["confidence_level"] == "LOW"
    assert by_sku["SKU-SPARSE"]["projected_7d_range"]["min"] <= by_sku["SKU-SPARSE"]["projected_7d_demand"] <= by_sku["SKU-SPARSE"]["projected_7d_range"]["max"]

    trends = analyze_demand_trends_and_market_intelligence(inv, sales, horizon_days=7)
    t_by_sku = {t["sku_id"]: t for t in trends}
    assert t_by_sku["SKU-STEADY"]["confidence_level"] == "HIGH"
    assert t_by_sku["SKU-SPARSE"]["confidence_level"] == "LOW"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest tests/test_analyzer.py -v`
Expected: FAIL (`ImportError: cannot import name 'score_demand_confidence'`)

- [ ] **Step 3: Implement confidence scoring in `src/forecasting/analyzer.py` and passthrough in `src/forecasting/optimizer.py`**

In `src/forecasting/analyzer.py`:
1. Add `score_demand_confidence`:
```python
def score_demand_confidence(
    active_days: int,
    observed_days: int,
    daily_velocity: float,
    daily_std: float,
    horizon_days: int = 7,
) -> Dict[str, Any]:
    """Computes deterministic demand confidence score (0-100), level, and horizon min/max band."""
    act = max(0, int(active_days or 0))
    obs = max(1, int(observed_days or 1))
    vel = max(0.0, float(daily_velocity or 0.0))
    std = max(0.0, float(daily_std or 0.0))
    hz = max(1, int(horizon_days or 7))

    if act <= 0 or vel <= 0.0:
        return {
            "confidence_score": 15,
            "confidence_level": "LOW",
            "projected_7d_range": {
                "min": 0.0,
                "max": round(max(std, 0.5) * hz, 1),
            },
        }

    coverage = min(1.0, act / float(obs))
    cv = std / vel
    stability = 1.0 / (1.0 + cv)
    score = max(0, min(100, int(round(100.0 * (0.45 * coverage + 0.55 * stability)))))

    if act < 3:
        score = min(score, 44)
        level = "LOW"
    elif score >= 75:
        level = "HIGH"
    elif score >= 45:
        level = "MEDIUM"
    else:
        level = "LOW"

    band_min = max(0.0, round((vel - std) * hz, 1))
    band_max = round((vel + std) * hz, 1)
    return {
        "confidence_score": int(score),
        "confidence_level": level,
        "projected_7d_range": {"min": band_min, "max": band_max},
    }
```
2. In `compute_sales_velocity`: add `grouped['observed_days'] = int(effective_window)` right before returning `grouped`.
3. In `calculate_inventory_deficits`: merge `['sku_id', 'daily_velocity', 'daily_std', 'active_days', 'observed_days', 'abc_tier']`, fillna (`daily_std=0.0`, `active_days=0`, `observed_days=1`), call `score_demand_confidence(...)`, and include `confidence_score`, `confidence_level`, `projected_7d_range` in each deficit dict.
4. In `analyze_demand_trends_and_market_intelligence`: add `active_days=('parsed_date', 'nunique')` to `stats_df` aggregation, compute `observed_span = max(1, int((max_date - df['parsed_date'].min()).days) + 1)`, call `score_demand_confidence(active_days, observed_span, adj_velocity, std_d, horizon_days=horizon_days)`, and attach `confidence_score`, `confidence_level`, `projected_7d_range` to each trend dict.

In `src/forecasting/optimizer.py`:
- Copy `confidence_score`, `confidence_level`, and `projected_7d_range` onto `candidates` and `allocated_items` (when present on `item`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest tests/test_analyzer.py tests/test_optimizer.py -v`
Expected: PASS

- [ ] **Step 5: Commit Task 1**

```bash
git add src/forecasting/analyzer.py src/forecasting/optimizer.py tests/test_analyzer.py
git commit -m "feat: add demand confidence scoring and horizon uncertainty bands"
```

---

### Task 2: Persistent Merchant Rules (SQLite CRUD, Feedback Rule Extraction, Optimizer & Replan Integration)

**Files:**
- Modify: `src/backend/db.py:88-105, 215-240`
- Modify: `src/forecasting/optimizer.py:1-195, 285-290`
- Modify: `src/agent/state.py:87-99`
- Modify: `src/agent/runner.py:96-120`
- Modify: `src/agent/graph.py:42, 142-160, 214-224`
- Test: `tests/test_optimizer.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Produces in `src/backend/db.py`:
  - `upsert_merchant_rule(rule: Dict[str, Any], db_path: Optional[str] = None) -> Dict[str, Any]`
  - `list_merchant_rules(enabled_only: bool = False, db_path: Optional[str] = None) -> List[Dict[str, Any]]`
  - `delete_merchant_rule(sku_id: str, db_path: Optional[str] = None) -> bool`
- Produces in `src/forecasting/optimizer.py`:
  - `extract_standing_rules_from_feedback(feedback: str, inventory_records: List[Dict[str, Any]], supplier_quotes: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]`
  - Updated `optimize_purchasing_plan(..., merchant_rules: Optional[List[Dict[str, Any]]] = None)` returning `"applied_rules": List[Dict[str, Any]]` alongside existing keys.
- Produces in `src/agent/state.py` & `src/agent/runner.py`:
  - `RestockState.save_feedback_as_rule: bool = False`, `RestockState.applied_rules: List[Dict[str, Any]] = Field(default_factory=list)`
  - `resume_pipeline_with_approval(approved: bool, rejection_reason: Optional[str] = None, thread_id: str = "default_session", save_as_rule: bool = False) -> Dict[str, Any]`

- [ ] **Step 1: Write failing tests in `tests/test_optimizer.py` and `tests/test_pipeline.py`**

Append rule-enforcement & extraction tests to `tests/test_optimizer.py`:
```python
from src.forecasting.optimizer import extract_standing_rules_from_feedback


def test_merchant_rules_enforcement_and_feedback_override():
    deficits = [
        {"sku_id": "SKU-A", "product_name": "Red Rice", "units_needed": 20, "abc_tier": "A", "urgency": "CRITICAL", "current_stock": 0, "min_safety_stock": 5},
        {"sku_id": "SKU-B", "product_name": "White Sugar", "units_needed": 20, "abc_tier": "A", "urgency": "HIGH", "current_stock": 2, "min_safety_stock": 5},
    ]
    quotes = [
        {"sku_id": "SKU-A", "supplier_id": "SUP-01", "supplier_name": "Kumara Wholesale", "unit_price_lkr": 200.0, "moq": 2, "in_stock": True},
        {"sku_id": "SKU-A", "supplier_id": "SUP-02", "supplier_name": "Pettah Central", "unit_price_lkr": 240.0, "moq": 2, "in_stock": True},
        {"sku_id": "SKU-B", "supplier_id": "SUP-01", "supplier_name": "Kumara Wholesale", "unit_price_lkr": 150.0, "moq": 2, "in_stock": True},
    ]
    rules = [
        {"sku_id": "SKU-A", "max_order_qty": 8, "preferred_supplier_id": "SUP-02", "blocked_supplier_id": None, "blocked_sku": False, "enabled": True},
        {"sku_id": "SKU-B", "blocked_sku": True, "enabled": True},
    ]

    plan = optimize_purchasing_plan(budget_lkr=10000.0, deficits=deficits, supplier_quotes=quotes, merchant_rules=rules)
    items_by_sku = {it["sku_id"]: it for it in plan["items"]}
    assert "SKU-B" not in items_by_sku
    assert items_by_sku["SKU-A"]["units_ordered"] == 8
    assert items_by_sku["SKU-A"]["supplier_id"] == "SUP-02"
    assert len(plan["applied_rules"]) == 2

    # Explicit one-off feedback overrides standing max_order_qty for SKU-A
    override_plan = optimize_purchasing_plan(
        budget_lkr=10000.0,
        deficits=deficits,
        supplier_quotes=quotes,
        merchant_feedback="set Red Rice to 12 units",
        merchant_rules=rules,
    )
    override_by_sku = {it["sku_id"]: it for it in override_plan["items"]}
    assert override_by_sku["SKU-A"]["units_ordered"] == 12


def test_extract_standing_rules_from_feedback():
    inventory = [
        {"sku_id": "SKU-002", "product_name": "White Sugar 1kg"},
        {"sku_id": "SKU-005", "product_name": "Farm Fresh Eggs"},
    ]
    quotes = [
        {"supplier_id": "SUP-01", "supplier_name": "Kumara Wholesale Distributors"},
        {"supplier_id": "SUP-02", "supplier_name": "Pettah Central Traders"},
    ]
    rules = extract_standing_rules_from_feedback(
        "cap Farm Fresh Eggs at 15, never order White Sugar, prefer Pettah Central for Eggs",
        inventory_records=inventory,
        supplier_quotes=quotes,
    )
    by_sku = {r["sku_id"]: r for r in rules}
    assert by_sku["SKU-005"]["max_order_qty"] == 15
    assert by_sku["SKU-005"]["preferred_supplier_id"] == "SUP-02"
    assert by_sku["SKU-002"]["blocked_sku"] is True
```

And append SQLite CRUD + replan persistence tests in `tests/test_pipeline.py`:
```python
from src.backend.db import upsert_merchant_rule, list_merchant_rules, delete_merchant_rule


def test_merchant_rules_crud_and_replan_persistence():
    saved = upsert_merchant_rule({
        "sku_id": "SKU-002",
        "max_order_qty": 12,
        "blocked_sku": False,
        "preferred_supplier_id": "SUP-01",
        "notes": "Keep sugar below 12",
        "enabled": True,
    })
    assert saved["sku_id"] == "SKU-002"
    assert saved["max_order_qty"] == 12
    assert len(list_merchant_rules()) == 1

    with pytest.raises(ValueError):
        upsert_merchant_rule({"sku_id": "SKU-002", "preferred_supplier_id": "SUP-01", "blocked_supplier_id": "SUP-01"})

    inv_df = pd.read_csv(ROOT_DIR / "data" / "sample_inventory.csv")
    sales_df = pd.read_csv(ROOT_DIR / "data" / "sample_sales.csv")
    seed_suppliers_from_json(str(ROOT_DIR / "data" / "sample_suppliers.json"))

    tid = "test_rule_replan_session"
    run_restock_pipeline(
        budget_lkr=30000.0,
        inventory_records=inv_df.to_dict(orient="records"),
        sales_records=sales_df.to_dict(orient="records"),
        thread_id=tid,
    )
    resumed = resume_pipeline_with_approval(
        approved=False,
        rejection_reason="cap White Sugar at 10",
        thread_id=tid,
        save_as_rule=True,
    )
    sugar_rules = [r for r in list_merchant_rules() if r["sku_id"] == "SKU-002"]
    assert sugar_rules and sugar_rules[0]["max_order_qty"] == 10
    sugar_items = [it for it in resumed["optimized_items"] if it["sku_id"] == "SKU-002"]
    assert not sugar_items or sugar_items[0]["units_ordered"] <= 10
    assert delete_merchant_rule("SKU-002") is True
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest tests/test_optimizer.py tests/test_pipeline.py -v`
Expected: FAIL (`ImportError` for `extract_standing_rules_from_feedback` / `upsert_merchant_rule`)

- [ ] **Step 3: Implement SQLite CRUD in `db.py`, extraction/enforcement in `optimizer.py`, and wiring in `state.py` / `runner.py` / `graph.py`**

1. **`src/backend/db.py`:**
   - Inside `init_db`, add `CREATE TABLE IF NOT EXISTS merchant_rules (...)` with columns `(sku_id TEXT PRIMARY KEY, max_order_qty INTEGER, blocked_sku INTEGER NOT NULL DEFAULT 0, preferred_supplier_id TEXT, blocked_supplier_id TEXT, notes TEXT, enabled INTEGER NOT NULL DEFAULT 1, updated_at TEXT NOT NULL)`.
   - Add `upsert_merchant_rule(rule, db_path=None)`: validate `sku_id` non-empty stripped string; validate `max_order_qty is None or int(max_order_qty) > 0`; strip optional `preferred_supplier_id` / `blocked_supplier_id` and raise `ValueError` if both are non-empty and identical; timestamp `datetime.now().strftime("%Y-%m-%d %H:%M:%S")`; `INSERT INTO merchant_rules ... ON CONFLICT(sku_id) DO UPDATE SET ...`; return normalized dict with booleans `blocked_sku`, `enabled`.
   - Add `list_merchant_rules(enabled_only=False, db_path=None)` and `delete_merchant_rule(sku_id, db_path=None)`.

2. **`src/forecasting/optimizer.py`:**
   - Add `extract_standing_rules_from_feedback(feedback, inventory_records, supplier_quotes=None)`:
     - Split on `,`, `;`, `and`, newline.
     - Match each clause to one or more SKUs (`_token_matches_clause` + `\b<sku_id>\b`).
     - Detect `blocked_sku` (`never order`, `block `, `exclude `, `remove `), `max_order_qty` (`(?:cap|limit|max|maximum|no more than)[^0-9]{0,20}(\d+)` or `at\s+(\d+)`), `preferred_supplier_id` (`(?:prefer|always use)\s+...` matching supplier_id or supplier_name tokens), and `blocked_supplier_id` (`(?:avoid|never use|block)\s+...` matching supplier_id/name).
     - Merge multiple clauses targeting the same SKU into one rule dict per SKU.
   - Update `optimize_purchasing_plan(..., merchant_rules: Optional[List[Dict[str, Any]]] = None)`:
     - Build `rules_by_sku` for `r.get("enabled", True)`.
     - Inside candidate construction loop, detect if explicit feedback matched this SKU (`feedback_targeted = has_explicit_feedback and _token_matches_clause(...)` or `adj_weight != weight or adj_max_units != max_u`).
     - Apply `blocked_sku`, `blocked_supplier_id`, `preferred_supplier_id`, and `max_order_qty` following spec precedence, appending a concise dict (`sku_id`, `action`, `detail`) to `applied_rules`.
     - Return `"applied_rules": applied_rules` in both empty-candidate and main return dicts.

3. **`src/agent/state.py`, `src/agent/runner.py`, `src/agent/graph.py`:**
   - Add `save_feedback_as_rule: bool = False`, `applied_rules: List[Dict[str, Any]] = Field(default_factory=list)`, `audit_report: Optional[Dict[str, Any]] = None` to `RestockState`.
   - Update `resume_pipeline_with_approval(approved, rejection_reason=None, thread_id="default_session", save_as_rule=False)` to pass `"save_feedback_as_rule": bool(save_as_rule and not approved)`.
   - In `optimize_budget_node`: fetch `rules = list_merchant_rules(enabled_only=True)`, pass `merchant_rules=rules` to `optimize_purchasing_plan(...)`, return `"applied_rules": plan.get("applied_rules", [])`.
   - In `replan_node`: if `sanitized_ok and state.save_feedback_as_rule`, call `extract_standing_rules_from_feedback(clean_reason, state.inventory_records, state.supplier_quotes)` and upsert each rule via `upsert_merchant_rule(r)` (recording errors cleanly in `logs` without crashing replan); always return `"save_feedback_as_rule": False`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest tests/test_optimizer.py tests/test_pipeline.py -v`
Expected: PASS

- [ ] **Step 5: Commit Task 2**

```bash
git add src/backend/db.py src/forecasting/optimizer.py src/agent/state.py src/agent/runner.py src/agent/graph.py tests/test_optimizer.py tests/test_pipeline.py
git commit -m "feat: add persistent SQLite merchant rules and replan rule capture"
```

---

### Task 3: Deterministic PO Self-Audit (`po_audit.py` + `reason_and_draft_node`)

**Files:**
- Create: `src/agent/po_audit.py`
- Modify: `src/agent/graph.py:161-190`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Produces in `src/agent/po_audit.py`:
  - `audit_purchase_order(po_doc: Dict[str, Any], state_data: Dict[str, Any]) -> Dict[str, Any]` returning `{"status": "CLEAN" | "WARNINGS" | "CRITICAL_FLAGS", "critical_count": int, "warning_count": int, "checks": [{"code": str, "severity": "CRITICAL" | "WARNING", "sku_id": Optional[str], "message": str}]}`.
- Produces in `src/agent/graph.py`:
  - `reason_and_draft_node` attaches `draft_po["audit_report"] = audit_report` and returns `"audit_report": audit_report` in state.

- [ ] **Step 1: Write failing tests in `tests/test_pipeline.py`**

```python
from src.agent.po_audit import audit_purchase_order


def test_po_audit_detects_conflicts_concentration_confidence_and_clean():
    clean_po = {
        "budget_limit_lkr": 10000.0,
        "total_spent_lkr": 6000.0,
        "rationale": "Total spent LKR 6,000.00 across two steady staples.",
        "items": [
            {"sku_id": "SKU-1", "product_name": "Rice", "units_ordered": 10, "total_cost_lkr": 3200.0, "confidence_level": "HIGH"},
            {"sku_id": "SKU-2", "product_name": "Dhal", "units_ordered": 10, "total_cost_lkr": 2800.0, "confidence_level": "HIGH"},
        ],
    }
    clean_res = audit_purchase_order(clean_po, {"deficits": clean_po["items"], "expiry_alerts": [], "overstock_items": []})
    assert clean_res["status"] == "CLEAN"
    assert clean_res["checks"] == []

    risky_po = {
        "budget_limit_lkr": 5000.0,
        "total_spent_lkr": 5200.0,
        "rationale": "Total spent LKR 1,000.00 only.",
        "items": [
            {"sku_id": "SKU-EXP", "product_name": "Fresh Milk", "units_ordered": 10, "total_cost_lkr": 4000.0, "confidence_level": "LOW"},
            {"sku_id": "SKU-OV", "product_name": "Tea Pack", "units_ordered": 4, "total_cost_lkr": 1200.0, "confidence_level": "HIGH"},
        ],
    }
    risky_res = audit_purchase_order(
        risky_po,
        {
            "deficits": [{"sku_id": "SKU-EXP"}, {"sku_id": "SKU-OV"}],
            "expiry_alerts": [{"sku_id": "SKU-EXP", "days_to_expiry": 2}],
            "overstock_items": [{"sku_id": "SKU-OV"}],
        },
    )
    codes = {c["code"] for c in risky_res["checks"]}
    assert risky_res["status"] == "CRITICAL_FLAGS"
    assert {"budget_overrun", "expiry_conflict", "overstock_conflict", "budget_concentration", "low_confidence_spend", "rationale_mismatch"}.issubset(codes)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest tests/test_pipeline.py -k po_audit -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'src.agent.po_audit'`)

- [ ] **Step 3: Implement `src/agent/po_audit.py` and hook into `reason_and_draft_node` (`src/agent/graph.py`)**

Implement `audit_purchase_order(po_doc, state_data)` checking all 6 deterministic rules cleanly, and in `src/agent/graph.py:reason_and_draft_node`:
```python
    audit_report = audit_purchase_order(draft_po, state.model_dump())
    draft_po["audit_report"] = audit_report

    return {
        "agent_rationale": rationale,
        "final_purchase_order": draft_po,
        "audit_report": audit_report,
    }
```

- [ ] **Step 4: Run full test suite to verify pipeline & audit pass**

Run: `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest tests/test_pipeline.py -v`
Expected: PASS

- [ ] **Step 5: Commit Task 3**

```bash
git add src/agent/po_audit.py src/agent/graph.py tests/test_pipeline.py
git commit -m "feat: add deterministic PO self-audit checks before human approval"
```

---

### Task 4: FastAPI Rules/Decision Endpoints & UI Integration

**Files:**
- Modify: `src/ui/api.py:60-87, 200-240, 276-316`
- Modify: `src/ui/static/index.html:240-315, 402-417, 570-575`
- Modify: `src/ui/static/app.js:280-360, 560-725`
- Modify: `src/ui/app.py:165-230, 275-315`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes from Tasks 1–3: `upsert_merchant_rule`, `list_merchant_rules`, `delete_merchant_rule`, `resume_pipeline_with_approval(..., save_as_rule=...)`, `audit_report`, `applied_rules`, and `confidence_score` / `confidence_level` / `projected_7d_range`.
- Produces in `src/ui/api.py`:
  - `GET /api/rules` -> `{"rules": [...]}`
  - `POST /api/rules` (`MerchantRuleRequest`) -> `{"rule": ..., "status": "saved"}` (422 on invalid input)
  - `DELETE /api/rules/{sku_id}` -> `{"deleted": True, "sku_id": sku_id}` (404 if missing)
  - `DecisionRequest.save_as_rule: bool = False`

- [ ] **Step 1: Write failing integration tests in `tests/test_api.py`**

Append tests verifying `/api/rules` CRUD (`GET`, `POST`, `422`, `DELETE`, `404`), `POST /api/decision` (`save_as_rule=True`) enforcing standing rules on next `/api/analyze`, `confidence_level` + `projected_7d_range` + `audit_report` in `/api/analyze` output, and `/static/app.js?v=6` in `/`:

```python
def test_api_rules_crud_decision_save_audit_and_confidence():
    client = TestClient(app)

    # 1. Analyze returns confidence metrics + deterministic audit report
    an_res = client.post("/api/analyze", data={"budget_lkr": "30000", "planning_horizon_days": "7", "strict_offline_mode": "true"})
    assert an_res.status_code == 200
    an_json = an_res.json()
    deficits = an_json["state"]["deficits"]
    assert deficits and deficits[0]["confidence_level"] in ("HIGH", "MEDIUM", "LOW")
    assert "projected_7d_range" in deficits[0]
    audit = an_json["state"]["audit_report"]
    assert audit["status"] in ("CLEAN", "WARNINGS", "CRITICAL_FLAGS")

    # 2. Rules CRUD
    assert client.get("/api/rules").json()["rules"] == []
    bad_res = client.post("/api/rules", json={"sku_id": "SKU-002", "preferred_supplier_id": "SUP-01", "blocked_supplier_id": "SUP-01"})
    assert bad_res.status_code == 422

    post_res = client.post("/api/rules", json={"sku_id": "SKU-002", "max_order_qty": 9, "notes": "Small shelf"})
    assert post_res.status_code == 200
    assert post_res.json()["rule"]["max_order_qty"] == 9
    assert len(client.get("/api/rules").json()["rules"]) == 1

    # 3. Analyze respects standing rule (SKU-002 capped <= 9)
    an2 = client.post("/api/analyze", data={"budget_lkr": "30000", "planning_horizon_days": "7", "strict_offline_mode": "true"}).json()
    sku2_items = [it for it in an2["state"]["optimized_items"] if it["sku_id"] == "SKU-002"]
    assert not sku2_items or sku2_items[0]["units_ordered"] <= 9

    # 4. Replan with save_as_rule=True persists rule in SQLite
    dec = client.post("/api/decision", json={
        "thread_id": "web_dashboard_session",
        "approved": False,
        "rejection_reason": "never order White Sugar",
        "save_as_rule": True,
    })
    assert dec.status_code == 200
    rules_map = {r["sku_id"]: r for r in client.get("/api/rules").json()["rules"]}
    assert rules_map["SKU-002"]["blocked_sku"] is True

    del_res = client.delete("/api/rules/SKU-002")
    assert del_res.status_code == 200 and del_res.json()["deleted"] is True
    assert client.delete("/api/rules/SKU-002").status_code == 404
```
Also update `test_api_health_and_dashboard_html` to assert `"/static/app.js?v=6"`.

- [ ] **Step 2: Run test to verify it fails**

Run: `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest tests/test_api.py -v`
Expected: FAIL (`KeyError: 'confidence_level'`, `404` on `/api/rules`, `AssertionError` on `/static/app.js?v=6`)

- [ ] **Step 3: Implement FastAPI endpoints and Tailwind + Streamlit UI updates**

1. `src/ui/api.py`: add `save_as_rule: bool = False` on `DecisionRequest`, `MerchantRuleRequest` Pydantic model, `GET /api/rules`, `POST /api/rules`, `DELETE /api/rules/{sku_id}`.
2. `src/ui/static/index.html` & `src/ui/static/app.js`:
   - Bump script tag to `/static/app.js?v=6`.
   - Tab 1: `#audit-banner-box`, confidence pill on PO items, active `#applied-rules-box`, `#input-save-rule` checkbox (`"Save as standing rule"`), and `"Standing Procurement Rules"` card (`loadMerchantRules()`, `saveMerchantRule()`, `removeMerchantRule()`), using `escapedUserText(...)` for all dynamic strings.
   - Tab 3: show Confidence pill (`HIGH`/`MEDIUM`/`LOW` + `%`) and `7d Range` (`min–max units`) in `#deficits-table-body`.
3. `src/ui/app.py`:
   - Tab 1: Audit status callout before Approve/Replan, Confidence column in PO table, `"Save as standing rule"` checkbox beside replan input, `"⚖️ Standing Merchant Rules"` expander (view / add / delete).
   - Tab 3: Confidence & `7d Range` display on deficit rows.

- [ ] **Step 4: Run full test suite (`py_compile` + `pytest -v`) and verify clean `git status`**

Run:
- `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m py_compile src/ui/api.py src/ui/app.py src/agent/po_audit.py`
- `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest -v`
Expected: all tests PASS (0 failed, 0 skipped) and zero `*.db` files in `git status`.

- [ ] **Step 5: Commit Task 4**

```bash
git add src/ui/api.py src/ui/static/index.html src/ui/static/app.js src/ui/app.py tests/test_api.py
git commit -m "feat: expose confidence bands, PO self-audit, and merchant rules in API and UI"
```

---

## Plan Self-Review Checklist
1. **Spec coverage:** Section 2 (Confidence Scoring) -> Task 1; Section 3 (Persistent Merchant Rules) -> Task 2 + Task 4; Section 4 (Deterministic PO Self-Audit) -> Task 3 + Task 4; Section 5 (API & UI) -> Task 4; Section 6 (TDD tests) -> Tasks 1–4.
2. **Placeholder scan:** Zero `TBD`/`TODO`, all signatures and checks explicitly specified.
3. **Type consistency:** `confidence_score`, `confidence_level`, `projected_7d_range`, `merchant_rules`, `applied_rules`, `save_feedback_as_rule`, `save_as_rule`, `audit_report`, `upsert_merchant_rule`, `list_merchant_rules`, `delete_merchant_rule`, `extract_standing_rules_from_feedback`, `audit_purchase_order` match across every task boundary.
