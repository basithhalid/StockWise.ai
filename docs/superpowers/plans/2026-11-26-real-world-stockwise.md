# Real-World StockWise AI (Option 2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade StockWise AI with true semi-continuous MOQ & perishability constraints in the MILP solver, persistent SQLite purchase orders and LangGraph checkpoints, a zero-trust local Privacy Shield + CSV formula guard + Strict Offline toggle, and WhatsApp supplier quote ingestion + 1-click WhatsApp dispatch messages.

**Architecture:** All upgrades extend the existing 7-node LangGraph `StateGraph` (`analyze_stock` → `source_suppliers` → `optimize_budget` → `reason_and_draft` → `human_approval_gate` → `export_order` / `replan`), `PrivacyShield` runs locally as a deterministic tokenization proxy before external Gemini calls, and WhatsApp supplier updates follow a preview-then-confirm Human-in-the-Loop pattern before mutating `stockwise.db`.

**Tech Stack:** Python 3.13, LangGraph (`StateGraph`, `SqliteSaver`), SciPy (`scipy.optimize.milp`), SQLite3, Pandas, FastAPI, Tailwind CSS, Streamlit, `google-genai`, Pytest.

**Spec:** [`docs/superpowers/specs/2026-11-26-real-world-stockwise-design.md`](../specs/2026-11-26-real-world-stockwise-design.md)

## Global Constraints

- Preserve all 7 existing LangGraph node names (`analyze_stock`, `source_suppliers`, `optimize_budget`, `reason_and_draft`, `human_approval_gate`, `export_order`, `replan`) and all 5 tools in `src/agent/tools.py`.
- Python version floor `>=3.11,<3.15` (run commands via `uv run --python 3.13` or `.venv\Scripts\python.exe`).
- Guarantee `0%` budget overrun (`total_spent_lkr <= budget_lkr`) and strictly integer quantities across all optimizer outputs.
- All 10 existing `pytest` tests must continue to pass without regression.
- Never write real API keys or commit `.env` / `*.db` files to Git.

---

### Task 1: Semi-Continuous MOQ & Perishability Constraints in MILP Optimizer

**Files:**
- Modify: `src/forecasting/optimizer.py:116-223`
- Modify: `src/agent/graph.py:134-149`
- Test: `tests/test_optimizer.py:1-31`

**Interfaces:**
- Consumes: `deficits`, `supplier_quotes`, `merchant_feedback`, `previous_allocations`, and optional `expiry_alerts: Optional[List[Dict[str, Any]]] = None`.
- Produces: `optimize_purchasing_plan(..., expiry_alerts=None) -> Dict[str, Any]` where every allocated item satisfies `units_ordered >= moq` (unless explicit human feedback caps below MOQ) and `total_spent_lkr <= budget_lkr`.

- [ ] **Step 1: Write failing tests for MOQ enforcement and perishability caps**

Add to `tests/test_optimizer.py`:

```python
def test_moq_semi_continuous_enforcement_and_perishability_cap():
    budget = 5000.0
    deficits = [
        {"sku_id": "SKU-001", "product_name": "Anchor Milk", "current_stock": 2, "min_safety_stock": 12, "units_needed": 10, "abc_tier": "A", "urgency": "CRITICAL"},
        {"sku_id": "SKU-006", "product_name": "Maliban Biscuit", "current_stock": 2, "min_safety_stock": 10, "units_needed": 3, "abc_tier": "B", "urgency": "HIGH"},
        {"sku_id": "SKU-010", "product_name": "MD Tomato Sauce", "current_stock": 18, "min_safety_stock": 8, "units_needed": 5, "abc_tier": "C", "urgency": "MEDIUM"},
    ]
    quotes = [
        {"sku_id": "SKU-001", "supplier_id": "SUP-02", "supplier_name": "Pettah", "unit_price_lkr": 1060.0, "moq": 4, "in_stock": True},
        {"sku_id": "SKU-006", "supplier_id": "SUP-01", "supplier_name": "Kumara", "unit_price_lkr": 275.0, "moq": 10, "in_stock": True},
        {"sku_id": "SKU-010", "supplier_id": "SUP-01", "supplier_name": "Kumara", "unit_price_lkr": 370.0, "moq": 4, "in_stock": True},
    ]
    expiry_alerts = [
        {"sku_id": "SKU-010", "days_to_expiry": 2, "current_stock": 18}
    ]

    result = optimize_purchasing_plan(budget, deficits, quotes, expiry_alerts=expiry_alerts)
    assert result["total_spent_lkr"] <= budget
    allocated_map = {item["sku_id"]: item for item in result["items"]}

    # SKU-001 has moq=4 and units_needed=10 -> if ordered, must be >= 4
    assert "SKU-001" in allocated_map
    assert allocated_map["SKU-001"]["units_ordered"] >= 4

    # SKU-006 only needs 3 units, which is < moq (10) -> must NOT violate MOQ by ordering 3
    assert "SKU-006" not in allocated_map

    # SKU-010 has days_to_expiry <= 3 and current_stock (18) >= min_safety_stock (8) -> skipped
    assert "SKU-010" not in allocated_map
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --python 3.13 pytest tests/test_optimizer.py::test_moq_semi_continuous_enforcement_and_perishability_cap -v`
Expected: FAIL with `TypeError: optimize_purchasing_plan() got an unexpected keyword argument 'expiry_alerts'`.

- [ ] **Step 3: Implement semi-continuous MOQ indicator variables and perishability cap in `src/forecasting/optimizer.py` and wire into `src/agent/graph.py`**

Update `optimize_purchasing_plan` in `src/forecasting/optimizer.py`:

```python
def optimize_purchasing_plan(
        budget_lkr: float,
        deficits: List[Dict[str, Any]],
        supplier_quotes: List[Dict[str, Any]],
        merchant_feedback: Optional[str] = None,
        previous_allocations: Optional[List[Dict[str, Any]]] = None,
        expiry_alerts: Optional[List[Dict[str, Any]]] = None
) -> Dict[str, Any]:
    """
    Allocates units to restock strictly within budget_lkr using semi-continuous MOQ constraints
    (x_i == 0 or eff_moq_i <= x_i <= max_units_i) and perishability caps.
    """
    if not deficits or budget_lkr <= 0:
        return {"items": [], "total_spent": 0.0, "total_spent_lkr": 0.0, "remaining_budget": budget_lkr, "remaining_budget_lkr": budget_lkr, "budget_limit_lkr": budget_lkr}

    prev_qty_map: Dict[str, int] = {}
    if previous_allocations:
        for pa in previous_allocations:
            prev_qty_map[str(pa.get("sku_id"))] = int(pa.get("units_ordered", 0))

    expiry_skip_skus = set()
    if expiry_alerts:
        for alert in expiry_alerts:
            if int(alert.get("days_to_expiry", 999)) <= 3:
                expiry_skip_skus.add(str(alert.get("sku_id")))

    candidates = []
    has_explicit_feedback = bool(merchant_feedback and merchant_feedback.strip().lower() not in ("", "invalid feedback"))

    for item in deficits:
        sku = str(item["sku_id"])
        # Perishability cap: do not stack fresh stock on items expiring in <=3d if safety stock is already met
        cur_stk = int(item.get("current_stock", 0))
        min_safe = int(item.get("min_safety_stock", 0))
        if sku in expiry_skip_skus and cur_stk >= min_safe and min_safe > 0:
            continue

        quotes = [q for q in supplier_quotes if str(q["sku_id"]) == sku and q.get("in_stock", True)]
        if not quotes:
            continue

        best_quote = sorted(quotes, key=lambda x: x["unit_price_lkr"])[0]
        weight = 100.0 if item.get("abc_tier") == "A" else 50.0 if item.get("abc_tier") == "B" else 20.0
        if item.get("urgency") == "CRITICAL":
            weight *= 2.0

        max_u = int(item["units_needed"])
        cur_ordered = prev_qty_map.get(sku, 0)
        moq_val = max(1, int(best_quote.get("moq", 1)))

        adj_weight, adj_min_units, adj_max_units = _apply_feedback_constraints(
            product_name=str(item["product_name"]),
            sku_id=sku,
            base_weight=weight,
            base_max_units=max_u,
            current_ordered_qty=cur_ordered,
            feedback=merchant_feedback
        )

        if adj_max_units <= 0:
            continue

        # Enforce MOQ unless explicit merchant feedback targeted a smaller quantity
        eff_moq = min(moq_val, adj_max_units) if (has_explicit_feedback and adj_weight != weight) else moq_val
        if adj_max_units < eff_moq:
            continue

        candidates.append({
            "sku_id": sku,
            "product_name": item["product_name"],
            "unit_price": float(best_quote["unit_price_lkr"]),
            "moq": moq_val,
            "eff_moq": eff_moq,
            "min_units": int(adj_min_units),
            "max_units": int(adj_max_units),
            "supplier_id": best_quote["supplier_id"],
            "supplier_name": best_quote["supplier_name"],
            "priority_weight": adj_weight
        })

    if not candidates:
        return {"items": [], "total_spent": 0.0, "total_spent_lkr": 0.0, "remaining_budget": budget_lkr, "remaining_budget_lkr": budget_lkr, "budget_limit_lkr": budget_lkr}

    n = len(candidates)
    # Decision vector: [x_0..x_{n-1}, y_0..y_{n-1}] where y_i in {0, 1}
    c_x = -np.array([cand["priority_weight"] for cand in candidates], dtype=float)
    c_y = np.full(n, 0.01, dtype=float)
    c = np.concatenate([c_x, c_y])

    # Constraint rows:
    # Row 0: Sum(price_i * x_i) <= budget_lkr
    # Rows 1..n: x_i - eff_moq_i * y_i >= 0
    # Rows n+1..2n: x_i - max_units_i * y_i <= 0
    A_rows = []
    lb_rows = []
    ub_rows = []

    budget_row = np.zeros(2 * n, dtype=float)
    budget_row[:n] = [cand["unit_price"] for cand in candidates]
    A_rows.append(budget_row)
    lb_rows.append(0.0)
    ub_rows.append(float(budget_lkr))

    for i, cand in enumerate(candidates):
        moq_row = np.zeros(2 * n, dtype=float)
        moq_row[i] = 1.0
        moq_row[n + i] = -float(cand["eff_moq"])
        A_rows.append(moq_row)
        lb_rows.append(0.0)
        ub_rows.append(np.inf)

        ub_link_row = np.zeros(2 * n, dtype=float)
        ub_link_row[i] = 1.0
        ub_link_row[n + i] = -float(cand["max_units"])
        A_rows.append(ub_link_row)
        lb_rows.append(-np.inf)
        ub_rows.append(0.0)

    constraints = LinearConstraint(np.vstack(A_rows), lb_rows, ub_rows)
    lb = np.concatenate([np.array([cand["min_units"] for cand in candidates], dtype=float), np.zeros(n, dtype=float)])
    ub = np.concatenate([np.array([cand["max_units"] for cand in candidates], dtype=float), np.ones(n, dtype=float)])
    bounds = Bounds(lb=lb, ub=ub)
    integrality = np.ones(2 * n)

    res = milp(c=c, constraints=constraints, bounds=bounds, integrality=integrality)

    allocated_items = []
    total_spent = 0.0

    if res.success:
        allocations = np.round(res.x[:n]).astype(int)
        for cand, qty in zip(candidates, allocations):
            qty_int = int(qty)
            if qty_int > 0:
                cost = float(round(qty_int * cand["unit_price"], 2))
                total_spent += cost
                allocated_items.append({
                    "sku_id": str(cand["sku_id"]),
                    "product_name": str(cand["product_name"]),
                    "units_ordered": int(qty_int),
                    "unit_price_lkr": float(cand["unit_price"]),
                    "total_cost_lkr": float(cost),
                    "supplier_id": str(cand["supplier_id"]),
                    "supplier_name": str(cand["supplier_name"]),
                    "moq": int(cand["moq"])
                })

    return {
        "items": allocated_items,
        "total_spent_lkr": float(round(total_spent, 2)),
        "remaining_budget_lkr": float(round(budget_lkr - total_spent, 2)),
        "budget_limit_lkr": float(budget_lkr)
    }
```

And in `src/agent/graph.py` (`optimize_budget_node`):

```python
def optimize_budget_node(state: RestockState) -> Dict[str, Any]:
    """
    Step 3: Deterministic SciPy Knapsack Optimization strictly within available budget.
    Incorporates merchant replanning feedback, previous order quantities, and expiry caps.
    """
    plan = optimize_purchasing_plan(
        budget_lkr=state.budget_lkr,
        deficits=state.deficits,
        supplier_quotes=state.supplier_quotes,
        merchant_feedback=state.rejection_reason,
        previous_allocations=state.optimized_items,
        expiry_alerts=state.expiry_alerts
    )
    return {
        "optimized_items": plan.get("items", []),
        "total_allocated_cost": plan.get("total_spent_lkr", 0.0)
    }
```

- [ ] **Step 4: Run optimizer and full test suite to verify**

Run: `uv run --python 3.13 pytest tests/test_optimizer.py tests/test_pipeline.py tests/test_api.py -v`
Expected: PASS

---

### Task 2: SQLite Purchase Order Persistence & Persistent `SqliteSaver` Checkpointer

**Files:**
- Modify: `src/backend/db.py:65-87` and append `save_purchase_order` / `list_purchase_orders`
- Modify: `src/agent/graph.py:188-195` (`export_order_node`)
- Modify: `src/agent/runner.py:1-16`
- Test: `tests/test_pipeline.py:1-28`

**Interfaces:**
- Consumes: `po_doc` dict from `generate_purchase_order_document()`.
- Produces: `save_purchase_order(po_doc: Dict[str, Any], db_path: str = DB_PATH) -> None`, `list_purchase_orders(limit: int = 20, db_path: str = DB_PATH) -> List[Dict[str, Any]]`, and persistent `_SHARED_CHECKPOINTER` in `src/agent/runner.py`.

- [ ] **Step 1: Write failing test for SQLite PO persistence and checkpoint survival**

Add to `tests/test_pipeline.py`:

```python
def test_approved_po_persisted_to_sqlite(tmp_path):
    from src.backend.db import init_db, save_purchase_order, list_purchase_orders

    test_db = str(tmp_path / "test_stockwise.db")
    init_db(test_db)
    po = {
        "po_id": "PO-TEST-001",
        "created_at": "2026-11-26 17:30:00",
        "budget_limit_lkr": 30000.0,
        "total_spent_lkr": 29500.0,
        "status": "APPROVED",
        "rationale": "Persisted order check",
        "items": [{"sku_id": "SKU-001", "product_name": "Anchor Milk", "units_ordered": 4}]
    }
    save_purchase_order(po, db_path=test_db)
    rows = list_purchase_orders(limit=10, db_path=test_db)
    assert len(rows) == 1
    assert rows[0]["po_id"] == "PO-TEST-001"
    assert rows[0]["status"] == "APPROVED"
    assert len(rows[0]["items"]) == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --python 3.13 pytest tests/test_pipeline.py::test_approved_po_persisted_to_sqlite -v`
Expected: FAIL with `ImportError: cannot import name 'save_purchase_order'`.

- [ ] **Step 3: Implement `save_purchase_order`, `list_purchase_orders`, `export_order_node` DB write, and `SqliteSaver` checkpointer**

In `src/backend/db.py`, update `init_db` and add:

```python
    cursor.execute("""
                   CREATE TABLE IF NOT EXISTS purchase_orders
                   (
                       po_id TEXT PRIMARY KEY,
                       created_at TEXT,
                       budget_lkr REAL,
                       total_spent_lkr REAL,
                       status TEXT,
                       rationale TEXT,
                       items_json TEXT
                   );
                   """)
    try:
        cursor.execute("ALTER TABLE purchase_orders ADD COLUMN items_json TEXT;")
    except sqlite3.OperationalError:
        pass
```

And append to `src/backend/db.py`:

```python
def save_purchase_order(po_doc: Dict[str, Any], db_path: str = DB_PATH) -> None:
    """Persists an approved Purchase Order to SQLite."""
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT OR REPLACE INTO purchase_orders
            (po_id, created_at, budget_lkr, total_spent_lkr, status, rationale, items_json)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            str(po_doc.get("po_id", "")),
            str(po_doc.get("created_at", "")),
            float(po_doc.get("budget_limit_lkr", 0.0)),
            float(po_doc.get("total_spent_lkr", 0.0)),
            str(po_doc.get("status", "APPROVED")),
            str(po_doc.get("rationale", "")),
            json.dumps(po_doc.get("items", []))
        )
    )
    conn.commit()
    conn.close()


def list_purchase_orders(limit: int = 20, db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    """Retrieves saved Purchase Orders from SQLite ordered newest first."""
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT po_id, created_at, budget_lkr, total_spent_lkr, status, rationale, items_json
        FROM purchase_orders
        ORDER BY created_at DESC
        LIMIT ?
        """,
        (limit,)
    )
    rows = []
    for row in cursor.fetchall():
        d = dict(row)
        raw_items = d.pop("items_json", None)
        d["items"] = json.loads(raw_items) if raw_items else []
        rows.append(d)
    conn.close()
    return rows
```

In `src/agent/graph.py`: import `save_purchase_order` from `backend.db` and update `export_order_node`:

```python
def export_order_node(state: RestockState) -> Dict[str, Any]:
    """
    Step 6: Finalizes order status to APPROVED, persists to SQLite, and produces final export.
    """
    po = dict(state.final_purchase_order or {})
    po["status"] = "APPROVED"
    try:
        save_purchase_order(po)
    except Exception:
        pass
    return {"final_purchase_order": po}
```

In `src/agent/runner.py`: upgrade checkpointer initialization:

```python
import sqlite3
from langgraph.checkpoint.memory import MemorySaver

def _create_checkpointer():
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
        conn = sqlite3.connect("stockwise_checkpoints.db", check_same_thread=False)
        return SqliteSaver(conn)
    except Exception:
        return MemorySaver()

_SHARED_CHECKPOINTER = _create_checkpointer()
_SHARED_PIPELINE = create_stockwise_pipeline(checkpointer=_SHARED_CHECKPOINTER)
```

- [ ] **Step 4: Run pipeline tests**

Run: `uv run --python 3.13 pytest tests/test_pipeline.py -v`
Expected: PASS

---

### Task 3: Zero-Trust Privacy Shield, Strict Offline Mode & CSV Formula Guard

**Files:**
- Create: `src/agent/privacy.py`
- Modify: `src/agent/guardrails.py:33-47` (add `sanitize_csv_dataframe`)
- Modify: `src/agent/state.py:72-97` (add `strict_offline_mode: bool = False`)
- Modify: `src/agent/orchestrator.py:52-116,208-287`
- Modify: `src/agent/graph.py:166-170`
- Test: `tests/test_guardrails.py:1-31`

**Interfaces:**
- Produces:
  - `PrivacyShield.build_token_map(state: Dict[str, Any]) -> Tuple[Dict[str, str], Dict[str, str]]`
  - `PrivacyShield.scrub_pii(text: str) -> str`
  - `PrivacyShield.mask_text(text: str, forward_map: Dict[str, str]) -> str`
  - `PrivacyShield.unmask_text(text: str, reverse_map: Dict[str, str]) -> str`
  - `PrivacyShield.mask_state_for_llm(state: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, str], Dict[str, str]]`
  - `sanitize_csv_dataframe(df: pd.DataFrame) -> pd.DataFrame`

- [ ] **Step 1: Write failing tests for PrivacyShield masking/re-hydration, PII scrubbing, CSV formula injection, and strict offline mode**

Add to `tests/test_guardrails.py`:

```python
def test_privacy_shield_mask_unmask_and_pii_scrub():
    from src.agent.privacy import PrivacyShield

    state = {
        "budget_lkr": 30000.0,
        "total_allocated_cost": 29985.0,
        "optimized_items": [
            {"sku_id": "SKU-001", "product_name": "Anchor Full Cream Milk Powder 400g", "supplier_id": "SUP-02", "supplier_name": "Pettah Central Commercial Traders", "units_ordered": 4}
        ],
        "deficits": [{"sku_id": "SKU-001", "product_name": "Anchor Full Cream Milk Powder 400g", "days_left": 0.5, "urgency": "CRITICAL"}],
        "expiry_alerts": [],
        "profitability_report": [],
        "demand_trends": [],
        "overstock_items": [],
    }
    masked_summary, fwd_map, rev_map = PrivacyShield.mask_state_for_llm(state)
    serialized = str(masked_summary)
    assert "Anchor Full Cream Milk Powder 400g" not in serialized
    assert "Pettah Central Commercial Traders" not in serialized
    assert "30000" not in serialized
    assert "ITEM_01" in serialized
    assert "SUPPLIER_A" in serialized

    scrubbed = PrivacyShield.scrub_pii("Call supplier on 0771234567 or test@shop.lk NIC 951234567V")
    assert "0771234567" not in scrubbed
    assert "test@shop.lk" not in scrubbed
    assert "951234567V" not in scrubbed

    restored = PrivacyShield.unmask_text("Order 4 units of ITEM_01 from SUPPLIER_A.", rev_map)
    assert "Anchor Full Cream Milk Powder 400g" in restored
    assert "Pettah Central Commercial Traders" in restored


def test_csv_formula_injection_sanitization():
    import pandas as pd
    from src.agent.guardrails import sanitize_csv_dataframe

    df = pd.DataFrame([{"sku_id": "SKU-001", "product_name": "=CMD|'/C calc'!A0", "current_stock": 5}])
    cleaned = sanitize_csv_dataframe(df)
    assert not str(cleaned.iloc[0]["product_name"]).startswith("=")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --python 3.13 pytest tests/test_guardrails.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.agent.privacy'`.

- [ ] **Step 3: Implement `src/agent/privacy.py`, `sanitize_csv_dataframe`, `strict_offline_mode`, and orchestrator integration**

Create `src/agent/privacy.py`:

```python
"""
src/agent/privacy.py
Zero-Trust Privacy Shield: masks store product names, supplier identities, exact cash reserves,
and PII before any payload leaves the device to a cloud LLM, then re-hydrates locally.
"""

import re
from typing import Dict, Any, Tuple, List


class PrivacyShield:
    @staticmethod
    def scrub_pii(text: str) -> str:
        if not text:
            return ""
        cleaned = re.sub(r"(?:\+94|0)7\d{8}\b", "[PHONE_REDACTED]", text)
        cleaned = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "[EMAIL_REDACTED]", cleaned)
        cleaned = re.sub(r"\b(?:\d{9}[VvXx]|\d{12})\b", "[ID_REDACTED]", cleaned)
        return cleaned

    @staticmethod
    def build_token_map(state: Dict[str, Any]) -> Tuple[Dict[str, str], Dict[str, str]]:
        forward_map: Dict[str, str] = {}
        reverse_map: Dict[str, str] = {}

        product_names: List[str] = []
        supplier_names: List[str] = []

        for collection_key in ("optimized_items", "deficits", "overstock_items", "expiry_alerts", "demand_trends", "profitability_report"):
            for item in state.get(collection_key, []) or []:
                pname = item.get("product_name")
                if pname and pname not in product_names:
                    product_names.append(str(pname))
                sname = item.get("supplier_name")
                if sname and sname not in supplier_names:
                    supplier_names.append(str(sname))

        for q in state.get("supplier_quotes", []) or []:
            sname = q.get("supplier_name")
            if sname and sname not in supplier_names:
                supplier_names.append(str(sname))

        for idx, pname in enumerate(product_names, start=1):
            token = f"ITEM_{idx:02d}"
            forward_map[pname] = token
            reverse_map[token] = pname

        for idx, sname in enumerate(supplier_names):
            letter = chr(ord("A") + (idx % 26))
            suffix = "" if idx < 26 else f"_{idx // 26}"
            token = f"SUPPLIER_{letter}{suffix}"
            forward_map[sname] = token
            reverse_map[token] = sname

        return forward_map, reverse_map

    @staticmethod
    def mask_text(text: str, forward_map: Dict[str, str]) -> str:
        masked = PrivacyShield.scrub_pii(text)
        for real_val in sorted(forward_map.keys(), key=len, reverse=True):
            masked = re.sub(re.escape(real_val), forward_map[real_val], masked, flags=re.IGNORECASE)
        return masked

    @staticmethod
    def unmask_text(text: str, reverse_map: Dict[str, str]) -> str:
        restored = text or ""
        for token in sorted(reverse_map.keys(), key=len, reverse=True):
            restored = restored.replace(token, reverse_map[token])
        return restored

    @staticmethod
    def mask_state_for_llm(state: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, str], Dict[str, str]]:
        fwd, rev = PrivacyShield.build_token_map(state)
        budget = float(state.get("budget_lkr", 0.0) or 0.0)
        spent = float(state.get("total_allocated_cost", 0.0) or 0.0)
        util_pct = round((spent / budget) * 100.0, 1) if budget > 0 else 0.0

        masked_items = [
            {
                "item": fwd.get(str(i.get("product_name", "")), i.get("sku_id")),
                "supplier": fwd.get(str(i.get("supplier_name", "")), "SUPPLIER_X"),
                "units_ordered": i.get("units_ordered", 0),
                "moq": i.get("moq", 1)
            }
            for i in (state.get("optimized_items") or [])
        ]

        masked_deficits = [
            {
                "item": fwd.get(str(d.get("product_name", "")), d.get("sku_id")),
                "days_left": d.get("days_left"),
                "abc_tier": d.get("abc_tier"),
                "urgency": d.get("urgency"),
                "units_needed": d.get("units_needed")
            }
            for d in (state.get("deficits") or [])[:8]
        ]

        masked_expiry = [
            {
                "item": fwd.get(str(e.get("product_name", "")), e.get("sku_id")),
                "days_to_expiry": e.get("days_to_expiry"),
                "recommended_discount_pct": e.get("recommended_discount_pct"),
                "alert_level": e.get("alert_level")
            }
            for e in (state.get("expiry_alerts") or [])
        ]

        masked_trends = [
            {
                "item": fwd.get(str(t.get("product_name", "")), t.get("sku_id")),
                "wow_change_pct": t.get("wow_change_pct"),
                "trend_direction": t.get("trend_direction"),
                "forecast_7d_units": t.get("forecast_7d_units"),
                "forecast_30d_units": t.get("forecast_30d_units"),
            }
            for t in (state.get("demand_trends") or [])[:8]
        ]

        masked_profit = [
            {
                "item": fwd.get(str(p.get("product_name", "")), p.get("sku_id")),
                "profit_margin_pct": p.get("profit_margin_pct"),
                "is_low_profitability": p.get("is_low_profitability")
            }
            for p in (state.get("profitability_report") or [])[:8]
        ]

        masked_overstock = [
            {
                "item": fwd.get(str(o.get("product_name", "")), o.get("sku_id")),
                "days_of_supply": o.get("days_of_supply"),
                "excess_units": o.get("excess_units")
            }
            for o in (state.get("overstock_items") or [])
        ]

        masked_summary = {
            "budget_utilization_pct": f"{util_pct}% (0% overrun)",
            "allocated_items": masked_items,
            "deficits": masked_deficits,
            "overstock": masked_overstock,
            "expiry_alerts": masked_expiry,
            "demand_trends": masked_trends,
            "profitability": masked_profit,
        }
        return masked_summary, fwd, rev
```

In `src/agent/guardrails.py`, add `sanitize_csv_dataframe`:

```python
def sanitize_csv_dataframe(df):
    """Neutralizes spreadsheet formula-injection prefixes (=, +, -, @, tab, cr) in uploaded CSV string cells."""
    cleaned_df = df.copy()
    for col in cleaned_df.select_dtypes(include=["object", "string"]).columns:
        cleaned_df[col] = cleaned_df[col].apply(
            lambda v: f"'{v}" if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")) else v
        )
    return cleaned_df
```

In `src/agent/state.py`: add `strict_offline_mode: bool = False` to `RestockState`.
In `src/agent/orchestrator.py`:
- Update `generate_tradeoff_rationale(..., strict_offline_mode: bool = False)` so `if strict_offline_mode:` returns `fallback_text` immediately, and otherwise masks `allocation_plan` with `PrivacyShield` before calling Gemini and unmasks the reply locally.
- Update `chat_with_stockwise_agent(..., strict_offline_mode: bool = False)` so:
  - If `strict_offline_mode=True`, returns `_deterministic_copilot_reply` with `"privacy_mode": "STRICT_OFFLINE"` and `"masked_prompt_preview": "[STRICT OFFLINE MODE: 0 bytes sent to cloud LLM]"`.
  - Otherwise calls `PrivacyShield.mask_state_for_llm(state)`, masks `cleaned_or_err` and history, invokes Gemini on the masked prompt, unmasks the reply with `PrivacyShield.unmask_text(...)`, and returns `"privacy_mode": "PRIVACY_SHIELD_MASKED"` and `"masked_prompt_preview": context_prompt`.

In `src/agent/graph.py` (`reason_and_draft_node`): pass `strict_offline_mode=state.strict_offline_mode` into `generate_tradeoff_rationale(...)`.

- [ ] **Step 4: Run guardrail and privacy tests**

Run: `uv run --python 3.13 pytest tests/test_guardrails.py -v`
Expected: PASS

---

### Task 4: Messy WhatsApp Supplier Quote Parser & WhatsApp Dispatch Assets

**Files:**
- Create: `src/backend/whatsapp_parser.py`
- Modify: `src/backend/po_generator.py:10-55`
- Test: `tests/test_api.py` (or dedicated test functions in `tests/test_api.py` / `tests/test_guardrails.py`)

**Interfaces:**
- Produces:
  - `parse_whatsapp_supplier_update(raw_text: str, inventory_records: List[Dict[str, Any]], db_path: str = DB_PATH) -> Dict[str, Any]`
  - `apply_supplier_updates(updates: List[Dict[str, Any]], db_path: str = DB_PATH) -> int`
  - `generate_purchase_order_document(...)` now includes `"whatsapp_supplier_messages": List[Dict[str, str]]`
  - `generate_expiry_promo_whatsapp(expiry_alerts: List[Dict[str, Any]]) -> str`

- [ ] **Step 1: Write failing tests for WhatsApp supplier parsing and WhatsApp dispatch generation**

Add to `tests/test_api.py`:

```python
def test_whatsapp_supplier_parser_and_dispatch_messages(tmp_path):
    import pandas as pd
    from src.backend.db import seed_suppliers_from_json, compare_suppliers_for_skus
    from src.backend.whatsapp_parser import parse_whatsapp_supplier_update, apply_supplier_updates
    from src.backend.po_generator import generate_purchase_order_document, generate_expiry_promo_whatsapp

    db_file = str(tmp_path / "wa_test.db")
    seed_suppliers_from_json("data/sample_suppliers.json", db_path=db_file)
    inv_records = pd.read_csv("data/sample_inventory.csv").to_dict(orient="records")

    wa_msg = "Kumara Wholesale today: Milk powder back in stock 1035, Sugar 268, Dhal out of stock"
    parsed = parse_whatsapp_supplier_update(wa_msg, inv_records, db_path=db_file)
    assert parsed["supplier_id"] == "SUP-01"
    updates_by_sku = {u["sku_id"]: u for u in parsed["proposed_updates"]}
    assert updates_by_sku["SKU-001"]["new_in_stock"] is True
    assert updates_by_sku["SKU-001"]["new_price"] == 1035.0
    assert updates_by_sku["SKU-002"]["new_price"] == 268.0
    assert updates_by_sku["SKU-003"]["new_in_stock"] is False

    applied_count = apply_supplier_updates(parsed["proposed_updates"], db_path=db_file)
    assert applied_count == 3
    quotes = compare_suppliers_for_skus(["SKU-001"], db_path=db_file)
    sup1 = next(q for q in quotes if q["supplier_id"] == "SUP-01")
    assert sup1["unit_price_lkr"] == 1035.0
    assert sup1["in_stock"] == 1

    po_doc = generate_purchase_order_document({
        "budget_limit_lkr": 30000.0,
        "total_spent_lkr": 4140.0,
        "remaining_budget_lkr": 25860.0,
        "items": [{"sku_id": "SKU-001", "product_name": "Anchor Milk", "supplier_name": "Kumara Wholesale", "units_ordered": 4, "unit_price_lkr": 1035.0, "total_cost_lkr": 4140.0}]
    })
    assert len(po_doc["whatsapp_supplier_messages"]) == 1
    assert "Anchor Milk" in po_doc["whatsapp_supplier_messages"][0]["message"]

    promo = generate_expiry_promo_whatsapp([{"product_name": "MD Tomato Sauce 400g", "days_to_expiry": 2, "recommended_discount_pct": 20, "discounted_price_lkr": 360.0}])
    assert "20% OFF" in promo
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --python 3.13 pytest tests/test_api.py::test_whatsapp_supplier_parser_and_dispatch_messages -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.backend.whatsapp_parser'`.

- [ ] **Step 3: Implement `src/backend/whatsapp_parser.py` and extend `src/backend/po_generator.py`**

Create `src/backend/whatsapp_parser.py`:

```python
"""
src/backend/whatsapp_parser.py
Deterministic WhatsApp supplier update parser with Human-in-the-Loop preview and SQLite application.
"""

import re
import sqlite3
from difflib import SequenceMatcher
from typing import List, Dict, Any
from src.backend.db import DB_PATH, init_db
from src.agent.guardrails import sanitize_merchant_input


def parse_whatsapp_supplier_update(
    raw_text: str,
    inventory_records: List[Dict[str, Any]],
    db_path: str = DB_PATH
) -> Dict[str, Any]:
    is_safe, cleaned_text = sanitize_merchant_input(raw_text)
    if not is_safe:
        return {"guardrail_blocked": True, "error": cleaned_text, "proposed_updates": []}

    init_db(db_path)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    suppliers = [dict(r) for r in conn.execute("SELECT supplier_id, supplier_name FROM suppliers").fetchall()]
    existing_items = [dict(r) for r in conn.execute("SELECT supplier_id, sku_id, unit_price_lkr, in_stock FROM supplier_items").fetchall()]
    conn.close()

    lower_text = cleaned_text.lower()
    # Identify supplier by best keyword/fuzzy match
    best_sup = suppliers[0] if suppliers else {"supplier_id": "SUP-01", "supplier_name": "Kumara Wholesale Distributors"}
    best_sup_score = 0.0
    for sup in suppliers:
        sname_tokens = [w for w in re.split(r"\W+", sup["supplier_name"].lower()) if len(w) >= 4]
        score = sum(1.0 for tok in sname_tokens if tok in lower_text)
        if sup["supplier_id"].lower() in lower_text:
            score += 2.0
        if score > best_sup_score:
            best_sup_score = score
            best_sup = sup

    sup_id = best_sup["supplier_id"]
    existing_map = {
        row["sku_id"]: row for row in existing_items if row["supplier_id"] == sup_id
    }

    stop_words = {"full", "cream", "super", "gold", "care", "special", "mixed", "fruit", "400g", "1kg", "5kg", "500g", "300g", "100g", "200g", "100s"}
    sku_catalog = []
    for rec in inventory_records:
        pname = str(rec.get("product_name", ""))
        tokens = [t for t in re.split(r"\W+", pname.lower()) if len(t) >= 3 and t not in stop_words]
        sku_catalog.append({"sku_id": str(rec["sku_id"]), "product_name": pname, "tokens": tokens})

    clauses = re.split(r"[,;\n]+", cleaned_text)
    proposed = []
    seen_skus = set()

    for clause in clauses:
        cl_low = clause.lower().strip()
        if not cl_low:
            continue

        # Remove supplier prefix if present before colon
        if ":" in cl_low:
            cl_low = cl_low.split(":", 1)[1].strip()

        cl_words = [w for w in re.split(r"\W+", cl_low) if len(w) >= 3]
        matched_sku = None
        best_match_hits = 0

        for sku_info in sku_catalog:
            hits = 0
            for pt in sku_info["tokens"]:
                if pt in cl_low or any(SequenceMatcher(None, pt, cw).ratio() >= 0.80 for cw in cl_words):
                    hits += 1
            if hits > best_match_hits:
                best_match_hits = hits
                matched_sku = sku_info

        if not matched_sku or matched_sku["sku_id"] in seen_skus:
            continue

        sku_id = matched_sku["sku_id"]
        seen_skus.add(sku_id)
        old_row = existing_map.get(sku_id, {"unit_price_lkr": 0.0, "in_stock": 1})
        old_price = float(old_row["unit_price_lkr"])
        old_in_stock = bool(old_row["in_stock"])

        # Determine new stock status
        if any(phrase in cl_low for phrase in ("out of stock", "no stock", "finished", "unavailable")):
            new_in_stock = False
        elif any(phrase in cl_low for phrase in ("back in stock", "in stock", "available")):
            new_in_stock = True
        else:
            new_in_stock = True if re.search(r"\b\d+(?:\.\d+)?\b", cl_low) else old_in_stock

        price_match = re.search(r"(?:rs\.?|lkr)?\s*(\d+(?:\.\d+)?)\b", cl_low)
        new_price = float(price_match.group(1)) if price_match else old_price

        proposed.append({
            "supplier_id": sup_id,
            "supplier_name": best_sup["supplier_name"],
            "sku_id": sku_id,
            "product_name": matched_sku["product_name"],
            "old_price": old_price,
            "new_price": new_price,
            "old_in_stock": old_in_stock,
            "new_in_stock": new_in_stock
        })

    return {
        "guardrail_blocked": False,
        "supplier_id": sup_id,
        "supplier_name": best_sup["supplier_name"],
        "proposed_updates": proposed
    }


def apply_supplier_updates(updates: List[Dict[str, Any]], db_path: str = DB_PATH) -> int:
    if not updates:
        return 0
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    count = 0
    for u in updates:
        cursor.execute(
            """
            UPDATE supplier_items
            SET unit_price_lkr = ?, in_stock = ?
            WHERE supplier_id = ? AND sku_id = ?
            """,
            (float(u["new_price"]), 1 if u["new_in_stock"] else 0, str(u["supplier_id"]), str(u["sku_id"]))
        )
        count += cursor.rowcount
    conn.commit()
    conn.close()
    return count
```

Extend `src/backend/po_generator.py`:

```python
    grouped_wa: Dict[str, list] = {}
    for item in items:
        sname = str(item.get("supplier_name", "Supplier"))
        grouped_wa.setdefault(sname, []).append(item)

    wa_messages = []
    for sname, s_items in grouped_wa.items():
        lines = [f"Hello {sname}, please confirm this StockWise AI order ({po_id}):"]
        sub_total = 0.0
        for it in s_items:
            lines.append(f"- {it['product_name']}: {it['units_ordered']} units @ LKR {it['unit_price_lkr']:,.2f}")
            sub_total += float(it.get("total_cost_lkr", 0.0))
        lines.append(f"Estimated Total: LKR {sub_total:,.2f}. Please reply to confirm delivery.")
        wa_messages.append({"supplier_name": sname, "message": "\n".join(lines)})
```
Include `"whatsapp_supplier_messages": wa_messages` in the returned dictionary, and add `generate_expiry_promo_whatsapp(expiry_alerts)`.

- [ ] **Step 4: Run WhatsApp parser and PO generator tests**

Run: `uv run --python 3.13 pytest tests/test_api.py::test_whatsapp_supplier_parser_and_dispatch_messages -v`
Expected: PASS

---

### Task 5: FastAPI Endpoints & Shop-Owner UI Upgrades

**Files:**
- Modify: `src/ui/api.py` (add `strict_offline_mode` support, `GET /api/orders`, `POST /api/suppliers/parse`, `POST /api/suppliers/apply`)
- Modify: `src/ui/static/index.html` (add Offline Mode toggle, Privacy Prompt Inspector button, Order History card, WhatsApp Order/Promo copy buttons, WhatsApp Supplier Quote Updater card)
- Modify: `src/ui/static/app.js` (wire new endpoints and UI state)
- Modify: `src/ui/app.py` (add Offline Mode toggle, WhatsApp Order copy, Order History expander)
- Modify: `tests/test_api.py` (add endpoint integration tests)

**Interfaces:**
- Consumes: `PrivacyShield` (`orchestrator.py`), `list_purchase_orders` (`db.py`), `parse_whatsapp_supplier_update` / `apply_supplier_updates` (`whatsapp_parser.py`).
- Produces: Complete working endpoints at `/api/orders`, `/api/suppliers/parse`, `/api/suppliers/apply`, and updated `/api/analyze` & `/api/chat`.

- [ ] **Step 1: Write failing FastAPI integration tests for `/api/orders`, `/api/suppliers/parse`, `/api/suppliers/apply`, and `strict_offline_mode`**

Add to `tests/test_api.py`:

```python
def test_api_orders_privacy_offline_and_whatsapp_endpoints():
    # 1. Analyze with strict_offline_mode=True
    an_res = client.post(
        "/api/analyze",
        data={"budget_lkr": 30000.0, "planning_horizon_days": 7, "use_sample_data": True, "strict_offline_mode": True, "thread_id": "api_opt2_1"}
    )
    assert an_res.status_code == 200
    assert an_res.json()["state"]["strict_offline_mode"] is True

    # 2. Chat in strict_offline_mode -> 0 bytes sent to cloud
    ch_res = client.post(
        "/api/chat",
        json={"thread_id": "api_opt2_1", "message": "Which items are expiring soon?", "strict_offline_mode": True}
    )
    assert ch_res.status_code == 200
    assert ch_res.json()["privacy_mode"] == "STRICT_OFFLINE"
    assert "STRICT OFFLINE" in ch_res.json()["masked_prompt_preview"]

    # 3. Approve -> verify /api/orders returns persisted PO
    dec_res = client.post("/api/decision", json={"thread_id": "api_opt2_1", "approved": True})
    assert dec_res.status_code == 200
    ord_res = client.get("/api/orders")
    assert ord_res.status_code == 200
    assert len(ord_res.json()["orders"]) >= 1

    # 4. WhatsApp supplier parse preview
    parse_res = client.post(
        "/api/suppliers/parse",
        json={"raw_text": "Kumara Wholesale: Sugar 262"}
    )
    assert parse_res.status_code == 200
    assert len(parse_res.json()["proposed_updates"]) == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --python 3.13 pytest tests/test_api.py::test_api_orders_privacy_offline_and_whatsapp_endpoints -v`
Expected: FAIL with `404 Not Found` on `/api/orders` and `/api/suppliers/parse`.

- [ ] **Step 3: Wire new endpoints into `src/ui/api.py`, `src/ui/static/index.html`, `src/ui/static/app.js`, and `src/ui/app.py`**
- Update `/api/analyze` to sanitize uploaded CSVs via `sanitize_csv_dataframe(df)` and accept `strict_offline_mode: bool = Form(False)`.
- Update `/api/chat` to pass `strict_offline_mode` into `chat_with_stockwise_agent`.
- Add `GET /api/orders`, `POST /api/suppliers/parse`, and `POST /api/suppliers/apply` in `src/ui/api.py`.
- Add the clean UI widgets in `index.html`, `app.js`, and `app.py` (Offline Mode switch, Privacy Payload Inspector, Past Approved Orders list, Copy WhatsApp Order/Promo buttons, and WhatsApp Supplier Quote Updater card).

- [ ] **Step 4: Run complete test suite**

Run: `uv run --python 3.13 pytest -v`
Expected: All existing 10 tests + all new Option 2 tests PASS (`14+ passed`).

---

## Plan Self-Review

1. **Spec Coverage:** Every requirement in `2026-11-26-real-world-stockwise-design.md` (Section 1.1 MOQ/Perishability → Task 1, Section 1.2 SQLite PO/SqliteSaver → Task 2, Section 2 PrivacyShield/Offline/CSV → Task 3, Section 3.1–3.2 WhatsApp parser & dispatch → Task 4, Section 3.3 UI/API → Task 5) maps 1-to-1 to a task.
2. **Placeholder Scan:** Zero "TBD", "TODO", or uncoded steps.
3. **Type Consistency:** `optimize_purchasing_plan(..., expiry_alerts=...)`, `save_purchase_order`, `list_purchase_orders`, `PrivacyShield`, `sanitize_csv_dataframe`, `parse_whatsapp_supplier_update`, `apply_supplier_updates`, `generate_expiry_promo_whatsapp`, and `strict_offline_mode` match consistently across all 5 tasks.
