# Chat-Driven Live CSV Export Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Persist shop sales history in SQLite, record `sold_since_order` sales atomically upon PO receipt, allow merchants to request updated `inventory.csv` and `sales.csv` files via a zero-cloud chat intent, and serve formula-sanitized CSV downloads in both the Web UI and Streamlit UI.

**Architecture:** `src/backend/db.py` gains `sales_records` (primary key `(date, sku_id)`), `sales_source` tracking in `app_metadata`, and transactional sales upserts inside `receive_purchase_order`'s existing `BEGIN IMMEDIATE` block. `src/agent/orchestrator.py` intercepts live CSV export chat prompts deterministically with zero cloud calls (`privacy_mode="LOCAL_CSV_EXPORT"`), returning row counts and download URLs in `csv_export`. `src/ui/api.py`, `src/ui/app.py`, and `src/ui/static/app.js` expose read-only `GET /api/export/inventory.csv` and `GET /api/export/sales.csv` endpoints, sync custom/sample sales CSVs cleanly without overwriting live receipt rows on refresh, and render download cards/buttons.

**Tech Stack:** Python 3.13, SQLite (`sqlite3`), pandas, FastAPI (`StreamingResponse`), Streamlit, Tailwind/Vanilla JS, pytest.

**Spec:** [`docs/superpowers/specs/2026-11-27-csv-export-design.md`](../specs/2026-11-27-csv-export-design.md)

## Global Constraints

- Preserve all 7 LangGraph node names (`analyze_stock`, `source_suppliers`, `optimize_budget`, `reason_and_draft`, `human_approval_gate`, `export_order`, `replan`) in `src/agent/graph.py` and all 5 tools in `src/agent/tools.py` unchanged.
- Zero cloud LLM calls (`0` outbound bytes) for the chat CSV export intent, even when `strict_offline_mode=False` (`privacy_mode="LOCAL_CSV_EXPORT"`, or `"STRICT_OFFLINE"` when offline mode is enabled).
- Chat export intent and export endpoints MUST be strictly read-only — never write CSVs to disk and never mutate SQLite tables.
- Pass exported CSV DataFrames through `sanitize_csv_dataframe` (`src/agent/guardrails.py`) before serialization.
- Escape every dynamic string/attribute in `src/ui/static/app.js` using `escapedUserText(...)` and bump asset version to `/static/app.js?v=10` in `src/ui/static/index.html`.
- Run all verification commands with `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe` inside the worktree; never commit `*.db` files.

---

### Task 1: SQLite `sales_records` Store & Transactional Receipt Sales Hook

**Files:**
- Modify: `src/backend/db.py:163-173`, `src/backend/db.py:318-455`, `src/backend/db.py:536-659`
- Test: `tests/test_db_receipts.py`

**Interfaces:**
- Consumes: existing `app_metadata` table, `inventory_items` table, `_resolve_db_path`, `_coerce_non_negative_int`, `_normalize_optional_text`, `_parse_strict_non_negative_int`, `sanitize_csv_dataframe` (`src/agent/guardrails.py`).
- Produces:
  - `get_sales_source(db_path: Optional[str] = None) -> Optional[str]`
  - `set_sales_source(source: str, db_path: Optional[str] = None) -> None`
  - `sync_sales_from_records(records: List[Dict[str, Any]], db_path: Optional[str] = None, source: Optional[str] = None) -> int`
  - `ensure_sales_seeded(csv_path: str, db_path: Optional[str] = None) -> None`
  - `list_sales_records(db_path: Optional[str] = None) -> List[Dict[str, Any]]` (returns `[{"date": str, "sku_id": str, "units_sold": int}, ...]`)
  - Updated `receive_purchase_order(...)` returning `"sales_rows_written": int` alongside existing keys, atomically upserting `sales_records` for each updated SKU with `sold_since_order > 0`.

- [ ] **Step 1: Write the failing unit tests in `tests/test_db_receipts.py`**

Append tests to `tests/test_db_receipts.py` covering `ensure_sales_seeded` idempotency, `sync_sales_from_records` duplicate `(date, sku_id)` aggregation & source tracking, `list_sales_records` ordering, `receive_purchase_order` upserting `sold_since_order > 0` on `received_at[:10]` (accumulating multiple receipts on the same day, skipping `sold_since_order == 0`), and rollback atomicity across `purchase_orders`, `inventory_items`, and `sales_records`.

```python
def test_sales_seeding_sync_aggregation_and_source_tracking(tmp_path):
    db_file = str(tmp_path / "sales_store.db")
    sample_sales = str(ROOT_DIR / "data" / "sample_sales.csv")

    db_mod.ensure_sales_seeded(sample_sales, db_path=db_file)
    initial = db_mod.list_sales_records(db_path=db_file)
    assert len(initial) > 0
    assert db_mod.get_sales_source(db_path=db_file) == "sample"
    assert [ (r["date"], r["sku_id"]) for r in initial ] == sorted(
        (r["date"], r["sku_id"]) for r in initial
    )

    # Second seed call is a no-op when non-empty
    db_mod.sync_sales_from_records(
        [
            {"date": "2026-11-26", "sku_id": "SKU-002", "units_sold": 3},
            {"date": "2026-11-26", "sku_id": "SKU-002", "units_sold": 4},
            {"date": "2026-11-25", "sku_id": "SKU-001", "units_sold": 2},
        ],
        db_path=db_file,
        source="custom",
    )
    assert db_mod.get_sales_source(db_path=db_file) == "custom"
    db_mod.ensure_sales_seeded(sample_sales, db_path=db_file)
    rows = db_mod.list_sales_records(db_path=db_file)
    assert rows == [
        {"date": "2026-11-25", "sku_id": "SKU-001", "units_sold": 2},
        {"date": "2026-11-26", "sku_id": "SKU-002", "units_sold": 7},
    ]

    with pytest.raises(ValueError):
        db_mod.sync_sales_from_records(
            [{"date": "", "sku_id": "SKU-001", "units_sold": 1}],
            db_path=db_file,
        )
    with pytest.raises(ValueError):
        db_mod.sync_sales_from_records(
            [{"date": "2026-11-26", "sku_id": "SKU-001", "units_sold": -1}],
            db_path=db_file,
        )


def test_receive_purchase_order_upserts_sales_records_and_rolls_back(tmp_path):
    import sqlite3

    db_file = str(tmp_path / "receipt_sales.db")
    db_mod.sync_inventory_from_records(
        [
            {
                "sku_id": "SKU-001",
                "product_name": "Milk",
                "category": "Dairy",
                "current_stock": 10,
                "min_safety_stock": 12,
                "unit_cost_lkr": 1000.0,
                "selling_price_lkr": 1150.0,
                "expiry_date": "2027-01-01",
            },
            {
                "sku_id": "SKU-002",
                "product_name": "Sugar",
                "category": "Staples",
                "current_stock": 10,
                "min_safety_stock": 20,
                "unit_cost_lkr": 250.0,
                "selling_price_lkr": 275.0,
                "expiry_date": "2027-05-01",
            },
        ],
        db_path=db_file,
        source="custom",
    )
    db_mod.sync_sales_from_records(
        [{"date": "2026-11-20", "sku_id": "SKU-001", "units_sold": 4}],
        db_path=db_file,
        source="custom",
    )

    po1 = {
        "po_id": "PO-SALE-1",
        "budget_limit_lkr": 30000.0,
        "total_spent_lkr": 5000.0,
        "status": "APPROVED",
        "rationale": "First PO",
        "items": [
            {"sku_id": "SKU-001", "product_name": "Milk", "units_ordered": 5},
            {"sku_id": "SKU-002", "product_name": "Sugar", "units_ordered": 8},
        ],
    }
    po2 = {
        "po_id": "PO-SALE-2",
        "budget_limit_lkr": 30000.0,
        "total_spent_lkr": 5000.0,
        "status": "APPROVED",
        "rationale": "Second PO same day",
        "items": [{"sku_id": "SKU-001", "product_name": "Milk", "units_ordered": 4}],
    }
    db_mod.save_purchase_order(po1, db_path=db_file)
    db_mod.save_purchase_order(po2, db_path=db_file)

    r1 = db_mod.receive_purchase_order(
        "PO-SALE-1",
        adjustments=[
            {"sku_id": "SKU-001", "sold_since_order": 3, "received_qty": 5},
            {"sku_id": "SKU-002", "sold_since_order": 0, "received_qty": 8},
        ],
        db_path=db_file,
    )
    assert r1["sales_rows_written"] == 1
    receipt_day = r1["received_at"][:10]
    rows_after_1 = db_mod.list_sales_records(db_path=db_file)
    assert rows_after_1 == [
        {"date": "2026-11-20", "sku_id": "SKU-001", "units_sold": 4},
        {"date": receipt_day, "sku_id": "SKU-001", "units_sold": 3},
    ]

    # Same-day second receipt increments units_sold cleanly
    r2 = db_mod.receive_purchase_order(
        "PO-SALE-2",
        adjustments=[{"sku_id": "SKU-001", "sold_since_order": 2, "received_qty": 4}],
        db_path=db_file,
    )
    assert r2["sales_rows_written"] == 1
    rows_after_2 = db_mod.list_sales_records(db_path=db_file)
    assert rows_after_2[-1] == {"date": receipt_day, "sku_id": "SKU-001", "units_sold": 5}

    # Verify rollback undoes status, inventory, AND sales_records if an error occurs mid-transaction
    po3 = {
        "po_id": "PO-SALE-3",
        "budget_limit_lkr": 30000.0,
        "total_spent_lkr": 1000.0,
        "status": "APPROVED",
        "rationale": "Rollback test",
        "items": [{"sku_id": "SKU-001", "product_name": "Milk", "units_ordered": 2}],
    }
    db_mod.save_purchase_order(po3, db_path=db_file)
    with sqlite3.connect(db_file) as conn:
        conn.execute(
            """
            CREATE TRIGGER abort_sales_insert
            BEFORE INSERT ON sales_records
            WHEN NEW.sku_id = 'SKU-001' AND NEW.units_sold = 9
            BEGIN
                SELECT RAISE(ABORT, 'simulated failure');
            END;
            """
        )
    before_inv = {r["sku_id"]: r["current_stock"] for r in db_mod.list_inventory_items(db_path=db_file)}
    with pytest.raises(sqlite3.DatabaseError):
        db_mod.receive_purchase_order(
            "PO-SALE-3",
            adjustments=[{"sku_id": "SKU-001", "sold_since_order": 9, "received_qty": 2}],
            db_path=db_file,
        )
    assert db_mod.get_purchase_order("PO-SALE-3", db_path=db_file)["status"] == "APPROVED"
    assert {r["sku_id"]: r["current_stock"] for r in db_mod.list_inventory_items(db_path=db_file)} == before_inv
    assert db_mod.list_sales_records(db_path=db_file) == rows_after_2
```

- [ ] **Step 2: Run the new tests to verify they fail (RED)**

Run: `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest tests/test_db_receipts.py -k "sales_seeding or upserts_sales_records" -v`
Expected: FAIL with `AttributeError: module 'src.backend.db' has no attribute 'ensure_sales_seeded'`.

- [ ] **Step 3: Implement `sales_records`, metadata helpers, and receipt sales upsert in `src/backend/db.py`**

1. Inside `init_db`, add:
```sql
CREATE TABLE IF NOT EXISTS sales_records
(
    date TEXT NOT NULL,
    sku_id TEXT NOT NULL,
    units_sold INTEGER NOT NULL CHECK(units_sold >= 0),
    PRIMARY KEY (date, sku_id)
);
CREATE INDEX IF NOT EXISTS idx_sales_records_date ON sales_records(date ASC, sku_id ASC);
```
2. Add generic or paired `get_sales_source(db_path=None)` / `set_sales_source(source, db_path=None)` storing `sales_source` (`"sample"` or `"custom"`) in `app_metadata`.
3. Add `sync_sales_from_records(records, db_path=None, source=None) -> int`:
   - Validate each dict has non-empty `date` and `sku_id`, and non-negative integral `units_sold` (`_coerce_non_negative_int`).
   - Aggregate duplicate `(date_str, sku_id)` keys by summing `units_sold`.
   - Inside `with contextlib.closing(sqlite3.connect(resolved_path)) as conn:` + `with conn:`, `DELETE FROM sales_records`, `executemany("INSERT INTO sales_records (date, sku_id, units_sold) VALUES (?, ?, ?)", sorted_rows)`, and upsert `app_metadata` `'sales_source'` when `source` is given.
4. Add `ensure_sales_seeded(csv_path, db_path=None) -> None`:
   - Count rows in `sales_records`; if `0` and `csv_path` exists, read with `pandas.read_csv(csv_path)`, run `sanitize_csv_dataframe`, and call `sync_sales_from_records(..., db_path=resolved_path, source="sample")`.
5. Add `list_sales_records(db_path=None) -> List[Dict[str, Any]]`:
   - Query `SELECT date, sku_id, units_sold FROM sales_records ORDER BY date ASC, sku_id ASC`.
6. Update `receive_purchase_order`:
   - Track `sales_rows_written = 0`, derive `receipt_date = received_at[:10]`.
   - Inside the per-SKU loop right after updating `inventory_items`, if `sold_since_order > 0`:
     ```python
     cursor.execute(
         """
         INSERT INTO sales_records (date, sku_id, units_sold)
         VALUES (?, ?, ?)
         ON CONFLICT(date, sku_id) DO UPDATE SET units_sold = units_sold + excluded.units_sold
         """,
         (receipt_date, sku_id, sold_since_order),
     )
     sales_rows_written += 1
     ```
   - Include `"sales_rows_written": sales_rows_written` in the returned dictionary.

- [ ] **Step 4: Run `tests/test_db_receipts.py` to verify GREEN**

Run: `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest tests/test_db_receipts.py -v`
Expected: ALL pass.

- [ ] **Step 5: Commit Task 1**

```bash
git add src/backend/db.py tests/test_db_receipts.py
git commit -m "feat: persist SQLite sales_records and record receipt-day sales"
```

---

### Task 2: Deterministic Zero-Cloud CSV Export Chat Intent (`src/agent/orchestrator.py`)

**Files:**
- Modify: `src/agent/orchestrator.py:1-15`, `src/agent/orchestrator.py:505-555`
- Test: `tests/test_guardrails.py`

**Interfaces:**
- Consumes: `list_inventory_items()` and `list_sales_records()` from `src/backend/db.py`; `sanitize_merchant_input()` from `src/agent/guardrails.py`.
- Produces: `_detect_and_build_csv_export_preview(message: str, state: Dict[str, Any]) -> Optional[Dict[str, Any]]` and `csv_export` key on `chat_with_stockwise_agent(...)` response:
  - `{"reply": str, "guardrail_triggered": False, "mode": str, "privacy_mode": "STRICT_OFFLINE" | "LOCAL_CSV_EXPORT", "masked_prompt_preview": "[LOCAL CSV EXPORT: 0 bytes sent to cloud LLM]", "csv_export": {"inventory_count": int, "sales_count": int, "as_of": str, "inventory_url": "/api/export/inventory.csv", "sales_url": "/api/export/sales.csv"} | None}`

- [ ] **Step 1: Write the failing unit tests in `tests/test_guardrails.py`**

Append tests verifying:
1. Export intent triggers on `"generate new sales and inventory csv"`, `"export updated inventory.csv"`, and `"download latest sales csv files"` with `0` outbound cloud calls even when `strict_offline_mode=False`, returning `privacy_mode="LOCAL_CSV_EXPORT"` (`"STRICT_OFFLINE"` when offline), `csv_export` with `inventory_count`, `sales_count`, `as_of`, `inventory_url == "/api/export/inventory.csv"`, and `sales_url == "/api/export/sales.csv"`.
2. Empty live tables return `csv_export: None` with a helpful reply message and `0` cloud calls.
3. `sqlite3.Error` degrades gracefully with `csv_export: None` and helpful error reply.
4. Non-export queries (`"Why did you switch suppliers?"`, `"Generate a discount idea for milk"`, `"Order PO-1 received"`) bypass `_detect_and_build_csv_export_preview` (`is None`) and never return `csv_export`.

```python
def test_chat_csv_export_intent_triggers_zero_cloud_and_bypasses_non_export(tmp_path, monkeypatch):
    import sqlite3
    from src.agent import orchestrator
    from src.backend import db as db_mod

    db_file = str(tmp_path / "chat_export.db")
    monkeypatch.setattr(db_mod, "DB_PATH", db_file)
    db_mod.sync_inventory_from_records(
        [
            {
                "sku_id": "SKU-002",
                "product_name": "White Sugar 1kg",
                "category": "Staples",
                "current_stock": 25,
                "min_safety_stock": 25,
                "unit_cost_lkr": 260.0,
                "selling_price_lkr": 275.0,
                "expiry_date": "2027-05-17",
            }
        ],
        db_path=db_file,
        source="sample",
    )
    db_mod.sync_sales_from_records(
        [{"date": "2026-11-26", "sku_id": "SKU-002", "units_sold": 6}],
        db_path=db_file,
        source="sample",
    )

    cloud_calls = []
    monkeypatch.setattr(orchestrator, "_get_api_key_and_model", lambda: (cloud_calls.append("called") or "fake-key", "gemini-test"))

    for prompt in (
        "generate new sales and inventory csv",
        "Please export my updated inventory csv and sales csv files",
        "download latest sales csv",
    ):
        res = orchestrator.chat_with_stockwise_agent(
            message=prompt,
            state={},
            strict_offline_mode=False,
        )
        assert res["guardrail_triggered"] is False
        assert res["privacy_mode"] == "LOCAL_CSV_EXPORT"
        assert "0 bytes" in res["masked_prompt_preview"].lower()
        assert res["csv_export"] is not None
        assert res["csv_export"]["inventory_count"] == 1
        assert res["csv_export"]["sales_count"] == 1
        assert res["csv_export"]["inventory_url"] == "/api/export/inventory.csv"
        assert res["csv_export"]["sales_url"] == "/api/export/sales.csv"
        assert res["csv_export"]["as_of"]

    # Non-export prompts must NOT trigger CSV export intent
    for non_export in (
        "Generate a discount idea for milk",
        "How are my sales trending this week?",
        "Why did White Sugar take 96% of budget?",
    ):
        assert orchestrator._detect_and_build_csv_export_preview(non_export, {}) is None

    # Empty tables degrade gracefully with csv_export=None
    empty_db = str(tmp_path / "empty_export.db")
    monkeypatch.setattr(db_mod, "DB_PATH", empty_db)
    db_mod.init_db(empty_db)
    res_empty = orchestrator.chat_with_stockwise_agent(
        message="generate new sales and inventory csv",
        state={},
        strict_offline_mode=False,
    )
    assert res_empty["privacy_mode"] == "LOCAL_CSV_EXPORT"
    assert res_empty["csv_export"] is None
    assert "no live" in res_empty["reply"].lower() or "empty" in res_empty["reply"].lower()

    # SQLite errors degrade gracefully
    monkeypatch.setattr(db_mod, "list_inventory_items", lambda *a, **kw: (_ for _ in ()).throw(sqlite3.OperationalError("locked")))
    res_err = orchestrator.chat_with_stockwise_agent(
        message="export inventory csv",
        state={},
        strict_offline_mode=True,
    )
    assert res_err["privacy_mode"] == "STRICT_OFFLINE"
    assert res_err["csv_export"] is None
    assert cloud_calls == []
```

- [ ] **Step 2: Run the test to verify it fails (RED)**

Run: `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest tests/test_guardrails.py -k "csv_export_intent" -v`
Expected: FAIL with `AttributeError: module 'src.agent.orchestrator' has no attribute '_detect_and_build_csv_export_preview'`.

- [ ] **Step 3: Implement `_detect_and_build_csv_export_preview` and wire into `chat_with_stockwise_agent` in `src/agent/orchestrator.py`**

1. Match phrases requiring both an export/generation verb (`generate`, `export`, `download`, `create`, `make`, `build`, `prepare`, `give me`, `get`) AND explicit CSV target (`csv` or `sales and inventory` / `inventory and sales` file keywords) so normal questions like `"Generate a discount idea"` or `"How are sales trending?"` never false-trigger.
2. Inside try/except `(sqlite3.Error, ValueError, OSError)`: call `list_inventory_items()` and `list_sales_records()`. On empty `inventory_rows` and empty `sales_rows`, return `{"reply": "No live inventory or sales rows are currently stored in SQLite. Run an analysis with sample data or upload CSVs first.", "csv_export": None}`.
3. Otherwise return reply summarizing the live row counts (`inventory_count`, `sales_count`), `as_of = datetime.now().strftime("%Y-%m-%d %H:%M:%S")`, and `csv_export` dict with `/api/export/inventory.csv` and `/api/export/sales.csv`.
4. Invoke right after `_detect_and_build_receipt_preview` inside `chat_with_stockwise_agent(...)`.

- [ ] **Step 4: Run `tests/test_guardrails.py` to verify GREEN**

Run: `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest tests/test_guardrails.py -v`
Expected: ALL pass.

- [ ] **Step 5: Commit Task 2**

```bash
git add src/agent/orchestrator.py tests/test_guardrails.py
git commit -m "feat: add zero-cloud live CSV export chat intent"
```

---

### Task 3: FastAPI Export Endpoints, Live SQLite Sales Wiring & Web/Streamlit Download Cards

**Files:**
- Modify: `src/ui/api.py`, `src/ui/app.py`, `src/ui/static/app.js`, `src/ui/static/index.html`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `ensure_sales_seeded`, `sync_sales_from_records`, `get_sales_source`, `list_sales_records`, `list_inventory_items`, `receive_purchase_order` (`src/backend/db.py`); `sanitize_csv_dataframe` (`src/agent/guardrails.py`); `csv_export` payload from `chat_with_stockwise_agent` (`src/agent/orchestrator.py`).
- Produces:
  - `GET /api/export/inventory.csv` (`200 text/csv` or `404`)
  - `GET /api/export/sales.csv` (`200 text/csv` or `404`)
  - Web UI download card + `LOCAL_CSV_EXPORT` privacy pill (`/static/app.js?v=10`) + `#file-sales` dirty-flag guard
  - Streamlit `st.download_button` pair + SQLite `sales_records` sync/re-seed parity.

- [ ] **Step 1: Write failing API & round-trip tests in `tests/test_api.py`**

1. Update `test_api_health_and_dashboard_html` assertion to `"/static/app.js?v=10"`.
2. Add `test_api_csv_export_404_empty_receipt_sales_and_round_trip`:
   - Fresh empty isolated DB -> `GET /api/export/inventory.csv` returns `404`, `GET /api/export/sales.csv` returns `404`.
   - Upload custom inventory (including a formula-prefixed `=CMD()` cell that gets sanitized) + custom sales CSV -> `POST /api/analyze` (`use_sample_data=False`) -> approve PO (`POST /api/decision`) -> confirm receipt with `sold_since_order=3` (`POST /api/orders/{po_id}/receive`) -> assert `sales_rows_written >= 1`.
   - Call `POST /api/chat` with `"generate new sales and inventory csv"` -> assert `privacy_mode == "LOCAL_CSV_EXPORT"` and `csv_export` counts & URLs.
   - Fetch `GET /api/export/inventory.csv` & `GET /api/export/sales.csv` -> assert `200`, `text/csv`, `Content-Disposition: attachment`, exact schema headers, formula cell prefixed/sanitized, updated `current_stock` in inventory CSV, and receipt-date `units_sold == 3` row in sales CSV!
   - Re-upload the two downloaded CSV bytes in a subsequent `POST /api/analyze` (`use_sample_data=False`) on a fresh thread/session -> verify it succeeds cleanly (`200`) with matching updated stock counts and deficits!
   - Also verify calling `POST /api/analyze` with `use_sample_data=False` without re-attaching `sales_csv` after custom sync preserves the receipt-day `units_sold` row, and switching back to `use_sample_data=True` re-seeds sample sales & inventory cleanly!

- [ ] **Step 2: Run targeted `tests/test_api.py` tests to verify RED**

Run: `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest tests/test_api.py -k "health_and_dashboard_html or csv_export" -v`
Expected: FAIL (`?v=10` missing, `404` route `/api/export/...` missing).

- [ ] **Step 3: Implement export endpoints, SQLite sales wiring, and Web/Streamlit UI**

1. **`src/ui/api.py`:**
   - Add helper `_build_csv_streaming_response(rows, columns, filename, empty_detail)`: raises `HTTPException(status_code=404, detail=empty_detail)` if `not rows`; constructs `pd.DataFrame(rows).reindex(columns=columns)`, runs `sanitize_csv_dataframe(...)`, exports `.to_csv(index=False)` into `io.StringIO()`, and returns `StreamingResponse(..., media_type="text/csv; charset=utf-8", headers={"Content-Disposition": f'attachment; filename="{filename}"'})`.
   - Add `@app.get("/api/export/inventory.csv")` (exact 8 columns `sku_id,product_name,category,current_stock,min_safety_stock,unit_cost_lkr,selling_price_lkr,expiry_date`, filename `inventory_live.csv`) and `@app.get("/api/export/sales.csv")` (exact 3 columns `date,sku_id,units_sold`, filename `sales_live.csv`).
   - Update `POST /api/analyze`: custom `sales_csv` calls `sync_sales_from_records(sales_records, source="custom")`; `use_sample_data=True` re-seeds `sample_sales.csv` when `get_sales_source() == "custom"` (else `ensure_sales_seeded(...)`) and loads `list_sales_records()`; `use_sample_data=False` without `sales_csv` reuses `list_sales_records()` when `get_sales_source() == "custom"` and non-empty (else HTTP `400`).
   - Update `POST /api/chat` cold bootstrap to use `ensure_sales_seeded(str(ROOT_DIR / "data" / "sample_sales.csv"))` + `list_sales_records()`.
   - Update `POST /api/orders/{po_id}/receive`: refresh `cached_state["sales_records"] = list_sales_records()` alongside `inventory_records` and return `"sales_rows_written": receipt["sales_rows_written"]`.
2. **`src/ui/static/index.html` & `src/ui/static/app.js`:**
   - Bump `src/ui/static/index.html` to `/static/app.js?v=10`.
   - Add `customSalesNeedsSync` & `hasSyncedCustomSales` listeners/tracking for `#file-sales` and `#input-sample` matching inventory sync logic.
   - Update `updatePrivacyPill` for `"LOCAL_CSV_EXPORT"` (`"Local CSV Export (0 Cloud Bytes)"`, sky badge).
   - Add `renderCsvExportCard(csvExport)` using `escapedUserText(...)` for `as_of`, row counts, and URLs with `<a href="..." download>` buttons; wire into `appendChatBubble` / `submitChatMessage`.
3. **`src/ui/app.py`:**
   - Mirror SQLite `sales_records` seeding, deduplicated custom upload (`synced_sales_signature`), sample switch re-seeding, and live `list_sales_records()` refresh on receipt confirm before `st.rerun()`.
   - Handle `LOCAL_CSV_EXPORT` privacy caption in Tab 2 and render live CSV counts + two `st.download_button` widgets (`inventory_live.csv` & `sales_live.csv`) built from `list_inventory_items()`, `list_sales_records()`, and `sanitize_csv_dataframe(...)` when `st.session_state.get("csv_export")` is active.

- [ ] **Step 4: Run targeted & full test suites + evals**

Run:
```bash
c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m py_compile src/backend/db.py src/agent/orchestrator.py src/ui/api.py src/ui/app.py
c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m evals.runner
c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest -v
```
Expected: `6/6` evals pass, all pytest tests pass, zero `*.db` files in `git status --short`.

- [ ] **Step 5: Commit Task 3**

```bash
git add src/ui/api.py src/ui/app.py src/ui/static/app.js src/ui/static/index.html tests/test_api.py
git commit -m "feat: add CSV export endpoints, live sales wiring, and chat download cards"
```
