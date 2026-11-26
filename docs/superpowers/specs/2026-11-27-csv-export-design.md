# Chat-Driven Live CSV Export: Design Spec

Status: Approved in chat (2026-11-27).

## Goal
After orders are received, the user can ask the chatbot to generate updated
`inventory.csv` and `sales.csv` files. They are drop-in replacements for the next upload.

## Decisions (from brainstorming)
1. Content: live operational snapshot (SQLite `inventory_items` + persisted sales history).
2. Sales: each confirmed `sold_since_order` is persisted as a real row on the receipt date.
   No spreading across days, nothing invented.
3. Delivery: deterministic zero-cloud chat intent returns a download card. Files are served
   by read-only endpoints. Nothing is written to disk.
4. Scope: full merged history, not a delta.

## Architecture

### Data layer (`src/backend/db.py`)
- New table `sales_records(date TEXT NOT NULL, sku_id TEXT NOT NULL, units_sold INTEGER NOT NULL, PRIMARY KEY(date, sku_id))` created in `init_db`.
- `ensure_sales_seeded(csv_path)`: seeds from `data/sample_sales.csv` only when the table is empty.
- `sync_sales_from_records(records, source=None)`: atomic replace on custom `sales_csv` upload (aggregating duplicate `(date, sku_id)` rows in input cleanly). Records `sales_source` (`"sample"` or `"custom"`) in `app_metadata`, matching `inventory_source`.
- `list_sales_records()`: sorted by `date`, then `sku_id`.
- Switching back to sample data re-seeds sales and inventory together.

### Receipt hook
- Inside the existing `BEGIN IMMEDIATE` transaction of `receive_purchase_order`, for each SKU with
  `sold_since_order > 0`: upsert `(receipt_date, sku_id)` with `units_sold = units_sold + sold_since_order`.
- Rollback undoes both the stock change and the sales rows.
- The return payload gains `sales_rows_written`.

### Export endpoints (`src/ui/api.py`)
- `GET /api/export/inventory.csv`: full `inventory_items`, columns `sku_id,product_name,category,current_stock,min_safety_stock,unit_cost_lkr,selling_price_lkr,expiry_date`.
- `GET /api/export/sales.csv`: full merged history `date,sku_id,units_sold`.
- `text/csv`, `Content-Disposition: attachment`, read-only.
- Cells pass through the existing formula-injection sanitizer.
- Empty table returns 404 with a clear message.

### Chat intent (`src/agent/orchestrator.py`)
- Runs after `sanitize_merchant_input`, before any LLM path.
- Matches phrases like "generate/export/download new (sales|inventory) csv".
- `privacy_mode="LOCAL_CSV_EXPORT"`, zero cloud calls.
- Returns a reply plus `csv_export`: inventory and sales row counts, as-of timestamp, download URLs.
- Never mutates the database or disk.

### UI
- Web (`app.js`): escaped export card with two download buttons. The privacy pill shows
  "Local CSV Export (0 Cloud Bytes)". Bump the asset version (`/static/app.js?v=10`). Track upload dirty flags for custom `sales_csv` alongside `inventory_csv` so post-receipt refreshes do not overwrite live SQLite sales rows.
- Streamlit (`app.py`): the same counts and two `st.download_button`s built from the db helpers.
- Analyze and chat use SQLite sales when no new `sales_csv` is uploaded. A custom upload syncs to SQLite.

## Invariants
- All 7 LangGraph nodes and all 5 tools are unchanged.
- Escape every dynamic value in `app.js` with `escapedUserText(...)`.
- Zero cloud bytes for the export intent, even when `strict_offline_mode=False`.

## Tests
- `tests/test_db_receipts.py`: seeding, sync, receipt upsert and aggregation, rollback.
- `tests/test_api.py`: both endpoints, 404 on empty, round trip (re-upload the exported CSVs and get matching state).
- `tests/test_guardrails.py`: intent triggers with 0 cloud calls, non-export messages bypass it.
- Existing evals and the full pytest suite must pass.

## Sequencing
Build after the Shopping List Budget Warning lands. Use its own branch and worktree, with the
usual flow: plan, then subagent-driven development.
