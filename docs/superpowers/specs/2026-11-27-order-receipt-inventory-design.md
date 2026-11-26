# StockWise AI — Order-Received Chatbot Confirmation & Live SQLite Inventory Design Spec

**Date:** 2026-11-27  
**Target Branch:** `rasindu` (after `0a44ee2`)  
**Approach:** Approach A — Deterministic Chat Receipt Preview + Editable Interim-Sales/Received Gate + Atomic SQLite `inventory_items` Store

---

## 1. Goals & Preserved Invariants

Enable shop owners to tell the AI Chatbot that an approved Purchase Order (`PO-...`) has arrived, preview exact stock changes (including editable **Sold Since Order** and **Received Qty** adjustments for sales or partial deliveries between ordering and arrival), confirm via a one-click HITL button, and persist the updated stock into SQLite for subsequent analyses.

### Preserved Invariants
- Exact 7 LangGraph nodes preserved in [src/agent/graph.py](src/agent/graph.py) and all 5 tools in [src/agent/tools.py](src/agent/tools.py) remain untouched.
- Zero cloud LLM calls during receipt parsing, previewing, or SQLite inventory updates (`strict_offline_mode` and `PrivacyShield` intact; 0 bytes sent to Gemini on receipt intent).
- Atomic duplicate-receipt protection: a PO can transition `APPROVED -> RECEIVED` once; re-submitting or re-chatting the same `po_id` cannot double-count stock.
- XSS escaping (`escapedUserText`) and CSV formula sanitization (`sanitize_csv_dataframe`) preserved across all new UI cards/inputs and sync paths.

---

## 2. Section 1: Persistent SQLite Inventory & PO Receipt Lifecycle (`src/backend/db.py`)

### Schema Additions (`init_db`)
1. Add `inventory_items` table:
```sql
CREATE TABLE IF NOT EXISTS inventory_items (
    sku_id TEXT PRIMARY KEY,
    product_name TEXT NOT NULL,
    category TEXT,
    current_stock INTEGER NOT NULL,
    min_safety_stock INTEGER NOT NULL,
    unit_cost_lkr REAL NOT NULL,
    selling_price_lkr REAL NOT NULL,
    expiry_date TEXT,
    updated_at TEXT NOT NULL
)
```
2. Add `received_at TEXT` column to `purchase_orders` (safe `ALTER TABLE purchase_orders ADD COLUMN received_at TEXT;` wrapped in `try/except sqlite3.OperationalError`).

### New Functions (all using `_resolve_db_path` + `contextlib.closing`)
- `sync_inventory_from_records(records: List[Dict[str, Any]], db_path: Optional[str] = None) -> int`
  - Clears and replaces `inventory_items` within a single transaction from sanitized DataFrame/record dicts (normalizing `NaN`/`None` `expiry_date` to `None`, coercing numeric fields safely). Used whenever the user uploads a custom `inventory_csv` or when seeding on empty store.
- `ensure_inventory_seeded(csv_path: str, db_path: Optional[str] = None) -> None`
  - Calls `init_db`, checks `SELECT COUNT(*) FROM inventory_items`; if `0` and `csv_path` exists, reads via `pd.read_csv(csv_path)` + `sync_inventory_from_records(...)`.
- `list_inventory_items(db_path: Optional[str] = None) -> List[Dict[str, Any]]`
  - Returns live inventory rows ordered by `sku_id ASC` (`expiry_date` omitted or `""`/`None` formatted cleanly for `analyzer.py`).
- `get_purchase_order(po_id: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]`
  - Fetches a single PO (`po_id`, `created_at`, `received_at`, `budget_lkr`, `total_spent_lkr`, `status`, `rationale`, `items`) or `None` if absent.
- `class OrderConflictError(ValueError): pass`
- `receive_purchase_order(po_id: str, adjustments: Optional[List[Dict[str, Any]]] = None, db_path: Optional[str] = None) -> Dict[str, Any]`
  - Executes atomically inside one SQLite transaction:
    1. Fetches PO by stripped `po_id`. Raises `KeyError` if missing.
    2. Checks `status == "APPROVED"`; raises `OrderConflictError` if already `"RECEIVED"` or in any non-`APPROVED` status.
    3. Maps optional `adjustments` by `sku_id`; validates `sold_since_order >= 0` and `received_qty >= 0` (rejecting `bool` / `None` / non-int with `ValueError`; defaults to `sold_since_order = 0`, `received_qty = units_ordered`).
    4. Updates `purchase_orders SET status = 'RECEIVED', received_at = ? WHERE po_id = ? AND status = 'APPROVED'` (`cursor.rowcount != 1` raises `OrderConflictError`).
    5. For each PO item present in `inventory_items`, computes `before_stock = int(row["current_stock"])`, `after_stock = max(0, before_stock - sold_since_order + received_qty)`, updates `inventory_items`, and commits.
    6. Returns `{"po_id", "status": "RECEIVED", "received_at", "updated_items": [{"sku_id", "product_name", "before_stock", "sold_since_order", "received_qty", "after_stock"}], "skipped_skus": [...]}`.

*(Note: `list_purchase_orders` also returns `received_at` cleanly alongside existing columns.)*

---

## 3. Section 2: Chatbot Receipt Preview & FastAPI Endpoints (`src/agent/orchestrator.py`, `src/ui/api.py`)

### Deterministic Receipt Intent in `chat_with_stockwise_agent`
- Runs **after** `sanitize_merchant_input(message)` (so prompt injections still trigger guardrails) and **before** cloud Gemini / Q&A routing:
  - Matches receipt intent (`receiv`, `arriv`, `deliver`, `stock in`, `stocked`, `came in`, `got order`) paired with either an explicit `PO-[0-9A-Za-z-]+` ID (case-normalized to uppercase `PO-...`) or latest-order phrases (`latest order`, `last order`, `recent order`).
  - Queries `get_purchase_order(po_id)` (or newest `APPROVED` PO in `list_purchase_orders` when `"latest order"` is used) and `list_inventory_items()` (falling back to `state.get("inventory_records", [])` if `inventory_items` is empty in unit tests).
  - Cases:
    1. **Unknown PO ID / No approved POs:** returns friendly message listing available `APPROVED` PO IDs (with `pending_receipt: None`).
    2. **Already `RECEIVED`:** returns confirmation that `po_id` was already marked received at `received_at` without touching stock (`pending_receipt: None`).
    3. **`APPROVED`:** returns item-by-item summary text plus structured payload:
       ```python
       "pending_receipt": {
           "po_id": str,
           "status": "APPROVED",
           "created_at": str,
           "items": [
               {
                   "sku_id": str,
                   "product_name": str,
                   "units_ordered": int,
                   "current_stock": int,
                   "sold_since_order": 0,
                   "received_qty": int,
                   "projected_stock": int,
               }
           ],
       }
       ```
       Sets `privacy_mode` to `"STRICT_OFFLINE"` if `strict_offline_mode` else `"LOCAL_RECEIPT_PREVIEW"` (with `masked_prompt_preview = "[LOCAL RECEIPT PREVIEW: 0 bytes sent to cloud LLM]"`).

### FastAPI Endpoints (`src/ui/api.py`)
- **`POST /api/analyze` & `/api/chat` bootstrap:**
  - When custom `inventory_csv` is uploaded -> sanitize with `sanitize_csv_dataframe`, call `sync_inventory_from_records(...)`, and run pipeline with those records.
  - When `use_sample_data=True` (and `/api/chat` auto-bootstrap) -> call `ensure_inventory_seeded("data/sample_inventory.csv")` and read live `list_inventory_items()` so any confirmed deliveries carry over into subsequent stock analyses!
- **New `POST /api/orders/{po_id}/receive`:**
  - Request body `Optional[ReceiveOrderRequest] = Body(default=None)` containing `items: Optional[List[ReceiptItemAdjustment]]` where each adjustment validates `sku_id` non-empty and non-boolean `int >= 0` for `sold_since_order` and `received_qty`.
  - Maps missing PO (`KeyError`) -> HTTP `404`, already-received (`OrderConflictError`) -> HTTP `409`, invalid adjustment (`ValueError`) -> HTTP `422`.
  - Updates `_LAST_ANALYZED_STATE` cached `inventory_records` with fresh `list_inventory_items()` and returns `{"po_id", "status": "RECEIVED", "received_at", "updated_items", "inventory_records"}`.

---

## 4. Section 3: UI Preview & Confirm Flow (`index.html`, `app.js`, `app.py`)

- **Tailwind Dashboard (`src/ui/static/app.js?v=8`):**
  - Update `updatePrivacyPill` to display `"Local Receipt Check (0 Cloud Bytes)"` cleanly on `"LOCAL_RECEIPT_PREVIEW"`.
  - When `/api/chat` returns `pending_receipt`, `appendChatBubble` appends a HITL confirmation card listing each item (`Product`, `Stored Stock`, editable `Sold Since Order` number input defaulting to `0`, editable `Received Qty` number input defaulting to `units_ordered`, live `New Stock = max(0, stored - sold + received)` preview) and a **Confirm Receipt & Update Stock** button.
  - Clicking confirm submits `POST /api/orders/{po_id}/receive`, disables inputs, displays `RECEIVED` confirmation in chat, calls `loadOrderHistory()` (showing `RECEIVED` badge in **Past Approved Orders**), and automatically runs `runAnalysis()` so Tab 1 & Tab 3 refresh with updated stock.
- **Streamlit UI (`src/ui/app.py`):**
  - Reads live SQLite `inventory_items` (`ensure_inventory_seeded` / `list_inventory_items`) for default runs and syncs `sync_inventory_from_records` when a custom inventory CSV is uploaded.
  - When `chat_with_stockwise_agent` returns `pending_receipt`, stores it in `st.session_state.pending_receipt` and renders editable `Sold Since Order` & `Received Qty` fields + **Confirm Receipt & Update Stock** button calling `receive_purchase_order(...)` directly, then updates `pipeline_state` / refreshes Tab 1 & Tab 3 via `st.rerun()`.

---

## 5. Verification Strategy (TDD)

1. `tests/test_db_receipts.py` (or `tests/test_pipeline.py`): SQLite `inventory_items` seeding, CSV sync, `receive_purchase_order` with `sold_since_order` + `received_qty` adjustments, `max(0, ...)` floor guard, `APPROVED -> RECEIVED` atomic transition, duplicate receipt (`OrderConflictError`), and missing PO (`KeyError`).
2. `tests/test_guardrails.py`: chat receipt intent extraction (`"PO-... received"`, `"latest order arrived"`, unknown PO, already-`RECEIVED` PO, zero cloud calls even with `strict_offline_mode=False`, prompt-injection blocked).
3. `tests/test_api.py`: end-to-end flow: `/api/analyze` -> `POST /api/decision` (`approved=True`, capturing `po_id`) -> `POST /api/chat` (`"Order <po_id> received"` returning `pending_receipt`) -> `POST /api/orders/<po_id>/receive` with `sold_since_order` + `received_qty` -> duplicate `POST /api/orders/<po_id>/receive` returns `409` -> `GET /api/orders` shows `RECEIVED` -> subsequent `POST /api/analyze` shows updated `current_stock`! Also check `test_api_health_and_dashboard_html` (`/static/app.js?v=8`).
