# Order-Received Chatbot Confirmation & Live SQLite Inventory Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable shop owners to report an arrived Purchase Order in the chatbot, preview and adjust interim sales / delivered quantities, confirm receipt via a HITL button, and persist updated stock in SQLite (`inventory_items`) across subsequent stock analyses.

**Architecture:** `src/backend/db.py` adds an `inventory_items` table (seeded once from `sample_inventory.csv`, refreshed on explicit CSV upload) and atomic `receive_purchase_order` (`APPROVED -> RECEIVED` with `max(0, before - sold + received)`). `src/agent/orchestrator.py` intercepts receipt messages deterministically before any cloud call to return a zero-token `pending_receipt` preview. `src/ui/api.py`, `app.js?v=8`, and `src/ui/app.py` expose `POST /api/orders/{po_id}/receive` and interactive Confirm Receipt cards that refresh live UI & order history.

**Tech Stack:** Python 3.13 (`c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe`), SQLite (`sqlite3` + `contextlib.closing`), Pandas, FastAPI/Pydantic, Tailwind + vanilla JS, Streamlit, Pytest.

**Spec:** `docs/superpowers/specs/2026-11-27-order-receipt-inventory-design.md`

## Global Constraints
- Preserve all 7 LangGraph node names in `src/agent/graph.py` and all 5 tools in `src/agent/tools.py`.
- Zero cloud LLM calls during receipt parsing or inventory updates (`strict_offline_mode` and `PrivacyShield` intact).
- Atomic duplicate-receipt protection (`APPROVED -> RECEIVED` once; re-submitting raises conflict / HTTP `409`).
- Escape all dynamic strings rendered in `src/ui/static/app.js` with `escapedUserText(...)`.
- Isolate all tests in `tmp_path` (`STOCKWISE_DB_PATH` / `STOCKWISE_CHECKPOINT_DB_PATH`); leave zero `*.db` files in `git status`.

---

### Task 1: SQLite Live Inventory & Atomic PO Receipt Persistence

**Files:**
- Modify: `src/backend/db.py:90-140, 226-274`
- Create: `tests/test_db_receipts.py`

**Interfaces:**
- Produces in `src/backend/db.py`:
  - `class OrderConflictError(ValueError): pass`
  - `sync_inventory_from_records(records: List[Dict[str, Any]], db_path: Optional[str] = None) -> int`
  - `ensure_inventory_seeded(csv_path: str, db_path: Optional[str] = None) -> None`
  - `list_inventory_items(db_path: Optional[str] = None) -> List[Dict[str, Any]]`
  - `get_purchase_order(po_id: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]`
  - `receive_purchase_order(po_id: str, adjustments: Optional[List[Dict[str, Any]]] = None, db_path: Optional[str] = None) -> Dict[str, Any]`
  - Updated `list_purchase_orders` returning `"received_at"`.

- [ ] **Step 1: Write failing tests in `tests/test_db_receipts.py`**

```python
import pytest
from pathlib import Path
from src.backend.db import (
    OrderConflictError,
    ensure_inventory_seeded,
    sync_inventory_from_records,
    list_inventory_items,
    save_purchase_order,
    get_purchase_order,
    receive_purchase_order,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_inventory_seeding_sync_and_atomic_receipt(tmp_path):
    db_file = str(tmp_path / "receipt_test.db")
    ensure_inventory_seeded(str(ROOT_DIR / "data" / "sample_inventory.csv"), db_path=db_file)
    items = list_inventory_items(db_path=db_file)
    assert len(items) == 12
    before_by_sku = {it["sku_id"]: it for it in items}
    assert before_by_sku["SKU-001"]["current_stock"] == 2
    assert before_by_sku["SKU-002"]["current_stock"] == 5

    # Ensure second ensure_inventory_seeded does NOT overwrite later stock changes
    sync_inventory_from_records([dict(it, current_stock=99 if it["sku_id"] == "SKU-001" else it["current_stock"]) for it in items], db_path=db_file)
    ensure_inventory_seeded(str(ROOT_DIR / "data" / "sample_inventory.csv"), db_path=db_file)
    assert {it["sku_id"]: it["current_stock"] for it in list_inventory_items(db_path=db_file)}["SKU-001"] == 99

    # Reset back to sample baseline and save an APPROVED PO
    sync_inventory_from_records(items, db_path=db_file)
    po = {
        "po_id": "PO-20261127-001",
        "created_at": "2026-11-27 09:00:00",
        "budget_limit_lkr": 30000.0,
        "total_spent_lkr": 16760.0,
        "status": "APPROVED",
        "rationale": "Test approval",
        "items": [
            {"sku_id": "SKU-001", "product_name": "Anchor Milk", "units_ordered": 11},
            {"sku_id": "SKU-002", "product_name": "White Sugar", "units_ordered": 20},
        ],
    }
    save_purchase_order(po, db_path=db_file)
    assert get_purchase_order("PO-20261127-001", db_path=db_file)["status"] == "APPROVED"

    # Receive with interim sales (2 sold of SKU-001) and partial delivery (15 of 20 SKU-002)
    res = receive_purchase_order(
        "PO-20261127-001",
        adjustments=[
            {"sku_id": "SKU-001", "sold_since_order": 2, "received_qty": 11},
            {"sku_id": "SKU-002", "sold_since_order": 8, "received_qty": 15},  # max(0, 5 - 8 + 15) = 12
        ],
        db_path=db_file,
    )
    assert res["status"] == "RECEIVED"
    after_by_sku = {it["sku_id"]: it["current_stock"] for it in list_inventory_items(db_path=db_file)}
    assert after_by_sku["SKU-001"] == 11  # max(0, 2 - 2 + 11)
    assert after_by_sku["SKU-002"] == 12  # max(0, 5 - 8 + 15)

    # Duplicate receipt must raise OrderConflictError
    with pytest.raises(OrderConflictError):
        receive_purchase_order("PO-20261127-001", db_path=db_file)

    # Missing PO must raise KeyError
    with pytest.raises(KeyError):
        receive_purchase_order("PO-DOES-NOT-EXIST", db_path=db_file)
```
*(Double-check `max(0, 5 - 8 + 15) == 12` before running!)*

- [ ] **Step 2: Run test to verify it fails**

Run: `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest tests/test_db_receipts.py -v`
Expected: FAIL (`ImportError`)

- [ ] **Step 3: Implement `inventory_items` & `receive_purchase_order` in `src/backend/db.py`**

Implement `inventory_items` table + `purchase_orders.received_at` migration inside `init_db`, plus `OrderConflictError`, `sync_inventory_from_records`, `ensure_inventory_seeded`, `list_inventory_items`, `get_purchase_order`, and `receive_purchase_order` cleanly using `contextlib.closing` and strict non-bool int checks.

- [ ] **Step 4: Run tests**

Run: `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest tests/test_db_receipts.py -v`
Expected: PASS

- [ ] **Step 5: Commit Task 1**

```bash
git add src/backend/db.py tests/test_db_receipts.py
git commit -m "feat: add SQLite inventory_items store and atomic PO receipt persistence"
```

---

### Task 2: Deterministic Chat Receipt Intent & Preview Builder

**Files:**
- Modify: `src/agent/orchestrator.py:300-345`
- Modify: `tests/test_guardrails.py`

**Interfaces:**
- Consumes from Task 1: `get_purchase_order`, `list_purchase_orders`, `list_inventory_items`.
- Produces in `src/agent/orchestrator.py`:
  - `chat_with_stockwise_agent` detects receipt phrases cleanly after `sanitize_merchant_input`, returning optional `"pending_receipt"` dict (`po_id`, `status`, `created_at`, `items` with `current_stock`, `sold_since_order=0`, `received_qty=units_ordered`, `projected_stock`), setting `privacy_mode = "STRICT_OFFLINE" if strict_offline_mode else "LOCAL_RECEIPT_PREVIEW"` and `masked_prompt_preview = "[LOCAL RECEIPT PREVIEW: 0 bytes sent to cloud LLM]"`.

- [ ] **Step 1: Write failing tests in `tests/test_guardrails.py`**

Test exact `PO-...` receipt preview, `"latest order received"`, already-`RECEIVED` idempotency reply (`pending_receipt is None`), missing PO reply, zero cloud LLM calls even when `strict_offline_mode=False`, and prompt-injection rejection (`guardrail_triggered=True`).

- [ ] **Step 2: Run test to verify it fails**

Run: `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest tests/test_guardrails.py -k receipt -v`
Expected: FAIL

- [ ] **Step 3: Implement `_detect_and_build_receipt_preview` in `src/agent/orchestrator.py`**

Add `_detect_and_build_receipt_preview(message: str, state: Dict[str, Any]) -> Optional[Dict[str, Any]]` and invoke it right after `sanitize_merchant_input` in `chat_with_stockwise_agent`.

- [ ] **Step 4: Run tests**

Run: `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest tests/test_guardrails.py -v`
Expected: PASS

- [ ] **Step 5: Commit Task 2**

```bash
git add src/agent/orchestrator.py tests/test_guardrails.py
git commit -m "feat: add deterministic order-receipt preview intent in chat copilot"
```

---

### Task 3: FastAPI Endpoint, Live Inventory Sync & Two-Step UI Confirm Cards

**Files:**
- Modify: `src/ui/api.py`
- Modify: `src/ui/static/index.html`
- Modify: `src/ui/static/app.js`
- Modify: `src/ui/app.py`
- Modify: `tests/test_api.py`

**Interfaces:**
- Consumes Tasks 1 & 2: `ensure_inventory_seeded`, `sync_inventory_from_records`, `list_inventory_items`, `receive_purchase_order`, `OrderConflictError`, `pending_receipt`.
- Produces in `src/ui/api.py`:
  - `POST /api/orders/{po_id}/receive` accepting optional `ReceiveOrderRequest` (`items: Optional[List[ReceiptItemAdjustment]]`), mapping missing PO -> `404`, conflict/already-received -> `409`, invalid adjustment -> `422`.
  - Updated `POST /api/analyze` & `/api/chat` bootstrap reading `list_inventory_items()` when `use_sample_data=True` and syncing `sync_inventory_from_records(...)` when custom `inventory_csv` is uploaded.
- UI (`index.html`, `app.js?v=8`, `app.py`): interactive receipt preview card with editable `Sold Since Order` + `Received Qty`, live projected stock preview, `Confirm Receipt & Update Stock` button, automatic `loadOrderHistory()` + `runAnalysis()` refresh (or Streamlit `st.rerun()`).

- [ ] **Step 1: Write failing integration tests in `tests/test_api.py`**

Add `test_api_chat_receipt_preview_confirm_and_live_inventory_refresh` covering: `/api/analyze` -> `POST /api/decision` (`approved=True`, capturing `po_id`) -> `POST /api/chat` (`"Order <po_id> has received"` returns `pending_receipt`) -> `POST /api/orders/<po_id>/receive` with `sold_since_order` & `received_qty` -> duplicate `POST /api/orders/<po_id>/receive` returns `409` -> `POST /api/orders/PO-NONE/receive` returns `404` -> `GET /api/orders` shows `RECEIVED` -> next `POST /api/analyze` shows updated `current_stock`. Also update `test_api_health_and_dashboard_html` for `/static/app.js?v=8`.

- [ ] **Step 2: Run tests to verify RED**

Run: `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest tests/test_api.py -v`
Expected: FAIL

- [ ] **Step 3: Implement API & Tailwind / Streamlit UI changes cleanly**

Ensure every dynamic value in `app.js` is escaped via `escapedUserText(...)`, validate non-bool `int >= 0` in `ReceiptItemAdjustment`, update `_LAST_ANALYZED_STATE` after receive, and refresh both dashboard & order history.

- [ ] **Step 4: Run `py_compile`, `evals.runner`, and full `pytest -v`**

Run:
- `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m py_compile src/backend/db.py src/agent/orchestrator.py src/ui/api.py src/ui/app.py`
- `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m evals.runner`
- `c:\Users\basit\Desktop\team-triplek\.venv\Scripts\python.exe -m pytest -v`
Expected: All pass with zero `*.db` files in `git status --short`.

- [ ] **Step 5: Commit Task 3**

```bash
git add src/ui/api.py src/ui/static/index.html src/ui/static/app.js src/ui/app.py tests/test_api.py
git commit -m "feat: add order receipt confirmation endpoint, live inventory sync, and chat UI card"
```
