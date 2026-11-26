# StockWise AI — Real-World Upgrade Design Specification (Option 2)

**Date:** 2026-11-26  
**Project:** StockWise AI (`team-triplek`)  
**Scope:** Real-World MILP Solver & SQLite Persistence, Zero-Trust Privacy Shield, and WhatsApp Supplier/Customer Dispatch  
**Constraint:** Preserve all 7 existing LangGraph node names (`analyze_stock`, `source_suppliers`, `optimize_budget`, `reason_and_draft`, `human_approval_gate`, `export_order`, `replan`), all 5 tools in `src/agent/tools.py`, and full backward compatibility with the existing 10 `pytest` tests.

---

## 1. Real-World MILP Solver & SQLite Persistence

### 1.1 Semi-Continuous MOQ & Perishability Constraints (`src/forecasting/optimizer.py`)
Currently, `optimize_purchasing_plan()` allocates integer quantities $x_i \in [0, \text{max\_units}_i]$ without enforcing supplier Minimum Order Quantities (`moq`) or checking whether an item is already close to expiry.

**Design:**
- **Binary Selection Variable per Candidate:** For $n$ candidates, extend the decision vector from $n$ variables to $2n$ variables: $[x_0, \dots, x_{n-1}, y_0, \dots, y_{n-1}]$, where $x_i \in \mathbb{Z}_{\ge 0}$ is the integer order quantity and $y_i \in \{0, 1\}$ indicates whether SKU $i$ is ordered.
- **Bounds & Integrality:**
  - $0 \le x_i \le \text{max\_units}_i$, $0 \le y_i \le 1$, with `integrality = np.ones(2 * n)`.
- **Linear Constraints (`scipy.optimize.milp`):**
  1. **Budget Cap:** $\sum_{i=0}^{n-1} p_i x_i \le \text{budget\_lkr}$ (`0%` budget overrun guarantee).
  2. **MOQ Lower Bound (when selected):** $x_i - \text{eff\_moq}_i \cdot y_i \ge 0$, where $\text{eff\_moq}_i = \text{moq}_i$ by default.
     - *Edge Case 1 (`max_units_i < moq_i` during normal run):* If `merchant_feedback` did not request a smaller quantity and `max_units_i < moq_i`, set `ub` for $y_i$ to `0` (cannot violate wholesaler MOQ unless a full MOQ pack is needed/affordable) OR if `merchant_feedback` explicitly requested an exact quantity below `moq_i` (e.g., `"set sugar to 2"`), set $\text{eff\_moq}_i = \min(\text{moq}_i, \text{max\_units}_i)$ so explicit human overrides still work.
     - *Edge Case 2 (`units_needed` vs `moq`):* In `tests/test_optimizer.py`, all quotes have `moq: 1`, which behaves identically under $x_i - 1 \cdot y_i \ge 0$.
  3. **Upper-Bound Linking Constraint:** $x_i - \text{max\_units}_i \cdot y_i \le 0$ (forces $x_i = 0$ whenever $y_i = 0$).
- **Objective Function:** Minimize $-\sum_{i=0}^{n-1} w_i x_i + 0.01 \sum_{i=0}^{n-1} y_i$ (a tiny tie-breaker penalty on $y_i$ ensures unused binary indicators stay $0$).
- **Perishability Cap (`src/agent/graph.py` -> `optimize_budget_node`):**
  - Pass `expiry_alerts=state.expiry_alerts` into `optimize_purchasing_plan()`.
  - If an SKU has `days_to_expiry <= 3` and `current_stock >= min_safety_stock`, exclude it from fresh reordering until expiring stock is discounted and cleared.

### 1.2 SQLite Order History & Persistent Checkpointer (`src/backend/db.py`, `src/agent/graph.py`, `src/agent/runner.py`)
- **Purchase Order Persistence (`src/backend/db.py`):**
  - Update `init_db()` to include `items_json TEXT` on `purchase_orders` (and execute `ALTER TABLE purchase_orders ADD COLUMN items_json TEXT` inside a safe `try/except sqlite3.OperationalError` if upgrading an existing `stockwise.db`).
  - Add `save_purchase_order(po_doc: Dict[str, Any], db_path: str = DB_PATH)` using parameterized `INSERT OR REPLACE INTO purchase_orders`.
  - Add `list_purchase_orders(limit: int = 20, db_path: str = DB_PATH) -> List[Dict[str, Any]]` ordered by `created_at DESC`.
  - Call `save_purchase_order(po)` inside `export_order_node` (`src/agent/graph.py`) whenever an order is finalized (`status = "APPROVED"`).
- **Persistent Graph Checkpointer (`src/agent/runner.py`):**
  - Instantiate `SqliteSaver` (`langgraph.checkpoint.sqlite.SqliteSaver`) backed by `sqlite3.connect("stockwise_checkpoints.db", check_same_thread=False)`, falling back cleanly to `MemorySaver()` if the SQLite connection cannot be opened.
  - Ensure `RestockState` serialization remains 100% JSON/msgpack-safe.

---

## 2. Zero-Trust Store Privacy Shield & Security

### 2.1 Local Tokenization & Re-Hydration Proxy (`src/agent/privacy.py`)
External LLM API calls (`generate_tradeoff_rationale()` and `chat_with_stockwise_agent()`) must never expose sensitive commercial identities, customer PII, or exact store cash reserves when Privacy Shield is active.

**Design (`PrivacyShield`):**
- **Token Mapping (`build_token_map(state)`):**
  - Maps every unique `sku_id` / `product_name` deterministically to `ITEM_01`, `ITEM_02`, ... (longest names sorted first for collision-free replacement).
  - Maps every unique `supplier_id` / `supplier_name` to `SUPPLIER_A`, `SUPPLIER_B`, ...
- **Financial Minimization (`mask_state_summary(state, token_map)`):**
  - Replaces absolute rupee budgets and unit costs with relative percentages and unit counts:
    - Budget utilization: `"99.9% of budget cap allocated (0% overrun)"` instead of raw `LKR 30,000`.
    - Keeps non-identifying operational metrics intact (`daily_velocity`, `days_left`, `profit_margin_pct`, `recommended_discount_pct`, `wow_change_pct`) so Gemini retains full analytical capability.
- **PII Scrubber (`scrub_pii(text)`):**
  - Masks Sri Lankan mobile numbers (`(?:\+94|0)7\d{8}` → `[PHONE_REDACTED]`), email addresses (`[EMAIL_REDACTED]`), and NIC numbers (`\b\d{9}[VvXx]|\b\d{12}\b` → `[ID_REDACTED]`).
- **Local Re-Hydration (`unmask_text(llm_reply, reverse_map)`):**
  - Replaces `ITEM_01` → real product name and `SUPPLIER_A` → real wholesaler name locally before returning the response to the UI.
- **Auditability (`last_masked_payload`):**
  - `chat_with_stockwise_agent()` returns `"masked_prompt_preview"` alongside `"reply"`, `"guardrail_triggered"`, `"mode"`, and `"privacy_mode"` (`"STRICT_OFFLINE"` vs. `"PRIVACY_SHIELD_MASKED"`).

### 2.2 Strict Offline Private Mode & CSV Formula Guard (`src/agent/state.py`, `src/agent/orchestrator.py`, `src/agent/guardrails.py`)
- Add `strict_offline_mode: bool = False` to `RestockState` and `ChatRequest` / `/api/analyze`.
- When `strict_offline_mode=True`, `generate_tradeoff_rationale()` and `chat_with_stockwise_agent()` bypass external Gemini calls entirely (`0 bytes` transmitted externally) and execute strictly via `_deterministic_copilot_reply()` and deterministic rationale generation.
- Add `sanitize_csv_dataframe(df: pd.DataFrame) -> pd.DataFrame` in `src/agent/guardrails.py` to strip or prefix-escape dangerous spreadsheet formula characters (`=`, `+`, `-`, `@`, `\t`, `\r`) in string columns on CSV upload.

---

## 3. Zero-CSV WhatsApp Quote Ingestion & Dispatch UI

### 3.1 Messy WhatsApp Supplier Quote Parser (`src/backend/whatsapp_parser.py`)
Small Sri Lankan shop owners receive daily wholesale price and stock changes via WhatsApp rather than structured JSON/CSV feeds.

**Design (`parse_whatsapp_supplier_update(text, db_path)`):**
- **Supplier Detection:** Matches sender/supplier name tokens against the `suppliers` table in `stockwise.db` using `SequenceMatcher` (e.g., `"Kumara"` → `SUP-01`, `"Pettah"` → `SUP-02`).
- **Clause Splitting & Item Matching:** Splits lines/commas, matches product keywords against known SKUs (using `SequenceMatcher >= 0.72` + stop-word filtering, matching `"Milk powder"` → `SKU-001`, `"Sugar"` → `SKU-002`, `"Dhal"` → `SKU-003`), and extracts:
  - Updated `unit_price_lkr` (numeric regex, e.g., `1035`, `Rs. 265`, `LKR 320`)
  - Stock status (`"out of stock"`, `"no stock"`, `"finished"` → `in_stock=False`; `"back in stock"`, `"available"`, `"in stock"`, or price update without out-of-stock flag → `in_stock=True`)
- **Human-in-the-Loop Confirmation Gate:**
  - `POST /api/suppliers/parse` returns proposed updates **without mutating `stockwise.db`**: `[{supplier_id, supplier_name, sku_id, product_name, old_price, new_price, old_in_stock, new_in_stock}]`.
  - `POST /api/suppliers/apply` applies the confirmed list via parameterized SQL `UPDATE supplier_items SET unit_price_lkr=?, in_stock=? WHERE supplier_id=? AND sku_id=?` (using `sanitize_merchant_input()` first on the raw text).

### 3.2 WhatsApp Dispatch Asset Generator (`src/backend/po_generator.py`)
- Extend `generate_purchase_order_document()` to include:
  - `whatsapp_supplier_messages`: A list of supplier-grouped plain-text order messages ready to paste into WhatsApp (`[{"supplier_name": ..., "message": ...}]`).
- Add `generate_expiry_promo_whatsapp(expiry_alerts: List[Dict[str, Any]]) -> str` to generate a ready-to-send customer broadcast message highlighting discounted expiring items.

### 3.3 Shop-Owner UI Integration (`src/ui/api.py`, `src/ui/static/index.html`, `src/ui/static/app.js`, `src/ui/app.py`)
- **Sidebar:** Add **"Strict Offline Private Mode (No Cloud AI)"** toggle (`strict_offline_mode`), passed to `/api/analyze`, `/api/decision`, and `/api/chat`.
- **Tab 1 (`1. Next Order`):**
  - Add **"Copy WhatsApp Order"** buttons for each supplier on approved POs.
  - Add a clean **"Past Approved Orders"** table backed by `GET /api/orders`.
- **Tab 2 (`2. AI Chatbot`):**
  - Add a privacy indicator pill (`Privacy Shield Active` / `Strict Offline Mode`) and a **"View Masked Data Sent to AI"** toggle showing `masked_prompt_preview`.
- **Tab 3 (`3. Stock & Demand`):**
  - Add a clean **"Update Supplier Prices from WhatsApp"** card (paste text → click **Preview Changes** → click **Confirm & Save Prices**, then click **Create My Shopping Plan** to see the new supplier/price reflected immediately).
- **Tab 4 (`4. Expiry & Discounts`):**
  - Add a **"Copy Customer WhatsApp Promo"** button.

---

## 4. Verification Plan
All existing 10 tests in `tests/` must continue to pass, plus new unit and integration tests covering:
1. Semi-continuous MOQ enforcement (`units_ordered == 0` or `units_ordered >= moq`) and perishability cap in `tests/test_optimizer.py`.
2. SQLite `save_purchase_order` / `list_purchase_orders` persistence and `SqliteSaver` checkpointer round-trip in `tests/test_pipeline.py`.
3. `PrivacyShield` masking/re-hydration, PII scrubbing, strict offline mode (`0` cloud calls), and CSV formula sanitization in `tests/test_guardrails.py`.
4. WhatsApp parser preview & apply endpoints + `/api/orders` + `strict_offline_mode` chat in `tests/test_api.py`.
