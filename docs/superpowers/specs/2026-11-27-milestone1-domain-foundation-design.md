# Milestone 1 Design: Data, Business Context Engine, Entity Resolution & Domain Services

**Date:** 2026-11-27  
**Branch:** `rasindu`  
**Scope:** Phases 2–5 & Phase 8/11 Data Foundation (`store_id = "default_store"` isolation, backward-compatible SQLite migrations, typed business-state envelopes, centralized entity resolution, 5 domain services, and shared `BusinessContextEngine`).

---

## 1. Goals & Constraints

- Preserve all existing working functionality, including the 7-node LangGraph procurement pipeline (`analyze_stock`, `source_suppliers`, `optimize_budget`, `reason_and_draft`, `human_approval_gate`, `export_order`, `replan`), `evals/scenarios.py`, `src/agent/tools.py` signatures, and `src/backend/db.py` public APIs.
- Introduce no new third-party dependencies.
- Never allow missing database rows to be coerced to zero stock, never fabricate prices/quantities/brands/suppliers, and never hardcode individual brands, suppliers, or products in resolution logic.
- Enforce store-level isolation (`store_id = "default_store"` default) across migrated tables and all domain services.

---

## 2. Backward-Compatible SQLite Schema (`src/backend/db.py`)

### 2.1 Additive `store_id` Columns
On `init_db(db_path)`, run idempotent `ALTER TABLE ... ADD COLUMN store_id TEXT NOT NULL DEFAULT 'default_store'` (ignoring `sqlite3.OperationalError` if already present) on:
- `inventory_items`
- `sales_records`
- `suppliers`
- `supplier_items`
- `purchase_orders`
- `merchant_rules`
- `order_feedback_outcomes`

Create supporting indexes (`idx_inventory_store_sku`, `idx_sales_store_date`, `idx_suppliers_store`, `idx_supplier_items_store_sku`, `idx_po_store_id`, `idx_rules_store_sku`). All existing `db.py` functions accept optional `store_id: str = "default_store"` and filter/write scoped to `store_id`.

### 2.2 New Normalized & Audit Tables
1. **`products`**
   - Columns: `store_id TEXT NOT NULL DEFAULT 'default_store'`, `sku_id TEXT NOT NULL`, `product_name TEXT NOT NULL`, `brand TEXT`, `category TEXT`, `size_unit TEXT`, `normalized_name TEXT NOT NULL`, `created_at TEXT NOT NULL`, `updated_at TEXT NOT NULL`, `PRIMARY KEY (store_id, sku_id)`.
   - Auto-backfilled from `inventory_items` during `init_db()` and `sync_inventory_from_records()` using deterministic parsing of size/unit tokens (e.g., `400g`, `1kg`, `500ml`, `100s`) and leading brand token without hardcoding brand lists.
2. **`product_aliases`**
   - Columns: `id INTEGER PRIMARY KEY AUTOINCREMENT`, `store_id TEXT NOT NULL DEFAULT 'default_store'`, `sku_id TEXT NOT NULL`, `alias TEXT NOT NULL`, `normalized_alias TEXT NOT NULL`, `UNIQUE (store_id, sku_id, normalized_alias)`.
3. **`stock_movements`**
   - Columns: `id INTEGER PRIMARY KEY AUTOINCREMENT`, `store_id TEXT NOT NULL DEFAULT 'default_store'`, `sku_id TEXT NOT NULL`, `movement_type TEXT NOT NULL` (`RECEIPT`, `SALE`, `MANUAL_ADJUSTMENT`, `SYNC`), `qty_delta INTEGER NOT NULL`, `before_stock INTEGER NOT NULL`, `after_stock INTEGER NOT NULL`, `reference_id TEXT`, `notes TEXT`, `created_at TEXT NOT NULL`.
   - Written atomically inside `receive_purchase_order()` (recording both `SALE` if `sold_since_order > 0` and `RECEIPT` if `received_qty > 0`) and `InventoryService.update_stock()`.
4. **`audit_logs`**
   - Columns: `id INTEGER PRIMARY KEY AUTOINCREMENT`, `store_id TEXT NOT NULL DEFAULT 'default_store'`, `actor TEXT NOT NULL`, `action TEXT NOT NULL`, `entity_type TEXT NOT NULL`, `entity_id TEXT`, `status TEXT NOT NULL`, `details_json TEXT`, `created_at TEXT NOT NULL`.

### 2.3 Rollback Strategy
All schema additions use `CREATE TABLE IF NOT EXISTS` or `ALTER TABLE ... ADD COLUMN ... DEFAULT 'default_store'`. Existing queries and `purchase_orders` / `inventory_items` / `sales_records` rows remain untouched. Rollback only requires reverting code and optionally dropping the 4 new tables (`products`, `product_aliases`, `stock_movements`, `audit_logs`).

---

## 3. Typed Business States (`src/domain/types.py`)

Define `BusinessStatus(str, Enum)`:
- `FOUND`
- `NOT_FOUND`
- `ZERO_STOCK`
- `NO_INVENTORY_RECORD`
- `OUT_OF_STOCK`
- `NOT_LISTED`
- `AMBIGUOUS`
- `STALE_DATA`
- `VALIDATION_ERROR`

Define Pydantic `BusinessResult`:
```python
class BusinessResult(BaseModel):
    status: BusinessStatus
    entity_type: str
    data: Any = None
    source: str = "database"
    last_updated: Optional[str] = None
    confidence: float = 1.0
    candidates: List[Dict[str, Any]] = Field(default_factory=list)
    message: Optional[str] = None
```
All domain service methods return `BusinessResult` (or `model_dump()` when serialized for tools), ensuring missing inventory rows return `NO_INVENTORY_RECORD` (never `0` stock) and missing supplier listings return `NOT_LISTED`.

---

## 4. Centralized Entity Resolution (`src/domain/entity_resolution.py`)

`EntityResolutionService` resolves products and suppliers deterministically from SQLite (`products`, `product_aliases`, `inventory_items`, `suppliers`) for a given `store_id`:
- **Normalization:** Lowercasing, punctuation stripping, size/unit extraction (`\b\d+(?:\.\d+)?\s*(?:kg|g|ml|l|pcs|packs?|units?|s)\b`), and stop-word filtering.
- **Product Resolution Cascade:**
  1. Exact `sku_id` match (`confidence = 1.0`)
  2. Exact normalized `product_name` or `product_aliases.normalized_alias` match (`confidence = 1.0`)
  3. Brand / category / size-unit / token-overlap scoring across `products` + `inventory_items`
  4. Fuzzy `SequenceMatcher` similarity (`>= 0.78`)
- **Supplier Resolution Cascade:**
  1. Exact `supplier_id` match (`confidence = 1.0`)
  2. Exact normalized `supplier_name` match (`confidence = 0.98`)
  3. Specific-token overlap & fuzzy `SequenceMatcher` (`>= 0.78`)
- **Ambiguity Detection:** When top candidates are within `0.08` score margin (or multiple products match a brand/category query equally), returns `BusinessStatus.AMBIGUOUS` with ranked `candidates`.
- **De-duplication:** Refactor `src/backend/whatsapp_parser.py` and `src/forecasting/optimizer.py` matching helpers to delegate to `EntityResolutionService` while keeping their existing public signatures intact.

---

## 5. Domain Services & Business Context Engine (`src/domain/`)

- **`ProductService` (`product_service.py`)**: `search_products`, `resolve_product`, `register_product` (with duplicate detection on normalized name + size_unit and audit logging), `update_product`, `add_alias`.
- **`InventoryService` (`inventory_service.py`)**: `get_stock` (`FOUND` / `ZERO_STOCK` / `NO_INVENTORY_RECORD` / `STALE_DATA`), `update_stock` (atomic `BEGIN IMMEDIATE` update + `stock_movements` + `audit_logs`), `get_stock_movements`, `calculate_reorder_requirements` (wrapping `analyzer.calculate_inventory_deficits`), `track_expiry` (wrapping `analyzer.analyze_expiry_and_waste_risk`).
- **`SupplierService` (`supplier_service.py`)**: `search_suppliers`, `resolve_supplier`, `get_supplier_products`, `resolve_brand_suppliers`, `check_availability` (`FOUND` / `OUT_OF_STOCK` / `NOT_LISTED`), `compare_prices` (wrapping `db.compare_suppliers_for_skus` + `SupplierRAG`).
- **`ProcurementService` (`procurement_service.py`)**: `generate_po`, `optimize_allocation` (wrapping `optimizer.optimize_purchasing_plan`), `track_approvals` (`list_purchase_orders` / `get_purchase_order`), `receive_po` (wrapping `db.receive_purchase_order` with sales reconciliation & `stock_movements` + `audit_logs`).
- **`AnalyticsService` (`analytics_service.py`)**: `get_sales_trends`, `get_velocity`, `get_abc_classification` (Pareto A/B/C by revenue/profit contribution), `get_profit_analysis`, `get_expiry_analysis`, `get_procurement_performance` (from `purchase_orders` + `order_feedback_outcomes`).
- **`BusinessContextEngine` (`context_engine.py`)**: Shared facade uniting `EntityResolutionService` and all 5 domain services to resolve cross-entity retail queries (product -> brand/category -> stock -> supplier availability/prices -> PO/movement history -> analytics) with explicit freshness checks (`STALE_DATA`).

---

## 6. Verification

- Add `tests/test_domain_foundation.py` testing:
  - Additive schema migration, `products` backfill, `store_id` isolation
  - All 9 `BusinessStatus` enum states (`NO_INVENTORY_RECORD` vs `ZERO_STOCK`, `NOT_LISTED` vs `OUT_OF_STOCK`, `AMBIGUOUS`, `STALE_DATA`, `VALIDATION_ERROR`)
  - Unseen product registration, duplicate prevention, alias/brand/size/fuzzy resolution
  - Transactional `update_stock` & `receive_purchase_order` writing `stock_movements` and `audit_logs`
  - `AnalyticsService` ABC classification & procurement performance
- Run full `pytest -q` and `evals/runner.py` to confirm zero regressions.
