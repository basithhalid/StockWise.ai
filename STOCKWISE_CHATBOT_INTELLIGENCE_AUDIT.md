# StockWise AI — Chatbot Intelligence Audit & Remediation Report

## 1. Executive Summary

This audit investigated why the StockWise AI chatbot returned generic fallback responses (e.g., *"Current store data does not include information on which products are selling the fastest..."*) for business questions that the underlying SQLite database and analytics engine could already answer.

We audited the full LangGraph copilot pipeline (`src/agent/copilot_graph.py`), orchestrator synthesis (`src/agent/orchestrator.py`), domain services (`src/domain/*.py`), and forecasting engine (`src/forecasting/analyzer.py`), identified four structural root causes, implemented deterministic fixes across routing, retrieval, formatting, and multi-turn session memory, and verified them with a new 15-case evaluation suite alongside the full regression test suite.

---

## 2. Root Causes Identified

1. **Intent Classification Keyword Gaps (`src/agent/copilot_graph.py`)**:
   - `classify_intent_and_extract()` only checked `"selling faster"`, missing natural phrasings such as *"fastest-selling"*, *"slowest-selling"*, *"units sold per day"*, *"sales rate"*, *"overstock"*, and *"valuation"*. Queries containing `"which products"` fell into `product_discovery` instead of `sales_analysis`.
2. **Unused Domain Services in `retrieve_context_node()` (`src/agent/copilot_graph.py`)**:
   - `AnalyticsService.get_velocity()` and `AnalyticsService.get_expiry_analysis()` were never invoked by the LangGraph retrieval node.
   - `EXPIRY_MANAGEMENT` mapped to `inventory_query`, which always called `BusinessContextEngine.get_product_context(query_phrase)` (single-SKU lookup) and returned `NOT_FOUND` on store-wide expiry questions.
   - Store-wide low-stock/deficit/overstock queries and general *"list all suppliers"* / *"what should I reorder"* queries lacked dedicated retrieval branches.
3. **Unformatted Tool Results (`src/agent/orchestrator.py`)**:
   - `_format_tool_results_summary()` only formatted a subset of `entity_type` payloads (`what_if_simulation`, `inventory_valuation`, `top_revenue_products`, `declining_demand`, `poor_profitability`, `business_preferences`).
   - Outputs from `sales_velocity_ranking`, `inventory_health`, `expiry_alerts`, `abc_classification`, `demand_trends`, `profitability`, `product_context`, `supplier`, `supplier_quotes`, `procurement_performance`, and `purchase_order` fell through to `_deterministic_copilot_reply()`, which inspected `RestockState` rather than live `tool_results`.
4. **Shallow Multi-Turn Session Memory (`src/agent/copilot_graph.py`, `src/agent/orchestrator.py`)**:
   - `audit_memory_update_node()` did not persist `last_analyzed_products` from `tool_results`, `retrieve_context_node()` did not resolve follow-up pronouns (*"it"*, *"them"*, *"that product"*), and `chat_with_stockwise_agent()` did not forward `session_context` to `run_copilot_routing()`.

---

## 3. Capability Matrix (Before vs. After)

| Business Question Category | Required Data | Existing / Added Service Method | Before | After |
| :--- | :--- | :--- | :--- | :--- |
| Fastest / slowest selling, units/day | `inventory_items`, `sales_records` | `AnalyticsService.get_sales_velocity_ranking()` | Generic fallback | **Answered from live SQLite** |
| ABC classification | `inventory_items`, `sales_records` | `AnalyticsService.get_abc_classification()` | Unformatted offline | **Answered from live SQLite** |
| Declining demand & sales trends | `inventory_items`, `sales_records` | `AnalyticsService.get_declining_demand_products()`, `get_sales_trends()` | Partial | **Answered from live SQLite** |
| Top revenue products | `inventory_items`, `sales_records` | `AnalyticsService.get_top_revenue_products()` | Supported | **Answered from live SQLite** |
| Inventory valuation & turnover | `inventory_items`, `sales_records` | `AnalyticsService.get_inventory_valuation_and_turnover()` | Supported | **Answered from live SQLite** |
| Safety-stock deficits & reorder needs | `inventory_items`, `sales_records` | `AnalyticsService.get_inventory_health_summary()` | Partial (state-only) | **Answered from live SQLite** |
| Overstock & tied-up capital | `inventory_items`, `sales_records` | `AnalyticsService.get_inventory_health_summary()` | Partial (state-only) | **Answered from live SQLite** |
| Expiry alerts & clearance discounts | `inventory_items`, `sales_records` | `AnalyticsService.get_expiry_analysis()` | Broken (`NOT_FOUND`) | **Answered from live SQLite** |
| Low-margin & profitability | `inventory_items`, `sales_records` | `AnalyticsService.get_profit_analysis()`, `get_poor_profitability_products()` | Supported | **Answered from live SQLite** |
| All suppliers & product quotes | `suppliers`, `supplier_items` | `SupplierService.search_suppliers()`, `check_availability()` | Partial | **Answered from live SQLite** |
| PO status & procurement performance | `purchase_orders`, `feedback_outcomes` | `ProcurementService.track_approvals()`, `AnalyticsService.get_procurement_performance()` | Partial | **Answered from live SQLite** |
| Multi-turn follow-up references | `session_context` | `audit_memory_update_node()` + pronoun resolution | Not resolved | **Resolved via `session_context`** |

---

## 4. Files Modified & Added

- `src/domain/analytics_service.py`: Added `get_sales_velocity_ranking()` and `get_inventory_health_summary()` with full calculation metadata and timestamps.
- `src/agent/copilot_graph.py`: Expanded `classify_intent_and_extract()` and `_score_deterministic_classification()`, wired all missing domain service calls in `retrieve_context_node()`, added pronoun follow-up resolution, and enriched `audit_memory_update_node()` + `run_copilot_routing(..., session_context=...)`.
- `src/agent/orchestrator.py`: Extended `_format_tool_results_summary()` to format all structured `tool_results` entity types (preserving contextual follow-up prompts for expiry and low-margin actions) and forwarded `session_context` in `chat_with_stockwise_agent()`.
- `tests/test_chatbot_intelligence_evals.py`: Added 15 parameterized and multi-turn intelligence evaluation tests verifying grounded answers across all business categories.

---

## 5. Security & Guardrails Preserved

- **PrivacyShield**: All cloud-mode prompts continue to pass through `PrivacyShield.mask_state_for_llm()` and `PrivacyShield.mask_text()`.
- **HITL Write Gates**: `inventory_add`, `product_registration`, and `inventory_update` still require `confirmed_write=True` and confidence >= `0.65`.
- **Procurement Approval**: Read-only chat queries never mutate inventory or bypass MILP/PO approval workflows.
