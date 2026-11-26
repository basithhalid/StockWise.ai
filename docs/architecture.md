# StockWise AI — System & Agent Architecture Reference

This document details the multi-layer architecture, module boundaries, state schemas, and storage engines implemented in **StockWise AI**.

![StockWise System Architecture](images/stockwise_system_architecture.jpg)

---

## 1. Multi-Layer System Architecture

StockWise AI separates conversational reasoning from mathematical optimization across four decoupled layers:

1. **User Interaction & Presentation Layer (`src/ui/app.py`)**
   - Built with **Streamlit** (`streamlit>=1.35.0`).
   - Provides sidebar controls for available purchasing budget (`LKR 1,000.00` to `LKR 1,000,000.00`), planning horizon (`3` to `30` days, default `7` days), and CSV file uploaders for store inventory and historical sales.
   - Displays four top-level KPI metrics (`Total Deficit SKUs`, `Critical Stockouts (<2d)`, `Budget Limit`, `Optimized Allocation`) and three operational tabs:
     - **Tab 1 (`Purchase Order Approval (HITL)`):** Agent rationale banner, budget utilization progress bar, itemized allocation table, **Approve Purchase Order** and **Request Re-plan / Re-allocate** actions, and one-click JSON/Markdown PO downloads.
     - **Tab 2 (`Demand & Deficit Analytics`):** 7-day projected deficit breakdown with daily velocity, days of stock remaining, ABC revenue tier, and urgency classification.
     - **Tab 3 (`Supplier Sourcing & Terms`):** Multi-vendor SQLite quote matrix and ChromaDB semantic policy terms.

2. **Agentic Orchestration & Guardrail Layer (`src/agent/`)**
   - **`graph.py`:** Compiles a 7-node LangGraph `StateGraph` (`create_stockwise_pipeline`) backed by an in-memory `MemorySaver` checkpointer and an explicit Human-in-the-Loop breakpoint (`interrupt_before=["human_approval_gate"]`).
   - **`runner.py`:** Exposes `run_restock_pipeline()` and `resume_pipeline_with_approval()` to manage thread-scoped graph invocation and state updates (`app.update_state(..., as_node="human_approval_gate")`).
   - **`orchestrator.py` & `model.py`:** Integrates Google Gemini (`gemini-3.5-flash-lite` via `langchain-google-genai` / `google-genai` at `temperature=0`) to synthesize human-readable explanations of supplier switches and budget trade-offs, with an automatic deterministic fallback when `GEMINI_API_KEY` is absent.
   - **`guardrails.py`:** Enforces financial bounds (`validate_budget_bounds`) and regex-based prompt-injection sanitization (`sanitize_merchant_input`).
   - **`state.py`:** Defines Pydantic v2 data schemas (`RestockState`, `InventoryItem`, `DeficitItem`, `SupplierQuote`, `RestockItemAllocation`, `PurchaseOrderDraft`).
   - **`tools.py`:** Wraps deterministic engines as `@tool`-decorated LangChain tools (`ALL_AGENT_TOOLS`).

3. **Deterministic Forecasting & Mathematical Optimization Layer (`src/forecasting/`)**
   - **`analyzer.py`:** Computes rolling 14-day sales velocity (`compute_sales_velocity`), cumulative revenue Pareto ABC classification (`classify_abc_inventory`), and 7-day replenishment deficits (`calculate_inventory_deficits`).
   - **`optimizer.py`:** Solves the bounded integer knapsack problem (`optimize_purchasing_plan`) via **SciPy Mixed-Integer Linear Programming** (`scipy.optimize.milp`), guaranteeing `0%` budget overrun (`total_spent_lkr <= budget_lkr`) and strictly integer order quantities.

4. **Data Persistence & Retrieval Layer (`src/backend/`, `data/`)**
   - **`db.py`:** Manages local SQLite database (`stockwise.db`) with tables `suppliers`, `supplier_items`, and `purchase_orders`, auto-seeding from `data/sample_suppliers.json`.
   - **`rag.py`:** Manages a persistent **ChromaDB** vector store (`./chroma_db`, collection `supplier_policies`) using `DefaultEmbeddingFunction()` to index and query unstructured supplier delivery and payment policies.
   - **`po_generator.py`:** Generates structured Purchase Order dictionaries and formatted Markdown reports (`PO-YYYYMMDD-N`).

---

## 2. Component & Data Flow Diagram

```mermaid
flowchart TB
    subgraph Client["1. User Interaction Layer (src/ui/app.py)"]
        UI["Streamlit Dashboard<br/>Budget Slider · CSV Upload · HITL Approval Tabs"]
    end

    subgraph Runner["2. Execution Runner (src/agent/runner.py)"]
        RUN["run_restock_pipeline()<br/>resume_pipeline_with_approval()"]
        CHK[("LangGraph MemorySaver<br/>Thread Checkpoint Store")]
    end

    subgraph Graph["3. LangGraph StateGraph (src/agent/graph.py)"]
        N1["analyze_stock<br/>(ingest_and_analyze_node)"]
        N2["source_suppliers<br/>(source_suppliers_node)"]
        N3["optimize_budget<br/>(optimize_budget_node)"]
        N4["reason_and_draft<br/>(reason_and_draft_node)"]
        N5{{"human_approval_gate<br/>(interrupt_before breakpoint)"}}
        N6["export_order<br/>(export_order_node)"]
        N7["replan<br/>(replan_node)"]
    end

    subgraph Engines["4. Deterministic Engines & Guardrails"]
        GRD["guardrails.py<br/>validate_budget_bounds()<br/>sanitize_merchant_input()"]
        ANA["forecasting/analyzer.py<br/>compute_sales_velocity()<br/>classify_abc_inventory()<br/>calculate_inventory_deficits()"]
        OPT["forecasting/optimizer.py<br/>optimize_purchasing_plan()<br/>(scipy.optimize.milp)"]
        POG["backend/po_generator.py<br/>generate_purchase_order_document()"]
    end

    subgraph Storage["5. Storage & External LLM API"]
        CSV[("data/*.csv & *.json<br/>sample_inventory.csv<br/>sample_sales.csv<br/>sample_suppliers.json")]
        SQL[("SQLite3: stockwise.db<br/>suppliers · supplier_items<br/>purchase_orders")]
        VEC[("ChromaDB: ./chroma_db<br/>collection: supplier_policies")]
        LLM[["Google Gemini API<br/>(gemini-3.5-flash-lite)"]]
    end

    CSV -->|"Load store & vendor data"| UI
    UI <-->|"Invoke / Resume with thread_id"| RUN
    RUN <-->|"Persist & restore RestockState"| CHK
    RUN -->|"Initial RestockState"| N1

    N1 <-->|"Validate LKR 1k - 1M"| GRD
    N1 <-->|"Compute 7d deficits"| ANA
    N1 -->|"deficits[]"| N2

    N2 <-->|"Query in-stock vendor quotes"| SQL
    N2 <-->|"Semantic query top_k=2"| VEC
    N2 -->|"supplier_quotes[], supplier_pdf_terms[]"| N3

    N3 <-->|"Solve MILP knapsack"| OPT
    N3 -->|"optimized_items[], total_allocated_cost"| N4

    N4 <-->|"Synthesize trade-off rationale"| LLM
    N4 <-->|"Build JSON & Markdown PO"| POG
    N4 -->|"agent_rationale, final_purchase_order"| N5

    N5 -->|"is_approved == True"| N6
    N5 -->|"is_approved == False (cycles < 3)"| N7
    N7 <-->|"Sanitize rejection_reason"| GRD
    N7 -->|"replanning_cycles + 1"| N3
    N6 -->|"Final APPROVED PO"| RUN
```

---

## 3. Central State Schema (`RestockState`)

Defined in `src/agent/state.py`, `RestockState` is the single typed contract passed across all 7 nodes in the LangGraph pipeline:

| Category | Field | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Inputs** | `budget_lkr` | `float` | `0.0` | Available cash purchasing budget in Sri Lankan Rupees (LKR). |
| **Inputs** | `planning_horizon_days` | `int` | `7` | Replenishment forecast window in days. |
| **Inputs** | `inventory_records` | `List[Dict[str, Any]]` | `[]` | Current stock rows parsed from `sample_inventory.csv` or user upload. |
| **Inputs** | `sales_records` | `List[Dict[str, Any]]` | `[]` | Historical daily sales rows parsed from `sample_sales.csv` or user upload. |
| **Analytics & Sourcing** | `deficits` | `List[Dict[str, Any]]` | `[]` | Computed SKU deficits with `daily_velocity`, `days_left`, `units_needed`, `abc_tier`, and `urgency`. |
| **Analytics & Sourcing** | `supplier_quotes` | `List[Dict[str, Any]]` | `[]` | Multi-vendor quotes retrieved from SQLite (`stockwise.db`). |
| **Analytics & Sourcing** | `supplier_pdf_terms` | `List[str]` | `[]` | Semantic delivery and payment policy snippets retrieved from ChromaDB. |
| **Optimization & Reasoning** | `optimized_items` | `List[Dict[str, Any]]` | `[]` | Integer SKU allocations produced by `scipy.optimize.milp`. |
| **Optimization & Reasoning** | `total_allocated_cost` | `float` | `0.0` | Sum of allocated item costs (`<= budget_lkr`). |
| **Optimization & Reasoning** | `agent_rationale` | `str` | `""` | Plain-English trade-off explanation from Gemini or deterministic fallback. |
| **Optimization & Reasoning** | `replanning_cycles` | `int` | `0` | Counter tracking merchant rejection/replanning iterations. |
| **Optimization & Reasoning** | `max_replanning_cycles` | `int` | `3` | Hard upper limit on replanning loops before termination. |
| **Human-in-the-Loop** | `is_approved` | `bool` | `False` | Merchant approval flag updated at `human_approval_gate`. |
| **Human-in-the-Loop** | `rejection_reason` | `Optional[str]` | `None` | Sanitized merchant feedback when requesting a re-plan. |
| **Human-in-the-Loop** | `final_purchase_order` | `Optional[Dict[str, Any]]` | `None` | Draft/Final Purchase Order object containing JSON items and `markdown_report`. |
| **Error State** | `error_message` | `Optional[str]` | `None` | Populated if `validate_budget_bounds()` rejects an out-of-range budget. |
