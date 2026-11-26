# StockWise AI — Agent Workflow & Decision Lifecycle

This document describes the step-by-step execution lifecycle, mathematical formulations, human-in-the-loop pause/resume mechanism, and bounded replanning loop in **StockWise AI**.

![StockWise Agent Workflow](images/stockwise_agent_workflow.jpg)

---

## 1. End-to-End Execution State Machine

```mermaid
stateDiagram-v2
    [*] --> analyze_stock: run_restock_pipeline(budget_lkr, inv, sales)
    
    state "1. analyze_stock (ingest_and_analyze_node)" as analyze_stock
    state "2. source_suppliers (source_suppliers_node)" as source_suppliers
    state "3. optimize_budget (optimize_budget_node)" as optimize_budget
    state "4. reason_and_draft (reason_and_draft_node)" as reason_and_draft
    state "5. human_approval_gate [INTERRUPT]" as human_approval_gate
    state "6. export_order (export_order_node)" as export_order
    state "7. replan (replan_node)" as replan

    analyze_stock --> source_suppliers: Valid budget & deficits[] computed
    source_suppliers --> optimize_budget: SQLite quotes[] + ChromaDB terms[]
    optimize_budget --> reason_and_draft: SciPy MILP optimized_items[] (0% overrun)
    reason_and_draft --> human_approval_gate: Gemini rationale + Draft PO generated

    human_approval_gate --> export_order: resume_pipeline_with_approval(approved=True)
    human_approval_gate --> replan: approved=False AND replanning_cycles < 3
    human_approval_gate --> [*]: approved=False AND replanning_cycles >= 3

    replan --> optimize_budget: sanitize_merchant_input() & replanning_cycles += 1
    export_order --> [*]: final_purchase_order.status = "APPROVED"
```

---

## 2. Mathematical Formulations in the Pipeline

### A. Rolling Sales Velocity & Pareto ABC Classification (`src/forecasting/analyzer.py`)
1. **Effective Observation Window:** Given a target `days_window = 14`, the analyzer computes the actual date span in the sales dataset (`effective_window = max(1, min(14, observed_days))`) and filters transactions within the last 14 days.
2. **Daily Sales Velocity:**
   $$\text{Daily Velocity}_i = \text{round}\left(\frac{\sum \text{Units Sold}_i}{\text{Effective Window}}, 2\right)$$
3. **ABC Revenue Tiering:** SKUs are sorted by descending `total_revenue_lkr` and partitioned by cumulative revenue share:
   - **Tier A:** Cumulative revenue share $\le 70\%$
   - **Tier B:** Cumulative revenue share $> 70\%$ and $\le 90\%$
   - **Tier C:** Cumulative revenue share $> 90\%$ (or items with zero recent sales, assigned fallback velocity `0.5`)
4. **7-Day Net Deficit & Urgency:**
   $$\text{Projected Demand}_i = \text{Daily Velocity}_i \times \text{Horizon Days}$$
   $$\text{Units Needed}_i = \max\left(0, \lceil \text{Min Safety Stock}_i + \text{Projected Demand}_i - \text{Current Stock}_i \rceil\right)$$
   - **`CRITICAL`:** $\text{Current Stock}_i == 0$ or $\text{Days Left}_i \le 2.0$
   - **`HIGH`:** $\text{Current Stock}_i < \text{Min Safety Stock}_i$
   - **`MEDIUM`:** $\text{Current Stock}_i \ge \text{Min Safety Stock}_i$ with positive 7-day net deficit

### B. Bounded Integer Knapsack Optimization (`src/forecasting/optimizer.py`)
For each deficit SKU $i \in \{1, \dots, n\}$ that has at least one in-stock supplier quote (`in_stock == True`), the optimizer selects the cheapest in-stock supplier with unit price $p_i$ and upper bound $u_i = \text{Units Needed}_i$.

Priority weight $w_i$ is assigned deterministically:
$$w_i = \begin{cases} 100.0 & \text{if Tier A} \\ 50.0 & \text{if Tier B} \\ 20.0 & \text{if Tier C} \end{cases} \times \begin{cases} 2.0 & \text{if Urgency == CRITICAL} \\ 1.0 & \text{otherwise} \end{cases}$$

`scipy.optimize.milp` solves for integer decision variables $x_i \in \mathbb{Z}$:
$$\max_{x} \sum_{i=1}^{n} w_i x_i \quad \text{subject to} \quad \sum_{i=1}^{n} p_i x_i \le \text{Budget}_{\text{LKR}}, \quad 0 \le x_i \le u_i, \quad x_i \in \mathbb{Z}$$

---

## 3. Human-in-the-Loop Interrupt & Resume Sequence

```mermaid
sequenceDiagram
    autonumber
    actor Merchant as Shop Owner (Streamlit UI)
    participant Runner as agent/runner.py
    participant Graph as LangGraph StateGraph
    participant Tools as Analyzer / DB / SciPy MILP
    participant Gemini as Gemini Orchestrator (orchestrator.py)

    Merchant->>Runner: run_restock_pipeline(budget_lkr=30000, inv, sales)
    Runner->>Graph: app.invoke(initial_state, thread_id)
    Graph->>Tools: 1. analyze_stock -> validate_budget_bounds & calculate_inventory_deficits
    Graph->>Tools: 2. source_suppliers -> compare_suppliers_for_skus & SupplierRAG.query_terms
    Graph->>Tools: 3. optimize_budget -> optimize_purchasing_plan (scipy.optimize.milp)
    Graph->>Gemini: 4. reason_and_draft -> generate_tradeoff_rationale()
    Gemini-->>Graph: Strategic trade-off explanation
    Graph->>Tools: generate_purchase_order_document()
    Note over Graph: Pauses at interrupt_before=["human_approval_gate"]
    Graph-->>Runner: Checkpointed state at human_approval_gate
    Runner-->>Merchant: Render Draft PO, Rationale & Metrics in Tab 1

    alt Merchant Approves Order
        Merchant->>Runner: resume_pipeline_with_approval(approved=True)
        Runner->>Graph: app.update_state(is_approved=True, as_node="human_approval_gate")
        Runner->>Graph: app.invoke(None, thread_id)
        Graph->>Graph: route_after_approval -> export_order_node (status="APPROVED")
        Graph-->>Merchant: Unlock Markdown & JSON PO Downloads
    else Merchant Requests Re-plan (replanning_cycles < 3)
        Merchant->>Runner: resume_pipeline_with_approval(approved=False, rejection_reason)
        Runner->>Graph: app.update_state(is_approved=False, rejection_reason)
        Runner->>Graph: app.invoke(None, thread_id)
        Graph->>Graph: route_after_approval -> replan_node (sanitize_merchant_input, cycles += 1)
        Graph->>Tools: Loop back to optimize_budget -> reason_and_draft
        Note over Graph: Pauses again at human_approval_gate
        Graph-->>Merchant: Display updated Draft PO
    end
```
