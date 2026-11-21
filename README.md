# StockWise AI — Autonomous Inventory Restocking Agent for Small Businesses

> **InnoHack '26 — Milestone 2 System Delivery**  
> **Team TripleK:** Basith Halid (Agent Lead), Rasindu Jayasundara (Data & Forecasting), Yenul Sakalasooriya (Backend & Tools), Nafeez Ahamed (Frontend UI)

---

## 📌 Overview
**StockWise AI** is an autonomous replenishment agent engineered for small and informal retail/grocery merchants. In volatile emerging markets, shop owners face razor-thin margins, cashflow limits, and supplier shortages. 

StockWise AI bridges the gap between raw store data and optimal procurement by:
1. **Forecasting 7-day replenishment deficits** using rolling sales velocity and Pareto ABC prioritization.
2. **Hybrid wholesale sourcing** across structured multi-vendor databases (SQLite) and unstructured supplier policy flyers (ChromaDB RAG).
3. **Solving a bounded knapsack problem (SciPy MILP)** that guarantees **0% budget overrun**.
4. **Synthesizing supplier trade-offs (Google Gemini 1.5 Flash)** and enforcing a **Human-in-the-Loop (HITL) approval gate** before committing any purchase orders.

---

## 🏗️ Architecture & Agent Workflow

### 1. System Architecture
![StockWise System Architecture](docs/images/stockwise_system_architecture.jpg)

### 2. Decision & Execution Workflow
![StockWise Agent Workflow](docs/images/stockwise_agent_workflow.jpg)

---

## ⚙️ Tech Stack & Key Components

| Subsystem | Technology | Responsibility |
|---|---|---|
| **Orchestration** | `LangGraph` (`StateGraph`) | Stateful agent execution, conditional fallback loops, and `interrupt_before` approval gates. |
| **Reasoning Engine** | `Google Gemini 1.5 Flash` | Trade-off synthesis, explanation of supplier stockouts, and order rationale. |
| **Validation** | `Pydantic v2` | Strict typing and serialization for `RestockState`, quotes, and purchase order models. |
| **Vector Database (RAG)** | `ChromaDB` | Semantic retrieval of supplier PDF policies, delivery days, and minimum order quantities. |
| **Catalog Storage** | `SQLite3` (`stockwise.db`) | Relational storage for multi-vendor pricing matrices and historical purchase orders. |
| **Mathematical Solver** | `SciPy` (`scipy.optimize.milp`) | Integer Linear Programming solving the bounded knapsack problem (0% budget overrun). |
| **Analytics Engine** | `Pandas` & `NumPy` | Rolling 14-day sales velocity, cumulative revenue ABC classification, and deficit math. |
| **Frontend UI** | `Streamlit` | Interactive dashboard for CSV upload, budget control, real-time metrics, and PO approval. |

---

## 🚀 Quickstart & Setup

### 1. Prerequisites
- Python 3.11+
- [`uv`](https://github.com/astral-sh/uv) (fast Python package installer)

### 2. Environment Setup
Clone the repository and install all dependencies:
```bash
git clone https://github.com/heshanthenura/team-triplek.git
cd team-triplek

# Sync dependencies and dev tools
uv sync --extra dev
```

### 3. Configure API Credentials
Create a `.env` file in the project root:
```env
GEMINI_API_KEY=your_google_gemini_api_key_here
```
*(Note: If no API key is provided, the system automatically falls back to deterministic rule-based rationales.)*

---

## 🧪 Running the Automated Test Suite

Run the full automated test suite verifying velocity calculations, zero-overrun knapsack guarantees, guardrail defenses, and pipeline interrupts:

```bash
uv run pytest -v
```

**Expected Result:**
```text
tests/test_analyzer.py::test_inventory_deficit_detection PASSED          [ 14%]
tests/test_guardrails.py::test_budget_bounds_valid PASSED                [ 28%]
tests/test_guardrails.py::test_budget_bounds_too_low PASSED              [ 42%]
tests/test_guardrails.py::test_budget_bounds_too_high PASSED             [ 57%]
tests/test_guardrails.py::test_prompt_injection_sanitization PASSED      [ 71%]
tests/test_optimizer.py::test_zero_budget_overrun_guarantee PASSED       [ 85%]
tests/test_pipeline.py::test_pipeline_interrupt_and_resume PASSED        [100%]

============================== 7 passed in 3.79s ==============================
```

---

## 🖥️ Launching the Web Application

Launch the interactive Streamlit dashboard:
```bash
uv run streamlit run src/ui/app.py
```
Open your browser at `http://localhost:8501`.

### Demo Steps:
1. Set **Available Budget** (e.g., `LKR 30,000.00`).
2. Leave **"Use bundled sample retail data"** checked.
3. Click **"🚀 Run Autonomous Restock Analysis"**.
4. Inspect the **7-Day Projected Inventory Deficits** and the **Gemini Trade-off Rationale**.
5. Click **"✅ Approve Purchase Order"** to finalize the order and download JSON/Markdown reports.

---

## 👥 Team & Roles (TripleK)
- **Basith Halid** — AI Agent Developer & LangGraph Orchestrator
- **Rasindu Jayasundara** — Data Engineering, Sales Velocity & Demand Forecasting
- **Yenul Sakalasooriya** — Backend Architecture, SQLite Catalogs & SciPy Optimization
- **Nafeez Ahamed** — Frontend UI & Human-in-the-Loop Interaction
