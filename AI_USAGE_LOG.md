# AI Usage Log — InnoHack '26

**Team Name:** TripleK  
**Category:** Local Economy Agents for Small Business & Livelihoods  
**Project:** StockWise AI — Autonomous Inventory Management & Procurement Agent  

---

## 1. AI Tools & Models Used

| Tool / Platform | Model Version | Used by | Primary Purpose |
| :--- | :--- | :--- | :--- |
| **Antigravity AI Assistant** | Gemini 3.8 Flash / Claude 3.5 Sonnet | Team TripleK | Architecture planning, code structure, technical diagrams, debugging, and test generation |
| **Google GenAI / LangChain** | Gemini 1.5 Flash (`gemini-1.5-flash`) | Application Runtime | Core LLM reasoning engine for StockWise Orchestrator, trade-off explanation, and Copilot Q&A |
| **ChromaDB / Sentence Transformers** | `all-MiniLM-L6-v2` | Application Runtime | Local vector embedding and semantic retrieval of supplier PDF policies and delivery rules |

---

## 2. Activity & Prompt Log

| Timestamp | Phase / Task | Tool & Model | Activity & What Was Generated | Output Kept? | Human Reviewer |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **2026-11-21 21:20** | **Phase 1: Problem Definition** | Antigravity (Gemini) | Analyzed Sri Lankan informal SME constraints, formulated problem statement, and established 0% budget overrun KPI. | Yes (Proposal) | Basith Halid |
| **2026-11-21 21:45** | **Phase 2: Agent Design** | Antigravity (Gemini) | Designed LangGraph `StateGraph`, Pydantic `RestockState`, and multi-layer agent orchestration hierarchy. | Yes | Basith Halid |
| **2026-11-21 22:15** | **Phase 3: Environment Setup** | Antigravity (Gemini) | Resolved Python 3.13 / `uv` dependencies, generated `pyproject.toml` configurations, and fixed Hatchling build targets. | Yes | All Team |
| **2026-11-21 22:25** | **Phase 4: Tool Engineering** | Antigravity (Gemini) | Built 5 deterministic tools: Pandas sales velocity/ABC analyzer, SQLite catalog schema, ChromaDB RAG, SciPy Knapsack MILP solver, and PO exporter. | Yes | Rasindu J. & Yenul S. |
| **2026-11-21 22:45** | **Phase 5: Agent Development** | Antigravity (Gemini) | Engineered Gemini system prompts, bound deterministic tools to LLM, and added regex injection and budget guardrails. | Yes | Basith Halid |
| **2026-11-21 23:25** | **Phase 6: LangGraph Pipeline** | Antigravity (Gemini) | Implemented StateGraph workflow nodes, conditional replenishment loops, and `interrupt_before` approval breakpoint. | Yes | Basith Halid & Yenul S. |
| **2026-11-22 00:18** | **System Visualization** | Antigravity (Pillow/Python) | Programmatically generated clean, high-resolution (2600x1750) technical architecture and sequence workflow diagrams (`stockwise_system_architecture.jpg`, `stockwise_agent_workflow.jpg`). | Yes | All Team |
| **2026-11-22 00:48** | **Debugging & Path Bootstrapping** | Antigravity (Gemini) | Diagnosed and fixed module import paths in `src/agent/graph.py` and implemented fallback rationale handler in `orchestrator.py`. | Yes | Basith Halid |
| **2026-11-22 01:00** | **Phase 7: Frontend UI** | Antigravity (Gemini) | Developed Streamlit web application (`src/ui/app.py`) with CSV upload, budget sliders, deficit tables, and PO approval. | Yes | Nafeez Ahamed |
| **2026-11-22 01:10** | **Phase 8: Test Suite & Defect Fixes** | Antigravity (Gemini) | Created Pytest test suite (`test_analyzer.py`, `test_guardrails.py`, `test_optimizer.py`, `test_pipeline.py`). Resolved `sale_date` KeyError, NumPy msgpack serialization, and Pydantic defaults. Achieved 7/7 passing tests. | Yes | All Team |
| **2026-11-22 01:24** | **Copilot Chatbot Integration** | Antigravity (Gemini) | Integrated interactive conversational assistant tab into Streamlit for natural-language merchant Q&A. | Yes | Nafeez A. & Basith H. |

---

## 3. Human Review & Verification Statement

All AI-assisted outputs, architectures, and generated code were rigorously reviewed, executed, and validated by Team TripleK members:
1. **Mathematical Isolation:** Critical financial arithmetic (knapsack budget constraints and revenue velocity) was strictly delegated to deterministic Python libraries (`scipy.optimize.milp` and `pandas`) to prevent LLM hallucinations.
2. **Security & Guardrail Auditing:** Prompt injection defenses and single-order budget bounds (`LKR 1,000` to `LKR 1,000,000`) were manually audited and verified with automated test suites.
3. **Execution Verification:** The entire codebase was verified with `uv run pytest -v` (100% test pass rate) and validated via live execution of the Streamlit dashboard prior to submission.

**Signed:**  
- **Basith Halid** (Agent Lead)  
- **Rasindu Jayasundara** (Data & Forecasting Lead)  
- **Yenul Sakalasooriya** (Backend & Storage Lead)  
- **Nafeez Ahamed** (Frontend & UI Lead)  
