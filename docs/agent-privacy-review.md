# StockWise AI — Security & Privacy Review Report

**Date:** 2026-11-26  
**Scope:** Read-only code and configuration audit of `c:/Users/basit/Desktop/team-triplek` (branch `rasindu`)  
**Overall Risk Rating:** **High** (for any multi-user, internet-facing, or non-localhost deployment; **Medium** for single-owner offline localhost use with `Strict Offline Private Mode` enabled)

---

## 1. Executive Summary

StockWise AI demonstrates strong deterministic financial safeguards (SciPy MILP budget enforcement, pre-approval HITL breakpoint, zero-LLM PO self-audit, CSV formula-injection neutralization, and an offline `PrivacyShield` proxy for cloud Gemini calls). However, the application was built as a single-user local MVP without authentication, authorization, transport encryption, data-retention controls, or full PII/alias coverage on free-text user prompts.

### Top 5 Security & Privacy Risks
1. **Unauthenticated Endpoints & Cross-Session State/Data Exposure (`SEC-01`, High):** None of the FastAPI endpoints ([src/ui/api.py](src/ui/api.py)) or Streamlit views ([src/ui/app.py](src/ui/app.py)) enforce authentication, authorization, or session ownership. Any caller reaching port `8000` or `8501` shares the single static API key in `src/.env`, can inspect `_LAST_ANALYZED_STATE["latest"]` across sessions, read all PO history, alter standing rules, overwrite supplier prices, and approve orders.
2. **Incomplete `PrivacyShield` Masking & Legacy Unproxied LLM Module (`SEC-02`, High):** `PrivacyShield` ([src/agent/privacy.py](src/agent/privacy.py)) misses formatted/spaced Sri Lankan phone numbers (`077-123-4567`, `+94 77 123 4567`), landlines, addresses, bank details, unanalyzed `inventory_records`/`sales_records` items, and partial product/supplier aliases (e.g., `"Anchor Milk"` instead of `"Anchor Full Cream Milk Powder 400g"`). Additionally, [src/model.py](src/model.py) still exposes an unproxied `generate_tradeoff_rationale()` and unsandboxed `ALL_AGENT_TOOLS` binding.
3. **Prompt Injection Bypass, Unchecked Tool File Paths, & Missing Browser CSP/SRI (`SEC-04`, High):** `sanitize_merchant_input()` ([src/agent/guardrails.py](src/agent/guardrails.py)) relies on a small 6-pattern regex blocklist; `/api/decision` still resumes the LangGraph thread even when `guardrail_warning` triggers ([src/ui/api.py:255-266](src/ui/api.py#L255-L266)); `tools.py:19-24` reads arbitrary CSV paths without allowlist validation; and `index.html:7-11` loads external CDN scripts without `integrity=` SRI hashes or CSP headers.
4. **Unencrypted Storage, No Retention/Deletion Controls, & Shared Local Secrets (`SEC-03`, `SEC-06`, Medium):** SQLite databases (`stockwise.db`, `stockwise_checkpoints.db`) and ChromaDB (`./chroma_db`) store store state, supplier terms, chat context, and order history unencrypted on disk with no TTL/purge mechanism, using a shared local credential (`src/.env:1` — `GOOGLE_API_KEY=AQ.A****PXXA`).
5. **Missing Rate/Spend Quotas, Audit Trail, & Governance Documentation (`SEC-05`, `SEC-07`, `SEC-08`, Medium):** API endpoints lack per-client rate limits, CSV upload size caps, persistent masked LLM/tool audit logs, and legal/compliance documentation (DPIA, privacy notice, retention schedule, Gemini zero-retention terms).

---

## 2. System & Data-Flow Map

### Stack Inventory
- **Agent Orchestration:** LangGraph `StateGraph` (`src/agent/graph.py:358-385`), persistent `SqliteSaver` checkpointer (`stockwise_checkpoints.db`, fallback `MemorySaver` in `src/agent/runner.py:25-43`), LangChain Core `@tool` definitions (`src/agent/tools.py:18-77`), Pydantic v2 state (`src/agent/state.py:65-104`).
- **LLM Providers & Embeddings:** Google Gemini (`gemini-3.5-flash-lite` default via `google-genai` in `src/agent/orchestrator.py:375-379` and `langchain.chat_models.init_chat_model` in `src/agent/orchestrator.py:111-115` and `src/model.py:19`); local ChromaDB `DefaultEmbeddingFunction` (`all-MiniLM-L6-v2` per `AI_USAGE_LOG.md:15` in `src/backend/rag.py:18`).
- **Tools / Plugins / MCP Servers:** 5 internal Python `@tool` wrappers in `src/agent/tools.py:18-77` (`ALL_AGENT_TOOLS`, bound only in unused legacy `src/model.py:20`). No external MCP servers or marketplace plugins are configured in repository code.
- **Databases & Stores:**
  - `stockwise.db` (`src/backend/db.py:22-135`): `suppliers`, `supplier_items`, `purchase_orders`, `merchant_rules`, `order_feedback_outcomes`.
  - `stockwise_checkpoints.db` (`src/agent/runner.py:16-43`): full serialized `RestockState` checkpoints per `thread_id`.
  - `./chroma_db` (`src/backend/rag.py:10-22`): `supplier_policies` embeddings & metadata.
  - In-memory caches: `_LAST_ANALYZED_STATE` (`src/ui/api.py:55`), Streamlit `st.session_state` (`src/ui/app.py:49-59`).
- **External Network Interfaces:** Google Gemini API over HTTPS (`google-genai` / `langchain-google-genai`, bypassed when `strict_offline_mode=True`); browser CDN fetches in `src/ui/static/index.html:7-11` (`cdn.tailwindcss.com`, `cdn.jsdelivr.net`, `unpkg.com`, `fonts.googleapis.com`).

### Data-Flow Diagram (Entry, Storage, Egress)

```text
[User Inputs & Uploads]
  ├─ CSVs (inventory_csv, sales_csv) ──► sanitize_csv_dataframe() ──► RestockState
  ├─ Free-text notes / WhatsApp / Chat ──► sanitize_merchant_input() ──► RestockState / whatsapp_parser
  └─ Budget & Standing Rules ──► validate_budget_bounds() / MerchantRuleRequest
        │
        ▼
[Local Stores (Unencrypted Disk & Process Memory)]
  ├─ stockwise.db (POs, supplier quotes/prices, standing rules, calibration outcomes)
  ├─ stockwise_checkpoints.db (full RestockState snapshots by thread_id)
  ├─ ./chroma_db (supplier policy text + vector embeddings)
  └─ _LAST_ANALYZED_STATE["latest"] / st.session_state
        │
        ├─── Strict Offline Mode OR Missing Key / Cooldown ───► Local Deterministic Engines ONLY (0 bytes outbound)
        │
        └─── Cloud AI Mode Enabled ──► PrivacyShield.mask_state_for_llm() + mask_text()
                                           │  (masks full product/supplier/SKU/IDs, budgets→%, basic 07*/email/NIC)
                                           ▼
                                    [Google Gemini API (HTTPS)] ──► raw reply ──► unmask_text() ──► UI / PO
                                    (Legacy src/model.py lacks PrivacyShield if invoked directly)
```

---

## 3. Security & Privacy Findings Table

| ID | Area | Severity | Status | Evidence (`file:line`) | Why It Matters | Concrete Recommended Fix |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| **SEC-01** | A | **High** | FAIL | [src/ui/api.py:55, 170-393](src/ui/api.py#L170-L393); [src/ui/app.py:64-245](src/ui/app.py#L64-L245) | Zero authentication/RBAC/session ownership. Anyone reaching port `8000`/`8501` can approve POs, delete rules, overwrite supplier prices, read PO history, and view `_LAST_ANALYZED_STATE["latest"]` across sessions. | Add token/session auth middleware + server-side user/tenant binding on `thread_id`, remove global `"latest"` cross-session fallback, and separate read vs. mutate/approve roles. |
| **SEC-02** | B | **High** | PARTIAL | [src/agent/privacy.py:25-137](src/agent/privacy.py#L25-L137); [src/agent/orchestrator.py:104-105, 340-346](src/agent/orchestrator.py#L340-L346); [src/model.py:24-57](src/model.py#L24-L57) | `scrub_pii` misses formatted phones (`077-123-4567`, `+94 77 ...`), landlines (`011-...`), addresses, and bank cards; `build_token_map` omits unanalyzed `inventory_records` and partial names (`"Anchor Milk"`); legacy `src/model.py` sends raw cash/names unmasked. | Tokenize significant aliases & `inventory_records`/`sales_records`, broaden PII regexes + optional NER pass, fail closed on masking errors, and remove or proxy `src/model.py`. |
| **SEC-03** | C | **Medium** | PARTIAL | [src/backend/db.py:25](src/backend/db.py#L25); [src/agent/runner.py:29](src/agent/runner.py#L29); [src/backend/rag.py:16](src/backend/rag.py#L16); `src/.env:1` (`GOOGLE_API_KEY=AQ.A****PXXA`); [README.md:433, 446](README.md#L433) | SQLite (`stockwise.db`, `stockwise_checkpoints.db`) and `./chroma_db` store operational/historical records plaintext at rest; shared static API key sits in local `src/.env`; FastAPI/Streamlit run over plaintext HTTP locally. | Require TLS termination before non-localhost exposure, enforce OS/SQLCipher disk encryption for DBs, and adopt secret manager/short-lived scoped credentials in production. |
| **SEC-04** | D | **High** | PARTIAL | [src/agent/guardrails.py:12-47](src/agent/guardrails.py#L12-L47); [src/agent/tools.py:19-58](src/agent/tools.py#L19-L58); [src/ui/api.py:255-266](src/ui/api.py#L255-L266); [src/ui/static/index.html:7-11](src/ui/static/index.html#L7-L11); [src/ui/app.py:175, 380](src/ui/app.py#L380) | Prompt injection regex blocklist is easily bypassed; `/api/decision` still resumes pipeline when `guardrail_warning` trips; `tools.py:23` lacks path allowlists; `index.html` CDN `<script>` tags lack SRI hashes/CSP; Streamlit `st.markdown` renders unescaped Markdown URLs. | Block/abort flagged `/api/decision` requests before resuming graph; confine `tools.py` file paths to an allowlisted directory + validate budget inside `solve_budget_allocation_tool`; add SRI + CSP headers and sanitize outbound Markdown links/images in `app.py`. |
| **SEC-05** | E | **Medium** | PARTIAL | [src/ui/api.py:170-243, 361-374](src/ui/api.py#L170-L243); [src/agent/orchestrator.py:135, 383](src/agent/orchestrator.py#L383) | Unbounded `UploadFile.read()` into memory, no request rate limiting or per-user Gemini token/spend cap, and no OS/container sandboxing around tools or Python runtime. | Enforce upload size limits (e.g., 2 MB max CSV), add per-client rate limiting & daily Gemini spend caps, and run backend containers non-root with restricted egress. |
| **SEC-06** | F | **Medium** | FAIL | [src/backend/rag.py:24-64](src/backend/rag.py#L24-L64); [src/backend/db.py:90-135](src/backend/db.py#L90-L135); [src/agent/runner.py:25-43](src/agent/runner.py#L25-L43) | `SupplierRAG.query_terms` applies no tenant/ACL `where` filter and records no document sanitization or provenance (`hash`, `ingested_at`); no retention TTL or purge mechanism exists for POs, outcomes, checkpoints, or ChromaDB chunks. | Add `tenant_id` metadata filters inside `collection.query`, sanitize/hash documents at ingestion, and add retention TTLs + deletion endpoints for checkpoints, PO history, and RAG docs. |
| **SEC-07** | G | **Medium** | PARTIAL | [src/agent/graph.py:268-274](src/agent/graph.py#L268-L274); [src/agent/runner.py:31-36](src/agent/runner.py#L31-L36); [tests/test_guardrails.py:72-105](tests/test_guardrails.py#L72-L105) | No dedicated masked audit log recording LLM/tool invocations, callers, latencies, or anomalies; `logs` can hold raw exception messages (`graph.py:273`); security tests do not cover formatted phones, alias bypasses, cross-thread leaks, or Markdown exfiltration. | Emit structured JSON audit logs (with scrubbed args/replies) for every LLM/tool call and expand security evals for PII format variants, aliases, and injection bypasses. |
| **SEC-08** | H | **Medium** | FAIL | [README.md](README.md); [docs/architecture.md](docs/architecture.md); [AI_USAGE_LOG.md](AI_USAGE_LOG.md) | No privacy policy, DPIA, retention policy, or documented Gemini data-processing / zero-retention guarantee exists in repo documentation. | Prepare a lightweight privacy notice + data-retention schedule, document API provider DPA/zero-retention settings, and obtain legal review for Sri Lanka PDPA (No. 9 of 2022) and GDPR applicability. |

---

## 4. Checklist Results by Area (A to H)

### A. Identity and Access
- **Scoped, short-lived credentials per agent/service:** **FAIL** — Uses a single long-lived static `GOOGLE_API_KEY` loaded from `.env` ([src/agent/orchestrator.py:45-49](src/agent/orchestrator.py#L45-L49), `src/.env:1` `GOOGLE_API_KEY=AQ.A****PXXA`).
- **Acts with requesting user's permissions vs. shared admin/service key:** **FAIL** — Every caller triggers the same local SQLite/ChromaDB files and shared Gemini key without user identity ([src/ui/api.py:170-393](src/ui/api.py#L170-L393)).
- **Authorization enforced in backend code rather than prompts:** **FAIL** — Neither RBAC/ABAC nor endpoint authentication exists in FastAPI (`src/ui/api.py`) or Streamlit (`src/ui/app.py`).
- **Read, write, delete, and send permissions separated:** **FAIL** — All read (`GET /api/orders`, `GET /api/rules`) and write/delete (`POST/DELETE /api/rules`, `POST /api/suppliers/apply`, `POST /api/decision`) endpoints are equally unauthenticated.
- **Secrets hardcoded, committed, tracked `.env`, or visible to model:** **PASS (Partial operational hygiene)** — `.gitignore:11-13` excludes `.env` and `src/.env`; `git log --all --oneline -- "*.env*"` and secret pattern scans across tracked files & history found **0 committed secrets**. `src/.env` exists locally (untracked) containing `GOOGLE_API_KEY=AQ.A****PXXA` (53 chars) and is never placed into LLM prompts or logs. **UNVERIFIED:** Whether previous forks/clones outside current local git history ever held secrets.

### B. PII and Data Minimization
- **Personal data reaching LLM or tools:** **PARTIAL** — Core inventory/sales datasets contain store SKUs/units/prices (`data/sample_inventory.csv:1-13`, `data/sample_sales.csv:1-15`), not end-customer PII; however free-text merchant chat messages, chat history (`history[-6:]`), rejection notes (`feedback`), and unanalyzed SKU/supplier aliases can carry shop-owner/supplier contact details (names, phones, emails, Sri Lankan NICs, bank/address notes) ([src/agent/orchestrator.py:105, 340-346](src/agent/orchestrator.py#L340-L346)).
- **PII detection/masking/tokenization & fail-closed behavior:** **PARTIAL** — `PrivacyShield.mask_state_for_llm` & `mask_text` ([src/agent/privacy.py:25-333](src/agent/privacy.py#L25-L333)) tokenize exact full `product_name`, `sku_id`, `supplier_name`, `supplier_id`, strip exact rupee prices/budgets (`%` utilization only), and redact emails, 9+V/X & 12-digit NICs, and unformatted `07XXXXXXXX`/`+947XXXXXXXX` numbers. **Gaps:** misses spaced/hyphenated phones (`077-123-4567`, `+94 77 ...`), landlines (`011-...`), addresses, bank details, partial product/supplier aliases (`"Anchor Milk"`), `inventory_records` items absent from `_STATE_COLLECTION_KEYS`; does **not** fail closed if `mask_text` or `mask_state_for_llm` isn't invoked (e.g., legacy `src/model.py:37-57`).
- **Logs, traces, error messages, and caches free of raw PII:** **PARTIAL** — Standard runtime prints no prompt payloads to stdout (`masked_prompt_preview` is returned to the local UI for user inspection in `orchestrator.py:391`), and `PrivacyShield` strips rupee figures from cloud payloads; however `RestockState` stored in `stockwise_checkpoints.db` (`runner.py:29-43`) and `_LAST_ANALYZED_STATE` (`api.py:55`) keep raw commercial/feedback strings, and `export_order_node` (`graph.py:272-274`) appends raw exception text `exc` to `logs`. **UNVERIFIED:** External LangSmith tracing if `LANGCHAIN_TRACING_V2` env vars were ever set externally (`langsmith` is in `.venv` via LangChain dependencies, though no LangSmith config exists in repo code).
- **Retention limits and deletion jobs for prompts, logs, memory, vector stores:** **FAIL** — Zero TTLs or purge jobs for `purchase_orders`, `order_feedback_outcomes`, `stockwise_checkpoints.db`, or `./chroma_db`; only `merchant_rules` supports deletion ([src/ui/api.py:351-358](src/ui/api.py#L351-L358)).

### C. Encryption
- **Encryption at rest (DBs, files, vector stores):** **FAIL (Application layer) / UNVERIFIED (OS layer)** — SQLite DBs (`src/backend/db.py:25`, `src/agent/runner.py:29`) and ChromaDB (`src/backend/rag.py:16`) use standard unencrypted local files. Host OS BitLocker / filesystem encryption cannot be verified from repo code.
- **TLS on all connections:** **PARTIAL** — Outbound Gemini API SDK calls and CDN script tags (`src/ui/static/index.html:7-11`) use `https://`, and zero `verify=False` or disabled certificate checks exist in `src/`. However, local server launch commands (`uvicorn src.ui.api:app --port 8000`, Streamlit `http://localhost:8501` in `README.md:433,446`) run plaintext HTTP with no TLS configuration or reverse-proxy hardening in the repo.
- **Key management (hardcoded keys, rotation, KMS/Vault):** **PARTIAL** — No hardcoded keys in source code; reads `API_KEY` / `GEMINI_API_KEY` / `GOOGLE_API_KEY` from env (`src/agent/orchestrator.py:45-49`), with a single static key in local `src/.env:1` (`GOOGLE_API_KEY=AQ.A****PXXA`) and no KMS/Vault or key-rotation integration.

### D. Prompt Injection and Exfiltration
- **Untrusted content ingestion points:** CSV uploads ([src/ui/api.py:197-213](src/ui/api.py#L197-L213), [src/ui/app.py:94-103](src/ui/app.py#L94-L103)), chat messages/history ([src/ui/api.py:293-326](src/ui/api.py#L293-L326)), PO rejection notes (`rejection_reason`, [src/ui/api.py:255-266](src/ui/api.py#L255-L266)), WhatsApp supplier pastes ([src/backend/whatsapp_parser.py:112-123](src/backend/whatsapp_parser.py#L112-L123)), and ChromaDB documents (`src/backend/rag.py:24-64`).
- **Instruction/data separation:** **PARTIAL** — Chat (`orchestrator.py:349-372`) embeds masked JSON state slices alongside a plain text template inside `contents=context_prompt` using string interpolation rather than strict role separation + structured delimiters; `generate_tradeoff_rationale` (`orchestrator.py:116-131`) separates `SystemMessage` and `HumanMessage` and avoids putting raw `recommendation` prose into `PrivacyShield.mask_state_for_llm`. `sanitize_merchant_input` (`guardrails.py:33-47`) is a small regex blocklist (`SUSPICIOUS_PATTERNS`) + `[<>{}$]` filter, bypassable by rewording.
- **Lethal Trifecta check (`Private Data` + `Untrusted Content` + `Outbound Channel`):** **PARTIAL (Flagged Prominently)** — `chat_with_stockwise_agent` (`src/agent/orchestrator.py:293-392`) and `generate_tradeoff_rationale` (`104-137`) access store commercial/order data (though redacted/tokenized by `PrivacyShield` before leaving the host), ingest untrusted user/feedback text, and make outbound HTTPS requests to Google Gemini API whose replies flow back to the UI (`st.markdown` / `formatChatMarkdown`) and Blob PO export (`downloadPO`). When `strict_offline_mode=True`, the outbound channel is disabled (`0` network calls). Legacy `src/model.py:13-57` (not wired into active UI/graph) combines full unmasked data, bound file-reading tools, and outbound Gemini calls if invoked directly.
- **Tool arguments validated against schemas:** **PARTIAL** — FastAPI endpoints use Pydantic v2 models (`DecisionRequest`, `MerchantRuleRequest`, `SupplierApplyRequest` in `src/ui/api.py:67-137`). However, LangChain tools in `src/agent/tools.py:19-68` accept raw strings (`inventory_csv_path: str`, `budget_lkr: float`) without path allowlists or `validate_budget_bounds()` inside `solve_budget_allocation_tool`.
- **Outbound network allowlist:** **FAIL (Application layer)** — No HTTP egress proxy or Python-level destination allowlist; `index.html:7-11` pulls JS/CSS from 4 external CDN origins without SRI hashes or CSP.
- **Unsafe rendering of model/tool outputs:** **PARTIAL** — Tailwind UI ([src/ui/static/app.js:625-672](src/ui/static/app.js#L625-L672)) HTML-escapes `&`, `<`, `>`, `"` across tables (`escapedUserText`) and chat (`formatChatMarkdown`), and neutralizes uploaded CSV formulas (`=`, `+`, `-`, `@`, `\t`, `\r` in `src/agent/guardrails.py:50-57`). **Gaps:** Streamlit (`src/ui/app.py:175, 380`) passes `rationale` and LLM `reply_text` straight to `st.info(...)` and `st.markdown(...)`, which can render attacker-controlled Markdown links/images (`![](https://...)`) if present in model replies; `downloadPO` exports unescaped `po.markdown_report` (`app.js:613`, though user-triggered download).

### E. Tools and Actions
- **Human approval showing exact impact for state-changing actions:** **PASS** — Stock PO execution pauses at `human_approval_gate` (`src/agent/graph.py:368-383`) before `export_order`; WhatsApp price updates require preview (`POST /api/suppliers/parse`) then explicit confirmation (`POST /api/suppliers/apply`, `src/ui/api.py:361-385`); WhatsApp promos/orders are copy-to-clipboard rather than auto-sent. *(Note: `POST /api/rules` and `DELETE /api/rules/{sku_id}` mutate DB directly upon button submit without an intermediate gate.)*
- **Sandboxed tools (containers, restricted filesystem/network):** **FAIL** — Runs directly in the host OS Python process with full user filesystem and network access; `analyze_stock_and_deficits_tool` (`src/agent/tools.py:19-25`) calls `pd.read_csv(inventory_csv_path)` on arbitrary paths.
- **Rate limits, spend caps, kill switch:** **PARTIAL** — Order budget bounded at `1,000–1,000,000 LKR` (`guardrails.py:9-30`); replan loops capped at `max_replanning_cycles = 3` (`state.py:95`); `strict_offline_mode` acts as a manual cloud kill switch; 8s Gemini call timeout + 30s/300s error cooldown (`orchestrator.py:135-140, 384-394`). **Missing:** HTTP rate limiting, CSV upload size caps, and daily/monthly Gemini token/cost quotas.
- **Third-party tools/MCP servers pinned, reviewed, least-privileged:** **PARTIAL** — No external MCP servers/plugins are used (`ALL_AGENT_TOOLS` is all internal code). However, Python dependencies in `pyproject.toml:13-28` and `requirements.txt:1-14` use `>=` lower bounds (though `uv.lock` pins exact resolved versions—except `langgraph-checkpoint-sqlite` pending lock sync online), and `index.html:7-9` loads unpinned `@latest` CDN scripts (`unpkg.com/lucide@latest`, `cdn.tailwindcss.com`, `cdn.jsdelivr.net/npm/chart.js`).

### F. RAG and Memory
- **Access controls inside vector query (`where` filters / per-tenant index):** **FAIL** — `SupplierRAG.query_terms` (`src/backend/rag.py:49-52`) queries a single shared collection (`supplier_policies`) with no tenant/user metadata `where` filter.
- **Per-user memory isolation and view/delete controls:** **PARTIAL** — LangGraph checkpoints isolate by `thread_id` (`runner.py:80`), **but** FastAPI lacks auth validating caller ownership of `thread_id`, defaults to `"web_dashboard_session"`, falls back across sessions via `_LAST_ANALYZED_STATE["latest"]` (`api.py:298, 365, 391`), and provides no UI/API to inspect or delete checkpoints, order outcomes, or vector chunks.
- **Deletion propagates to embeddings, caches, backups:** **FAIL** — Deleting standing rules deletes only the SQLite `merchant_rules` row; no cascading cleanup exists for `_LAST_ANALYZED_STATE`, `stockwise_checkpoints.db`, `purchase_orders`, `order_feedback_outcomes`, or `./chroma_db`.
- **Secrets/sensitive data prevented from memory writes:** **FAIL** — Checkpointer (`runner.py:91`) serializes the entire `RestockState` (including raw `inventory_records`, `sales_records`, `rejection_reason`, `final_purchase_order`) directly to `stockwise_checkpoints.db` without PII scrubbing.
- **Documents sanitized at ingestion with provenance:** **FAIL** — `SupplierRAG.index_supplier_documents` (`src/backend/rag.py:24-40`) stores only `{"supplier_id": ...}` metadata, with no content sanitization, source URI/author provenance, ingestion timestamp, or content hash.

### G. Logging, Monitoring, Testing
- **Masked audit trail of model calls & tool calls + access-controlled logs:** **FAIL** — No structured audit log records Gemini prompt hashes, token counts, latencies, callers, or tool invocations; local UI returns transient `masked_prompt_preview` per chat response only, and `RestockState.logs` appends raw `exc` strings (`graph.py:273`).
- **Tests/evals for PII leakage, prompt injection, cross-user isolation:** **PARTIAL** — [tests/test_guardrails.py](tests/test_guardrails.py) and [evals/scenarios.py](evals/scenarios.py) verify basic PII regex redaction (`0771234567`, email, NIC), full-name masking, CSV formula neutralization, strict offline 0-cloud guarantees, and `"Ignore previous instructions..."` / `"Bypass budget..."` rejection. **Missing:** adversarial injection bypass suites, formatted phone/alias leakage tests, Markdown exfiltration checks, and multi-tenant authorization isolation tests.
- **Anomaly detection / alerting on unusual tool use or data volume:** **FAIL** — No anomaly detection or alerting exists beyond deterministic PO self-audit checks for budget/concentration/expiry ([src/agent/po_audit.py](src/agent/po_audit.py)).

### H. Governance and Compliance
- **DPIA, data-flow docs, privacy policy, LLM DPA (zero retention / no training):** **FAIL / UNVERIFIED** — Architecture diagrams and workflow docs ([docs/architecture.md](docs/architecture.md), [README.md](README.md), [AI_USAGE_LOG.md](AI_USAGE_LOG.md)) describe system components (with `docs/architecture.md` slightly pre-dating SQLite `SqliteSaver` & `PrivacyShield` updates), **but** contain no DPIA, privacy notice, retention schedule, or documented Google Gemini API data-processing / zero-retention terms.
- **Regulatory items to confirm with legal counsel (not legal conclusions):**
  - **Sri Lanka Personal Data Protection Act (PDPA, No. 9 of 2022):** Confirm with legal counsel whether shop owner, employee, or supplier contact records (names, NICs, phone numbers, emails ingested via chat, WhatsApp messages, or CSVs) qualify as personal data requiring lawful basis, transparency notices, retention limits, data-subject deletion/access workflows, and cross-border transfer safeguards before sending text to external cloud APIs (even when redacted/tokenized).
  - **EU GDPR:** Confirm with legal counsel whether any EU/EEA data subjects' personal data is ever processed; if so, cross-border transfer mechanisms, DPAs, retention limits, and erasure/access rights would need formal review.

---

## 5. Prioritized Remediation Plan

### Quick Wins (< 1 Day)
1. Remove or disable legacy unproxied `src/model.py` (or route it through `PrivacyShield`) and enforce `tools.py` path allowlisting + `validate_budget_bounds` inside `solve_budget_allocation_tool`.
2. Abort `POST /api/decision` (`HTTP 400`) when `sanitize_merchant_input` fails (`src/ui/api.py:255-266`) instead of resuming the graph with `"Invalid feedback"`.
3. Add CSV file-size limits (e.g., 2 MB) on `/api/analyze` (`src/ui/api.py:198, 209`), add a `Strict-Transport-Security` / `Content-Security-Policy` header middleware, and pin exact versions + `integrity=` SRI hashes (or bundle locally) for CDN assets in `src/ui/static/index.html:7-11`.
4. Expand `PrivacyShield.scrub_pii` (`src/agent/privacy.py:25-32`) for spaced/hyphenated phones, `+94`, landlines, and card patterns, scan `inventory_records`/`sales_records` + product/supplier word aliases in `build_token_map`, and neutralize external Markdown image links (`![...](...)`) before `st.markdown` in `src/ui/app.py`.

### Medium Changes (< 1 Week)
1. Implement API authentication (HMAC/JWT session tokens or API bearer auth + Streamlit auth gate) and bind `thread_id`, `/api/orders`, `/api/rules`, `/api/suppliers/*`, and `/api/chat` strictly to authenticated user/shop IDs, removing the global `_LAST_ANALYZED_STATE["latest"]` fallback.
2. Add per-IP / per-session rate limiting (`slowapi` or FastAPI middleware) and daily Gemini request/token spend budgets.
3. Implement structured, PII-scrubbed audit logging for all LLM calls, tool invocations, PO approvals, and supplier price changes.
4. Add SQLite/ChromaDB data-retention TTLs and a `DELETE /api/sessions/{thread_id}` / data-purge endpoint covering checkpoints, PO history, outcomes, and RAG chunks.

### Larger Changes (> 1 Week)
1. Enforce encryption at rest (SQLCipher or KMS-backed encrypted volume) + TLS termination reverse proxy for production deployment, with scoped secret injection rather than static `.env` files.
2. Re-architect multi-tenant RAG (`tenant_id` ACL `where=` filtering inside ChromaDB `query`, ingestion sanitization, and provenance hashing) and build an automated red-team adversarial evaluation suite for prompt injection, PII aliases, and cross-tenant isolation.
3. Complete formal governance package (Privacy Notice, DPIA, retention policy, and verified Google Cloud/Gemini enterprise zero-retention DPA).

---

## 6. Could Not Be Verified From Code Alone

1. **Google Gemini API account tier & training/retention settings:** Whether `GOOGLE_API_KEY=AQ.A****PXXA` is on a paid/enterprise billing tier with zero data retention / no model training enabled vs. free consumer tier cannot be determined from repository files.
2. **Host & OS controls:** Whether BitLocker/disk encryption, host firewall rules (`localhost`-only binding vs. LAN exposure), and file ACLs protect `stockwise.db`, `stockwise_checkpoints.db`, `./chroma_db`, and `src/.env` on the host machine.
3. **External environment variables / tracing:** Whether `LANGCHAIN_TRACING_V2` / `LANGSMITH_API_KEY` or reverse-proxy TLS configs are configured in external runtime shells/environments.
4. **Prior git history outside local repo / production database contents:** Whether secrets or real customer PII ever existed in external forks, screenshots, or local untracked `stockwise.db` / `output/` / PDF artifacts (`IH26_TripleK_*.pdf`).
