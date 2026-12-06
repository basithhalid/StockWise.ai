"""
src/ui/api.py
FastAPI Backend & Modern SaaS Web Server for StockWise AI.
Serves the Tailwind CSS + Chart.js Single-Page Dashboard at '/' and exposes REST endpoints
for the 7-node LangGraph StateGraph pipeline, HITL approval gate, and guardrail inspection.
"""

import io
import json
import os
import queue
import sys
import threading
from pathlib import Path
from typing import Optional, List, Dict, Any
import pandas as pd
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Body, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator, model_validator

# Ensure project root and src are on sys.path
UI_DIR = Path(__file__).resolve().parent
SRC_DIR = UI_DIR.parent
ROOT_DIR = SRC_DIR.parent
STATIC_DIR = UI_DIR / "static"

for p in [str(SRC_DIR), str(ROOT_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from src.agent.runner import run_restock_pipeline, resume_pipeline_with_approval, get_shared_pipeline
from src.agent.guardrails import validate_budget_bounds, sanitize_merchant_input, sanitize_csv_dataframe
from src.agent.orchestrator import chat_with_stockwise_agent, check_model_health
from src.agent.telemetry import execution_scope, new_execution_id, utc_now_iso
from src.backend.db import (
    init_db,
    ensure_suppliers_seeded,
    seed_suppliers_from_data,
    INVENTORY_EXPORT_COLUMNS,
    SALES_EXPORT_COLUMNS,
    serialize_csv_records,
    prepare_inventory_rows,
    prepare_sales_rows,
    sync_inventory_and_sales_from_records,
    ensure_inventory_seeded,
    sync_inventory_from_records,
    get_inventory_source,
    list_inventory_items,
    ensure_sales_seeded,
    sync_sales_from_records,
    get_sales_source,
    list_sales_records,
    list_purchase_orders,
    receive_purchase_order,
    OrderConflictError,
    upsert_merchant_rule,
    list_merchant_rules,
    delete_merchant_rule,
    get_copilot_session,
    upsert_copilot_session,
    record_daily_sale,
)
from src.backend.whatsapp_parser import parse_whatsapp_supplier_update, apply_supplier_updates
from src.backend.po_generator import generate_expiry_promo_whatsapp
from src.backend.rag import SupplierRAG

app = FastAPI(
    title="StockWise AI — Autonomous Retail & Procurement Agent API",
    version="1.0.0",
    description="LangGraph 7-Node StateGraph API with SciPy MILP Optimization, ChromaDB RAG, and Human-in-the-Loop Approval Gate."
)

# Mount static directory
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Latest analyzed state cache so /api/chat responds instantaneously
_LAST_ANALYZED_STATE: dict = {}

def _build_csv_streaming_response(
    rows: List[Dict[str, Any]],
    columns: List[str],
    filename: str,
    empty_detail: str,
) -> StreamingResponse:
    """Serializes live SQLite rows into a sanitized attachment CSV StreamingResponse."""
    if not rows:
        raise HTTPException(status_code=404, detail=empty_detail)
    csv_text = serialize_csv_records(rows, columns)
    return StreamingResponse(
        iter([csv_text]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def _ensure_seeded():
    """Seeds SQLite from sample_suppliers.json only when supplier_items is empty."""
    suppliers_json = ROOT_DIR / "data" / "sample_suppliers.json"
    if suppliers_json.exists():
        ensure_suppliers_seeded(str(suppliers_json))
    else:
        init_db()


class DecisionRequest(BaseModel):
    thread_id: str = "web_dashboard_session"
    approved: bool
    rejection_reason: Optional[str] = None
    save_as_rule: bool = False


class MerchantRuleRequest(BaseModel):
    sku_id: str = Field(..., min_length=1)
    max_order_qty: Optional[int] = Field(default=None, gt=0)
    blocked_sku: bool = False
    preferred_supplier_id: Optional[str] = None
    blocked_supplier_id: Optional[str] = None
    notes: Optional[str] = None
    enabled: bool = True

    @field_validator("max_order_qty", mode="before")
    @classmethod
    def reject_bool_max_order_qty(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("max_order_qty must be an integer, not a boolean.")
        return value

    @field_validator("sku_id")
    @classmethod
    def validate_sku_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("sku_id must not be empty.")
        return cleaned

    @field_validator("preferred_supplier_id", "blocked_supplier_id", "notes")
    @classmethod
    def strip_optional_text(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @model_validator(mode="after")
    def validate_supplier_conflict(self) -> "MerchantRuleRequest":
        if (
            self.preferred_supplier_id
            and self.blocked_supplier_id
            and self.preferred_supplier_id == self.blocked_supplier_id
        ):
            raise ValueError("preferred_supplier_id and blocked_supplier_id cannot be the same supplier.")
        return self


class ChatRequest(BaseModel):
    thread_id: str = "web_dashboard_session"
    message: str
    history: Optional[list] = None
    strict_offline_mode: bool = False


class SupplierParseRequest(BaseModel):
    raw_text: str


class SupplierUpdateItem(BaseModel):
    supplier_id: str = Field(..., min_length=1)
    sku_id: str = Field(..., min_length=1)
    new_price: float = Field(..., gt=0)
    new_in_stock: bool


class SupplierApplyRequest(BaseModel):
    updates: List[SupplierUpdateItem]


class ReceiptItemAdjustment(BaseModel):
    sku_id: str = Field(..., min_length=1)
    sold_since_order: int = Field(default=0, ge=0)
    received_qty: int = Field(..., ge=0)

    @field_validator("sku_id")
    @classmethod
    def validate_sku_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("sku_id must not be empty.")
        return cleaned

    @field_validator("sold_since_order", "received_qty", mode="before")
    @classmethod
    def reject_non_int_quantities(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("Quantity must be an integer, not a boolean, float, or string.")
        return value


class ReceiveOrderRequest(BaseModel):
    items: Optional[List[ReceiptItemAdjustment]] = None


@app.get("/", include_in_schema=False)
def serve_dashboard():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Dashboard index.html not found.")
    return FileResponse(str(index_file))


@app.get("/welcome", include_in_schema=False)
@app.get("/landing", include_in_schema=False)
def serve_landing():
    landing_file = STATIC_DIR / "landing.html"
    if not landing_file.exists():
        raise HTTPException(status_code=404, detail="Landing page not found.")
    return FileResponse(str(landing_file))


@app.get("/api/health")
def health_check():
    _ensure_seeded()
    has_gemini_key = bool(os.getenv("API_KEY") or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    model_name = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
    model_health = check_model_health(force=False, probe_live=False)
    return {
        "status": "ok",
        "agent": "StockWise Procurement Orchestrator",
        "graph_nodes": [
            "analyze_stock",
            "source_suppliers",
            "optimize_budget",
            "reason_and_draft",
            "human_approval_gate",
            "export_order",
            "replan"
        ],
        "llm_mode": f"Google Gemini ({model_name})" if has_gemini_key else "Deterministic Fallback Mode",
        "model_health": model_health,
        "solver": "SciPy MILP (scipy.optimize.milp)"
    }


@app.get("/api/model-health")
def get_model_health(force: bool = False):
    """Performs an honest live model reachability check and returns provider/model status."""
    return check_model_health(force=force, probe_live=True)


@app.get("/api/export/inventory.csv")
def export_inventory_csv():
    """Exports live SQLite inventory_items as a sanitized downloadable CSV."""
    return _build_csv_streaming_response(
        list_inventory_items(),
        INVENTORY_EXPORT_COLUMNS,
        "inventory_live.csv",
        "No live inventory records available to export.",
    )


@app.get("/api/export/sales.csv")
def export_sales_csv():
    """Exports live SQLite sales_records as a sanitized downloadable CSV."""
    return _build_csv_streaming_response(
        list_sales_records(),
        SALES_EXPORT_COLUMNS,
        "sales_live.csv",
        "No live sales records available to export.",
    )


async def _prepare_analyze_records(
    use_sample_data: bool,
    inventory_csv: Optional[UploadFile],
    sales_csv: Optional[UploadFile],
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Parses uploaded CSVs or loads/syncs sample SQLite records for both /api/analyze and /api/analyze/stream."""
    parsed_inv_records = None
    if inventory_csv is not None and inventory_csv.filename:
        inv_bytes = await inventory_csv.read()
        try:
            inv_df = sanitize_csv_dataframe(pd.read_csv(io.BytesIO(inv_bytes)))
            if inv_df.empty:
                raise ValueError("CSV contains no data rows.")
            parsed_inv_records = inv_df.to_dict(orient="records")
            prepare_inventory_rows(parsed_inv_records)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid inventory CSV file: {exc}")

    parsed_sales_records = None
    if sales_csv is not None and sales_csv.filename:
        sales_bytes = await sales_csv.read()
        try:
            sales_df = sanitize_csv_dataframe(pd.read_csv(io.BytesIO(sales_bytes)))
            if sales_df.empty:
                raise ValueError("CSV contains no data rows.")
            parsed_sales_records = sales_df.to_dict(orient="records")
            prepare_sales_rows(parsed_sales_records)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid sales CSV file: {exc}")

    if not use_sample_data:
        existing_inv = list_inventory_items() if parsed_inv_records is None else None
        if parsed_inv_records is None and not (get_inventory_source() == "custom" and existing_inv):
            raise HTTPException(status_code=400, detail="Please upload an inventory CSV or enable sample data.")

        existing_sales = list_sales_records() if parsed_sales_records is None else None
        if parsed_sales_records is None and not (get_sales_source() == "custom" and existing_sales):
            raise HTTPException(status_code=400, detail="Please upload a sales CSV or enable sample data.")

        if parsed_inv_records is not None or parsed_sales_records is not None:
            try:
                sync_inventory_and_sales_from_records(
                    inventory_records=parsed_inv_records,
                    sales_records=parsed_sales_records,
                    inventory_source="custom" if parsed_inv_records is not None else None,
                    sales_source="custom" if parsed_sales_records is not None else None,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}")

        return list_inventory_items(), list_sales_records()

    switching_to_sample = get_inventory_source() == "custom" or get_sales_source() == "custom"
    sample_inv_path = ROOT_DIR / "data" / "sample_inventory.csv"
    sample_sales_path = ROOT_DIR / "data" / "sample_sales.csv"

    inv_to_sync = parsed_inv_records
    inv_source = "custom" if parsed_inv_records is not None else None
    if inv_to_sync is None and switching_to_sample and sample_inv_path.exists():
        inv_to_sync = sanitize_csv_dataframe(pd.read_csv(sample_inv_path)).to_dict(orient="records")
        inv_source = "sample"

    sales_to_sync = parsed_sales_records
    sales_source = "custom" if parsed_sales_records is not None else None
    if sales_to_sync is None and switching_to_sample and sample_sales_path.exists():
        sales_to_sync = sanitize_csv_dataframe(pd.read_csv(sample_sales_path)).to_dict(orient="records")
        sales_source = "sample"

    if inv_to_sync is not None or sales_to_sync is not None:
        sync_inventory_and_sales_from_records(
            inventory_records=inv_to_sync,
            sales_records=sales_to_sync,
            inventory_source=inv_source,
            sales_source=sales_source,
        )
    if inv_to_sync is None:
        ensure_inventory_seeded(str(sample_inv_path))
    if sales_to_sync is None:
        ensure_sales_seeded(str(sample_sales_path))

    return list_inventory_items(), list_sales_records()


def _sse_format(payload: Dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, default=str)}\n\n"


@app.post("/api/analyze")
async def analyze_restock(
    budget_lkr: float = Form(30000.0),
    planning_horizon_days: int = Form(7),
    use_sample_data: bool = Form(True),
    strict_offline_mode: bool = Form(False),
    thread_id: str = Form("web_dashboard_session"),
    inventory_csv: Optional[UploadFile] = File(None),
    sales_csv: Optional[UploadFile] = File(None),
):
    """
    Executes the LangGraph StateGraph pipeline up to the human_approval_gate breakpoint.
    Validates budget guardrails first and returns structured telemetry for all 6 intelligence modules.
    """
    _ensure_seeded()

    valid_budget, budget_err = validate_budget_bounds(budget_lkr)
    if not valid_budget:
        return JSONResponse(
            status_code=400,
            content={
                "guardrail_triggered": True,
                "guardrail_type": "BUDGET_BOUNDS",
                "error_message": budget_err,
            }
        )

    try:
        inv_records, sales_records = await _prepare_analyze_records(
            use_sample_data=use_sample_data,
            inventory_csv=inventory_csv,
            sales_csv=sales_csv,
        )

        state_output = run_restock_pipeline(
            budget_lkr=budget_lkr,
            inventory_records=inv_records,
            sales_records=sales_records,
            thread_id=thread_id,
            planning_horizon_days=planning_horizon_days,
            strict_offline_mode=strict_offline_mode,
        )
        from src.domain.context_engine import BusinessContextEngine

        state_output["reconciliation"] = BusinessContextEngine().reconcile_inventory_and_suppliers(
            inventory_records=state_output.get("inventory_records")
        )
        _LAST_ANALYZED_STATE[thread_id] = state_output
        _LAST_ANALYZED_STATE["latest"] = state_output

        expiry_promo = generate_expiry_promo_whatsapp(state_output.get("expiry_alerts", []))

        return {
            "guardrail_triggered": False,
            "thread_id": thread_id,
            "current_node": "human_approval_gate",
            "expiry_promo_whatsapp": expiry_promo,
            "state": state_output
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline execution error: {str(e)}")


@app.post("/api/analyze/stream")
async def analyze_restock_stream(
    budget_lkr: float = Form(30000.0),
    planning_horizon_days: int = Form(7),
    use_sample_data: bool = Form(True),
    strict_offline_mode: bool = Form(False),
    thread_id: str = Form("web_dashboard_session"),
    inventory_csv: Optional[UploadFile] = File(None),
    sales_csv: Optional[UploadFile] = File(None),
):
    """
    Executes the LangGraph restock pipeline and streams real backend tool events via Server-Sent Events (SSE).
    """
    _ensure_seeded()

    valid_budget, budget_err = validate_budget_bounds(budget_lkr)
    if not valid_budget:
        return JSONResponse(
            status_code=400,
            content={
                "guardrail_triggered": True,
                "guardrail_type": "BUDGET_BOUNDS",
                "error_message": budget_err,
            }
        )

    inv_records, sales_records = await _prepare_analyze_records(
        use_sample_data=use_sample_data,
        inventory_csv=inventory_csv,
        sales_csv=sales_csv,
    )

    execution_id = new_execution_id("plan")
    event_q: queue.Queue[Optional[Dict[str, Any]]] = queue.Queue()

    def _worker() -> None:
        try:
            with execution_scope(execution_id, event_q.put):
                state_output = run_restock_pipeline(
                    budget_lkr=budget_lkr,
                    inventory_records=inv_records,
                    sales_records=sales_records,
                    thread_id=thread_id,
                    planning_horizon_days=planning_horizon_days,
                    strict_offline_mode=strict_offline_mode,
                )
            from src.domain.context_engine import BusinessContextEngine

            state_output["reconciliation"] = BusinessContextEngine().reconcile_inventory_and_suppliers(
                inventory_records=state_output.get("inventory_records")
            )
            _LAST_ANALYZED_STATE[thread_id] = state_output
            _LAST_ANALYZED_STATE["latest"] = state_output
            expiry_promo = generate_expiry_promo_whatsapp(state_output.get("expiry_alerts", []))
            event_q.put({
                "event_type": "final_result",
                "execution_id": execution_id,
                "timestamp": utc_now_iso(),
                "payload": {
                    "guardrail_triggered": False,
                    "thread_id": thread_id,
                    "current_node": "human_approval_gate",
                    "expiry_promo_whatsapp": expiry_promo,
                    "state": state_output,
                },
            })
        except Exception as exc:
            event_q.put({
                "event_type": "error",
                "execution_id": execution_id,
                "timestamp": utc_now_iso(),
                "error_message": f"Pipeline execution error: {exc}",
            })
        finally:
            event_q.put(None)

    threading.Thread(target=_worker, daemon=True).start()

    def _stream():
        while True:
            item = event_q.get()
            if item is None:
                break
            yield _sse_format(item)

    return StreamingResponse(
        _stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _require_owner_role(request: Request) -> None:
    """Enforces optional API token and owner-only role checks on mutating endpoints."""
    expected_token = os.getenv("STOCKWISE_API_TOKEN", "").strip()
    if expected_token:
        auth_hdr = (request.headers.get("authorization") or "").strip()
        bearer = auth_hdr[7:].strip() if auth_hdr.lower().startswith("bearer ") else ""
        api_key = (request.headers.get("x-api-key") or "").strip()
        if bearer != expected_token and api_key != expected_token:
            raise HTTPException(status_code=401, detail="Invalid or missing API token.")
    role = (request.headers.get("x-stockwise-role") or "owner").strip().lower()
    if role == "staff":
        raise HTTPException(status_code=403, detail="Owner role required for this action.")


@app.post("/api/decision")
def process_human_decision(req: DecisionRequest, request: Request):
    _require_owner_role(request)
    """
    Resumes the paused LangGraph thread from human_approval_gate:
    - If approved=True: routes to export_order_node and marks PO as APPROVED.
    - If approved=False: validates rejection_reason against prompt-injection guardrails,
      routes to replan_node (up to max_replanning_cycles=3), and returns the replanned state.
    """
    guardrail_warning = None
    if not req.approved and req.rejection_reason:
        is_safe, cleaned_or_msg = sanitize_merchant_input(req.rejection_reason)
        if not is_safe:
            guardrail_warning = cleaned_or_msg

    try:
        updated_state = resume_pipeline_with_approval(
            approved=req.approved,
            rejection_reason=req.rejection_reason,
            thread_id=req.thread_id,
            save_as_rule=req.save_as_rule,
        )
        _LAST_ANALYZED_STATE[req.thread_id] = updated_state
        _LAST_ANALYZED_STATE["latest"] = updated_state
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to resume thread '{req.thread_id}': {str(e)}")

    cycles = updated_state.get("replanning_cycles", 0)
    max_cycles = updated_state.get("max_replanning_cycles", 3)
    is_approved = updated_state.get("is_approved", False)

    if is_approved:
        current_node = "export_order"
    elif cycles >= max_cycles:
        current_node = "end_max_cycles"
    else:
        current_node = "human_approval_gate"

    return {
        "thread_id": req.thread_id,
        "current_node": current_node,
        "guardrail_triggered": guardrail_warning is not None,
        "guardrail_type": "PROMPT_INJECTION" if guardrail_warning else None,
        "guardrail_message": guardrail_warning,
        "state": updated_state
    }


def _resolve_chat_state(req: ChatRequest) -> dict:
    """Loads or bootstraps the grounded RestockState for both /api/chat and /api/chat/stream."""
    state_values = _LAST_ANALYZED_STATE.get(req.thread_id) or _LAST_ANALYZED_STATE.get("latest")
    if not state_values:
        config = {"configurable": {"thread_id": req.thread_id}}
        snapshot = get_shared_pipeline().get_state(config)
        state_values = snapshot.values if snapshot and snapshot.values else {}

    if not state_values:
        _ensure_seeded()
        ensure_inventory_seeded(str(ROOT_DIR / "data" / "sample_inventory.csv"))
        ensure_sales_seeded(str(ROOT_DIR / "data" / "sample_sales.csv"))
        inv_records = list_inventory_items()
        sales_records = list_sales_records()
        state_values = run_restock_pipeline(
            budget_lkr=30000.0,
            inventory_records=inv_records,
            sales_records=sales_records,
            thread_id=req.thread_id,
            planning_horizon_days=7,
            strict_offline_mode=req.strict_offline_mode,
        )
        _LAST_ANALYZED_STATE[req.thread_id] = state_values
        _LAST_ANALYZED_STATE["latest"] = state_values
    return state_values


@app.post("/api/chat")
def chat_copilot_endpoint(req: ChatRequest):
    """
    Conversational AI Copilot endpoint grounded on the store's live LangGraph RestockState.
    """
    state_values = _resolve_chat_state(req)
    persisted_ctx = get_copilot_session(req.thread_id)
    res = chat_with_stockwise_agent(
        message=req.message,
        state=state_values,
        history=req.history,
        strict_offline_mode=req.strict_offline_mode,
        session_context=persisted_ctx,
    )
    if res.get("session_context"):
        upsert_copilot_session(req.thread_id, res["session_context"])
    return res


@app.post("/api/chat/stream")
def chat_copilot_stream_endpoint(req: ChatRequest):
    """
    Streams real backend tool execution, model usage, and the final copilot response via SSE.
    """
    execution_id = new_execution_id("chat")
    event_q: queue.Queue[Optional[Dict[str, Any]]] = queue.Queue()

    def _worker() -> None:
        try:
            with execution_scope(execution_id, event_q.put):
                state_values = _resolve_chat_state(req)
                persisted_ctx = get_copilot_session(req.thread_id)
                result = chat_with_stockwise_agent(
                    message=req.message,
                    state=state_values,
                    history=req.history,
                    strict_offline_mode=req.strict_offline_mode,
                    session_context=persisted_ctx,
                )
                if result.get("session_context"):
                    upsert_copilot_session(req.thread_id, result["session_context"])
            event_q.put({
                "event_type": "final_result",
                "execution_id": execution_id,
                "timestamp": utc_now_iso(),
                "payload": result,
            })
        except Exception as exc:
            event_q.put({
                "event_type": "error",
                "execution_id": execution_id,
                "timestamp": utc_now_iso(),
                "error_message": f"Chat execution error: {exc}",
            })
        finally:
            event_q.put(None)

    threading.Thread(target=_worker, daemon=True).start()

    def _stream():
        while True:
            item = event_q.get()
            if item is None:
                break
            yield _sse_format(item)

    return StreamingResponse(
        _stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/orders")
def get_order_history():
    """Returns persisted Purchase Order history from SQLite."""
    return {"orders": list_purchase_orders()}


@app.get("/api/alerts")
def get_proactive_alerts_endpoint():
    """Returns proactive business alerts computed from live SQLite inventory, expiry, and margin records."""
    from src.domain.analytics_service import AnalyticsService

    res = AnalyticsService().get_proactive_alerts()
    return {"status": res.status.value, "alerts": res.data or []}


@app.get("/api/preferences")
def list_preferences_endpoint():
    """Returns saved store business preferences."""
    from src.backend.db import list_business_preferences

    return {"preferences": list_business_preferences()}


@app.post("/api/preferences")
def save_preference_endpoint(payload: Dict[str, Any] = Body(...)):
    """Saves or updates a store business preference."""
    from src.backend.db import upsert_business_preference

    pref_key = str(payload.get("pref_key") or "").strip()
    pref_value = str(payload.get("pref_value") or "").strip()
    category = str(payload.get("category") or "general").strip()
    if not pref_key or not pref_value:
        raise HTTPException(status_code=400, detail="pref_key and pref_value are required.")
    saved = upsert_business_preference(pref_key, pref_value, category=category)
    return {"status": "SAVED", "preference": saved}


@app.delete("/api/preferences/{pref_key}")
def delete_preference_endpoint(pref_key: str):
    """Deletes a saved store business preference."""
    from src.backend.db import delete_business_preference

    deleted = delete_business_preference(pref_key)
    return {"deleted": deleted, "pref_key": pref_key}


@app.post("/api/orders/{po_id}/receive")
def receive_order_endpoint(
    po_id: str,
    req: Optional[ReceiveOrderRequest] = Body(default=None),
):
    """Marks an APPROVED Purchase Order as RECEIVED and updates live SQLite inventory."""
    adjustments = (
        [item.model_dump() for item in req.items]
        if req is not None and req.items is not None
        else None
    )
    try:
        receipt = receive_purchase_order(po_id, adjustments=adjustments)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Purchase order '{po_id}' not found.")
    except OrderConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    live_inventory = list_inventory_items()
    live_sales = list_sales_records()
    for cached_state in _LAST_ANALYZED_STATE.values():
        if isinstance(cached_state, dict):
            cached_state["inventory_records"] = live_inventory
            cached_state["sales_records"] = live_sales

    return {
        "po_id": receipt["po_id"],
        "status": receipt["status"],
        "received_at": receipt["received_at"],
        "updated_items": receipt["updated_items"],
        "sales_rows_written": receipt["sales_rows_written"],
        "inventory_records": live_inventory,
    }


@app.get("/api/rules")
def get_merchant_rules():
    """Returns all standing per-SKU procurement rules from SQLite."""
    return {"rules": list_merchant_rules(enabled_only=False)}


@app.post("/api/rules")
def save_merchant_rule(req: MerchantRuleRequest, request: Request):
    """Creates or updates a standing per-SKU procurement rule."""
    _require_owner_role(request)
    try:
        saved = upsert_merchant_rule(req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {"rule": saved, "status": "saved"}


@app.delete("/api/rules/{sku_id}")
def remove_merchant_rule(sku_id: str):
    """Deletes a standing per-SKU procurement rule by sku_id."""
    cleaned_sku = sku_id.strip()
    deleted = delete_merchant_rule(cleaned_sku)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Standing rule for '{cleaned_sku}' not found.")
    return {"deleted": True, "sku_id": cleaned_sku}


@app.post("/api/suppliers/parse")
def parse_supplier_whatsapp(req: SupplierParseRequest):
    """Parses a WhatsApp supplier price/stock message into previewable HITL updates."""
    _ensure_seeded()
    latest_state = _LAST_ANALYZED_STATE.get("latest") or {}
    inv_records = latest_state.get("inventory_records")
    if not inv_records:
        inv_records = pd.read_csv(ROOT_DIR / "data" / "sample_inventory.csv").to_dict(orient="records")

    result = parse_whatsapp_supplier_update(req.raw_text, inv_records)
    if result.get("guardrail_blocked"):
        return JSONResponse(status_code=400, content=result)
    return result


@app.post("/api/suppliers/apply")
def apply_supplier_whatsapp_updates(req: SupplierApplyRequest):
    """Applies confirmed WhatsApp supplier price and stock availability updates to SQLite."""
    _ensure_seeded()
    try:
        payload = [u.model_dump() if hasattr(u, "model_dump") else dict(u) for u in req.updates]
        count = apply_supplier_updates(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {"applied_count": count, "status": "updated"}


class AddInventoryItemRequest(BaseModel):
    product_name: str = Field(..., min_length=1)
    sku_id: Optional[str] = None
    category: Optional[str] = "Groceries"
    current_stock: int = Field(default=0, ge=0)
    min_safety_stock: int = Field(default=10, ge=0)
    unit_cost_lkr: float = Field(default=0.0, ge=0.0)
    selling_price_lkr: float = Field(default=0.0, ge=0.0)
    expiry_date: Optional[str] = None
    supplier_mode: str = Field(default="none")
    supplier_id: Optional[str] = None
    supplier_name: Optional[str] = None
    delivery_days: Optional[List[str]] = None
    lead_time_days: Optional[int] = Field(default=1, ge=0)
    supplier_unit_price_lkr: Optional[float] = None
    moq: Optional[int] = Field(default=1, ge=1)
    in_stock: bool = True

    @field_validator("current_stock", "min_safety_stock", "lead_time_days", "moq", mode="before")
    @classmethod
    def reject_bool_ints(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Numeric quantities must be integers, not boolean.")
        return value


@app.get("/api/suppliers")
def list_suppliers_endpoint():
    """Returns all suppliers currently stored in SQLite for the active store."""
    from src.backend.db import list_suppliers

    _ensure_seeded()
    return {"suppliers": list_suppliers()}


@app.post("/api/inventory/add")
def add_inventory_item_endpoint(req: AddInventoryItemRequest, request: Request):
    """Adds a new product to SQLite catalog & live inventory_items after HITL confirmation."""
    _require_owner_role(request)
    from src.domain.inventory_service import InventoryService
    from src.domain.types import BusinessStatus

    supplier_assignment = None
    mode = (req.supplier_mode or "none").strip().lower()
    if mode != "none":
        supplier_assignment = {
            "mode": mode,
            "supplier_id": req.supplier_id,
            "supplier_name": req.supplier_name,
            "delivery_days": req.delivery_days,
            "lead_time_days": req.lead_time_days,
            "unit_price_lkr": req.supplier_unit_price_lkr if req.supplier_unit_price_lkr is not None else req.unit_cost_lkr,
            "moq": req.moq,
            "in_stock": req.in_stock,
        }

    svc = InventoryService()
    res = svc.add_inventory_item(
        product_name=req.product_name,
        sku_id=req.sku_id,
        category=req.category or "Groceries",
        current_stock=req.current_stock,
        min_safety_stock=req.min_safety_stock,
        unit_cost_lkr=req.unit_cost_lkr,
        selling_price_lkr=req.selling_price_lkr,
        expiry_date=req.expiry_date,
        supplier_assignment=supplier_assignment,
        actor="merchant_chat_hitl",
    )
    if res.status in (BusinessStatus.VALIDATION_ERROR, BusinessStatus.NOT_FOUND):
        raise HTTPException(status_code=422, detail=res.message or "Validation failed.")

    live_inventory = list_inventory_items()
    for cached_state in _LAST_ANALYZED_STATE.values():
        if isinstance(cached_state, dict):
            cached_state["inventory_records"] = live_inventory

    return {
        "status": res.status.value,
        "item": res.data,
        "warnings": (res.data or {}).get("warnings", []),
        "message": res.message,
        "inventory_records": live_inventory,
    }


@app.post("/api/suppliers/upload")
async def upload_suppliers_json(suppliers_json: UploadFile = File(...)):
    """Replaces SQLite supplier catalog from an uploaded custom suppliers.json file."""
    try:
        raw_bytes = await suppliers_json.read()
        parsed = json.loads(raw_bytes.decode("utf-8"))
        items_count = seed_suppliers_from_data(parsed, replace=True)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid suppliers JSON: {exc}")

    from src.domain.context_engine import BusinessContextEngine

    latest_state = _LAST_ANALYZED_STATE.get("latest") or {}
    reconciliation = BusinessContextEngine().reconcile_inventory_and_suppliers(
        inventory_records=latest_state.get("inventory_records")
    )
    return {
        "status": "updated",
        "suppliers_count": len(parsed.get("suppliers") or []),
        "items_count": items_count,
        "reconciliation": reconciliation,
    }


class PriceUpdateRequest(BaseModel):
    sku_id: str = Field(..., min_length=1)
    new_price_lkr: float = Field(..., gt=0)
    notes: Optional[str] = None


class RecordSaleRequest(BaseModel):
    sku_id: str = Field(..., min_length=1)
    units_sold: int = Field(..., gt=0)
    sale_date: Optional[str] = None


@app.post("/api/inventory/update-price")
def update_inventory_price_endpoint(req: PriceUpdateRequest, request: Request):
    """HITL-confirmed endpoint to update selling_price_lkr for an existing SKU."""
    _require_owner_role(request)
    from src.domain.inventory_service import InventoryService

    res = InventoryService().update_price(
        req.sku_id,
        new_price=req.new_price_lkr,
        notes=req.notes or "Confirmed via UI/Chat HITL",
        actor="merchant_ui",
    )
    if res.status.value in ("NO_INVENTORY_RECORD", "VALIDATION_ERROR"):
        raise HTTPException(status_code=400, detail=res.message or "Failed to update price.")
    return {"status": "UPDATED", "result": res.model_dump()}


@app.post("/api/sales/record")
def record_daily_sale_endpoint(req: RecordSaleRequest):
    """Records a live POS daily sale and decrements current_stock atomically."""
    from src.domain.inventory_service import InventoryService

    inv_svc = InventoryService()
    stk_res = inv_svc.update_stock(
        req.sku_id,
        qty_delta=-req.units_sold,
        movement_type="POS_SALE",
        notes=f"POS sale recorded ({req.units_sold} units)",
        actor="pos_sync",
    )
    if stk_res.status.value in ("NO_INVENTORY_RECORD", "VALIDATION_ERROR"):
        raise HTTPException(status_code=400, detail=stk_res.message or "Unable to record sale.")
    sale_row = record_daily_sale(req.sku_id, req.units_sold, sale_date=req.sale_date)
    return {"status": "RECORDED", "sale": sale_row, "inventory": stk_res.data}


@app.get("/api/expiry-promo")
def get_expiry_promo():
    """Returns a customer-ready WhatsApp clearance promo message for expiring items."""
    latest_state = _LAST_ANALYZED_STATE.get("latest") or {}
    alerts = latest_state.get("expiry_alerts")
    if alerts is None:
        from src.domain.analytics_service import AnalyticsService

        exp_res = AnalyticsService().get_expiry_analysis()
        alerts = exp_res.data if isinstance(exp_res.data, list) else []
    return {"promo_message": generate_expiry_promo_whatsapp(alerts or [])}

