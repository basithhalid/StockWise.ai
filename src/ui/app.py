"""
src/ui/app.py
Simple, Shop-Owner-Friendly Streamlit Interface for StockWise AI.
"""

import sys
from pathlib import Path

# Add project root and src to sys.path
SRC_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = SRC_DIR.parent
for p in [str(SRC_DIR), str(ROOT_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import time
import streamlit as st
import pandas as pd
import json

from src.agent.runner import run_restock_pipeline, resume_pipeline_with_approval
from src.agent.guardrails import sanitize_csv_dataframe
from src.agent.orchestrator import chat_with_stockwise_agent, check_model_health
from src.agent.telemetry import execution_scope, new_execution_id
from src.backend.db import (
    INVENTORY_EXPORT_COLUMNS,
    SALES_EXPORT_COLUMNS,
    serialize_csv_records,
    prepare_inventory_rows,
    prepare_sales_rows,
    sync_inventory_and_sales_from_records,
    ensure_suppliers_seeded,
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
)
from src.backend.whatsapp_parser import parse_whatsapp_supplier_update, apply_supplier_updates
from src.backend.po_generator import generate_expiry_promo_whatsapp

st.set_page_config(
    page_title="StockWise AI | Smart Shop Assistant",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

def _format_confidence_label(row: dict) -> str:
    """Formats demand confidence level and score for Streamlit table cells."""
    conf_lvl = row.get("confidence_level")
    conf_score = row.get("confidence_score")
    if conf_lvl and conf_score is not None:
        return f"{conf_lvl} ({conf_score}%)"
    return conf_lvl or "N/A"


if "pipeline_state" not in st.session_state:
    st.session_state.pipeline_state = None
if "po_approved" not in st.session_state:
    st.session_state.po_approved = False
if "pending_receipt" not in st.session_state:
    st.session_state.pending_receipt = None
if "csv_export" not in st.session_state:
    st.session_state.csv_export = None
if "synced_inv_signature" not in st.session_state:
    st.session_state.synced_inv_signature = None
if "synced_sales_signature" not in st.session_state:
    st.session_state.synced_sales_signature = None
if "cached_sales_records" not in st.session_state:
    st.session_state.cached_sales_records = None
if "active_run_config" not in st.session_state:
    st.session_state.active_run_config = None
if "exec_events" not in st.session_state:
    st.session_state.exec_events = []
if "exec_summary" not in st.session_state:
    st.session_state.exec_summary = None
if "exec_duration_ms" not in st.session_state:
    st.session_state.exec_duration_ms = 0.0
if "exec_error" not in st.session_state:
    st.session_state.exec_error = None
if "session_token_usage" not in st.session_state:
    st.session_state.session_token_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "requests_with_usage": 0}
if "model_health" not in st.session_state:
    st.session_state.model_health = None
if "pending_write_action" not in st.session_state:
    st.session_state.pending_write_action = None
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = [
        {
            "role": "assistant",
            "content": "Hello! I've checked your shop's stock, expiry dates, sales trends, and profit margins. Ask me anything in plain English!"
        }
    ]

# ---------------------------------------------------------
# Sidebar: Simple Shop Settings
# ---------------------------------------------------------
with st.sidebar:
    st.title("🛒 StockWise AI")
    st.caption("Smart Restocking, Expiry Alerts & Profit Assistant")
    st.divider()

    st.subheader("1. Your Purchasing Budget")
    budget_lkr = st.number_input(
        "Cash Available to Spend (LKR)",
        min_value=1000.0,
        max_value=1000000.0,
        value=30000.0,
        step=1000.0
    )
    horizon_days = st.slider("Plan Stock For Next (Days)", min_value=3, max_value=30, value=7)

    st.divider()
    st.subheader("2. Shop Records")

    use_sample_data = st.checkbox("Use sample grocery shop data", value=True)
    strict_offline_mode = st.checkbox("Strict Offline Private Mode (No Cloud AI)", value=False)
    uploaded_inv = None
    uploaded_sales = None
    uploaded_suppliers = None
    if not use_sample_data:
        uploaded_inv = st.file_uploader("Upload Current Stock (CSV)", type=["csv"])
        uploaded_sales = st.file_uploader("Upload Past Sales (CSV)", type=["csv"])
        uploaded_suppliers = st.file_uploader("Upload Suppliers (JSON, optional)", type=["json"])

    if st.button("✨ Create My Shopping Plan", type="primary", use_container_width=True):
        st.session_state.po_approved = False
        st.session_state.pending_receipt = None
        st.session_state.csv_export = None
        with st.spinner("Checking your shop's stock, expiry dates, and supplier prices..."):
            try:
                ensure_suppliers_seeded(str(ROOT_DIR / "data" / "sample_suppliers.json"))
                if not use_sample_data and uploaded_suppliers is not None:
                    from src.backend.db import seed_suppliers_from_data
                    sup_data = json.loads(uploaded_suppliers.getvalue().decode("utf-8"))
                    seed_suppliers_from_data(sup_data, replace=True)

                if not use_sample_data:
                    inv_to_sync = None
                    new_inv_sig = None
                    if uploaded_inv is not None:
                        file_sig = (
                            getattr(uploaded_inv, "name", None),
                            getattr(uploaded_inv, "size", None),
                            getattr(uploaded_inv, "file_id", None),
                        )
                        existing_inv = list_inventory_items()
                        if (
                            st.session_state.get("synced_inv_signature") != file_sig
                            or get_inventory_source() != "custom"
                            or not existing_inv
                        ):
                            inv_df = sanitize_csv_dataframe(pd.read_csv(uploaded_inv))
                            if inv_df.empty:
                                st.error("Uploaded Current Stock CSV contains no rows.")
                                st.stop()
                            inv_to_sync = inv_df.to_dict(orient="records")
                            prepare_inventory_rows(inv_to_sync)
                            new_inv_sig = file_sig
                    else:
                        existing_inv = list_inventory_items()
                        if not (get_inventory_source() == "custom" and existing_inv):
                            st.error("Please upload your Current Stock CSV.")
                            st.stop()

                    sales_to_sync = None
                    new_sales_sig = None
                    if uploaded_sales is not None:
                        sales_sig = (
                            getattr(uploaded_sales, "name", None),
                            getattr(uploaded_sales, "size", None),
                            getattr(uploaded_sales, "file_id", None),
                        )
                        existing_sales = list_sales_records()
                        if (
                            st.session_state.get("synced_sales_signature") != sales_sig
                            or get_sales_source() != "custom"
                            or not existing_sales
                        ):
                            sales_df = sanitize_csv_dataframe(pd.read_csv(uploaded_sales))
                            if sales_df.empty:
                                st.error("Uploaded Past Sales CSV contains no rows.")
                                st.stop()
                            sales_to_sync = sales_df.to_dict(orient="records")
                            prepare_sales_rows(sales_to_sync)
                            new_sales_sig = sales_sig
                    else:
                        existing_sales = list_sales_records()
                        if not (get_sales_source() == "custom" and existing_sales):
                            st.error("Please upload your Past Sales CSV.")
                            st.stop()

                    if inv_to_sync is not None or sales_to_sync is not None:
                        sync_inventory_and_sales_from_records(
                            inventory_records=inv_to_sync,
                            sales_records=sales_to_sync,
                            inventory_source="custom" if inv_to_sync is not None else None,
                            sales_source="custom" if sales_to_sync is not None else None,
                        )
                    if new_inv_sig is not None:
                        st.session_state.synced_inv_signature = new_inv_sig
                    if new_sales_sig is not None:
                        st.session_state.synced_sales_signature = new_sales_sig
                    inv_records = list_inventory_items()
                    sales_records = list_sales_records()
                else:
                    st.session_state.synced_inv_signature = None
                    st.session_state.synced_sales_signature = None
                    sample_inv_path = ROOT_DIR / "data" / "sample_inventory.csv"
                    sample_sales_path = ROOT_DIR / "data" / "sample_sales.csv"
                    switching_from_custom = (
                        get_inventory_source() == "custom" or get_sales_source() == "custom"
                    )
                    if switching_from_custom:
                        sample_inv_recs = (
                            sanitize_csv_dataframe(pd.read_csv(sample_inv_path)).to_dict(orient="records")
                            if sample_inv_path.exists()
                            else None
                        )
                        sample_sales_recs = (
                            sanitize_csv_dataframe(pd.read_csv(sample_sales_path)).to_dict(orient="records")
                            if sample_sales_path.exists()
                            else None
                        )
                        sync_inventory_and_sales_from_records(
                            inventory_records=sample_inv_recs,
                            sales_records=sample_sales_recs,
                            inventory_source="sample" if sample_inv_recs is not None else None,
                            sales_source="sample" if sample_sales_recs is not None else None,
                        )
                    else:
                        ensure_inventory_seeded(str(sample_inv_path))
                        ensure_sales_seeded(str(sample_sales_path))
                    inv_records = list_inventory_items()
                    sales_records = list_sales_records()

                st.session_state.cached_sales_records = sales_records
                st.session_state.active_run_config = {
                    "budget_lkr": float(budget_lkr),
                    "planning_horizon_days": int(horizon_days),
                    "strict_offline_mode": bool(strict_offline_mode),
                }

                captured_events = []
                summary_box = {"payload": None}
                st.session_state.exec_error = None
                t0 = time.perf_counter()

                def _sink(evt: dict):
                    if evt.get("event_type") == "execution_summary":
                        summary_box["payload"] = evt
                    elif evt.get("event_type") in ("tool_completed", "tool_failed", "tool_skipped"):
                        captured_events.append(evt)

                with execution_scope(new_execution_id("st_run"), _sink):
                    state_output = run_restock_pipeline(
                        budget_lkr=budget_lkr,
                        inventory_records=inv_records,
                        sales_records=sales_records,
                        thread_id="streamlit_user_session",
                        planning_horizon_days=horizon_days,
                        strict_offline_mode=strict_offline_mode,
                    )
                st.session_state.exec_events = captured_events
                st.session_state.exec_summary = summary_box["payload"]
                st.session_state.exec_duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                st.session_state.pipeline_state = state_output
                st.success("Your shopping plan is ready!")

            except Exception as e:
                st.session_state.exec_error = str(e)
                st.error(f"Could not create plan: {str(e)}")

# ---------------------------------------------------------
# Main Panel
# ---------------------------------------------------------
st.title("🏪 Your Shop Assistant")

state = st.session_state.pipeline_state

if not state:
    st.info("👈 Enter your budget on the left and click **'Create My Shopping Plan'** to get started.")
else:
    deficits = state.get("deficits", [])
    overstock_items = state.get("overstock_items", [])
    demand_trends = state.get("demand_trends", [])
    expiry_alerts = state.get("expiry_alerts", [])
    profitability_report = state.get("profitability_report", [])
    allocated_items = state.get("optimized_items", [])
    total_spent = state.get("total_allocated_cost", 0.0)
    rationale = state.get("agent_rationale", "")
    po_draft = state.get("final_purchase_order") or {}

    # 4 Simple Summary Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Order Total", f"LKR {total_spent:,.0f}", delta=f"LKR {budget_lkr - total_spent:,.0f} left")
    with col2:
        critical_count = sum(1 for d in deficits if d.get("urgency") == "CRITICAL")
        st.metric("Items Running Low", f"{len(deficits)} Products", delta=f"{critical_count} urgent")
    with col3:
        total_expiry_loss = sum(e.get("estimated_loss_lkr", 0.0) for e in expiry_alerts)
        st.metric("Expiring Soon", f"{len(expiry_alerts)} Products", delta=f"Save LKR {total_expiry_loss:,.0f}")
    with col4:
        low_margin_count = sum(1 for p in profitability_report if p.get("is_low_profitability"))
        st.metric("Low-Profit Items", f"{low_margin_count} Products")

    st.divider()

    # 5 Clean, Easy-to-Understand Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🛒 1. Next Order",
        "💬 2. AI Chatbot",
        "📦 3. Stock & Demand",
        "⏳ 4. Expiry & Discounts",
        "💰 5. Profit & Prices"
    ])

    # ---------------- TAB 1: NEXT ORDER ----------------
    with tab1:
        exec_events = st.session_state.get("exec_events") or []
        exec_summary = st.session_state.get("exec_summary")
        exec_dur = st.session_state.get("exec_duration_ms", 0.0)
        exec_err = st.session_state.get("exec_error")
        if exec_events or exec_err:
            step_label = f"{len(exec_events)}/9 steps" if exec_events else "Error"
            status_label = "Failed" if exec_err else "Completed"
            with st.expander(
                f"🧠 AI Agent Execution Monitor — {status_label} ({step_label} | {exec_dur / 1000.0:.2f}s)",
                expanded=bool(exec_err),
            ):
                if exec_err:
                    st.error(exec_err)
                for ev in exec_events:
                    st_icon = "✅" if ev.get("status") == "completed" else "⏭️" if ev.get("status") == "skipped" else "❌"
                    st.markdown(
                        f"{st_icon} **{ev.get('title', ev.get('step_id'))}** "
                        f"(`{ev.get('tool_name', '')}`) — {ev.get('duration_ms', 0.0):.1f} ms  \n"
                        f"<small>{ev.get('detail') or ev.get('description', '')}</small>",
                        unsafe_allow_html=True,
                    )
                if exec_summary:
                    s1, s2, s3, s4 = st.columns(4)
                    s1.metric("Products Analyzed", exec_summary.get("products_analyzed", 0))
                    s2.metric("Recommended", exec_summary.get("products_recommended", 0))
                    s3.metric("Budget Utilization", f"{exec_summary.get('budget_utilization_pct', 0.0)}%")
                    s4.metric("Validation", exec_summary.get("validation_status", "UNKNOWN"))

        st.subheader("Recommended Shopping List")
        if rationale:
            st.info(f"✨ **AI Summary:** {rationale}")

        progress_val = min(1.0, total_spent / budget_lkr) if budget_lkr > 0 else 0.0
        st.progress(progress_val, text=f"Budget Used: LKR {total_spent:,.2f} of LKR {budget_lkr:,.2f}")

        applied_rules = state.get("applied_rules", [])
        if applied_rules:
            rule_chips = " | ".join(
                f"{r.get('sku_id')}: {r.get('detail') or r.get('action')}"
                for r in applied_rules
            )
            st.caption(f"⚖️ **Standing Rules Applied:** {rule_chips}")

        calibration_notes = [n for n in (state.get("calibration_notes") or []) if isinstance(n, dict)]
        if calibration_notes:
            cal_chips = " | ".join(
                f"{n.get('product_name') or n.get('sku_id')}: "
                f"{float(n.get('multiplier') if n.get('multiplier') is not None else 1.0):.2f}x "
                f"({int(n.get('base_units') or 0)} -> {int(n.get('calibrated_units') or 0)} units, "
                f"{int(n.get('samples') or 0)} approvals)"
                for n in calibration_notes
            )
            st.info(f"🎯 **Demand Calibration Applied:** {cal_chips}")

        if allocated_items:
            po_rows = [
                {
                    "Product": item.get("product_name"),
                    "Supplier": item.get("supplier_name"),
                    "Confidence": _format_confidence_label(item),
                    "Quantity to Buy": item.get("units_ordered"),
                    "Unit Price (LKR)": item.get("unit_price_lkr"),
                    "Total Cost (LKR)": item.get("total_cost_lkr"),
                }
                for item in allocated_items
            ]
            st.dataframe(pd.DataFrame(po_rows), use_container_width=True, hide_index=True)
        else:
            st.info("No items selected for this order.")

        audit_report = state.get("audit_report") or po_draft.get("audit_report") or {}
        audit_status = audit_report.get("status")
        audit_checks = audit_report.get("checks") or []
        if audit_status == "CRITICAL_FLAGS":
            details = "\n".join(
                f"- **{'Important' if c.get('severity') == 'CRITICAL' else 'Note'}:** {c.get('message')}"
                for c in audit_checks
            )
            st.error(f"🚨 **Order Check — Action Needed**\n{details}")
        elif audit_status == "WARNINGS":
            details = "\n".join(
                f"- **{'Important' if c.get('severity') == 'CRITICAL' else 'Note'}:** {c.get('message')}"
                for c in audit_checks
            )
            st.warning(f"⚠️ **Order Check — Review Note**\n{details}")
        elif audit_status == "CLEAN":
            st.success("✅ **Order Check — All Clear:** Everything looks good and ready to approve.")
        budget_guidance = audit_report.get("budget_guidance") or {}
        if budget_guidance and (
            int(budget_guidance.get("unallocated_feasible_count") or 0) > 0
            or any(c.get("code") in ("budget_concentration", "budget_shortfall") for c in audit_checks)
        ):
            st.caption(
                f"Budget Options — Minimum Safe Spend: LKR {float(budget_guidance.get('recommended_item_budget_lkr') or 0):,.0f} | "
                f"Add 1 More / All Minimums: LKR {float(budget_guidance.get('min_unlock_next_budget_lkr') or 0):,.0f} / "
                f"LKR {float(budget_guidance.get('min_moq_all_deficits_budget_lkr') or 0):,.0f} | "
                f"Full Restock: LKR {float(budget_guidance.get('full_horizon_budget_lkr') or 0):,.0f}"
            )

        col_app, col_mod = st.columns(2)
        with col_app:
            if st.button("✅ Approve Order", type="primary", use_container_width=True, disabled=not allocated_items):
                final_state = resume_pipeline_with_approval(approved=True, thread_id="streamlit_user_session")
                st.session_state.pipeline_state = final_state
                st.session_state.po_approved = True
                st.success("🎉 Order Approved!")

        with col_mod:
            replan_note = st.text_input("Want to change something?", placeholder="e.g. Add more Dhal, reduce Flour")
            save_as_rule = st.checkbox("Save as standing rule", key="st_save_as_rule")
            if st.button("🔄 Update My Order", use_container_width=True):
                if replan_note:
                    replan_state = resume_pipeline_with_approval(
                        approved=False,
                        rejection_reason=replan_note,
                        thread_id="streamlit_user_session",
                        save_as_rule=save_as_rule,
                    )
                    st.session_state.pipeline_state = replan_state
                    st.rerun()
                else:
                    st.warning("Please type what you want to change first.")

        if st.session_state.po_approved or po_draft.get("status") == "APPROVED":
            st.download_button(
                "📥 Download Approved Order",
                data=po_draft.get("markdown_report", ""),
                file_name=f"{po_draft.get('po_id', 'Order')}.md",
                mime="text/markdown"
            )
            wa_msgs = po_draft.get("whatsapp_supplier_messages", [])
            if wa_msgs:
                with st.expander("📱 WhatsApp Supplier Orders (Ready to Copy)"):
                    for wm in wa_msgs:
                        st.markdown(f"**{wm['supplier_name']}**")
                        st.code(wm["message"], language=None)

        with st.expander("⚖️ Standing Merchant Rules"):
            rules = list_merchant_rules(enabled_only=False)
            if rules:
                rules_df = pd.DataFrame([
                    {
                        "SKU": r["sku_id"],
                        "Max Qty": r["max_order_qty"] if r["max_order_qty"] is not None else "—",
                        "Blocked SKU": r["blocked_sku"],
                        "Preferred Supplier": r["preferred_supplier_id"] or "—",
                        "Blocked Supplier": r["blocked_supplier_id"] or "—",
                        "Notes": r["notes"] or "—",
                        "Updated": r["updated_at"],
                    }
                    for r in rules
                ])
                st.dataframe(rules_df, use_container_width=True, hide_index=True)
            else:
                st.caption("No standing merchant rules configured yet.")

            with st.form("st_add_rule_form"):
                r_col1, r_col2, r_col3 = st.columns(3)
                with r_col1:
                    r_sku = st.text_input("SKU ID", placeholder="e.g. SKU-002")
                    r_blocked = st.checkbox("Block SKU completely")
                with r_col2:
                    r_max = st.number_input("Max Order Qty (0 = no cap)", min_value=0, value=0, step=1)
                    r_pref_sup = st.text_input("Preferred Supplier ID", placeholder="e.g. SUP-01")
                with r_col3:
                    r_block_sup = st.text_input("Blocked Supplier ID", placeholder="e.g. SUP-02")
                    r_notes = st.text_input("Notes", placeholder="Optional shelf/policy note")

                if st.form_submit_button("Save Standing Rule"):
                    try:
                        upsert_merchant_rule({
                            "sku_id": r_sku,
                            "max_order_qty": int(r_max) if r_max > 0 else None,
                            "blocked_sku": r_blocked,
                            "preferred_supplier_id": r_pref_sup or None,
                            "blocked_supplier_id": r_block_sup or None,
                            "notes": r_notes or None,
                            "enabled": True,
                        })
                        st.success(f"Saved standing rule for {r_sku.strip()}.")
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))

            if rules:
                del_sku = st.selectbox("Select rule to delete", [r["sku_id"] for r in rules], key="st_del_rule_sku")
                if st.button("🗑️ Delete Selected Rule", key="st_del_rule_btn"):
                    if delete_merchant_rule(del_sku):
                        st.success(f"Deleted standing rule for {del_sku}.")
                        st.rerun()

        with st.expander("📜 Past Approved Orders"):
            past_orders = list_purchase_orders()
            if past_orders:
                hist_df = pd.DataFrame([
                    {
                        "Order ID": o["po_id"],
                        "Date": o["created_at"],
                        "Budget (LKR)": o["budget_lkr"],
                        "Total Spent (LKR)": o["total_spent_lkr"],
                        "Status": o["status"],
                        "Items": len(o.get("items", [])),
                    }
                    for o in past_orders
                ])
                st.dataframe(hist_df, use_container_width=True, hide_index=True)
            else:
                st.caption("No past approved orders recorded yet.")

    # ---------------- TAB 2: AI CHATBOT ----------------
    with tab2:
        st.subheader("💬 Ask Your StockWise AI Assistant")
        if st.session_state.model_health is None:
            st.session_state.model_health = check_model_health(probe_live=False)
        mh = st.session_state.model_health
        tok = st.session_state.session_token_usage

        mh_col1, mh_col2, mh_col3 = st.columns([2, 2, 1])
        with mh_col1:
            status_str = str(mh.get("status", "unknown")).capitalize()
            st.caption(
                f"**Model:** {mh.get('provider', 'Unknown')} / `{mh.get('model') or 'N/A'}` · "
                f"**Status:** {status_str} ({mh.get('connection_status', '')})"
            )
        with mh_col2:
            if tok["requests_with_usage"] > 0:
                st.caption(
                    f"**Session Tokens:** In {tok['input_tokens']:,} · Out {tok['output_tokens']:,} · Total {tok['total_tokens']:,}"
                )
            else:
                st.caption("**Session Tokens:** Usage unavailable")
        with mh_col3:
            if st.button("🔄 Check Health", key="st_recheck_health", use_container_width=True):
                st.session_state.model_health = check_model_health(force=True, probe_live=True)
                st.rerun()

        last_privacy_mode = st.session_state.get("last_privacy_mode")
        if strict_offline_mode or last_privacy_mode == "STRICT_OFFLINE":
            st.info("🔒 **Strict Offline Mode:** All answers are generated locally on your device (0 bytes sent to cloud AI).")
        elif last_privacy_mode == "LOCAL_RECEIPT_PREVIEW":
            st.info("📦 **Local Receipt Check (0 Cloud Bytes):** Order receipt preview ran locally with 0 bytes sent to cloud AI.")
        elif last_privacy_mode == "LOCAL_CSV_EXPORT":
            st.info("📄 **Local CSV Export (0 Cloud Bytes):** Live CSV snapshot prepared locally with 0 bytes sent to cloud AI.")
        elif last_privacy_mode == "LOCAL_FALLBACK":
            st.info("🛡️ **Local Fallback (Privacy Shield):** Cloud AI unavailable; answered locally on your device with 0 bytes sent.")
        else:
            st.info("🛡️ **Privacy Shield Active:** Real shop names and cash figures are masked before contacting the cloud AI.")

        q1, q2, q3 = st.columns(3)
        quick_prompt = None
        with q1:
            if st.button("⏳ Expiring items & discounts", use_container_width=True):
                quick_prompt = "Which items are expiring soon and what discounts do you recommend?"
        with q2:
            if st.button("🚚 Supplier switches & stockouts", use_container_width=True):
                quick_prompt = "Which items had supplier switches or out-of-stock suppliers, and why?"
        with q3:
            if st.button("💰 Low-profit products", use_container_width=True):
                quick_prompt = "Which products have low profit margins and need repricing?"

        for msg in st.session_state.chat_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_query = st.chat_input("Type your question in plain English...") or quick_prompt
        if user_query:
            st.session_state.chat_messages.append({"role": "user", "content": user_query})
            with st.chat_message("user"):
                st.markdown(user_query)

            res = chat_with_stockwise_agent(
                message=user_query,
                state=state,
                history=st.session_state.chat_messages,
                strict_offline_mode=strict_offline_mode,
            )
            st.session_state.last_privacy_mode = res.get("privacy_mode")
            st.session_state.model_health = check_model_health(probe_live=False)
            usage = res.get("model_usage") or {}
            if usage.get("usage_available"):
                st.session_state.session_token_usage["input_tokens"] += int(usage.get("input_tokens") or 0)
                st.session_state.session_token_usage["output_tokens"] += int(usage.get("output_tokens") or 0)
                st.session_state.session_token_usage["total_tokens"] += int(usage.get("total_tokens") or 0)
                st.session_state.session_token_usage["requests_with_usage"] += 1
            if res.get("pending_action"):
                st.session_state.pending_write_action = res["pending_action"]
            if res.get("pending_receipt"):
                st.session_state.pending_receipt = res["pending_receipt"]
            elif "pending_receipt" in res and res["pending_receipt"] is None:
                st.session_state.pending_receipt = None
            if res.get("csv_export"):
                st.session_state.csv_export = res["csv_export"]
            elif "csv_export" in res and res["csv_export"] is None:
                st.session_state.csv_export = None
            reply_text = res.get("reply", "")
            st.session_state.chat_messages.append({"role": "assistant", "content": reply_text})
            with st.chat_message("assistant"):
                st.markdown(reply_text)
                if res.get("tools_executed"):
                    with st.expander(f"🔧 Tools Executed ({len(res['tools_executed'])})"):
                        for t in res["tools_executed"]:
                            st.caption(
                                f"• `{t.get('tool_name')}` [{t.get('status')}] "
                                f"({t.get('duration_ms', 0.0):.1f} ms) — {t.get('detail', t.get('description', ''))}"
                            )
                if res.get("privacy_mode") == "LOCAL_FALLBACK":
                    st.caption("🛡️ Local Fallback (Privacy Shield)")
                if res.get("masked_prompt_preview"):
                    with st.expander("View Masked Data Sent to AI"):
                        st.code(res["masked_prompt_preview"], language=None)

        pending_write = st.session_state.get("pending_write_action")
        if pending_write and pending_write.get("action_type") == "add_inventory_item":
            item_draft = pending_write.get("item") or {}
            with st.container(border=True):
                st.markdown("#### ➕ Confirm New Inventory Item")
                c1, c2 = st.columns(2)
                new_name = c1.text_input("Product Name", value=str(item_draft.get("product_name") or ""), key="st_add_inv_name")
                new_cat = c2.text_input("Category", value=str(item_draft.get("category") or "Groceries"), key="st_add_inv_cat")
                n1, n2, n3, n4 = st.columns(4)
                new_stk = n1.number_input("Stock", min_value=0, value=int(item_draft.get("current_stock") or 0), step=1, key="st_add_inv_stk")
                new_safe = n2.number_input("Safety Stock", min_value=0, value=int(item_draft.get("min_safety_stock") or 10), step=1, key="st_add_inv_safe")
                new_cost = n3.number_input("Unit Cost (LKR)", min_value=0.0, value=float(item_draft.get("unit_cost_lkr") or 0.0), step=10.0, key="st_add_inv_cost")
                new_price = n4.number_input("Selling Price (LKR)", min_value=0.0, value=float(item_draft.get("selling_price_lkr") or 0.0), step=10.0, key="st_add_inv_price")
                new_exp = st.text_input("Expiry Date (YYYY-MM-DD, optional)", value=str(item_draft.get("expiry_date") or ""), key="st_add_inv_exp")
                if float(new_price) < float(new_cost):
                    st.warning(f"⚠️ Selling price (LKR {float(new_price):,.2f}) is lower than unit cost (LKR {float(new_cost):,.2f}).")
                sup_mode = st.selectbox("Supplier Assignment", ["No Supplier Yet", "Existing Supplier", "New Supplier"], key="st_add_sup_mode")
                sup_assignment = None
                if sup_mode == "Existing Supplier":
                    from src.backend.db import list_suppliers
                    sups = list_suppliers()
                    sup_opts = {f"{s['supplier_id']} — {s['supplier_name']}": s["supplier_id"] for s in sups}
                    if sup_opts:
                        sc1, sc2, sc3 = st.columns(3)
                        chosen_lbl = sc1.selectbox("Existing Supplier", list(sup_opts.keys()), key="st_add_ex_sup")
                        ex_price = sc2.number_input("Wholesale Price (LKR)", min_value=0.0, value=float(new_cost or 0.0), step=10.0, key="st_add_ex_price")
                        ex_moq = sc3.number_input("MOQ", min_value=1, value=1, step=1, key="st_add_ex_moq")
                        sup_assignment = {"mode": "existing", "supplier_id": sup_opts[chosen_lbl], "unit_price_lkr": float(ex_price), "moq": int(ex_moq), "in_stock": True}
                    else:
                        st.warning("No existing suppliers found. Switch to 'New Supplier' or 'No Supplier Yet'.")
                elif sup_mode == "New Supplier":
                    ns1, ns2, ns3 = st.columns(3)
                    ns_id = ns1.text_input("New Supplier ID *", placeholder="e.g. SUP-03", key="st_add_ns_id")
                    ns_name = ns2.text_input("Supplier Name *", placeholder="e.g. Lanka Foods", key="st_add_ns_name")
                    ns_days = ns3.text_input("Delivery Days *", placeholder="Monday, Thursday", key="st_add_ns_days")
                    ns4, ns5, ns6 = st.columns(3)
                    ns_lead = ns4.number_input("Lead Time (Days) *", min_value=0, value=2, step=1, key="st_add_ns_lead")
                    ns_price = ns5.number_input("Wholesale Price (LKR) *", min_value=0.0, value=float(new_cost or 0.0), step=10.0, key="st_add_ns_price")
                    ns_moq = ns6.number_input("MOQ *", min_value=1, value=1, step=1, key="st_add_ns_moq")
                    sup_assignment = {
                        "mode": "new",
                        "supplier_id": ns_id,
                        "supplier_name": ns_name,
                        "delivery_days": ns_days,
                        "lead_time_days": int(ns_lead),
                        "unit_price_lkr": float(ns_price),
                        "moq": int(ns_moq),
                        "in_stock": True,
                    }
                if st.button("✅ Confirm & Add to Inventory", type="primary", key="st_confirm_add_inv"):
                    from src.domain.inventory_service import InventoryService
                    add_res = InventoryService().add_inventory_item(
                        product_name=new_name,
                        sku_id=item_draft.get("sku_id") or None,
                        category=new_cat,
                        current_stock=int(new_stk),
                        min_safety_stock=int(new_safe),
                        unit_cost_lkr=float(new_cost),
                        selling_price_lkr=float(new_price),
                        expiry_date=new_exp.strip() or None,
                        supplier_assignment=sup_assignment,
                        actor="streamlit_chat_hitl",
                    )
                    if add_res.status.value in ("FOUND", "ZERO_STOCK"):
                        st.session_state.pending_write_action = None
                        st.success(add_res.message or "Added to inventory.")
                    else:
                        st.error(add_res.message or "Could not add item.")

        csv_export = st.session_state.get("csv_export")
        if csv_export:
            with st.container(border=True):
                st.markdown("#### 📄 Live CSV Export Snapshot")
                st.caption(
                    f"As of: {csv_export.get('as_of') or 'N/A'} | "
                    f"Inventory: {int(csv_export.get('inventory_count') or 0)} SKU rows | "
                    f"Sales: {int(csv_export.get('sales_count') or 0)} rows | 0 Cloud Bytes"
                )
                dl_col1, dl_col2 = st.columns(2)
                with dl_col1:
                    if csv_export.get("inventory_url"):
                        inv_export_rows = list_inventory_items()
                        if inv_export_rows:
                            st.download_button(
                                "📥 Download inventory_live.csv",
                                data=serialize_csv_records(inv_export_rows, INVENTORY_EXPORT_COLUMNS).encode("utf-8"),
                                file_name="inventory_live.csv",
                                mime="text/csv",
                                use_container_width=True,
                                key="st_dl_inventory_live_csv",
                            )
                        else:
                            st.caption("Inventory CSV empty (unavailable).")
                    else:
                        st.caption("Inventory CSV empty (unavailable).")
                with dl_col2:
                    if csv_export.get("sales_url"):
                        sales_export_rows = list_sales_records()
                        if sales_export_rows:
                            st.download_button(
                                "📥 Download sales_live.csv",
                                data=serialize_csv_records(sales_export_rows, SALES_EXPORT_COLUMNS).encode("utf-8"),
                                file_name="sales_live.csv",
                                mime="text/csv",
                                use_container_width=True,
                                key="st_dl_sales_live_csv",
                            )
                        else:
                            st.caption("Sales CSV empty (unavailable).")
                    else:
                        st.caption("Sales CSV empty (unavailable).")

        pending_receipt = st.session_state.get("pending_receipt")
        if pending_receipt and pending_receipt.get("po_id"):
            rcpt_po_id = pending_receipt["po_id"]
            with st.container(border=True):
                st.markdown(f"#### 📦 Confirm Order Receipt: `{rcpt_po_id}`")
                st.caption(
                    f"Status: {pending_receipt.get('status', 'APPROVED')} | "
                    f"Created: {pending_receipt.get('created_at') or 'N/A'}"
                )
                rcpt_adjustments = []
                for item in pending_receipt.get("items", []):
                    sku_id = item["sku_id"]
                    stored_stock = int(item.get("current_stock", 0))
                    ordered_qty = int(item.get("units_ordered", 0))
                    c_info, c_sold, c_recv, c_proj = st.columns([2.2, 1.2, 1.2, 1.4])
                    with c_info:
                        st.markdown(f"**{item.get('product_name', sku_id)}** (`{sku_id}`)")
                        st.caption(f"Stored: {stored_stock} | Ordered: {ordered_qty}")
                    with c_sold:
                        sold_qty = st.number_input(
                            "Sold Since Order",
                            min_value=0,
                            value=int(item.get("sold_since_order", 0)),
                            step=1,
                            key=f"st_rcpt_sold_{rcpt_po_id}_{sku_id}",
                        )
                    with c_recv:
                        recv_qty = st.number_input(
                            "Received Qty",
                            min_value=0,
                            value=int(item.get("received_qty", ordered_qty)),
                            step=1,
                            key=f"st_rcpt_recv_{rcpt_po_id}_{sku_id}",
                        )
                    projected_stock = max(0, stored_stock - int(sold_qty) + int(recv_qty))
                    with c_proj:
                        st.metric("New Stock", f"{projected_stock} units")
                    rcpt_adjustments.append({
                        "sku_id": sku_id,
                        "sold_since_order": int(sold_qty),
                        "received_qty": int(recv_qty),
                    })

                if st.button("✅ Confirm Receipt & Update Stock", type="primary", key=f"st_rcpt_confirm_{rcpt_po_id}"):
                    try:
                        receipt = receive_purchase_order(rcpt_po_id, adjustments=rcpt_adjustments)
                        st.session_state.pending_receipt = None
                        st.session_state.csv_export = None
                        live_inv = list_inventory_items()
                        live_sales = list_sales_records()
                        if live_sales:
                            st.session_state.cached_sales_records = live_sales
                        cached_sales = live_sales or st.session_state.get("cached_sales_records") or (
                            st.session_state.pipeline_state.get("sales_records")
                            if isinstance(st.session_state.pipeline_state, dict)
                            else None
                        )
                        run_cfg = st.session_state.get("active_run_config") or {
                            "budget_lkr": float(budget_lkr),
                            "planning_horizon_days": int(horizon_days),
                            "strict_offline_mode": bool(strict_offline_mode),
                        }
                        if cached_sales:
                            st.session_state.pipeline_state = run_restock_pipeline(
                                budget_lkr=run_cfg["budget_lkr"],
                                inventory_records=live_inv,
                                sales_records=cached_sales,
                                thread_id="streamlit_user_session",
                                planning_horizon_days=run_cfg["planning_horizon_days"],
                                strict_offline_mode=run_cfg["strict_offline_mode"],
                            )
                            st.session_state.po_approved = False
                        elif st.session_state.pipeline_state is not None:
                            st.session_state.pipeline_state["inventory_records"] = live_inv
                            st.session_state.pipeline_state["sales_records"] = live_sales
                        st.session_state.chat_messages.append({
                            "role": "assistant",
                            "content": f"✅ Confirmed receipt of **{receipt['po_id']}** at {receipt['received_at']}. Live inventory updated.",
                        })
                        st.success(f"Order {receipt['po_id']} marked RECEIVED and stock updated!")
                        st.rerun()
                    except (KeyError, OrderConflictError, ValueError) as exc:
                        st.error(f"Could not confirm receipt: {exc}")

    # ---------------- TAB 3: STOCK & DEMAND ----------------
    with tab3:
        st.subheader("Products Running Low")
        if deficits:
            def_rows = []
            for d in deficits:
                rng = d.get("projected_7d_range") or {}
                rng_label = (
                    f"{rng['min']}–{rng['max']} units"
                    if rng.get("min") is not None and rng.get("max") is not None
                    else "—"
                )
                def_rows.append({
                    "Product": d.get("product_name"),
                    "In Stock Now": d.get("current_stock"),
                    "Daily Sales": d.get("daily_velocity"),
                    "Days Until Empty": d.get("days_left"),
                    "Suggested Reorder": d.get("units_needed"),
                    "7d Range": rng_label,
                    "Confidence": _format_confidence_label(d),
                    "Urgency": d.get("urgency"),
                })
            st.dataframe(pd.DataFrame(def_rows), use_container_width=True, hide_index=True)

        st.subheader("7-Day & 30-Day Customer Demand Forecast")
        if demand_trends:
            tr_df = pd.DataFrame(demand_trends).rename(columns={
                "product_name": "Product",
                "trend_direction": "Sales Trend",
                "forecast_7d_units": "Expected Next 7 Days",
                "forecast_30d_units": "Expected Next 30 Days",
                "agent_insight": "What You Should Know"
            })
            st.dataframe(tr_df[["Product", "Sales Trend", "Expected Next 7 Days", "Expected Next 30 Days", "What You Should Know"]], use_container_width=True, hide_index=True)

        if overstock_items:
            st.subheader("Overstocked & Slow-Moving Products")
            ov_df = pd.DataFrame(overstock_items).rename(columns={
                "product_name": "Product",
                "current_stock": "Current Stock",
                "excess_units": "Extra Units",
                "tied_up_capital_lkr": "Cash Tied Up (LKR)",
                "recommendation": "Advice"
            })
            st.dataframe(ov_df[["Product", "Current Stock", "Extra Units", "Cash Tied Up (LKR)", "Advice"]], use_container_width=True, hide_index=True)

        with st.expander("📱 Update Supplier Prices from WhatsApp"):
            wa_msg = st.text_area(
                "Paste supplier WhatsApp message",
                placeholder="e.g. Kumara Wholesale: Milk powder back in stock 1035, Sugar 265, Dhal out of stock",
            )
            if st.button("Preview Changes", key="st_wa_preview_btn"):
                if not wa_msg.strip():
                    st.warning("Please paste a supplier message first.")
                else:
                    ensure_suppliers_seeded("data/sample_suppliers.json")
                    inv_records = state.get("inventory_records", [])
                    parsed = parse_whatsapp_supplier_update(wa_msg, inv_records)
                    if parsed.get("guardrail_blocked"):
                        st.session_state.pop("wa_proposed_updates", None)
                        st.error(parsed.get("error", "Message blocked by safety check."))
                    elif not parsed.get("proposed_updates"):
                        st.session_state.pop("wa_proposed_updates", None)
                        st.info("No matching product updates found in that message.")
                    else:
                        st.session_state.wa_proposed_updates = parsed["proposed_updates"]

            proposed = st.session_state.get("wa_proposed_updates")
            if proposed:
                prev_df = pd.DataFrame(proposed)[
                    ["product_name", "supplier_name", "old_price", "new_price", "new_in_stock"]
                ].rename(columns={
                    "product_name": "Product",
                    "supplier_name": "Supplier",
                    "old_price": "Old Price (LKR)",
                    "new_price": "New Price (LKR)",
                    "new_in_stock": "In Stock",
                })
                st.dataframe(prev_df, use_container_width=True, hide_index=True)
                if st.button("✅ Confirm & Save Prices", key="st_wa_apply_btn"):
                    try:
                        saved = apply_supplier_updates(proposed)
                        st.session_state.pop("wa_proposed_updates", None)
                        st.success(f"Saved {saved} supplier price/stock update(s). Re-run 'Create My Shopping Plan' to recalculate.")
                    except ValueError as exc:
                        st.error(str(exc))

    # ---------------- TAB 4: EXPIRY & DISCOUNTS ----------------
    with tab4:
        st.subheader("Products Nearing Expiry & Suggested Discounts")
        if expiry_alerts:
            promo_text = generate_expiry_promo_whatsapp(expiry_alerts)
            if promo_text:
                with st.expander("📱 Customer WhatsApp Clearance Promo (Ready to Copy)"):
                    st.code(promo_text, language=None)
            for alert in expiry_alerts:
                st.warning(f"**{alert['product_name']}**: {alert['agent_recommendation']}  \n💡 **Promotion Idea:** {alert['promotional_bundle']}")

    # ---------------- TAB 5: PROFIT & PRICES ----------------
    with tab5:
        st.subheader("Product Profit Margins & Selling Price Advice")
        if profitability_report:
            for p in profitability_report:
                if p.get("is_low_profitability"):
                    st.warning(f"💡 **{p['product_name']}**: {p['agent_pricing_advice']}")

            pr_df = pd.DataFrame(profitability_report).rename(columns={
                "product_name": "Product",
                "unit_cost_lkr": "Buying Cost (LKR)",
                "selling_price_lkr": "Selling Price (LKR)",
                "unit_profit_lkr": "Profit per Unit (LKR)",
                "profit_margin_pct": "Profit Margin (%)",
                "recommended_selling_price_lkr": "Suggested Price (LKR)"
            })
            st.dataframe(pr_df[["Product", "Buying Cost (LKR)", "Selling Price (LKR)", "Profit per Unit (LKR)", "Profit Margin (%)", "Suggested Price (LKR)"]], use_container_width=True, hide_index=True)
