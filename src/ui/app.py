"""
src/ui/app.py
Streamlit Web Application & Human-in-the-Loop Dashboard for StockWise AI.
"""

import sys
from pathlib import Path

# Add project root and src to sys.path
SRC_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = SRC_DIR.parent
for p in [str(SRC_DIR), str(ROOT_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import streamlit as st
import pandas as pd
import json

from src.agent.runner import run_restock_pipeline, resume_pipeline_with_approval
from src.agent.guardrails import validate_budget_bounds
from src.backend.db import init_db, seed_suppliers_from_json
from src.agent.orchestrator import answer_merchant_query

# Page Configuration
st.set_page_config(
    page_title="StockWise AI | Restock Assistant",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .badge-critical { color: #dc2626; font-weight: bold; }
    .badge-high { color: #ea580c; font-weight: bold; }
    .badge-medium { color: #0284c7; }
</style>
""", unsafe_allow_html=True)

# Session State Initialization
if "pipeline_state" not in st.session_state:
    st.session_state.pipeline_state = None
if "po_approved" not in st.session_state:
    st.session_state.po_approved = False
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        {
            "role": "assistant",
            "content": "👋 **Hello! I am your StockWise AI Assistant.**\n\nAsk me anything about your current inventory, supplier price comparisons, or why certain restock quantities were chosen!"
        }
    ]

# ---------------------------------------------------------
# Sidebar: Configuration & Data Ingestion
# ---------------------------------------------------------
with st.sidebar:
    st.title("📦 StockWise AI")
    st.caption("Autonomous Procurement & Restock Agent for SMEs")
    st.divider()

    st.subheader("1. Restock Parameters")
    budget_lkr = st.number_input(
        "Available Budget (LKR)",
        min_value=1000.0,
        max_value=1000000.0,
        value=30000.0,
        step=1000.0,
        help="Strict upper limit for the replenishment cycle."
    )
    horizon_days = st.slider("Planning Horizon (Days)", min_value=3, max_value=30, value=7)

    st.divider()
    st.subheader("2. Store Datasets")

    uploaded_inv = st.file_uploader("Current Stock (CSV)", type=["csv"])
    uploaded_sales = st.file_uploader("Sales History (CSV)", type=["csv"])

    use_sample_data = st.checkbox("Use bundled sample retail data", value=True)

    if st.button("🚀 Run Autonomous Restock Analysis", type="primary", use_container_width=True):
        st.session_state.po_approved = False
        with st.spinner("Analyzing store velocity, sourcing vendors & optimizing budget..."):
            try:
                # Load inventory
                if uploaded_inv is not None:
                    inv_df = pd.read_csv(uploaded_inv)
                elif use_sample_data:
                    inv_df = pd.read_csv("data/sample_inventory.csv")
                else:
                    st.error("Please upload or enable sample inventory CSV.")
                    st.stop()

                # Load sales
                if uploaded_sales is not None:
                    sales_df = pd.read_csv(uploaded_sales)
                elif use_sample_data:
                    sales_df = pd.read_csv("data/sample_sales.csv")
                else:
                    st.error("Please upload or enable sample sales CSV.")
                    st.stop()

                # Seed DB if not present
                init_db()
                seed_suppliers_from_json("data/sample_suppliers.json")

                # Execute LangGraph Pipeline up to Human Approval Gate
                state_output = run_restock_pipeline(
                    budget_lkr=budget_lkr,
                    inventory_records=inv_df.to_dict(orient="records"),
                    sales_records=sales_df.to_dict(orient="records"),
                    thread_id="streamlit_user_session"
                )
                st.session_state.pipeline_state = state_output
                st.success("Analysis complete! Review the draft purchase order below.")

            except Exception as e:
                st.error(f"Error executing restock pipeline: {str(e)}")

# ---------------------------------------------------------
# Main Panel: Results & Human-in-the-Loop Gate
# ---------------------------------------------------------
st.title("🛒 Inventory Restock Intelligence Dashboard")

state = st.session_state.pipeline_state

if not state:
    st.info("👈 Set your purchasing budget and click **'Run Autonomous Restock Analysis'** in the sidebar to begin.")
else:
    deficits = state.get("deficits", [])
    quotes = state.get("supplier_quotes", [])
    allocated_items = state.get("optimized_items", [])
    total_spent = state.get("total_allocated_cost", 0.0)
    rationale = state.get("agent_rationale", "")
    po_draft = state.get("final_purchase_order", {})

    # Top Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Deficit SKUs", len(deficits))
    with col2:
        critical_count = sum(1 for d in deficits if d.get("urgency") == "CRITICAL")
        st.metric("Critical Stockouts (<2d)", critical_count)
    with col3:
        st.metric("Budget Limit", f"LKR {budget_lkr:,.2f}")
    with col4:
        st.metric("Optimized Allocation", f"LKR {total_spent:,.2f}",
                  delta=f"-LKR {budget_lkr - total_spent:,.2f} remaining")

    st.divider()

    # Tabs for structured review
    tab1, tab2, tab3, tab4 = st.tabs([
        "📋 Purchase Order Approval (HITL)",
        "🔍 Demand & Deficit Analytics",
        "🏢 Supplier Sourcing & Terms",
        "💬 Ask StockWise Copilot"
    ])

    # ---------------- TAB 1: HUMAN-IN-THE-LOOP APPROVAL ----------------
    with tab1:
        st.subheader("Human-in-the-Loop Review Gate")

        # Strategic Rationale from Gemini
        if rationale:
            st.info(f"💡 **Agent Restock Rationale:**\n\n{rationale}")

        # Budget Progress
        progress_val = min(1.0, total_spent / budget_lkr) if budget_lkr > 0 else 0.0
        st.progress(progress_val, text=f"Budget Allocated: LKR {total_spent:,.2f} of LKR {budget_lkr:,.2f}")

        # Draft Items Table
        if allocated_items:
            po_df = pd.DataFrame(allocated_items)
            display_cols = ["sku_id", "product_name", "supplier_name", "units_ordered", "unit_price_lkr",
                            "total_cost_lkr"]
            st.dataframe(po_df[display_cols], use_container_width=True)

            # Approval & Replanning Actions
            col_app, col_mod = st.columns([1, 1])

            with col_app:
                if st.button("✅ Approve Purchase Order", type="primary", use_container_width=True):
                    final_state = resume_pipeline_with_approval(approved=True, thread_id="streamlit_user_session")
                    st.session_state.pipeline_state = final_state
                    st.session_state.po_approved = True
                    st.success("🎉 Purchase Order APPROVED and finalized!")

            with col_mod:
                replan_note = st.text_input("Modification Instructions (if rejecting):",
                                            placeholder="e.g. Prioritize more Dhal, reduce Rice")
                if st.button("🔄 Request Re-plan / Re-allocate", use_container_width=True):
                    if replan_note:
                        with st.spinner("Re-optimizing budget with your feedback..."):
                            replan_state = resume_pipeline_with_approval(approved=False, rejection_reason=replan_note,
                                                                         thread_id="streamlit_user_session")
                            st.session_state.pipeline_state = replan_state
                            st.rerun()
                    else:
                        st.warning("Please enter feedback before requesting a re-plan.")

            # PO Export Section
            if st.session_state.po_approved or po_draft.get("status") == "APPROVED":
                st.success("✅ Order is locked and approved.")
                st.download_button(
                    "📥 Download Purchase Order (Markdown)",
                    data=po_draft.get("markdown_report", ""),
                    file_name=f"{po_draft.get('po_id', 'PO')}.md",
                    mime="text/markdown"
                )
                st.download_button(
                    "📥 Download Purchase Order (JSON)",
                    data=json.dumps(po_draft, indent=2),
                    file_name=f"{po_draft.get('po_id', 'PO')}.json",
                    mime="application/json"
                )
        else:
            st.warning("No items allocated within the current budget constraints.")

    # ---------------- TAB 2: DEFICIT ANALYTICS ----------------
    with tab2:
        st.subheader("7-Day Projected Inventory Deficits")
        if deficits:
            def_df = pd.DataFrame(deficits)
            st.dataframe(def_df[["sku_id", "product_name", "current_stock", "min_safety_stock", "daily_velocity",
                                 "days_left", "units_needed", "abc_tier", "urgency"]], use_container_width=True)
        else:
            st.info("No deficits detected.")

    # ---------------- TAB 3: SUPPLIER SOURCING ----------------
    with tab3:
        st.subheader("Multi-Vendor Quotes & Stock Availability")
        if quotes:
            q_df = pd.DataFrame(quotes)
            st.dataframe(q_df[["sku_id", "supplier_name", "unit_price_lkr", "moq", "lead_time_days", "in_stock"]],
                         use_container_width=True)

        st.subheader("ChromaDB Supplier Terms & Policies")
        pdf_terms = state.get("supplier_pdf_terms", [])
        if pdf_terms:
            for term in pdf_terms:
                st.markdown(f"- {term}")
        else:
            st.caption("Standard payment: Cash on delivery / 7-day credit for verified retail partners.")

    # ---------------- TAB 4: INTERACTIVE CHATBOT ----------------
    with tab4:
        st.subheader("💬 StockWise Conversational Copilot")
        st.caption("Ask questions about item velocities, vendor stockouts, or budget trade-offs.")

        # Display chat messages from history
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Chat Input
        if user_query := st.chat_input("Ask a question about your inventory or replenishment plan..."):
            # Display user message
            st.session_state.chat_history.append({"role": "user", "content": user_query})
            with st.chat_message("user"):
                st.markdown(user_query)

            # Generate assistant response
            with st.chat_message("assistant"):
                with st.spinner("Analyzing store context..."):
                    bot_reply = answer_merchant_query(
                        user_query=user_query,
                        current_state=state,
                        chat_history=st.session_state.chat_history
                    )
                    st.markdown(bot_reply)

            st.session_state.chat_history.append({"role": "assistant", "content": bot_reply})