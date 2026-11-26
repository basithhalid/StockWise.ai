"""
src/backend/po_generator.py
Purchase Order generator: formats structured JSON, Markdown, and tabular outputs.
"""

from typing import Dict, Any, List
from datetime import datetime
from uuid import uuid4


def _build_whatsapp_supplier_messages(
    po_id: str, items: List[Dict[str, Any]]
) -> List[Dict[str, str]]:
    """Groups PO line items by supplier into copy-ready WhatsApp dispatch messages."""
    grouped_wa: Dict[str, List[Dict[str, Any]]] = {}
    for item in items:
        sname = str(item.get("supplier_name", "Supplier"))
        grouped_wa.setdefault(sname, []).append(item)

    wa_messages: List[Dict[str, str]] = []
    for sname, s_items in grouped_wa.items():
        lines = [f"Hello {sname}, please confirm this StockWise AI order ({po_id}):"]
        sub_total = 0.0
        for it in s_items:
            lines.append(
                f"- {it['product_name']}: {it['units_ordered']} units @ LKR {it['unit_price_lkr']:,.2f}"
            )
            sub_total += float(it.get("total_cost_lkr", 0.0))
        lines.append(f"Estimated Total: LKR {sub_total:,.2f}. Please reply to confirm delivery.")
        wa_messages.append({"supplier_name": sname, "message": "\n".join(lines)})
    return wa_messages


def generate_purchase_order_document(
        optimization_plan: Dict[str, Any],
        rationale: str = ""
) -> Dict[str, Any]:
    """
    Formats the finalized purchase order into a structured document and Markdown report.
    """
    now = datetime.now()
    timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
    po_id = f"PO-{now.strftime('%Y%m%d-%H%M%S')}-{len(optimization_plan.get('items', []))}-{uuid4().hex[:4]}"

    items = optimization_plan.get("items", [])
    total_spent = optimization_plan.get("total_spent_lkr", 0.0)
    budget = optimization_plan.get("budget_limit_lkr", 0.0)
    remaining = optimization_plan.get("remaining_budget_lkr", 0.0)

    # Generate Markdown Summary
    md_lines = [
        f"# Purchase Order: {po_id}",
        f"**Date:** {timestamp}  ",
        f"**Budget Limit:** LKR {budget:,.2f} | **Total Spent:** LKR {total_spent:,.2f} | **Remaining:** LKR {remaining:,.2f}\n",
        "## Strategic Rationale",
        f"{rationale or 'Optimized for high-velocity FMCG items strictly within budget limit.'}\n",
        "## Allocated Restock Items",
        "| SKU | Product Name | Supplier | Quantity | Unit Price (LKR) | Total (LKR) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: |"
    ]

    for item in items:
        md_lines.append(
            f"| {item['sku_id']} | {item['product_name']} | {item['supplier_name']} | "
            f"{item['units_ordered']} | {item['unit_price_lkr']:,.2f} | {item['total_cost_lkr']:,.2f} |"
        )

    markdown_content = "\n".join(md_lines)
    wa_messages = _build_whatsapp_supplier_messages(po_id, items)

    return {
        "po_id": po_id,
        "created_at": timestamp,
        "budget_limit_lkr": budget,
        "total_spent_lkr": total_spent,
        "remaining_budget_lkr": remaining,
        "items": items,
        "rationale": rationale,
        "markdown_report": markdown_content,
        "whatsapp_supplier_messages": wa_messages,
        "status": "PENDING_APPROVAL"
    }


def generate_expiry_promo_whatsapp(expiry_alerts: List[Dict[str, Any]]) -> str:
    """
    Formats expiring-soon inventory alerts into a customer-facing WhatsApp clearance broadcast.
    """
    if not expiry_alerts:
        return ""

    promo_items = [
        alert for alert in expiry_alerts
        if int(alert.get("days_to_expiry") or 0) > 0
        and 0 < int(alert.get("recommended_discount_pct") or 0) < 100
    ]
    if not promo_items:
        return ""

    lines = ["Fresh Clearance Deals Today! Limited stock available:"]
    for alert in promo_items:
        name = alert.get("product_name", "Item")
        discount_pct = int(alert.get("recommended_discount_pct") or 0)
        discounted_price = float(alert.get("discounted_price_lkr") or 0.0)
        days_left = int(alert.get("days_to_expiry") or 1)
        lines.append(
            f"- {name}: {discount_pct}% OFF -> Now LKR {discounted_price:,.2f} "
            f"(valid for {days_left} day{'s' if days_left != 1 else ''})"
        )
    lines.append("Reply to this message to reserve yours before stocks run out!")
    return "\n".join(lines)