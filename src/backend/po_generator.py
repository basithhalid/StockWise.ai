"""
src/backend/po_generator.py
Purchase Order generator: formats structured JSON, Markdown, and tabular outputs.
"""

from typing import Dict, Any
from datetime import datetime


def generate_purchase_order_document(
        optimization_plan: Dict[str, Any],
        rationale: str = ""
) -> Dict[str, Any]:
    """
    Formats the finalized purchase order into a structured document and Markdown report.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    po_id = f"PO-{datetime.now().strftime('%Y%m%d')}-{len(optimization_plan.get('items', []))}"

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

    return {
        "po_id": po_id,
        "created_at": timestamp,
        "budget_limit_lkr": budget,
        "total_spent_lkr": total_spent,
        "remaining_budget_lkr": remaining,
        "items": items,
        "rationale": rationale,
        "markdown_report": markdown_content,
        "status": "PENDING_APPROVAL"
    }