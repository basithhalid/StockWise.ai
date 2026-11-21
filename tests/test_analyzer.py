"""
tests/test_analyzer.py
Unit tests for sales velocity and 7-day deficit calculation.
"""
import pandas as pd
from src.forecasting.analyzer import calculate_inventory_deficits


def test_inventory_deficit_detection():
    # Synthetic inventory where SKU-001 has only 2 units left against 12 safety stock
    inv_df = pd.DataFrame([{
        "sku_id": "SKU-001",
        "product_name": "Anchor Milk Powder 400g",
        "category": "Dairy",
        "current_stock": 2,
        "min_safety_stock": 12,
        "unit_cost_lkr": 1050.0,
        "selling_price_lkr": 1180.0
    }])

    # 3 days of sales history selling 2 units/day (velocity = 2 units/day)
    sales_df = pd.DataFrame([
        {"sku_id": "SKU-001", "product_name": "Anchor Milk Powder 400g", "units_sold": 2, "total_revenue_lkr": 2360.0,
         "sale_date": "2026-11-20"},
        {"sku_id": "SKU-001", "product_name": "Anchor Milk Powder 400g", "units_sold": 2, "total_revenue_lkr": 2360.0,
         "sale_date": "2026-11-21"},
    ])

    deficits = calculate_inventory_deficits(inv_df, sales_df, horizon_days=7)
    assert len(deficits) == 1
    item = deficits[0]
    assert item["sku_id"] == "SKU-001"
    # Target = 12 (safety) + 7*velocity - 2 current stock
    assert item["units_needed"] > 0
    assert item["urgency"] == "CRITICAL"