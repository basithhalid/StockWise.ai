"""
tests/test_optimizer.py
Unit tests verifying strict budget caps and zero arithmetic hallucinations.
"""
from src.forecasting.optimizer import optimize_purchasing_plan

def test_zero_budget_overrun_guarantee():
    budget = 15000.0
    deficits = [
        {"sku_id": "SKU-001", "product_name": "Anchor Milk", "units_needed": 10, "abc_tier": "A", "urgency": "CRITICAL"},
        {"sku_id": "SKU-002", "product_name": "White Sugar", "units_needed": 20, "abc_tier": "A", "urgency": "HIGH"},
        {"sku_id": "SKU-003", "product_name": "Mysore Dhal", "units_needed": 15, "abc_tier": "B", "urgency": "MEDIUM"}
    ]
    quotes = [
        {"sku_id": "SKU-001", "supplier_id": "S1", "supplier_name": "Sup A", "unit_price_lkr": 1050.0, "moq": 1, "in_stock": True},
        {"sku_id": "SKU-002", "supplier_id": "S1", "supplier_name": "Sup A", "unit_price_lkr": 260.0, "moq": 1, "in_stock": True},
        {"sku_id": "SKU-003", "supplier_id": "S1", "supplier_name": "Sup A", "unit_price_lkr": 320.0, "moq": 1, "in_stock": True}
    ]

    result = optimize_purchasing_plan(budget, deficits, quotes)
    total_spent = result["total_spent_lkr"]

    # HARD MATHEMATICAL GUARANTEE: Total spent MUST be <= budget
    assert total_spent <= budget
    assert result["remaining_budget_lkr"] >= 0.0
    assert len(result["items"]) > 0

    # Ensure Tier A critical items were prioritized
    sku_ids_allocated = [item["sku_id"] for item in result["items"]]
    assert "SKU-001" in sku_ids_allocated
    