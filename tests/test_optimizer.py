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


def test_moq_semi_continuous_enforcement_and_perishability_cap():
    budget = 5000.0
    deficits = [
        {"sku_id": "SKU-001", "product_name": "Anchor Milk", "current_stock": 2, "min_safety_stock": 12, "units_needed": 10, "abc_tier": "A", "urgency": "CRITICAL"},
        {"sku_id": "SKU-006", "product_name": "Maliban Biscuit", "current_stock": 2, "min_safety_stock": 10, "units_needed": 3, "abc_tier": "B", "urgency": "HIGH"},
        {"sku_id": "SKU-010", "product_name": "MD Tomato Sauce", "current_stock": 18, "min_safety_stock": 8, "units_needed": 5, "abc_tier": "C", "urgency": "MEDIUM"},
    ]
    quotes = [
        {"sku_id": "SKU-001", "supplier_id": "SUP-02", "supplier_name": "Pettah", "unit_price_lkr": 1060.0, "moq": 4, "in_stock": True},
        {"sku_id": "SKU-006", "supplier_id": "SUP-01", "supplier_name": "Kumara", "unit_price_lkr": 275.0, "moq": 10, "in_stock": True},
        {"sku_id": "SKU-010", "supplier_id": "SUP-01", "supplier_name": "Kumara", "unit_price_lkr": 370.0, "moq": 4, "in_stock": True},
    ]
    expiry_alerts = [
        {"sku_id": "SKU-010", "days_to_expiry": 2, "current_stock": 18}
    ]

    result = optimize_purchasing_plan(budget, deficits, quotes, expiry_alerts=expiry_alerts)
    assert result["total_spent_lkr"] <= budget
    allocated_map = {item["sku_id"]: item for item in result["items"]}

    # SKU-001 has moq=4 and units_needed=10 -> if ordered, must be >= 4
    assert "SKU-001" in allocated_map
    assert allocated_map["SKU-001"]["units_ordered"] >= 4

    # SKU-006 only needs 3 units, which is < moq (10) -> must NOT violate MOQ by ordering 3
    assert "SKU-006" not in allocated_map

    # SKU-010 has days_to_expiry <= 3 and current_stock (18) >= min_safety_stock (8) -> skipped
    assert "SKU-010" not in allocated_map
