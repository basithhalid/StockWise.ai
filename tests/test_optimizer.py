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


def test_perishability_cap_skips_safe_stock_allows_low_stock():
    budget = 20000.0
    deficits = [
        {"sku_id": "SKU-010", "product_name": "MD Tomato Sauce", "current_stock": 18, "min_safety_stock": 8, "units_needed": 5, "abc_tier": "A", "urgency": "CRITICAL"},
        {"sku_id": "SKU-011", "product_name": "Fresh Curd", "current_stock": 2, "min_safety_stock": 8, "units_needed": 6, "abc_tier": "B", "urgency": "HIGH"},
    ]
    quotes = [
        {"sku_id": "SKU-010", "supplier_id": "SUP-01", "supplier_name": "Kumara", "unit_price_lkr": 370.0, "moq": 4, "in_stock": True},
        {"sku_id": "SKU-011", "supplier_id": "SUP-01", "supplier_name": "Kumara", "unit_price_lkr": 400.0, "moq": 4, "in_stock": True},
    ]
    expiry_alerts = [
        {"sku_id": "SKU-010", "days_to_expiry": 2, "current_stock": 18},
        {"sku_id": "SKU-011", "days_to_expiry": 2, "current_stock": 2},
    ]

    result = optimize_purchasing_plan(budget, deficits, quotes, expiry_alerts=expiry_alerts)
    assert result["total_spent_lkr"] <= budget
    allocated_map = {item["sku_id"]: item for item in result["items"]}

    # SKU-010 is easily affordable (4 * 370 = 1480 <= remaining budget), but skipped due to expiry <= 3d & safe stock met
    assert "SKU-010" not in allocated_map

    # SKU-011 is also expiring <= 3d, but current_stock (2) < min_safety_stock (8) -> allowed to restock
    assert "SKU-011" in allocated_map
    assert allocated_map["SKU-011"]["units_ordered"] == 6


def test_moq_semi_continuous_milp_indicator_enforcement():
    budget = 5000.0
    deficits = [
        {"sku_id": "SKU-001", "product_name": "Anchor Milk", "current_stock": 2, "min_safety_stock": 12, "units_needed": 4, "abc_tier": "A", "urgency": "CRITICAL"},
        {"sku_id": "SKU-006", "product_name": "Maliban Biscuit", "current_stock": 2, "min_safety_stock": 12, "units_needed": 10, "abc_tier": "B", "urgency": "HIGH"},
    ]
    quotes = [
        {"sku_id": "SKU-001", "supplier_id": "SUP-02", "supplier_name": "Pettah", "unit_price_lkr": 1000.0, "moq": 4, "in_stock": True},
        {"sku_id": "SKU-006", "supplier_id": "SUP-01", "supplier_name": "Kumara", "unit_price_lkr": 300.0, "moq": 5, "in_stock": True},
    ]

    result = optimize_purchasing_plan(budget, deficits, quotes)
    assert result["total_spent_lkr"] <= budget
    allocated_map = {item["sku_id"]: item for item in result["items"]}

    # SKU-001 takes 4 units (4000 LKR), leaving 1000 LKR remaining budget
    assert "SKU-001" in allocated_map
    assert allocated_map["SKU-001"]["units_ordered"] == 4

    # SKU-006 passed pre-MILP (units_needed=10 >= moq=5) and 1 unit (300) fits in 1000 LKR,
    # but 5 units (1500) exceeds remaining budget -> 2n MILP indicator forces x=0 instead of partial < MOQ
    assert "SKU-006" not in allocated_map


def test_merchant_feedback_overrides_moq_floor():
    budget = 5000.0
    deficits = [
        {"sku_id": "SKU-001", "product_name": "Anchor Milk", "current_stock": 2, "min_safety_stock": 12, "units_needed": 10, "abc_tier": "A", "urgency": "CRITICAL"},
    ]
    quotes = [
        {"sku_id": "SKU-001", "supplier_id": "SUP-02", "supplier_name": "Pettah", "unit_price_lkr": 1060.0, "moq": 4, "in_stock": True},
    ]

    result = optimize_purchasing_plan(
        budget,
        deficits,
        quotes,
        merchant_feedback="set Anchor Milk to 2 units",
    )
    assert result["total_spent_lkr"] <= budget
    allocated_map = {item["sku_id"]: item for item in result["items"]}
    assert "SKU-001" in allocated_map
    assert allocated_map["SKU-001"]["units_ordered"] == 2
    assert result["total_spent_lkr"] == 2120.0
