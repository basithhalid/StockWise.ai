"""
tests/test_optimizer.py
Unit tests verifying strict budget caps and zero arithmetic hallucinations.
"""
from src.forecasting.optimizer import optimize_purchasing_plan, extract_standing_rules_from_feedback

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


def test_merchant_rules_enforcement_and_feedback_override():
    deficits = [
        {
            "sku_id": "SKU-A",
            "product_name": "Red Rice",
            "units_needed": 20,
            "abc_tier": "A",
            "urgency": "CRITICAL",
            "current_stock": 0,
            "min_safety_stock": 5,
            "confidence_score": 82,
            "confidence_level": "HIGH",
            "projected_7d_range": {"min": 12.0, "max": 24.0},
        },
        {
            "sku_id": "SKU-B",
            "product_name": "White Sugar",
            "units_needed": 20,
            "abc_tier": "A",
            "urgency": "HIGH",
            "current_stock": 2,
            "min_safety_stock": 5,
        },
    ]
    quotes = [
        {"sku_id": "SKU-A", "supplier_id": "SUP-01", "supplier_name": "Kumara Wholesale", "unit_price_lkr": 200.0, "moq": 2, "in_stock": True},
        {"sku_id": "SKU-A", "supplier_id": "SUP-02", "supplier_name": "Pettah Central", "unit_price_lkr": 240.0, "moq": 2, "in_stock": True},
        {"sku_id": "SKU-B", "supplier_id": "SUP-01", "supplier_name": "Kumara Wholesale", "unit_price_lkr": 150.0, "moq": 2, "in_stock": True},
    ]
    rules = [
        {"sku_id": "SKU-A", "max_order_qty": 8, "preferred_supplier_id": "SUP-02", "blocked_supplier_id": None, "blocked_sku": False, "enabled": True},
        {"sku_id": "SKU-B", "blocked_sku": True, "enabled": True},
    ]

    plan = optimize_purchasing_plan(budget_lkr=10000.0, deficits=deficits, supplier_quotes=quotes, merchant_rules=rules)
    items_by_sku = {it["sku_id"]: it for it in plan["items"]}
    assert "SKU-B" not in items_by_sku
    assert items_by_sku["SKU-A"]["units_ordered"] == 8
    assert items_by_sku["SKU-A"]["supplier_id"] == "SUP-02"
    assert items_by_sku["SKU-A"]["confidence_score"] == 82
    assert items_by_sku["SKU-A"]["confidence_level"] == "HIGH"
    assert items_by_sku["SKU-A"]["projected_7d_range"] == {"min": 12.0, "max": 24.0}
    assert len(plan["applied_rules"]) >= 2

    # Explicit one-off feedback overrides standing max_order_qty for SKU-A
    override_plan = optimize_purchasing_plan(
        budget_lkr=10000.0,
        deficits=deficits,
        supplier_quotes=quotes,
        merchant_feedback="set Red Rice to 12 units",
        merchant_rules=rules,
    )
    override_by_sku = {it["sku_id"]: it for it in override_plan["items"]}
    assert override_by_sku["SKU-A"]["units_ordered"] == 12


def test_merchant_rules_blocked_supplier_and_preferred_fallback():
    deficits = [
        {"sku_id": "SKU-A", "product_name": "Red Rice", "units_needed": 10, "abc_tier": "A", "urgency": "CRITICAL"},
        {"sku_id": "SKU-B", "product_name": "White Sugar", "units_needed": 10, "abc_tier": "A", "urgency": "HIGH"},
        {"sku_id": "SKU-C", "product_name": "Mysore Dhal", "units_needed": 10, "abc_tier": "B", "urgency": "MEDIUM"},
    ]
    quotes = [
        # SKU-A: SUP-01 is cheaper but blocked -> must use SUP-02
        {"sku_id": "SKU-A", "supplier_id": "SUP-01", "supplier_name": "Kumara Wholesale", "unit_price_lkr": 100.0, "moq": 2, "in_stock": True},
        {"sku_id": "SKU-A", "supplier_id": "SUP-02", "supplier_name": "Pettah Central", "unit_price_lkr": 150.0, "moq": 2, "in_stock": True},
        # SKU-B: preferred SUP-02 is out of stock -> fallback to cheapest feasible SUP-01
        {"sku_id": "SKU-B", "supplier_id": "SUP-01", "supplier_name": "Kumara Wholesale", "unit_price_lkr": 120.0, "moq": 2, "in_stock": True},
        {"sku_id": "SKU-B", "supplier_id": "SUP-02", "supplier_name": "Pettah Central", "unit_price_lkr": 110.0, "moq": 2, "in_stock": False},
        # SKU-C: only supplier is blocked -> skipped cleanly
        {"sku_id": "SKU-C", "supplier_id": "SUP-01", "supplier_name": "Kumara Wholesale", "unit_price_lkr": 130.0, "moq": 2, "in_stock": True},
    ]
    rules = [
        {"sku_id": "SKU-A", "blocked_supplier_id": "SUP-01", "enabled": True},
        {"sku_id": "SKU-B", "preferred_supplier_id": "SUP-02", "enabled": True},
        {"sku_id": "SKU-C", "blocked_supplier_id": "SUP-01", "enabled": True},
    ]
    plan = optimize_purchasing_plan(budget_lkr=20000.0, deficits=deficits, supplier_quotes=quotes, merchant_rules=rules)
    items_by_sku = {it["sku_id"]: it for it in plan["items"]}
    assert items_by_sku["SKU-A"]["supplier_id"] == "SUP-02"
    assert items_by_sku["SKU-B"]["supplier_id"] == "SUP-01"
    assert "SKU-C" not in items_by_sku
    assert any(r["sku_id"] == "SKU-B" and "fallback" in r["action"] for r in plan["applied_rules"])
    assert any(r["sku_id"] == "SKU-C" and "blocked" in r["action"] for r in plan["applied_rules"])

    empty_plan = optimize_purchasing_plan(budget_lkr=0.0, deficits=deficits, supplier_quotes=quotes, merchant_rules=rules)
    assert empty_plan["applied_rules"] == []


def test_extract_standing_rules_from_feedback():
    inventory = [
        {"sku_id": "SKU-002", "product_name": "White Sugar 1kg"},
        {"sku_id": "SKU-004", "product_name": "Keeri Samba Rice 5kg"},
        {"sku_id": "SKU-005", "product_name": "Farm Fresh Eggs"},
    ]
    quotes = [
        {"supplier_id": "SUP-01", "supplier_name": "Kumara Wholesale Distributors"},
        {"supplier_id": "SUP-02", "supplier_name": "Pettah Central Traders"},
    ]
    rules = extract_standing_rules_from_feedback(
        "cap Farm Fresh Eggs at 15, never order White Sugar, prefer Pettah Central for Eggs",
        inventory_records=inventory,
        supplier_quotes=quotes,
    )
    by_sku = {r["sku_id"]: r for r in rules}
    assert by_sku["SKU-005"]["max_order_qty"] == 15
    assert by_sku["SKU-005"]["preferred_supplier_id"] == "SUP-02"
    assert by_sku["SKU-005"].get("blocked_sku", False) is False
    assert by_sku["SKU-002"]["blocked_sku"] is True

    # Supplier-level block/avoid must NOT mark the SKU as blocked_sku=True
    sup_rules = extract_standing_rules_from_feedback(
        "avoid Kumara for Sugar; block SUP-01 for Rice; limit Rice to 6",
        inventory_records=inventory,
        supplier_quotes=quotes,
    )
    sup_by_sku = {r["sku_id"]: r for r in sup_rules}
    assert sup_by_sku["SKU-002"]["blocked_supplier_id"] == "SUP-01"
    assert sup_by_sku["SKU-002"].get("blocked_sku", False) is False
    assert sup_by_sku["SKU-004"]["blocked_supplier_id"] == "SUP-01"
    assert sup_by_sku["SKU-004"]["max_order_qty"] == 6
    assert sup_by_sku["SKU-004"].get("blocked_sku", False) is False

    # Standalone SKU block still sets blocked_sku=True
    sku_block = extract_standing_rules_from_feedback(
        "block White Sugar",
        inventory_records=inventory,
        supplier_quotes=quotes,
    )
    assert len(sku_block) == 1
    assert sku_block[0]["sku_id"] == "SKU-002"
    assert sku_block[0]["blocked_sku"] is True


def test_fix_round_1_extraction_and_optimizer_edge_cases():
    inventory = [
        {"sku_id": "SKU-002", "product_name": "White Sugar 1kg"},
        {"sku_id": "SKU-004", "product_name": "Keeri Samba Rice 5kg"},
    ]
    quotes = [
        {"sku_id": "SKU-002", "supplier_id": "SUP-01", "supplier_name": "Kumara Wholesale Distributors", "unit_price_lkr": 255.0, "moq": 5, "in_stock": True},
        {"sku_id": "SKU-002", "supplier_id": "SUP-02", "supplier_name": "Pettah Central Traders", "unit_price_lkr": 260.0, "moq": 2, "in_stock": True},
    ]

    # 1. Digits inside SKU-002 / SUP-01 must NOT be captured as cap quantity
    sku_id_cap = extract_standing_rules_from_feedback(
        "limit SKU-002 to 10",
        inventory_records=inventory,
        supplier_quotes=quotes,
    )
    assert len(sku_id_cap) == 1
    assert sku_id_cap[0]["sku_id"] == "SKU-002"
    assert sku_id_cap[0]["max_order_qty"] == 10

    sup_id_cap = extract_standing_rules_from_feedback(
        "cap SUP-01 Rice at 10",
        inventory_records=inventory,
        supplier_quotes=quotes,
    )
    assert len(sup_id_cap) == 1
    assert sup_id_cap[0]["sku_id"] == "SKU-004"
    assert sup_id_cap[0]["max_order_qty"] == 10

    # 2. Unmatched supplier in "block <supplier> for <product>" must NOT set blocked_sku=True
    unknown_sup_block = extract_standing_rules_from_feedback(
        "block Unknown Traders for White Sugar",
        inventory_records=inventory,
        supplier_quotes=quotes,
    )
    assert all(r.get("blocked_sku", False) is False for r in unknown_sup_block)

    # 3. Word-boundary matching: "lower the price of Sugar" must NOT match Rice
    price_phrase = extract_standing_rules_from_feedback(
        "lower the price of White Sugar",
        inventory_records=inventory,
        supplier_quotes=quotes,
    )
    assert all(r["sku_id"] != "SKU-004" for r in price_phrase)

    # 4. "never order White Sugar" immediately excludes SKU-002 even when blocked_sku=True rule also exists
    deficits = [
        {"sku_id": "SKU-002", "product_name": "White Sugar 1kg", "units_needed": 10, "abc_tier": "A", "urgency": "CRITICAL"},
        {"sku_id": "SKU-004", "product_name": "Keeri Samba Rice 5kg", "units_needed": 10, "abc_tier": "A", "urgency": "HIGH"},
    ]
    all_quotes = quotes + [
        {"sku_id": "SKU-004", "supplier_id": "SUP-01", "supplier_name": "Kumara Wholesale Distributors", "unit_price_lkr": 1400.0, "moq": 2, "in_stock": True},
    ]
    block_plan = optimize_purchasing_plan(
        budget_lkr=30000.0,
        deficits=deficits,
        supplier_quotes=all_quotes,
        merchant_feedback="never order White Sugar",
        merchant_rules=[{"sku_id": "SKU-002", "blocked_sku": True, "enabled": True}],
    )
    assert all(it["sku_id"] != "SKU-002" for it in block_plan["items"])

    # 5. "prefer Pettah Central for White Sugar" must NOT override standing max_order_qty=6
    pref_plan = optimize_purchasing_plan(
        budget_lkr=30000.0,
        deficits=deficits,
        supplier_quotes=all_quotes,
        merchant_feedback="prefer Pettah Central for White Sugar",
        merchant_rules=[{"sku_id": "SKU-002", "max_order_qty": 6, "preferred_supplier_id": "SUP-02", "enabled": True}],
    )
    sugar_items = [it for it in pref_plan["items"] if it["sku_id"] == "SKU-002"]
    assert len(sugar_items) == 1
    assert sugar_items[0]["units_ordered"] == 6
    assert sugar_items[0]["supplier_id"] == "SUP-02"

    # 6. Preferred-supplier MOQ/stockout fallback selects cheapest FEASIBLE quote (sorted_quotes[1])
    fallback_deficits = [
        {"sku_id": "SKU-X", "product_name": "Special Tea", "units_needed": 4, "abc_tier": "A", "urgency": "HIGH"},
    ]
    fallback_quotes = [
        {"sku_id": "SKU-X", "supplier_id": "SUP-03", "supplier_name": "High MOQ Cheap", "unit_price_lkr": 100.0, "moq": 6, "in_stock": True},
        {"sku_id": "SKU-X", "supplier_id": "SUP-01", "supplier_name": "Feasible Backup", "unit_price_lkr": 120.0, "moq": 2, "in_stock": True},
        {"sku_id": "SKU-X", "supplier_id": "SUP-02", "supplier_name": "Preferred OOS", "unit_price_lkr": 95.0, "moq": 2, "in_stock": False},
    ]
    fb_plan = optimize_purchasing_plan(
        budget_lkr=5000.0,
        deficits=fallback_deficits,
        supplier_quotes=fallback_quotes,
        merchant_rules=[{"sku_id": "SKU-X", "preferred_supplier_id": "SUP-02", "enabled": True}],
    )
    assert len(fb_plan["items"]) == 1
    assert fb_plan["items"][0]["supplier_id"] == "SUP-01"
    assert fb_plan["items"][0]["units_ordered"] == 4


def test_cap_phrasing_no_more_than_and_removed_sku_applied_rules_and_range_copy():
    deficits = [
        {
            "sku_id": "SKU-001",
            "product_name": "Anchor Full Cream Milk Powder 400g",
            "units_needed": 15,
            "abc_tier": "A",
            "urgency": "CRITICAL",
            "projected_7d_range": {"min": 10.0, "max": 18.0},
        },
        {
            "sku_id": "SKU-002",
            "product_name": "White Sugar 1kg",
            "units_needed": 15,
            "abc_tier": "A",
            "urgency": "HIGH",
        },
    ]
    quotes = [
        {"sku_id": "SKU-001", "supplier_id": "SUP-02", "supplier_name": "Pettah Central", "unit_price_lkr": 1060.0, "moq": 4, "in_stock": True},
        {"sku_id": "SKU-002", "supplier_id": "SUP-01", "supplier_name": "Kumara Wholesale", "unit_price_lkr": 255.0, "moq": 5, "in_stock": True},
    ]
    prev_alloc = [{"sku_id": "SKU-001", "units_ordered": 10}]

    # "no more than 8 Anchor Milk" must cap at <= 8 (NOT 10 + 8 = 18), both with and without standing rule
    for rules in (None, [{"sku_id": "SKU-001", "max_order_qty": 8, "enabled": True}]):
        plan = optimize_purchasing_plan(
            budget_lkr=30000.0,
            deficits=deficits,
            supplier_quotes=quotes,
            merchant_feedback="no more than 8 Anchor Milk",
            previous_allocations=prev_alloc,
            merchant_rules=rules,
        )
        milk_items = [it for it in plan["items"] if it["sku_id"] == "SKU-001"]
        assert len(milk_items) == 1
        assert milk_items[0]["units_ordered"] <= 8

    # "max 6 Anchor Milk" and "at most 6 Anchor Milk" also cap cleanly
    for phrase in ("max 6 Anchor Milk", "at most 6 Anchor Milk"):
        capped = optimize_purchasing_plan(
            budget_lkr=30000.0,
            deficits=deficits,
            supplier_quotes=quotes,
            merchant_feedback=phrase,
            previous_allocations=prev_alloc,
        )
        milk = [it for it in capped["items"] if it["sku_id"] == "SKU-001"]
        assert len(milk) == 1
        assert milk[0]["units_ordered"] <= 6

    # Removing a SKU that also has a standing max_order_qty rule must NOT emit a spurious max_order_qty entry
    removed_plan = optimize_purchasing_plan(
        budget_lkr=30000.0,
        deficits=deficits,
        supplier_quotes=quotes,
        merchant_feedback="remove White Sugar",
        merchant_rules=[{"sku_id": "SKU-002", "max_order_qty": 8, "enabled": True}],
    )
    assert all(it["sku_id"] != "SKU-002" for it in removed_plan["items"])
    assert not any(
        r["sku_id"] == "SKU-002" and r["action"] == "max_order_qty"
        for r in removed_plan["applied_rules"]
    )

    # projected_7d_range on allocated items must be a shallow copy, not aliased to deficit dict
    milk_out = [it for it in removed_plan["items"] if it["sku_id"] == "SKU-001"][0]
    milk_out["projected_7d_range"]["min"] = 999.0
    assert deficits[0]["projected_7d_range"]["min"] == 10.0


def test_critical_high_price_sku_not_starved_by_cheap_sku(tmp_path):
    """Critical high-ticket SKUs (e.g. Milk Powder) must not be starved at LKR 30k by cheap staples, and multi-supplier POs must mix SUP-01 and SUP-02."""
    import json
    import pandas as pd
    from pathlib import Path
    from src.forecasting.analyzer import calculate_inventory_deficits, analyze_expiry_and_waste_risk

    root = Path(__file__).resolve().parent.parent
    inv_df = pd.read_csv(root / "data" / "sample_inventory.csv")
    sales_df = pd.read_csv(root / "data" / "sample_sales.csv")
    deficits = calculate_inventory_deficits(inv_df, sales_df, horizon_days=7)
    expiry = analyze_expiry_and_waste_risk(inv_df, sales_df)

    with open(root / "data" / "sample_suppliers.json", "r", encoding="utf-8") as f:
        sup_data = json.load(f)
    quotes = []
    for s in sup_data["suppliers"]:
        for sku_id, q in s["items"].items():
            quotes.append({
                "supplier_id": s["supplier_id"],
                "supplier_name": s["supplier_name"],
                "lead_time_days": s["lead_time_days"],
                "sku_id": sku_id,
                "unit_price_lkr": q["unit_price_lkr"],
                "moq": q["moq"],
                "in_stock": q["in_stock"],
            })

    plan = optimize_purchasing_plan(30000.0, deficits, quotes, expiry_alerts=expiry)
    assert plan["total_spent_lkr"] <= 30000.0
    by_sku = {it["sku_id"]: it for it in plan["items"]}
    assert "SKU-001" in by_sku, f"Expected urgent SKU-001 Anchor Milk in PO, got {list(by_sku)}"
    assert "SKU-002" in by_sku, f"Expected urgent SKU-002 White Sugar in PO, got {list(by_sku)}"
    assert by_sku["SKU-001"]["supplier_id"] == "SUP-02"
    assert len({it["supplier_id"] for it in plan["items"]}) >= 2
