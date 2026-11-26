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


def test_overstock_expiry_trends_and_profitability():
    from src.forecasting.analyzer import (
        detect_overstock_items,
        analyze_demand_trends_and_market_intelligence,
        analyze_expiry_and_waste_risk,
        analyze_profitability_and_pricing,
    )
    inv_df = pd.read_csv("data/sample_inventory.csv")
    sales_df = pd.read_csv("data/sample_sales.csv")

    overstock = detect_overstock_items(inv_df, sales_df, horizon_days=7)
    assert len(overstock) >= 1
    assert any(o["sku_id"] == "SKU-009" for o in overstock)

    trends = analyze_demand_trends_and_market_intelligence(inv_df, sales_df, horizon_days=7)
    assert len(trends) == len(inv_df)
    assert all("forecast_7d_units" in t and "forecast_30d_units" in t for t in trends)

    expiry_alerts = analyze_expiry_and_waste_risk(inv_df, sales_df)
    assert len(expiry_alerts) >= 3
    assert any(e["recommended_discount_pct"] >= 10 for e in expiry_alerts)

    profitability = analyze_profitability_and_pricing(inv_df, sales_df)
    assert len(profitability) == len(inv_df)
    assert any(p["is_low_profitability"] is True for p in profitability)


def test_score_demand_confidence_levels_and_bounds():
    from src.forecasting.analyzer import score_demand_confidence

    high = score_demand_confidence(active_days=14, observed_days=14, daily_velocity=5.0, daily_std=0.5, horizon_days=7)
    assert high["confidence_level"] == "HIGH"
    assert high["confidence_score"] >= 75
    assert high["projected_7d_range"] == {"min": 31.5, "max": 38.5}

    medium = score_demand_confidence(active_days=10, observed_days=14, daily_velocity=5.0, daily_std=2.5, horizon_days=7)
    assert medium["confidence_level"] == "MEDIUM"
    assert 45 <= medium["confidence_score"] < 75

    short_hist = score_demand_confidence(active_days=2, observed_days=14, daily_velocity=5.0, daily_std=0.0, horizon_days=7)
    assert short_hist["confidence_level"] == "LOW"
    assert short_hist["confidence_score"] <= 44

    erratic_low = score_demand_confidence(active_days=4, observed_days=14, daily_velocity=1.0, daily_std=5.0, horizon_days=7)
    assert erratic_low["confidence_level"] == "LOW"
    assert erratic_low["confidence_score"] < 45
    assert erratic_low["projected_7d_range"] == {"min": 0.0, "max": 42.0}

    volatile = score_demand_confidence(active_days=10, observed_days=14, daily_velocity=2.0, daily_std=4.0, horizon_days=7)
    assert volatile["confidence_level"] in ("LOW", "MEDIUM")
    assert volatile["projected_7d_range"]["min"] == 0.0
    assert volatile["projected_7d_range"]["max"] == 42.0

    no_sales = score_demand_confidence(active_days=0, observed_days=14, daily_velocity=0.0, daily_std=0.0, horizon_days=7)
    assert no_sales["confidence_level"] == "LOW"
    assert no_sales["confidence_score"] == 15
    assert no_sales["projected_7d_range"] == {"min": 0.0, "max": 3.5}


def test_deficits_and_trends_include_confidence_fields():
    from src.forecasting.analyzer import analyze_demand_trends_and_market_intelligence

    inv = pd.DataFrame([
        {
            "sku_id": "SKU-STEADY",
            "product_name": "Steady Rice",
            "category": "Staples",
            "current_stock": 5,
            "min_safety_stock": 15,
            "unit_cost_lkr": 200.0,
            "selling_price_lkr": 240.0,
        },
        {
            "sku_id": "SKU-SPARSE",
            "product_name": "Sparse Spice",
            "category": "Spices",
            "current_stock": 2,
            "min_safety_stock": 10,
            "unit_cost_lkr": 100.0,
            "selling_price_lkr": 130.0,
        },
        {
            "sku_id": "SKU-NOSALES",
            "product_name": "Silent Salt",
            "category": "Staples",
            "current_stock": 1,
            "min_safety_stock": 8,
            "unit_cost_lkr": 80.0,
            "selling_price_lkr": 100.0,
        },
    ])
    dates = pd.date_range("2026-11-01", periods=10, freq="D")
    rows = [{"sku_id": "SKU-STEADY", "sale_date": d.strftime("%Y-%m-%d"), "units_sold": 4} for d in dates]
    rows.append({"sku_id": "SKU-SPARSE", "sale_date": "2026-11-10", "units_sold": 8})
    sales = pd.DataFrame(rows)

    deficits = calculate_inventory_deficits(inv, sales, horizon_days=7)
    by_sku = {d["sku_id"]: d for d in deficits}
    assert by_sku["SKU-STEADY"]["confidence_level"] == "HIGH"
    assert by_sku["SKU-STEADY"]["confidence_score"] >= 75
    assert by_sku["SKU-SPARSE"]["confidence_level"] == "LOW"
    assert by_sku["SKU-SPARSE"]["projected_7d_range"]["min"] <= by_sku["SKU-SPARSE"]["projected_7d_demand"] <= by_sku["SKU-SPARSE"]["projected_7d_range"]["max"]
    assert by_sku["SKU-NOSALES"]["confidence_level"] == "LOW"
    assert by_sku["SKU-NOSALES"]["confidence_score"] == 15

    trends = analyze_demand_trends_and_market_intelligence(inv, sales, horizon_days=7)
    t_by_sku = {t["sku_id"]: t for t in trends}
    assert t_by_sku["SKU-STEADY"]["confidence_level"] == "HIGH"
    assert t_by_sku["SKU-SPARSE"]["confidence_level"] == "LOW"
    assert t_by_sku["SKU-SPARSE"]["projected_7d_range"]["min"] <= t_by_sku["SKU-SPARSE"]["projected_7d_range"]["max"]
    assert t_by_sku["SKU-NOSALES"]["confidence_level"] == "LOW"
    assert t_by_sku["SKU-NOSALES"]["confidence_score"] == 15


def test_optimizer_carries_confidence_fields_onto_allocated_items():
    from src.forecasting.optimizer import optimize_purchasing_plan

    inv = pd.DataFrame([
        {
            "sku_id": "SKU-STEADY",
            "product_name": "Steady Rice",
            "category": "Staples",
            "current_stock": 2,
            "min_safety_stock": 10,
            "unit_cost_lkr": 200.0,
            "selling_price_lkr": 240.0,
        },
    ])
    dates = pd.date_range("2026-11-01", periods=10, freq="D")
    sales = pd.DataFrame([{"sku_id": "SKU-STEADY", "sale_date": d.strftime("%Y-%m-%d"), "units_sold": 3} for d in dates])
    deficits = calculate_inventory_deficits(inv, sales, horizon_days=7)
    quotes = [
        {"sku_id": "SKU-STEADY", "supplier_id": "SUP-01", "supplier_name": "Kumara", "unit_price_lkr": 200.0, "moq": 1, "in_stock": True}
    ]
    plan = optimize_purchasing_plan(budget_lkr=10000.0, deficits=deficits, supplier_quotes=quotes)
    assert len(plan["items"]) == 1
    po_item = plan["items"][0]
    assert po_item["confidence_level"] == deficits[0]["confidence_level"]
    assert po_item["confidence_score"] == deficits[0]["confidence_score"]
    assert po_item["projected_7d_range"] == deficits[0]["projected_7d_range"]

    # Synthetic deficit omitting confidence fields should still succeed cleanly
    synthetic_plan = optimize_purchasing_plan(
        budget_lkr=5000.0,
        deficits=[{"sku_id": "SKU-SYN", "product_name": "Synthetic Item", "units_needed": 5, "abc_tier": "A", "urgency": "HIGH"}],
        supplier_quotes=[{"sku_id": "SKU-SYN", "supplier_id": "SUP-01", "supplier_name": "Kumara", "unit_price_lkr": 100.0, "moq": 1, "in_stock": True}],
    )
    assert len(synthetic_plan["items"]) == 1
    assert synthetic_plan["items"][0]["units_ordered"] == 5


def test_score_demand_confidence_handles_nan_and_inf():
    import math
    from src.forecasting.analyzer import score_demand_confidence

    cases = [
        score_demand_confidence(active_days=5, observed_days=14, daily_velocity=float("nan"), daily_std=0.5),
        score_demand_confidence(active_days=10, observed_days=14, daily_velocity=4.0, daily_std=float("nan")),
        score_demand_confidence(active_days=10, observed_days=14, daily_velocity=float("inf"), daily_std=float("inf")),
        score_demand_confidence(active_days=float("nan"), observed_days=float("nan"), daily_velocity=2.0, daily_std=1.0, horizon_days=float("nan")),
    ]
    for res in cases:
        assert isinstance(res["confidence_score"], int)
        assert 0 <= res["confidence_score"] <= 100
        assert res["confidence_level"] in ("HIGH", "MEDIUM", "LOW")
        assert math.isfinite(res["projected_7d_range"]["min"])
        assert math.isfinite(res["projected_7d_range"]["max"])
        assert res["projected_7d_range"]["min"] >= 0.0
        assert res["projected_7d_range"]["max"] >= res["projected_7d_range"]["min"]
