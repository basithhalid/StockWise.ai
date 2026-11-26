"""
src/forecasting/analyzer.py
Deterministic Sales Velocity, ABC Analysis, 7/30-Day Deficit Calculator, Overstock Detection,
Demand Trend & Spike Intelligence, Expiry & Waste Management, and Profit & Pricing Intelligence.
"""

import math
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np


def compute_sales_velocity(
    sales_df: pd.DataFrame,
    days_window: int = 14,
    inventory_df: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """
    Computes daily average sales rate (velocity) and standard deviation per SKU.
    Dynamically bounds window if sales dataset has fewer days than days_window.
    Supports both 'date' and 'sale_date' column names.
    """
    sales_df = sales_df.copy()

    # Normalize date column ('date' or 'sale_date')
    date_col = 'sale_date' if 'sale_date' in sales_df.columns else 'date' if 'date' in sales_df.columns else None
    if date_col is None:
        raise KeyError("sales_df must contain either 'date' or 'sale_date' column.")

    sales_df['parsed_date'] = pd.to_datetime(sales_df[date_col])
    max_date = sales_df['parsed_date'].max()
    min_date = sales_df['parsed_date'].min()

    # Calculate actual observed span in the dataset, capped at days_window
    observed_days = (max_date - min_date).days + 1 if pd.notnull(max_date) and pd.notnull(min_date) else 1
    effective_window = max(1, min(days_window, observed_days))

    cutoff_date = max_date - pd.Timedelta(days=days_window)
    recent_sales = sales_df[sales_df['parsed_date'] >= cutoff_date].copy()

    # Calculate revenue if missing
    if 'total_revenue_lkr' not in recent_sales.columns:
        if inventory_df is not None and 'selling_price_lkr' in inventory_df.columns:
            recent_sales = recent_sales.merge(inventory_df[['sku_id', 'selling_price_lkr']], on='sku_id', how='left')
            recent_sales['total_revenue_lkr'] = recent_sales['units_sold'] * recent_sales['selling_price_lkr'].fillna(100.0)
        else:
            recent_sales['total_revenue_lkr'] = recent_sales['units_sold'] * 100.0

    # Group by sku_id (and product_name if present)
    group_cols = ['sku_id']
    if 'product_name' in recent_sales.columns:
        group_cols.append('product_name')

    grouped = recent_sales.groupby(group_cols).agg(
        total_units_sold=('units_sold', 'sum'),
        total_revenue_lkr=('total_revenue_lkr', 'sum'),
        active_days=('parsed_date', 'nunique'),
        daily_std=('units_sold', 'std'),
        max_daily_units=('units_sold', 'max')
    ).reset_index()

    grouped['daily_std'] = grouped['daily_std'].fillna(0.0).round(2)
    # Velocity = units sold / effective observed window
    grouped['daily_velocity'] = (grouped['total_units_sold'] / effective_window).round(2)
    grouped['observed_days'] = int(effective_window)
    return grouped


def _safe_finite_int(value: Any, default: int, minimum: int) -> int:
    if value is None or isinstance(value, bool):
        return max(minimum, default)
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return max(minimum, default)
    if not math.isfinite(parsed):
        return max(minimum, default)
    return max(minimum, int(parsed))


def _safe_finite_float(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(parsed):
        return default
    return max(0.0, parsed)


def score_demand_confidence(
    active_days: int,
    observed_days: int,
    daily_velocity: float,
    daily_std: float,
    horizon_days: int = 7,
) -> Dict[str, Any]:
    """Computes deterministic demand confidence score (0-100), level, and horizon min/max band."""
    act = _safe_finite_int(active_days, 0, 0)
    obs = _safe_finite_int(observed_days, 1, 1)
    vel = _safe_finite_float(daily_velocity, 0.0)
    std = _safe_finite_float(daily_std, 0.0)
    hz = _safe_finite_int(horizon_days, 7, 1)

    if act <= 0 or vel <= 0.0:
        return {
            "confidence_score": 15,
            "confidence_level": "LOW",
            "projected_7d_range": {
                "min": 0.0,
                "max": round(max(std, 0.5) * hz, 1),
            },
        }

    coverage = min(1.0, act / float(obs))
    cv = std / vel
    stability = 1.0 / (1.0 + cv)
    score = max(0, min(100, int(round(100.0 * (0.45 * coverage + 0.55 * stability)))))

    if act < 3:
        score = min(score, 44)
        level = "LOW"
    elif score >= 75:
        level = "HIGH"
    elif score >= 45:
        level = "MEDIUM"
    else:
        level = "LOW"

    band_min = max(0.0, round((vel - std) * hz, 1))
    band_max = round((vel + std) * hz, 1)
    return {
        "confidence_score": int(score),
        "confidence_level": level,
        "projected_7d_range": {"min": band_min, "max": band_max},
    }


def classify_abc_inventory(velocity_df: pd.DataFrame) -> pd.DataFrame:
    """
    Classifies products into A (top 70% revenue), B (next 20%), C (bottom 10%).
    """
    df = velocity_df.sort_values(by='total_revenue_lkr', ascending=False).copy()
    df['cumulative_revenue'] = df['total_revenue_lkr'].cumsum()
    total_rev = df['total_revenue_lkr'].sum()
    df['revenue_share'] = df['cumulative_revenue'] / (total_rev if total_rev > 0 else 1)

    def get_tier(share):
        if share <= 0.70:
            return 'A'
        elif share <= 0.90:
            return 'B'
        else:
            return 'C'

    df['abc_tier'] = df['revenue_share'].apply(get_tier)
    return df


def calculate_inventory_deficits(
        inventory_df: pd.DataFrame,
        sales_df: pd.DataFrame,
        horizon_days: int = 7
) -> List[Dict[str, Any]]:
    """
    Identifies items that will breach safety stock within horizon_days.
    Deficit = max(0, (safety_stock + projected_sales) - current_stock)
    """
    velocity_df = compute_sales_velocity(sales_df, inventory_df=inventory_df)
    abc_df = classify_abc_inventory(velocity_df)

    merged = pd.merge(
        inventory_df,
        abc_df[['sku_id', 'daily_velocity', 'daily_std', 'active_days', 'observed_days', 'abc_tier']],
        on='sku_id',
        how='left',
    )
    merged['daily_velocity'] = merged['daily_velocity'].fillna(0.5)  # fallback minimal velocity
    merged['daily_std'] = merged['daily_std'].fillna(0.0)
    merged['active_days'] = merged['active_days'].fillna(0).astype(int)
    merged['observed_days'] = merged['observed_days'].fillna(1).astype(int)
    merged['abc_tier'] = merged['abc_tier'].fillna('C')

    deficits = []
    for _, row in merged.iterrows():
        current_stock = int(row['current_stock'])
        safety_stock = int(row['min_safety_stock'])
        velocity = float(row['daily_velocity'])
        daily_std = float(row['daily_std'])
        active_days = int(row['active_days'])
        observed_days = int(row['observed_days'])
        unit_cost = float(row['unit_cost_lkr'])

        projected_demand = velocity * horizon_days
        # Target stock needed to survive horizon while maintaining safety threshold
        target_stock = safety_stock + projected_demand
        net_needed = max(0, int(np.ceil(target_stock - current_stock)))

        # Days of stock left before complete stockout
        days_left = round(current_stock / velocity, 1) if velocity > 0 else 999.0

        if net_needed > 0 or current_stock <= safety_stock:
            conf = score_demand_confidence(
                active_days=active_days,
                observed_days=observed_days,
                daily_velocity=velocity,
                daily_std=daily_std,
                horizon_days=horizon_days,
            )
            deficits.append({
                "sku_id": str(row['sku_id']),
                "product_name": str(row['product_name']),
                "category": str(row['category']),
                "current_stock": int(current_stock),
                "min_safety_stock": int(safety_stock),
                "daily_velocity": float(velocity),
                "days_left": float(days_left),
                "projected_7d_demand": float(round(projected_demand, 1)),
                "horizon_days": int(horizon_days),
                "units_needed": int(net_needed),
                "unit_cost_lkr": float(unit_cost),
                "estimated_cost_lkr": float(round(net_needed * unit_cost, 2)),
                "abc_tier": str(row['abc_tier']),
                "urgency": "CRITICAL" if current_stock == 0 or days_left <= 2 else "HIGH" if current_stock < safety_stock else "MEDIUM",
                "confidence_score": conf["confidence_score"],
                "confidence_level": conf["confidence_level"],
                "projected_7d_range": conf["projected_7d_range"],
            })

    # Sort by urgency and ABC tier
    deficits.sort(key=lambda x: (x['days_left'], 0 if x['abc_tier'] == 'A' else 1))
    return deficits


def detect_overstock_items(
    inventory_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    horizon_days: int = 7
) -> List[Dict[str, Any]]:
    """
    Identifies overstocked and slow-moving products tying up working capital.
    Flags items where current_stock exceeds (min_safety_stock + 2 * projected_demand) or days_of_supply >= 21.
    """
    velocity_df = compute_sales_velocity(sales_df, inventory_df=inventory_df)
    abc_df = classify_abc_inventory(velocity_df)
    merged = pd.merge(inventory_df, abc_df[['sku_id', 'daily_velocity', 'abc_tier']], on='sku_id', how='left')
    merged['daily_velocity'] = merged['daily_velocity'].fillna(0.2)
    merged['abc_tier'] = merged['abc_tier'].fillna('C')

    overstocked = []
    for _, row in merged.iterrows():
        current_stock = int(row['current_stock'])
        safety_stock = int(row['min_safety_stock'])
        velocity = float(row['daily_velocity'])
        unit_cost = float(row['unit_cost_lkr'])

        projected_demand = velocity * horizon_days
        optimal_ceiling = safety_stock + max(projected_demand * 1.5, 4.0)
        days_supply = round(current_stock / velocity, 1) if velocity > 0 else 999.0

        if current_stock > safety_stock and (current_stock > optimal_ceiling or days_supply >= 21.0):
            excess_units = max(1, int(current_stock - np.ceil(safety_stock + projected_demand)))
            tied_capital = round(excess_units * unit_cost, 2)
            overstocked.append({
                "sku_id": str(row['sku_id']),
                "product_name": str(row['product_name']),
                "category": str(row['category']),
                "current_stock": current_stock,
                "min_safety_stock": safety_stock,
                "daily_velocity": velocity,
                "days_of_supply": float(days_supply),
                "excess_units": excess_units,
                "tied_up_capital_lkr": float(tied_capital),
                "abc_tier": str(row['abc_tier']),
                "status": "OVERSTOCKED (Slow-Moving)" if velocity < 1.0 else "OVERSTOCKED",
                "recommendation": f"Pause restocking for {int(min(30, days_supply))} days; free up LKR {tied_capital:,.2f} cash."
            })

    overstocked.sort(key=lambda x: x["tied_up_capital_lkr"], reverse=True)
    return overstocked


def analyze_demand_trends_and_market_intelligence(
    inventory_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    horizon_days: int = 7
) -> List[Dict[str, Any]]:
    """
    Analyzes historical sales patterns, week-over-week demand trends (increasing/decreasing),
    7-day and 30-day forecasts, unusual sales spikes (z-score / peak detection), and seasonal signals.
    """
    df = sales_df.copy()
    date_col = 'sale_date' if 'sale_date' in df.columns else 'date' if 'date' in df.columns else None
    if date_col is None or df.empty:
        return []

    df['parsed_date'] = pd.to_datetime(df[date_col])
    max_date = df['parsed_date'].max()
    observed_span = max(1, int((max_date - df['parsed_date'].min()).days) + 1)

    # Recent 7 days vs Previous 7 days
    w1_cutoff = max_date - pd.Timedelta(days=6)
    w2_cutoff = max_date - pd.Timedelta(days=13)

    recent_7d = df[df['parsed_date'] >= w1_cutoff]
    prev_7d = df[(df['parsed_date'] >= w2_cutoff) & (df['parsed_date'] < w1_cutoff)]

    r_agg = recent_7d.groupby('sku_id')['units_sold'].sum().to_dict()
    p_agg = prev_7d.groupby('sku_id')['units_sold'].sum().to_dict()
    stats_df = df.groupby('sku_id').agg(
        mean_daily=('units_sold', 'mean'),
        std_daily=('units_sold', 'std'),
        max_daily=('units_sold', 'max'),
        active_days=('parsed_date', 'nunique'),
    ).reset_index()
    stats_df['std_daily'] = stats_df['std_daily'].fillna(0.0)
    stats_map = stats_df.set_index('sku_id').to_dict(orient='index')

    trends = []
    for _, row in inventory_df.iterrows():
        sku = str(row['sku_id'])
        name = str(row['product_name'])
        cat = str(row['category'])
        cur_stock = int(row['current_stock'])

        recent_units = float(r_agg.get(sku, 0.0))
        prev_units = float(p_agg.get(sku, 0.0))

        if prev_units > 0:
            wow_change_pct = round(((recent_units - prev_units) / prev_units) * 100.0, 1)
        elif recent_units > 0:
            wow_change_pct = 100.0
        else:
            wow_change_pct = 0.0

        s_info = stats_map.get(sku, {"mean_daily": 0.0, "std_daily": 0.0, "max_daily": 0.0, "active_days": 0})
        mean_d = float(s_info["mean_daily"] or 0.0)
        std_d = float(0.0 if pd.isna(s_info["std_daily"]) else s_info["std_daily"])
        max_d = float(s_info["max_daily"] or 0.0)
        active_days = int(s_info.get("active_days") or 0)

        # Trend direction
        if wow_change_pct >= 12.0:
            trend_dir = "INCREASING"
        elif wow_change_pct <= -12.0:
            trend_dir = "DECREASING"
        else:
            trend_dir = "STABLE"

        # Unusual sales spike detection (max day exceeds mean + 1.8 * std and >= 4 units)
        has_spike = bool(std_d > 0 and max_d >= (mean_d + 1.8 * std_d) and max_d >= 4)
        spike_note = f"Unusual sales surge detected (peak {int(max_d)} units/day vs {mean_d:.1f} avg)" if has_spike else "Normal daily variance"

        # Trend-adjusted daily velocity
        trend_multiplier = max(0.75, min(1.35, 1.0 + (wow_change_pct / 200.0)))
        adj_velocity = round((recent_units / 7.0) * trend_multiplier, 2) if recent_units > 0 else round(mean_d, 2)

        forecast_7d = int(np.ceil(adj_velocity * 7))
        forecast_30d = int(np.ceil(adj_velocity * 30))
        forecast_horizon = int(np.ceil(adj_velocity * horizon_days))
        rec_purchase_qty = max(0, int(np.ceil(row['min_safety_stock'] + forecast_horizon - cur_stock)))

        # Seasonal / Category demand tag
        seasonal_tag = "High Festival/Staple Demand" if cat in ("Staples", "Grains", "Dairy") and wow_change_pct >= 10 else "Steady Year-Round"

        if trend_dir == "INCREASING":
            insight = (
                f"{name} sales increased by {wow_change_pct:+.1f}% vs previous week. "
                f"Recommend ordering {rec_purchase_qty} units for the next {horizon_days} days."
            )
        elif trend_dir == "DECREASING":
            insight = (
                f"{name} sales decreased by {wow_change_pct:.1f}% vs previous week. "
                f"Trim reorder quantity to {rec_purchase_qty} units to avoid overstock."
            )
        else:
            insight = f"{name} demand is stable ({adj_velocity:.1f} units/day); recommended purchase: {rec_purchase_qty} units."

        conf = score_demand_confidence(
            active_days=active_days,
            observed_days=observed_span,
            daily_velocity=adj_velocity,
            daily_std=std_d,
            horizon_days=horizon_days,
        )

        trends.append({
            "sku_id": sku,
            "product_name": name,
            "category": cat,
            "prev_7d_units": int(prev_units),
            "recent_7d_units": int(recent_units),
            "wow_change_pct": float(wow_change_pct),
            "trend_direction": trend_dir,
            "forecast_7d_units": forecast_7d,
            "forecast_30d_units": forecast_30d,
            "forecast_horizon_units": forecast_horizon,
            "recommended_purchase_qty": rec_purchase_qty,
            "unusual_spike_detected": has_spike,
            "anomaly_note": spike_note,
            "seasonal_signal": seasonal_tag,
            "agent_insight": insight,
            "confidence_score": conf["confidence_score"],
            "confidence_level": conf["confidence_level"],
            "projected_7d_range": conf["projected_7d_range"],
        })

    trends.sort(key=lambda x: abs(x["wow_change_pct"]), reverse=True)
    return trends


def analyze_expiry_and_waste_risk(
    inventory_df: pd.DataFrame,
    sales_df: Optional[pd.DataFrame] = None,
    reference_date: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Tracks product expiry dates, generates 7-day / 3-day / 1-day / EXPIRED alerts,
    estimates financial loss (LKR) from unsold expiring stock, recommends markdown discounts,
    and suggests promotional bundles with high-velocity Tier-A staples.
    """
    if 'expiry_date' not in inventory_df.columns:
        return []

    # Determine reference 'today' date from latest sales timestamp or explicit parameter
    if reference_date:
        ref_dt = pd.to_datetime(reference_date)
    elif sales_df is not None and not sales_df.empty:
        date_col = 'sale_date' if 'sale_date' in sales_df.columns else 'date' if 'date' in sales_df.columns else None
        ref_dt = pd.to_datetime(sales_df[date_col]).max() if date_col else pd.Timestamp.now().normalize()
    else:
        ref_dt = pd.Timestamp.now().normalize()

    velocity_map = {}
    if sales_df is not None and not sales_df.empty:
        vel_df = compute_sales_velocity(sales_df, inventory_df=inventory_df)
        velocity_map = vel_df.set_index('sku_id')['daily_velocity'].to_dict()

    alerts = []
    for _, row in inventory_df.iterrows():
        exp_raw = row.get('expiry_date')
        if pd.isna(exp_raw) or not str(exp_raw).strip():
            continue

        exp_dt = pd.to_datetime(str(exp_raw))
        days_to_expiry = int((exp_dt - ref_dt).days)
        sku = str(row['sku_id'])
        name = str(row['product_name'])
        cat = str(row['category'])
        cur_stock = int(row['current_stock'])
        unit_cost = float(row['unit_cost_lkr'])
        sell_price = float(row['selling_price_lkr'])
        velocity = float(velocity_map.get(sku, 0.5))

        # Flag items expiring within 14 days or already expired
        if days_to_expiry <= 14:
            if days_to_expiry <= 0:
                alert_tier = "EXPIRED (Write-Off)"
                discount_pct = 100
                expected_unsold = cur_stock
            elif days_to_expiry <= 1:
                alert_tier = "1-DAY CRITICAL ALERT"
                discount_pct = 30
                expected_unsold = max(1, int(np.ceil(cur_stock - velocity * 1)))
            elif days_to_expiry <= 3:
                alert_tier = "3-DAY HIGH ALERT"
                discount_pct = 20
                expected_unsold = max(1, int(np.ceil(cur_stock - velocity * 3)))
            elif days_to_expiry <= 7:
                alert_tier = "7-DAY WARNING ALERT"
                discount_pct = 10
                expected_unsold = max(1, int(np.ceil(cur_stock - velocity * min(7, max(1, days_to_expiry)))))
            else:
                alert_tier = "14-DAY WATCH"
                discount_pct = 5
                expected_unsold = max(0, int(np.ceil(cur_stock - velocity * days_to_expiry)))

            estimated_loss_lkr = round(expected_unsold * unit_cost, 2)
            discounted_price = round(sell_price * (1.0 - discount_pct / 100.0), 2) if discount_pct < 100 else 0.0

            # Suggest promotional bundle pairing with a fast-moving staple
            bundle_partner = "Ceylonta Black Tea 200g" if cat in ("Dairy", "Snacks") else "Keeri Samba Rice 5kg" if cat == "Groceries" else "White Sugar 1kg"
            bundle_suggestion = (
                f"Remove {cur_stock} expired units from shelf immediately."
                if days_to_expiry <= 0
                else f"Bundle {name} + {bundle_partner} with a {discount_pct}% combo discount (LKR {discounted_price:,.2f}/unit)."
            )

            agent_msg = (
                f"Your {name} stock has {cur_stock} units expired ({abs(days_to_expiry)}d ago). Estimated waste loss: LKR {estimated_loss_lkr:,.2f}."
                if days_to_expiry <= 0
                else f"Your {name} stock has {cur_stock} units expiring within {days_to_expiry} days. "
                     f"I recommend a {discount_pct}% promotional discount (to LKR {discounted_price:,.2f}) to prevent LKR {estimated_loss_lkr:,.2f} in expired stock losses."
            )

            alerts.append({
                "sku_id": sku,
                "product_name": name,
                "category": cat,
                "current_stock": cur_stock,
                "expiry_date": str(exp_raw),
                "days_to_expiry": days_to_expiry,
                "alert_level": alert_tier,
                "recommended_discount_pct": int(discount_pct),
                "discounted_price_lkr": float(discounted_price),
                "at_risk_units": int(expected_unsold),
                "estimated_loss_lkr": float(estimated_loss_lkr),
                "promotional_bundle": bundle_suggestion,
                "agent_recommendation": agent_msg
            })

    alerts.sort(key=lambda x: x["days_to_expiry"])
    return alerts


def analyze_profitability_and_pricing(
    inventory_df: pd.DataFrame,
    sales_df: Optional[pd.DataFrame] = None,
    target_margin_pct: float = 15.0
) -> List[Dict[str, Any]]:
    """
    Calculates individual product profit margins, identifies low-profitability products (<10% margin),
    analyzes purchase cost vs selling price, recommends suitable selling prices, identifies
    profitable product combinations, and estimates the effect of a 5% promotional discount on profit.
    """
    velocity_map = {}
    if sales_df is not None and not sales_df.empty:
        vel_df = compute_sales_velocity(sales_df, inventory_df=inventory_df)
        velocity_map = vel_df.set_index('sku_id')['daily_velocity'].to_dict()

    report = []
    for _, row in inventory_df.iterrows():
        sku = str(row['sku_id'])
        name = str(row['product_name'])
        cat = str(row['category'])
        cost = float(row['unit_cost_lkr'])
        price = float(row['selling_price_lkr'])
        velocity = float(velocity_map.get(sku, 0.5))

        unit_profit = round(price - cost, 2)
        margin_pct = round((unit_profit / price) * 100.0, 2) if price > 0 else 0.0
        weekly_profit_lkr = round(unit_profit * velocity * 7.0, 2)

        is_low_margin = margin_pct < 10.0
        # Recommended selling price to achieve at least target_margin_pct (15%) or preserve current healthy price
        rec_price = round(cost / (1.0 - (target_margin_pct / 100.0)), 2) if is_low_margin else price

        # Effect of a 5% promotional discount on unit profit & margin
        disc_5_price = round(price * 0.95, 2)
        disc_5_unit_profit = round(disc_5_price - cost, 2)
        disc_5_margin_pct = round((disc_5_unit_profit / disc_5_price) * 100.0, 2) if disc_5_price > 0 else 0.0

        # Profitable combo recommendation
        combo_partner = "Anchor Full Cream Milk Powder 400g" if cat in ("Beverages", "Snacks") else "Mysore Dhal 1kg" if cat in ("Grains", "Staples") else "Munchee Super Cream Cracker 500g"
        priority_tier = "HIGH PRIORITY (High Weekly Profit)" if weekly_profit_lkr >= 1500 else "REPRICE NEEDED (Low Margin)" if is_low_margin else "STANDARD"

        if is_low_margin:
            advice = (
                f"Your product ({name}) has a profit margin of only {margin_pct:.1f}%. "
                f"Based on its purchasing cost of LKR {cost:,.2f}, I recommend reviewing its selling price to LKR {rec_price:,.2f} ({target_margin_pct:.0f}% target margin)."
            )
        else:
            advice = (
                f"{name} earns a healthy {margin_pct:.1f}% margin (LKR {unit_profit:,.2f}/unit; LKR {weekly_profit_lkr:,.2f}/week). "
                f"Prioritize restock and pair with {combo_partner}."
            )

        report.append({
            "sku_id": sku,
            "product_name": name,
            "category": cat,
            "unit_cost_lkr": cost,
            "selling_price_lkr": price,
            "unit_profit_lkr": unit_profit,
            "profit_margin_pct": margin_pct,
            "weekly_profit_contribution_lkr": weekly_profit_lkr,
            "is_low_profitability": is_low_margin,
            "recommended_selling_price_lkr": rec_price,
            "profit_after_5pct_discount_lkr": disc_5_unit_profit,
            "margin_after_5pct_discount_pct": disc_5_margin_pct,
            "profitable_combo_pairing": f"{name} + {combo_partner}",
            "priority_recommendation": priority_tier,
            "agent_pricing_advice": advice
        })

    report.sort(key=lambda x: (not x["is_low_profitability"], -x["weekly_profit_contribution_lkr"]))
    return report
