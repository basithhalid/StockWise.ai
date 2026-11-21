"""
src/forecasting/analyzer.py
Deterministic Sales Velocity, ABC Analysis, and 7-Day Deficit Calculator.
"""

from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np


def compute_sales_velocity(sales_df: pd.DataFrame, days_window: int = 14) -> pd.DataFrame:
    """
    Computes daily average sales rate (velocity) and standard deviation per SKU.
    Dynamically bounds window if sales dataset has fewer days than days_window.
    """
    sales_df = sales_df.copy()
    sales_df['sale_date'] = pd.to_datetime(sales_df['sale_date'])
    max_date = sales_df['sale_date'].max()
    min_date = sales_df['sale_date'].min()

    # Calculate actual observed span in the dataset, capped at days_window
    observed_days = (max_date - min_date).days + 1 if pd.notnull(max_date) and pd.notnull(min_date) else 1
    effective_window = max(1, min(days_window, observed_days))

    cutoff_date = max_date - pd.Timedelta(days=days_window)
    recent_sales = sales_df[sales_df['sale_date'] >= cutoff_date]

    grouped = recent_sales.groupby(['sku_id', 'product_name']).agg(
        total_units_sold=('units_sold', 'sum'),
        total_revenue_lkr=('total_revenue_lkr', 'sum'),
        active_days=('sale_date', 'nunique')
    ).reset_index()

    # Velocity = units sold / effective observed window
    grouped['daily_velocity'] = (grouped['total_units_sold'] / effective_window).round(2)
    return grouped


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
    velocity_df = compute_sales_velocity(sales_df)
    abc_df = classify_abc_inventory(velocity_df)

    merged = pd.merge(inventory_df, abc_df[['sku_id', 'daily_velocity', 'abc_tier']], on='sku_id', how='left')
    merged['daily_velocity'] = merged['daily_velocity'].fillna(0.5)  # fallback minimal velocity
    merged['abc_tier'] = merged['abc_tier'].fillna('C')

    deficits = []
    for _, row in merged.iterrows():
        current_stock = int(row['current_stock'])
        safety_stock = int(row['min_safety_stock'])
        velocity = float(row['daily_velocity'])
        unit_cost = float(row['unit_cost_lkr'])

        projected_demand = velocity * horizon_days
        # Target stock needed to survive horizon while maintaining safety threshold
        target_stock = safety_stock + projected_demand
        net_needed = max(0, int(np.ceil(target_stock - current_stock)))

        # Days of stock left before complete stockout
        days_left = round(current_stock / velocity, 1) if velocity > 0 else 999.0

        if net_needed > 0 or current_stock <= safety_stock:
            deficits.append({
                "sku_id": row['sku_id'],
                "product_name": row['product_name'],
                "category": row['category'],
                "current_stock": current_stock,
                "min_safety_stock": safety_stock,
                "daily_velocity": velocity,
                "days_left": days_left,
                "projected_7d_demand": round(projected_demand, 1),
                "units_needed": net_needed,
                "unit_cost_lkr": unit_cost,
                "estimated_cost_lkr": round(net_needed * unit_cost, 2),
                "abc_tier": row['abc_tier'],
                "urgency": "CRITICAL" if current_stock == 0 or days_left <= 2 else "HIGH" if current_stock < safety_stock else "MEDIUM"
            })

    # Sort by urgency and ABC tier
    deficits.sort(key=lambda x: (x['days_left'], 0 if x['abc_tier'] == 'A' else 1))
    return deficits