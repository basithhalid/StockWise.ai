"""
src/forecasting/analyzer.py
Deterministic Sales Velocity, ABC Analysis, and 7-Day Deficit Calculator.
"""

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
        active_days=('parsed_date', 'nunique')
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
    velocity_df = compute_sales_velocity(sales_df, inventory_df=inventory_df)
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
                "sku_id": str(row['sku_id']),
                "product_name": str(row['product_name']),
                "category": str(row['category']),
                "current_stock": int(current_stock),
                "min_safety_stock": int(safety_stock),
                "daily_velocity": float(velocity),
                "days_left": float(days_left),
                "projected_7d_demand": float(round(projected_demand, 1)),
                "units_needed": int(net_needed),
                "unit_cost_lkr": float(unit_cost),
                "estimated_cost_lkr": float(round(net_needed * unit_cost, 2)),
                "abc_tier": str(row['abc_tier']),
                "urgency": "CRITICAL" if current_stock == 0 or days_left <= 2 else "HIGH" if current_stock < safety_stock else "MEDIUM"
            })

    # Sort by urgency and ABC tier
    deficits.sort(key=lambda x: (x['days_left'], 0 if x['abc_tier'] == 'A' else 1))
    return deficits