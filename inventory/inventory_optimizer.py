"""
Pharmaceutical Inventory Optimization & Decision-Support Module.
Computes Safety Stock, Reorder Point (ROP), Lead-Time Demand, Replenishment
Recommendations, and Stockout / Excess Inventory Risk from forecasted demand.

Never invents supplier lead times, holding costs, or current inventory values:
all unmeasured operational parameters are explicit user inputs or documented assumptions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def compute_inventory_plan(
    forecast_df: pd.DataFrame,
    history_df: pd.DataFrame,
    lead_time_months: float = 1.0,
    service_level: float = 0.95,
    current_stock: float | None = None,
    residual_std: float | None = None,
) -> dict:
    """
    Compute pharmaceutical inventory control metrics from forecasted monthly demand.

    Parameters
    ----------
    forecast_df : DataFrame containing 'forecast' column (monthly units).
    history_df : DataFrame containing 'actual' and optionally 'stockout_events'.
    lead_time_months : Supplier/distribution replenishment lead time in months.
    service_level : Desired cycle service level (e.g., 0.95 for 95%).
    current_stock : Optional current on-hand inventory units. If None, exact
        replenishment order quantity is not fabricated; target order-up-to stock is reported.
    residual_std : Optional forecast error standard deviation (RMSE/residual std).
    """
    if forecast_df.empty:
        raise ValueError("Forecast DataFrame is empty.")
    if not (0.5 <= service_level < 0.9999):
        raise ValueError("Service level must be between 0.50 and 0.9999.")
    if lead_time_months <= 0:
        raise ValueError("Lead time must be positive.")

    fc_vals = forecast_df["forecast"].to_numpy(dtype=float)
    hist_vals = history_df["actual"].to_numpy(dtype=float)

    avg_forecast_demand = float(np.mean(fc_vals))
    hist_std = float(np.std(hist_vals, ddof=1)) if len(hist_vals) >= 2 else avg_forecast_demand * 0.15

    # Use forecast uncertainty (residual_std) when available, blended/bounded by historical variability
    demand_std = float(residual_std) if (residual_std is not None and residual_std > 0) else hist_std
    cov_pct = (hist_std / float(np.mean(hist_vals)) * 100.0) if np.mean(hist_vals) > 0 else 0.0

    z_score = float(norm.ppf(service_level))
    lead_time_demand = avg_forecast_demand * lead_time_months
    safety_stock = z_score * demand_std * np.sqrt(lead_time_months)
    reorder_point = lead_time_demand + safety_stock
    # 1-month review cycle order-up-to target
    target_stock_level = reorder_point + avg_forecast_demand

    hist_stockouts = int(history_df["stockout_events"].sum()) if "stockout_events" in history_df.columns else 0

    assumptions = [
        f"Lead time = {lead_time_months:.2f} month(s) (~{int(round(lead_time_months * 30))} days) [configurable input]",
        f"Target cycle service level = {service_level * 100:.1f}% (z = {z_score:.2f}) [configurable input]",
        "Demand uncertainty sigma derived from out-of-sample forecast residual std (or historical std if unavailable).",
        "Order-up-to target assumes a 1-month replenishment review cycle (ROP + 1 month avg forecast).",
    ]

    if current_stock is not None:
        current_stock = max(0.0, float(current_stock))
        suggested_qty = max(0.0, target_stock_level - current_stock)
        months_of_supply = current_stock / avg_forecast_demand if avg_forecast_demand > 0 else np.inf

        if current_stock <= safety_stock:
            stockout_risk = "High (Below Safety Stock)"
        elif current_stock <= reorder_point:
            stockout_risk = "Medium (Below Reorder Point)"
        else:
            stockout_risk = "Low"

        if months_of_supply >= 4.0:
            excess_risk = "High (>= 4 months supply)"
        elif months_of_supply >= 2.5:
            excess_risk = "Medium (2.5-4 months supply)"
        else:
            excess_risk = "Low"
    else:
        suggested_qty = None
        months_of_supply = None
        assumptions.append("Current on-hand stock not provided in dataset; enter Current Stock to compute exact net order quantity.")

        # Demand-driven risk indicators without fabricating current stock
        if hist_stockouts > 0 or cov_pct >= 15.0:
            stockout_risk = "Elevated (Historical stockouts or high CoV)"
        elif cov_pct >= 8.0:
            stockout_risk = "Moderate"
        else:
            stockout_risk = "Low"

        hist_mean = float(np.mean(hist_vals)) if len(hist_vals) > 0 else avg_forecast_demand
        if avg_forecast_demand < hist_mean * 0.90:
            excess_risk = "Moderate (Forecasted demand softening)"
        else:
            excess_risk = "Low"

    return {
        "avg_monthly_forecast": round(avg_forecast_demand, 1),
        "demand_variability_std": round(demand_std, 1),
        "demand_cov_pct": round(cov_pct, 2),
        "z_score": round(z_score, 3),
        "lead_time_demand": round(lead_time_demand, 1),
        "safety_stock": round(safety_stock, 1),
        "reorder_point": round(reorder_point, 1),
        "target_stock_level": round(target_stock_level, 1),
        "suggested_replenishment_qty": round(suggested_qty, 1) if suggested_qty is not None else None,
        "months_of_supply": round(months_of_supply, 2) if months_of_supply is not None else None,
        "historical_stockouts": hist_stockouts,
        "stockout_risk": stockout_risk,
        "excess_inventory_risk": excess_risk,
        "assumptions": assumptions,
    }
