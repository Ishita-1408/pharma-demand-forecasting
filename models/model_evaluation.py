"""
Evaluation metrics and model comparison utilities for Pharma Demand IQ.
Handles zero-demand observations safely and computes MAE, RMSE, MAPE, sMAPE, WAPE, and R2.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(actual: np.ndarray | pd.Series, predicted: np.ndarray | pd.Series) -> dict[str, float]:
    """Compute regression and business-oriented forecasting metrics."""
    y_true = np.asarray(actual, dtype=float)
    y_pred = np.asarray(predicted, dtype=float)

    # Clip negative predictions to zero for unit demand
    y_pred = np.clip(y_pred, 0.0, None)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

    # Safe MAPE: exclude zero-demand observations
    non_zero = y_true != 0
    if np.any(non_zero):
        mape = float(np.mean(np.abs((y_true[non_zero] - y_pred[non_zero]) / y_true[non_zero])) * 100.0)
    else:
        mape = np.nan

    # Safe sMAPE: handle 0/0 pairs
    denom = np.abs(y_true) + np.abs(y_pred)
    valid_smape = denom > 0
    if np.any(valid_smape):
        smape = float(np.mean(2.0 * np.abs(y_true[valid_smape] - y_pred[valid_smape]) / denom[valid_smape]) * 100.0)
    else:
        smape = 0.0

    # WAPE: business-oriented volume-weighted error
    total_actual = np.sum(np.abs(y_true))
    wape = float(np.sum(np.abs(y_true - y_pred)) / total_actual * 100.0) if total_actual > 0 else np.nan

    # R2: meaningful when variance > 0 and n >= 2
    if len(y_true) >= 2 and np.var(y_true) > 0:
        r2 = float(r2_score(y_true, y_pred))
    else:
        r2 = np.nan

    return {
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "MAPE": round(mape, 3) if not np.isnan(mape) else np.nan,
        "sMAPE": round(smape, 3),
        "WAPE": round(wape, 3) if not np.isnan(wape) else np.nan,
        "R2": round(r2, 4) if not np.isnan(r2) else np.nan,
    }


def build_leaderboard(
    predictions_df: pd.DataFrame,
    actual_col: str = "actual",
    pred_col: str = "predicted",
    model_col: str = "model",
) -> pd.DataFrame:
    """Aggregate metrics per model and rank by WAPE (primary) and RMSE (tie-breaker)."""
    rows = []
    for model_name, grp in predictions_df.groupby(model_col):
        m = compute_metrics(grp[actual_col], grp[pred_col])
        m[model_col] = model_name
        m["n_obs"] = len(grp)
        rows.append(m)

    if not rows:
        return pd.DataFrame(columns=[model_col, "MAE", "RMSE", "MAPE", "sMAPE", "WAPE", "R2", "n_obs", "Rank"])

    lb = pd.DataFrame(rows)
    lb = lb.sort_values(["WAPE", "RMSE", "MAE"], ascending=[True, True, True]).reset_index(drop=True)
    lb["Rank"] = np.arange(1, len(lb) + 1)
    cols = ["Rank", model_col, "WAPE", "MAE", "RMSE", "MAPE", "sMAPE", "R2", "n_obs"]
    return lb[cols]


def build_group_breakdown(
    predictions_df: pd.DataFrame,
    group_cols: list[str],
    actual_col: str = "actual",
    pred_col: str = "predicted",
    model_col: str = "model",
) -> pd.DataFrame:
    """Compute per-group (e.g., product_name or region) metrics for every model."""
    rows = []
    for keys, grp in predictions_df.groupby(group_cols + [model_col]):
        if not isinstance(keys, tuple):
            keys = (keys,)
        m = compute_metrics(grp[actual_col], grp[pred_col])
        row = {col: val for col, val in zip(group_cols + [model_col], keys)}
        row.update(m)
        rows.append(row)
    return pd.DataFrame(rows)


def compute_residuals(
    predictions_df: pd.DataFrame,
    actual_col: str = "actual",
    pred_col: str = "predicted",
) -> pd.DataFrame:
    """Add residual diagnostics to a predictions DataFrame."""
    df = predictions_df.copy()
    df["residual"] = df[actual_col] - df[pred_col]
    df["abs_error"] = np.abs(df["residual"])
    df["pct_error"] = np.where(df[actual_col] != 0, (df["residual"] / df[actual_col]) * 100.0, np.nan)
    return df
