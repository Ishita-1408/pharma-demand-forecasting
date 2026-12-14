"""
Validation-weighted Ensemble Forecasting.
Weights are derived strictly from out-of-sample validation predictions and the
ensemble is retained only if it genuinely improves validation performance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from models.model_evaluation import build_leaderboard, compute_metrics


def fit_ensemble_weights(
    val_predictions_df: pd.DataFrame,
    top_k: int = 3,
    actual_col: str = "actual",
    pred_col: str = "predicted",
    model_col: str = "model",
    index_cols: list[str] | None = None,
) -> dict:
    """
    Fit non-negative weights summing to 1 on validation predictions.
    Retains the ensemble only if it beats the best individual model on validation WAPE.
    """
    if index_cols is None:
        index_cols = [c for c in ["date", "product_name", "region"] if c in val_predictions_df.columns]

    lb = build_leaderboard(val_predictions_df, actual_col=actual_col, pred_col=pred_col, model_col=model_col)
    if lb.empty or len(lb) < 2:
        return {
            "retain_ensemble": False,
            "weights": {},
            "best_single_model": lb[model_col].iloc[0] if not lb.empty else None,
            "best_single_wape": float(lb["WAPE"].iloc[0]) if not lb.empty else np.nan,
            "ensemble_val_wape": np.nan,
            "reason": "Insufficient models for ensemble.",
        }

    candidates = lb[model_col].head(min(top_k, len(lb))).tolist()
    best_single = lb[model_col].iloc[0]
    best_single_wape = float(lb["WAPE"].iloc[0])

    sub = val_predictions_df[val_predictions_df[model_col].isin(candidates)]
    piv = sub.pivot_table(index=index_cols, columns=model_col, values=pred_col, aggfunc="mean")
    actuals = (
        sub.groupby(index_cols)[actual_col]
        .first()
        .reindex(piv.index)
        .to_numpy(dtype=float)
    )
    valid_mask = ~piv.isna().any(axis=1)
    piv = piv.loc[valid_mask]
    actuals = actuals[valid_mask.to_numpy()]

    if len(piv) == 0:
        return {
            "retain_ensemble": False,
            "weights": {},
            "best_single_model": best_single,
            "best_single_wape": best_single_wape,
            "ensemble_val_wape": np.nan,
            "reason": "No aligned validation rows across candidate models.",
        }

    P = piv[candidates].to_numpy(dtype=float)
    k = len(candidates)

    def objective(w: np.ndarray) -> float:
        pred = np.clip(P @ w, 0.0, None)
        denom = np.sum(np.abs(actuals))
        return float(np.sum(np.abs(actuals - pred)) / denom * 100.0) if denom > 0 else float(np.mean((actuals - pred) ** 2))

    # Initialize with inverse-WAPE weights
    wapes = np.array([max(float(lb.loc[lb[model_col] == m, "WAPE"].iloc[0]), 1e-3) for m in candidates])
    w0 = (1.0 / wapes)
    w0 = w0 / w0.sum()

    res = minimize(
        objective,
        x0=w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )

    weights_arr = res.x if res.success else w0
    weights_arr = np.maximum(weights_arr, 0.0)
    if weights_arr.sum() > 0:
        weights_arr = weights_arr / weights_arr.sum()
    else:
        weights_arr = w0

    ens_pred = np.clip(P @ weights_arr, 0.0, None)
    ens_metrics = compute_metrics(actuals, ens_pred)
    ens_wape = float(ens_metrics["WAPE"])
    retain = ens_wape < best_single_wape

    weights_dict = {m: round(float(w), 4) for m, w in zip(candidates, weights_arr) if w > 0.001}
    # Re-normalize after rounding/pruning tiny weights
    total_w = sum(weights_dict.values())
    if total_w > 0:
        weights_dict = {m: round(w / total_w, 4) for m, w in weights_dict.items()}

    reason = (
        f"Ensemble WAPE ({ens_wape:.3f}%) improved over best single model {best_single} ({best_single_wape:.3f}%)."
        if retain
        else f"Ensemble WAPE ({ens_wape:.3f}%) did not beat best single model {best_single} ({best_single_wape:.3f}%); retained best single model."
    )

    return {
        "retain_ensemble": bool(retain),
        "weights": weights_dict,
        "best_single_model": best_single,
        "best_single_wape": best_single_wape,
        "ensemble_val_wape": ens_wape,
        "ensemble_val_metrics": ens_metrics,
        "reason": reason,
    }


def apply_ensemble_predictions(
    predictions_df: pd.DataFrame,
    weights: dict[str, float],
    actual_col: str = "actual",
    pred_col: str = "predicted",
    model_col: str = "model",
    index_cols: list[str] | None = None,
    ensemble_name: str = "Weighted_Ensemble",
) -> pd.DataFrame:
    """Compute weighted ensemble rows from individual model predictions."""
    if not weights:
        return pd.DataFrame()
    if index_cols is None:
        index_cols = [c for c in ["date", "product_name", "category", "region"] if c in predictions_df.columns]

    models = list(weights.keys())
    sub = predictions_df[predictions_df[model_col].isin(models)]
    piv = sub.pivot_table(index=index_cols, columns=model_col, values=pred_col, aggfunc="mean")
    avail = [m for m in models if m in piv.columns]
    if len(avail) != len(models):
        return pd.DataFrame()

    w_vec = np.array([weights[m] for m in avail], dtype=float)
    w_vec = w_vec / w_vec.sum()
    ens_vals = np.clip(piv[avail].to_numpy(dtype=float) @ w_vec, 0.0, None)

    out = piv.index.to_frame(index=False)
    if actual_col in sub.columns:
        actual_series = sub.groupby(index_cols)[actual_col].first().reindex(piv.index)
        out[actual_col] = actual_series.to_numpy(dtype=float)
    out[pred_col] = ens_vals
    out[model_col] = ensemble_name
    return out
