"""
Multi-step Forecasting Engine for Pharma Demand IQ.
Supports Product-level and Regional-level forecasts across Baseline, Statistical,
Pooled ML (recursive), and Validation-Weighted Ensemble models.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.baseline_models import BASELINE_MODELS
from models.statistical_models import STATISTICAL_MODELS
from models.ml_models import recursive_forecast_ml

Z_80 = 1.28155  # 80% two-sided prediction interval


def get_available_models(include_auto: bool = True) -> list[str]:
    models = (
        list(BASELINE_MODELS.keys())
        + list(STATISTICAL_MODELS.keys())
        + ["Ridge", "Random_Forest", "XGBoost", "LightGBM", "Weighted_Ensemble"]
    )
    if include_auto:
        return ["Auto (Best Model)"] + models
    return models


def _load_bundle_and_meta(level: str, project_root: Path) -> tuple[dict | None, dict | None, pd.DataFrame]:
    artifacts_dir = project_root / "artifacts" / "models"
    processed_dir = project_root / "data" / "processed"

    bundle_path = artifacts_dir / f"{level}_ml_bundle.joblib"
    meta_path = artifacts_dir / "training_metadata.json"
    test_preds_path = processed_dir / f"{level}_test_predictions.csv"

    bundle = joblib.load(bundle_path) if bundle_path.exists() else None
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
    test_preds = pd.read_csv(test_preds_path, parse_dates=["date"]) if test_preds_path.exists() else pd.DataFrame()
    return bundle, meta, test_preds


def _estimate_empirical_std(
    test_preds: pd.DataFrame,
    model_name: str,
    product_name: str,
    region: str | None,
) -> float | None:
    """Estimate residual standard deviation from out-of-sample test predictions, or None if unavailable."""
    if not test_preds.empty and "residual" in test_preds.columns:
        sub = test_preds[(test_preds["model"] == model_name) & (test_preds["product_name"] == product_name)]
        if region is not None and "region" in sub.columns:
            sub = sub[sub["region"] == region]
        if len(sub) >= 3:
            std = float(np.std(sub["residual"], ddof=1))
            if std > 0:
                return std
        sub_m = test_preds[test_preds["model"] == model_name]
        if len(sub_m) >= 3:
            std = float(np.std(sub_m["residual"], ddof=1))
            if std > 0:
                return std
    return None


def _forecast_single_model(
    model_name: str,
    history_df: pd.DataFrame,
    series: pd.Series,
    future_dates: pd.DatetimeIndex,
    horizon: int,
    product_name: str,
    category: str,
    region: str | None,
    target_col: str,
    bundle: dict | None,
    test_preds: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Generate (mean, lower_80, upper_80, interval_method) for a single non-ensemble model."""
    if model_name in BASELINE_MODELS:
        mean = BASELINE_MODELS[model_name](series, horizon)
        nan_arr = np.full(horizon, np.nan, dtype=float)
        return mean, nan_arr, nan_arr, "Not supported (deterministic baseline point forecast)"

    if model_name in STATISTICAL_MODELS:
        mean, lower, upper = STATISTICAL_MODELS[model_name](series, horizon)
        return mean, lower, upper, f"{model_name} analytical/parametric 80% interval"

    if bundle is not None and model_name in bundle.get("ml_models", {}):
        pipe = bundle["ml_models"][model_name]
        min_date = pd.Timestamp(bundle["min_date"])
        cat_cols = bundle["cat_cols"]
        meta = {"product_name": product_name, "category": category}
        if region is not None:
            meta["region"] = region

        mean = recursive_forecast_ml(
            pipeline=pipe,
            history_df=history_df,
            future_dates=future_dates,
            meta=meta,
            target_col=target_col,
            min_date=min_date,
            cat_cols=cat_cols,
        )
        resid_std = _estimate_empirical_std(test_preds, model_name, product_name, region)
        if resid_std is not None:
            steps = np.sqrt(np.arange(1, horizon + 1))
            lower = np.clip(mean - Z_80 * resid_std * steps, 0.0, None)
            upper = np.clip(mean + Z_80 * resid_std * steps, 0.0, None)
            return mean, lower, upper, "Empirical out-of-sample residual interval (80%)"
        nan_arr = np.full(horizon, np.nan, dtype=float)
        return mean, nan_arr, nan_arr, "Not supported (point forecast; no out-of-sample residuals)"

    raise ValueError(f"Model '{model_name}' is not available or not yet trained.")


def generate_forecast(
    product_name: str,
    region: str = "All Regions",
    model_name: str = "Auto (Best Model)",
    horizon: int = 6,
    project_root: Path | None = None,
) -> dict:
    """
    Generate future monthly demand forecasts for a product (and optional region).
    """
    root = project_root or PROJECT_ROOT
    raw_dir = root / "data" / "raw"

    is_regional = region != "All Regions"
    level = "regional" if is_regional else "product"

    if is_regional:
        df = pd.read_csv(raw_dir / "synthetic_sales_data.csv", parse_dates=["date"])
        sub = df[(df["product_name"] == product_name) & (df["region"] == region)].sort_values("date").copy()
        target_col = "units_sold"
    else:
        df = pd.read_csv(raw_dir / "aggregated_monthly_sales.csv", parse_dates=["date"])
        sub = df[df["product_name"] == product_name].sort_values("date").copy()
        target_col = "total_units_sold"

    if sub.empty:
        raise ValueError(f"No historical data found for product='{product_name}', region='{region}'.")

    category = str(sub["category"].iloc[0])
    series = sub.set_index("date")[target_col].asfreq("MS")
    last_date = pd.Timestamp(series.index.max())
    future_dates = pd.date_range(start=last_date + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")

    bundle, meta, test_preds = _load_bundle_and_meta(level, root)

    # Resolve Auto (Best Model)
    resolved_model = model_name
    if model_name == "Auto (Best Model)":
        if bundle is not None and bundle.get("best_model"):
            resolved_model = bundle["best_model"]
        elif meta is not None and meta.get(level, {}).get("best_model"):
            resolved_model = meta[level]["best_model"]
        else:
            resolved_model = "SARIMAX"

    if resolved_model == "Weighted_Ensemble":
        if bundle is None or not bundle.get("ensemble_info", {}).get("weights"):
            raise ValueError("Ensemble weights not found. Run the training pipeline first.")
        weights: dict[str, float] = bundle["ensemble_info"]["weights"]
        comp_means = []
        comp_weights = []
        for comp_name, w in weights.items():
            m_mean, _, _, _ = _forecast_single_model(
                model_name=comp_name,
                history_df=sub,
                series=series,
                future_dates=future_dates,
                horizon=horizon,
                product_name=product_name,
                category=category,
                region=region if is_regional else None,
                target_col=target_col,
                bundle=bundle,
                test_preds=test_preds,
            )
            comp_means.append(m_mean)
            comp_weights.append(w)

        w_arr = np.asarray(comp_weights, dtype=float)
        w_arr = w_arr / w_arr.sum()
        mean = np.clip(np.sum([w * m for w, m in zip(w_arr, comp_means)], axis=0), 0.0, None)
        resid_std = _estimate_empirical_std(test_preds, "Weighted_Ensemble", product_name, region if is_regional else None)
        if resid_std is not None:
            steps = np.sqrt(np.arange(1, horizon + 1))
            lower = np.clip(mean - Z_80 * resid_std * steps, 0.0, None)
            upper = np.clip(mean + Z_80 * resid_std * steps, 0.0, None)
            interval_method = f"Ensemble ({', '.join(f'{k}:{v:.0%}' for k, v in weights.items())}) empirical 80% interval"
        else:
            lower = np.full(horizon, np.nan, dtype=float)
            upper = np.full(horizon, np.nan, dtype=float)
            interval_method = f"Ensemble ({', '.join(f'{k}:{v:.0%}' for k, v in weights.items())}) point forecast"
    else:
        mean, lower, upper, interval_method = _forecast_single_model(
            model_name=resolved_model,
            history_df=sub,
            series=series,
            future_dates=future_dates,
            horizon=horizon,
            product_name=product_name,
            category=category,
            region=region if is_regional else None,
            target_col=target_col,
            bundle=bundle,
            test_preds=test_preds,
        )

    forecast_df = pd.DataFrame(
        {
            "date": future_dates,
            "product_name": product_name,
            "region": region,
            "model": resolved_model,
            "forecast": np.round(mean, 1),
            "lower_80": np.round(lower, 1),
            "upper_80": np.round(upper, 1),
        }
    )

    history_out = sub[["date", target_col]].rename(columns={target_col: "actual"}).copy()
    if "stockout_flag" in sub.columns:
        history_out["stockout_events"] = sub["stockout_flag"]
    elif "stockout_count" in sub.columns:
        history_out["stockout_events"] = sub["stockout_count"]
    else:
        history_out["stockout_events"] = 0

    return {
        "history_df": history_out.reset_index(drop=True),
        "forecast_df": forecast_df,
        "selected_model": resolved_model,
        "requested_model": model_name,
        "level": level,
        "interval_method": interval_method,
    }
