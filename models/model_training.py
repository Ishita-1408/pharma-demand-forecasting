"""
End-to-end Multi-Model Training, Validation, and Evaluation Pipeline for Pharma Demand IQ.

Chronological Splits (36 monthly observations: Jan 2022 - Dec 2024):
- Train:      2022-01-01 to 2023-12-01 (24 months) -> model fitting & ML CV tuning
- Validation: 2024-01-01 to 2024-06-01 (6 months)  -> model selection & ensemble weights
- Test:       2024-07-01 to 2024-12-01 (6 months)  -> unbiased holdout evaluation

Evaluates both:
1. Product-level demand (data/raw/aggregated_monthly_sales.csv)
2. Regional-level demand (data/raw/synthetic_sales_data.csv)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

# Ensure project root is importable when run as script
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.baseline_models import BASELINE_MODELS
from models.statistical_models import STATISTICAL_MODELS
from models.ml_models import (
    extract_feature_importance,
    recursive_forecast_ml,
    train_pooled_ml_models,
)
from models.model_evaluation import (
    build_group_breakdown,
    build_leaderboard,
    compute_residuals,
)
from models.ensemble import apply_ensemble_predictions, fit_ensemble_weights

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pharma_training")

VAL_START = pd.Timestamp("2024-01-01")
TEST_START = pd.Timestamp("2024-07-01")


def chronological_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split DataFrame strictly chronologically into train, val, and test."""
    train = df[df["date"] < VAL_START].copy()
    val = df[(df["date"] >= VAL_START) & (df["date"] < TEST_START)].copy()
    test = df[df["date"] >= TEST_START].copy()
    return train, val, test


def _evaluate_split(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    group_cols: list[str],
    cat_cols: list[str],
    target_col: str,
    min_date: pd.Timestamp,
    ml_models: dict,
    include_prophet: bool = True,
) -> pd.DataFrame:
    """Generate out-of-sample predictions on `eval_df` using models fit on `train_df`."""
    records: list[dict] = []
    eval_dates = sorted(eval_df["date"].unique())
    horizon = len(eval_dates)

    stat_registry = dict(STATISTICAL_MODELS)
    if not include_prophet:
        stat_registry.pop("Prophet", None)

    for keys, grp_eval in eval_df.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_map = dict(zip(group_cols, keys))

        mask_train = np.ones(len(train_df), dtype=bool)
        for col, val in key_map.items():
            mask_train &= (train_df[col] == val).to_numpy()
        grp_train = train_df.loc[mask_train].sort_values("date")

        grp_eval_sorted = grp_eval.sort_values("date")
        actuals = grp_eval_sorted[target_col].to_numpy(dtype=float)
        dates = grp_eval_sorted["date"].to_numpy()
        category = str(grp_eval_sorted["category"].iloc[0])

        series_train = grp_train.set_index("date")[target_col].asfreq("MS")

        # 1. Baseline models
        for m_name, fn in BASELINE_MODELS.items():
            try:
                preds = fn(series_train, horizon)
                for dt, act, pr in zip(dates, actuals, preds):
                    records.append({**key_map, "category": category, "date": dt, "model": m_name, "actual": act, "predicted": pr})
            except Exception as exc:
                logger.warning("Baseline %s failed for %s: %s", m_name, key_map, exc)

        # 2. Statistical models
        for m_name, fn in stat_registry.items():
            try:
                preds, _, _ = fn(series_train, horizon)
                for dt, act, pr in zip(dates, actuals, preds):
                    records.append({**key_map, "category": category, "date": dt, "model": m_name, "actual": act, "predicted": pr})
            except Exception as exc:
                logger.warning("Statistical %s failed for %s: %s", m_name, key_map, exc)

        # 3. Pooled ML models (recursive multi-step)
        meta = {**key_map, "category": category}
        for m_name, pipe in ml_models.items():
            try:
                preds = recursive_forecast_ml(
                    pipeline=pipe,
                    history_df=grp_train,
                    future_dates=eval_dates,
                    meta=meta,
                    target_col=target_col,
                    min_date=min_date,
                    cat_cols=cat_cols,
                )
                for dt, act, pr in zip(dates, actuals, preds):
                    records.append({**key_map, "category": category, "date": dt, "model": m_name, "actual": act, "predicted": pr})
            except Exception as exc:
                logger.warning("ML %s failed for %s: %s", m_name, key_map, exc)

    return pd.DataFrame(records)


def _run_level_pipeline(
    df: pd.DataFrame,
    level_name: str,
    group_cols: list[str],
    cat_cols: list[str],
    target_col: str,
    artifacts_dir: Path,
    processed_dir: Path,
    include_prophet: bool = True,
) -> dict:
    """Run full train -> validation -> ensemble -> test -> final refit pipeline for one granularity."""
    logger.info("=== Starting %s pipeline (%d rows, %d series) ===", level_name, len(df), df.groupby(group_cols).ngroups)
    min_date = pd.Timestamp(df["date"].min())
    train_df, val_df, test_df = chronological_split(df)

    # Step 1: Train pooled ML models on Train only (2022-01 .. 2023-12)
    logger.info("[%s] Tuning & training pooled ML models on Train (%s to %s)...", level_name, train_df["date"].min().date(), train_df["date"].max().date())
    ml_train, best_params = train_pooled_ml_models(
        train_df=train_df,
        group_cols=group_cols,
        cat_cols=cat_cols,
        target_col=target_col,
        min_date=min_date,
    )

    # Step 2: Evaluate all models on Validation (2024-01 .. 2024-06)
    logger.info("[%s] Evaluating all models on Validation (%s to %s)...", level_name, val_df["date"].min().date(), val_df["date"].max().date())
    val_preds = _evaluate_split(
        train_df=train_df,
        eval_df=val_df,
        group_cols=group_cols,
        cat_cols=cat_cols,
        target_col=target_col,
        min_date=min_date,
        ml_models=ml_train,
        include_prophet=include_prophet,
    )

    # Step 3: Fit Ensemble strictly on Validation predictions
    ens_info = fit_ensemble_weights(val_preds, top_k=3)
    logger.info("[%s] Ensemble check: %s", level_name, ens_info["reason"])
    if ens_info["weights"]:
        ens_val_rows = apply_ensemble_predictions(val_preds, ens_info["weights"])
        if not ens_val_rows.empty:
            val_preds = pd.concat([val_preds, ens_val_rows], ignore_index=True)

    val_leaderboard = build_leaderboard(val_preds)

    # Step 4: Refit on Train + Val (2022-01 .. 2024-06) and evaluate on untouched Test (2024-07 .. 2024-12)
    train_val_df = pd.concat([train_df, val_df], ignore_index=True)
    logger.info("[%s] Refitting on Train+Val and evaluating on Test (%s to %s)...", level_name, test_df["date"].min().date(), test_df["date"].max().date())
    ml_train_val, _ = train_pooled_ml_models(
        train_df=train_val_df,
        group_cols=group_cols,
        cat_cols=cat_cols,
        target_col=target_col,
        min_date=min_date,
    )
    test_preds = _evaluate_split(
        train_df=train_val_df,
        eval_df=test_df,
        group_cols=group_cols,
        cat_cols=cat_cols,
        target_col=target_col,
        min_date=min_date,
        ml_models=ml_train_val,
        include_prophet=include_prophet,
    )
    if ens_info["weights"]:
        ens_test_rows = apply_ensemble_predictions(test_preds, ens_info["weights"])
        if not ens_test_rows.empty:
            test_preds = pd.concat([test_preds, ens_test_rows], ignore_index=True)

    test_preds = compute_residuals(test_preds)
    test_leaderboard = build_leaderboard(test_preds)
    product_breakdown = build_group_breakdown(test_preds, ["product_name"])
    region_breakdown = build_group_breakdown(test_preds, ["region"]) if "region" in group_cols else pd.DataFrame()

    # Best model selected strictly by Validation WAPE (excluding ensemble if not retained)
    valid_candidates = val_leaderboard.copy()
    if not ens_info["retain_ensemble"]:
        valid_candidates = valid_candidates[valid_candidates["model"] != "Weighted_Ensemble"]
    best_model_name = str(valid_candidates.iloc[0]["model"])

    # Step 5: Refit pooled ML models on full 36-month history for future forecasting
    logger.info("[%s] Refitting ML models on full dataset for future forecasting...", level_name)
    ml_full, final_params = train_pooled_ml_models(
        train_df=df,
        group_cols=group_cols,
        cat_cols=cat_cols,
        target_col=target_col,
        min_date=min_date,
    )

    # Feature importance from full-data ML models
    imp_frames = []
    for m_name, pipe in ml_full.items():
        df_imp = extract_feature_importance(pipe, cat_cols=cat_cols)
        df_imp["model"] = m_name
        imp_frames.append(df_imp)
    feature_importance_df = pd.concat(imp_frames, ignore_index=True) if imp_frames else pd.DataFrame()

    # Save artifacts
    prefix = level_name.lower()
    val_leaderboard.to_csv(processed_dir / f"{prefix}_val_leaderboard.csv", index=False)
    test_leaderboard.to_csv(processed_dir / f"{prefix}_test_leaderboard.csv", index=False)
    val_preds.to_csv(processed_dir / f"{prefix}_val_predictions.csv", index=False)
    test_preds.to_csv(processed_dir / f"{prefix}_test_predictions.csv", index=False)
    product_breakdown.to_csv(processed_dir / f"{prefix}_product_breakdown.csv", index=False)
    if not region_breakdown.empty:
        region_breakdown.to_csv(processed_dir / f"{prefix}_region_breakdown.csv", index=False)
    if not feature_importance_df.empty:
        feature_importance_df.to_csv(processed_dir / f"{prefix}_feature_importance.csv", index=False)

    bundle = {
        "level": level_name,
        "ml_models": ml_full,
        "best_params": final_params,
        "best_model": best_model_name,
        "ensemble_info": ens_info,
        "group_cols": group_cols,
        "cat_cols": cat_cols,
        "target_col": target_col,
        "min_date": str(min_date.date()),
    }
    joblib.dump(bundle, artifacts_dir / f"{prefix}_ml_bundle.joblib")

    return {
        "best_model": best_model_name,
        "ensemble_info": ens_info,
        "val_leaderboard": val_leaderboard,
        "test_leaderboard": test_leaderboard,
    }


def run_full_training_pipeline(project_root: Path | None = None) -> dict:
    """Execute the complete product-level and regional-level training & evaluation pipeline."""
    root = project_root or PROJECT_ROOT
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    artifacts_dir = root / "artifacts" / "models"
    processed_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df_agg = pd.read_csv(raw_dir / "aggregated_monthly_sales.csv", parse_dates=["date"])
    df_raw = pd.read_csv(raw_dir / "synthetic_sales_data.csv", parse_dates=["date"])

    product_summary = _run_level_pipeline(
        df=df_agg,
        level_name="product",
        group_cols=["product_name"],
        cat_cols=["product_name", "category"],
        target_col="total_units_sold",
        artifacts_dir=artifacts_dir,
        processed_dir=processed_dir,
        include_prophet=True,
    )

    regional_summary = _run_level_pipeline(
        df=df_raw,
        level_name="regional",
        group_cols=["product_name", "region"],
        cat_cols=["product_name", "category", "region"],
        target_col="units_sold",
        artifacts_dir=artifacts_dir,
        processed_dir=processed_dir,
        include_prophet=False,
    )

    meta = {
        "splits": {
            "train": "2022-01-01 to 2023-12-01 (24 months)",
            "validation": "2024-01-01 to 2024-06-01 (6 months)",
            "test": "2024-07-01 to 2024-12-01 (6 months)",
        },
        "product": {
            "best_model": product_summary["best_model"],
            "ensemble": product_summary["ensemble_info"],
        },
        "regional": {
            "best_model": regional_summary["best_model"],
            "ensemble": regional_summary["ensemble_info"],
        },
    }
    with open(artifacts_dir / "training_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)

    logger.info("Training complete. Product best: %s | Regional best: %s",
                product_summary["best_model"], regional_summary["best_model"])
    return {"product": product_summary, "regional": regional_summary, "metadata": meta}


if __name__ == "__main__":
    summary = run_full_training_pipeline()
    print("\n=== PRODUCT-LEVEL TEST LEADERBOARD ===")
    print(summary["product"]["test_leaderboard"].to_string(index=False))
    print("\n=== REGIONAL-LEVEL TEST LEADERBOARD ===")
    print(summary["regional"]["test_leaderboard"].to_string(index=False))
