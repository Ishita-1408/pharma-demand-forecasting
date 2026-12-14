"""
Pooled / Global Machine Learning models for monthly pharmaceutical demand forecasting:
- Ridge Regression
- Random Forest Regressor
- XGBoost Regressor
- LightGBM Regressor

Features are strictly causal (computed from past observations only) and multi-step
forecasting uses recursive prediction updates to prevent data leakage.
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class DateTimeSeriesSplit:
    """
    Chronological expanding-window splitter grouped by unique `date`.
    Ensures all products/regions in the same month stay together in either
    the training fold or validation fold (zero cross-sectional month leakage).
    """

    def __init__(self, dates: pd.Series, n_splits: int = 3):
        self.dates = pd.to_datetime(dates).reset_index(drop=True)
        self.n_splits = n_splits

    def split(self, X=None, y=None, groups=None):
        unique_dates = np.sort(self.dates.unique())
        n_dates = len(unique_dates)
        if n_dates <= self.n_splits:
            raise ValueError(f"Not enough unique dates ({n_dates}) for {self.n_splits} splits.")
        fold_size = max(1, n_dates // (self.n_splits + 1))
        for i in range(1, self.n_splits + 1):
            train_end_idx = n_dates - (self.n_splits - i + 1) * fold_size
            val_end_idx = train_end_idx + fold_size if i < self.n_splits else n_dates
            train_dates = unique_dates[:train_end_idx]
            val_dates = unique_dates[train_end_idx:val_end_idx]
            train_idx = np.where(self.dates.isin(train_dates))[0]
            val_idx = np.where(self.dates.isin(val_dates))[0]
            if len(train_idx) > 0 and len(val_idx) > 0:
                yield train_idx, val_idx

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits


RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "month",
    "quarter",
    "month_sin",
    "month_cos",
    "is_q4",
    "is_winter",
    "is_diwali_month",
    "time_idx",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_6",
    "lag_12",
    "rolling_mean_3",
    "rolling_std_3",
    "rolling_mean_6",
    "rolling_mean_12",
    "ewm_mean_3",
    "diff_1",
]


def add_calendar_features(df: pd.DataFrame, min_date: pd.Timestamp) -> pd.DataFrame:
    """Add deterministic calendar and cyclical features for a given date."""
    out = df.copy()
    dt = pd.to_datetime(out["date"])
    out["month"] = dt.dt.month
    out["quarter"] = dt.dt.quarter
    out["month_sin"] = np.sin(2.0 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * out["month"] / 12.0)
    out["is_q4"] = out["month"].isin([10, 11, 12]).astype(int)
    out["is_winter"] = out["month"].isin([11, 12, 1, 2]).astype(int)
    out["is_diwali_month"] = (out["month"] == 10).astype(int)
    out["time_idx"] = (dt.dt.year - min_date.year) * 12 + (dt.dt.month - min_date.month)
    return out


def compute_causal_lag_features(
    df: pd.DataFrame,
    group_cols: list[str],
    target_col: str,
    min_date: pd.Timestamp,
) -> pd.DataFrame:
    """
    Compute strictly causal lag and rolling features per series group.
    Only past values (shift >= 1) are used for every row.
    """
    out = df.sort_values(group_cols + ["date"]).copy()
    out = add_calendar_features(out, min_date=min_date)

    grp = out.groupby(group_cols)[target_col]
    shifted = grp.shift(1)

    out["lag_1"] = shifted
    out["lag_2"] = grp.shift(2)
    out["lag_3"] = grp.shift(3)
    out["lag_6"] = grp.shift(6)
    out["lag_12"] = grp.shift(12)

    out["rolling_mean_3"] = grp.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    out["rolling_std_3"] = grp.transform(lambda s: s.shift(1).rolling(3, min_periods=2).std()).fillna(0.0)
    out["rolling_mean_6"] = grp.transform(lambda s: s.shift(1).rolling(6, min_periods=1).mean())
    out["rolling_mean_12"] = grp.transform(lambda s: s.shift(1).rolling(12, min_periods=1).mean())
    out["ewm_mean_3"] = grp.transform(lambda s: s.shift(1).ewm(span=3, adjust=False).mean())
    out["diff_1"] = out["lag_1"] - out["lag_2"]

    return out


def _build_preprocessor(cat_cols: list[str], scale_numeric: bool) -> ColumnTransformer:
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(steps=num_steps)

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def _get_model_specs() -> dict[str, dict]:
    from xgboost import XGBRegressor
    from lightgbm import LGBMRegressor

    return {
        "Ridge": {
            "estimator": Ridge(random_state=RANDOM_STATE),
            "scale": True,
            "param_grid": {"model__alpha": [0.1, 1.0, 10.0, 50.0, 100.0]},
        },
        "Random_Forest": {
            "estimator": RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1),
            "scale": False,
            "param_grid": {
                "model__n_estimators": [150, 250],
                "model__max_depth": [4, 8, None],
                "model__min_samples_leaf": [1, 2],
            },
        },
        "XGBoost": {
            "estimator": XGBRegressor(
                random_state=RANDOM_STATE,
                n_jobs=1,
                objective="reg:squarederror",
                verbosity=0,
            ),
            "scale": False,
            "param_grid": {
                "model__n_estimators": [100, 200],
                "model__max_depth": [3, 5],
                "model__learning_rate": [0.05, 0.1],
            },
        },
        "LightGBM": {
            "estimator": LGBMRegressor(
                random_state=RANDOM_STATE,
                n_jobs=1,
                verbose=-1,
            ),
            "scale": False,
            "param_grid": {
                "model__n_estimators": [100, 200],
                "model__max_depth": [3, 5],
                "model__learning_rate": [0.05, 0.1],
                "model__num_leaves": [15, 31],
            },
        },
    }


def train_pooled_ml_models(
    train_df: pd.DataFrame,
    group_cols: list[str],
    cat_cols: list[str],
    target_col: str,
    min_date: pd.Timestamp,
) -> tuple[dict[str, Pipeline], dict[str, dict]]:
    """
    Train and chronologically tune pooled ML models on `train_df` only.
    Returns (fitted_pipelines, best_params_dict).
    """
    feat_df = compute_causal_lag_features(
        train_df, group_cols=group_cols, target_col=target_col, min_date=min_date
    )
    # Drop only rows where lag_1 is unavailable (first month of each series)
    feat_df = feat_df.dropna(subset=["lag_1"]).sort_values(["date"] + group_cols).reset_index(drop=True)

    feature_cols = NUMERIC_FEATURES + cat_cols
    X = feat_df[feature_cols]
    y = feat_df[target_col].to_numpy(dtype=float)

    n_splits = min(3, max(2, feat_df["date"].nunique() // 6))
    tscv = DateTimeSeriesSplit(feat_df["date"], n_splits=n_splits)

    specs = _get_model_specs()
    fitted_models: dict[str, Pipeline] = {}
    best_params: dict[str, dict] = {}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, spec in specs.items():
            pre = _build_preprocessor(cat_cols=cat_cols, scale_numeric=spec["scale"])
            pipe = Pipeline(steps=[("prep", pre), ("model", spec["estimator"])])
            search = GridSearchCV(
                estimator=pipe,
                param_grid=spec["param_grid"],
                cv=tscv,
                scoring="neg_root_mean_squared_error",
                n_jobs=-1,
                refit=True,
            )
            search.fit(X, y)
            fitted_models[name] = search.best_estimator_
            best_params[name] = {k.replace("model__", ""): v for k, v in search.best_params_.items()}

    return fitted_models, best_params


def _build_single_step_features(
    history_values: list[float],
    target_date: pd.Timestamp,
    meta: dict[str, str],
    min_date: pd.Timestamp,
    cat_cols: list[str],
) -> pd.DataFrame:
    """Construct a single-row feature DataFrame from history buffer for `target_date`."""
    n = len(history_values)
    lag_1 = history_values[-1] if n >= 1 else np.nan
    lag_2 = history_values[-2] if n >= 2 else np.nan
    lag_3 = history_values[-3] if n >= 3 else np.nan
    lag_6 = history_values[-6] if n >= 6 else np.nan
    lag_12 = history_values[-12] if n >= 12 else np.nan

    r3 = history_values[-3:] if n >= 1 else []
    r6 = history_values[-6:] if n >= 1 else []
    r12 = history_values[-12:] if n >= 1 else []

    rolling_mean_3 = float(np.mean(r3)) if r3 else np.nan
    rolling_std_3 = float(np.std(r3, ddof=1)) if len(r3) >= 2 else 0.0
    rolling_mean_6 = float(np.mean(r6)) if r6 else np.nan
    rolling_mean_12 = float(np.mean(r12)) if r12 else np.nan
    ewm_mean_3 = float(pd.Series(history_values).ewm(span=3, adjust=False).mean().iloc[-1]) if n >= 1 else np.nan
    diff_1 = (lag_1 - lag_2) if (not np.isnan(lag_1) and not np.isnan(lag_2)) else np.nan

    month = target_date.month
    row = {
        "month": month,
        "quarter": (month - 1) // 3 + 1,
        "month_sin": float(np.sin(2.0 * np.pi * month / 12.0)),
        "month_cos": float(np.cos(2.0 * np.pi * month / 12.0)),
        "is_q4": int(month in (10, 11, 12)),
        "is_winter": int(month in (11, 12, 1, 2)),
        "is_diwali_month": int(month == 10),
        "time_idx": (target_date.year - min_date.year) * 12 + (target_date.month - min_date.month),
        "lag_1": lag_1,
        "lag_2": lag_2,
        "lag_3": lag_3,
        "lag_6": lag_6,
        "lag_12": lag_12,
        "rolling_mean_3": rolling_mean_3,
        "rolling_std_3": rolling_std_3,
        "rolling_mean_6": rolling_mean_6,
        "rolling_mean_12": rolling_mean_12,
        "ewm_mean_3": ewm_mean_3,
        "diff_1": diff_1,
    }
    for c in cat_cols:
        row[c] = meta[c]

    return pd.DataFrame([row])[NUMERIC_FEATURES + cat_cols]


def recursive_forecast_ml(
    pipeline: Pipeline,
    history_df: pd.DataFrame,
    future_dates: pd.DatetimeIndex | list[pd.Timestamp],
    meta: dict[str, str],
    target_col: str,
    min_date: pd.Timestamp,
    cat_cols: list[str],
) -> np.ndarray:
    """
    Generate multi-step forecasts recursively by feeding each step's prediction
    back into the lag and rolling feature buffer.
    """
    hist_sorted = history_df.sort_values("date")
    buf = hist_sorted[target_col].to_numpy(dtype=float).tolist()
    preds = []

    for dt in pd.to_datetime(future_dates):
        X_step = _build_single_step_features(
            history_values=buf,
            target_date=pd.Timestamp(dt),
            meta=meta,
            min_date=min_date,
            cat_cols=cat_cols,
        )
        y_hat = max(0.0, float(pipeline.predict(X_step)[0]))
        preds.append(y_hat)
        buf.append(y_hat)

    return np.asarray(preds, dtype=float)


def extract_feature_importance(pipeline: Pipeline, cat_cols: list[str]) -> pd.DataFrame:
    """Extract normalized feature importance or absolute coefficients from a fitted pipeline."""
    prep: ColumnTransformer = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]

    cat_names: list[str] = []
    if "cat" in prep.named_transformers_:
        ohe: OneHotEncoder = prep.named_transformers_["cat"].named_steps["ohe"]
        cat_names = ohe.get_feature_names_out(cat_cols).tolist()

    feature_names = NUMERIC_FEATURES + cat_names

    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        importances = np.abs(np.asarray(model.coef_, dtype=float)).ravel()
    else:
        return pd.DataFrame(columns=["feature", "importance", "importance_pct"])

    total = float(np.sum(importances))
    pct = (importances / total * 100.0) if total > 0 else np.zeros_like(importances)

    df_imp = pd.DataFrame(
        {
            "feature": feature_names[: len(importances)],
            "importance": importances,
            "importance_pct": pct,
        }
    ).sort_values("importance", ascending=False).reset_index(drop=True)
    return df_imp
