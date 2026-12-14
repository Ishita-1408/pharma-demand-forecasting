"""
Unit tests for Pharma Demand IQ:
- Chronological splitting & causal feature engineering (no data leakage)
- Evaluation metrics (including zero-demand safety)
- Baseline models & recursive ML forecasting
- Inventory optimization calculations
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.model_training import chronological_split
from models.ml_models import DateTimeSeriesSplit, compute_causal_lag_features, recursive_forecast_ml
from models.model_evaluation import compute_metrics, build_leaderboard
from models.baseline_models import forecast_naive, forecast_seasonal_naive, forecast_moving_average
from forecasting.forecast_engine import generate_forecast
from inventory.inventory_optimizer import compute_inventory_plan


def _make_sample_df(n_months: int = 36) -> pd.DataFrame:
    dates = pd.date_range("2022-01-01", periods=n_months, freq="MS")
    return pd.DataFrame(
        {
            "date": dates,
            "product_name": ["ProdA"] * n_months,
            "category": ["Anxiolytic"] * n_months,
            "total_units_sold": np.arange(100, 100 + n_months, dtype=float),
        }
    )


def test_chronological_split_no_overlap():
    df = _make_sample_df(36)
    train, val, test = chronological_split(df)
    assert len(train) == 24
    assert len(val) == 6
    assert len(test) == 6
    assert train["date"].max() < val["date"].min()
    assert val["date"].max() < test["date"].min()


def test_causal_lag_features_no_leakage():
    df = _make_sample_df(12)
    feat = compute_causal_lag_features(
        df, group_cols=["product_name"], target_col="total_units_sold", min_date=pd.Timestamp("2022-01-01")
    )
    assert np.isnan(feat.loc[0, "lag_1"])
    assert feat.loc[1, "lag_1"] == 100.0
    assert feat.loc[3, "lag_3"] == 100.0
    # Rolling mean at index 3 must only use indices 0, 1, 2 (100, 101, 102) -> 101.0
    assert pytest.approx(feat.loc[3, "rolling_mean_3"], rel=1e-6) == 101.0


def test_metrics_zero_demand_handling():
    actual = np.array([0.0, 100.0, 200.0, 0.0])
    pred = np.array([10.0, 110.0, 180.0, 0.0])
    m = compute_metrics(actual, pred)
    assert m["MAE"] == pytest.approx(10.0, rel=1e-3)
    assert m["WAPE"] == pytest.approx(40.0 / 300.0 * 100.0, rel=1e-3)
    assert not np.isnan(m["MAPE"])
    assert not np.isnan(m["sMAPE"])


def test_leaderboard_ranking():
    df = pd.DataFrame(
        {
            "model": ["M1", "M1", "M2", "M2"],
            "actual": [100.0, 200.0, 100.0, 200.0],
            "predicted": [100.0, 200.0, 150.0, 250.0],
        }
    )
    lb = build_leaderboard(df)
    assert lb.iloc[0]["model"] == "M1"
    assert lb.iloc[0]["Rank"] == 1
    assert lb.iloc[0]["WAPE"] == 0.0


def test_baseline_forecasts():
    s = pd.Series(np.arange(1, 25, dtype=float))
    assert np.allclose(forecast_naive(s, 3), [24.0, 24.0, 24.0])
    assert np.allclose(forecast_seasonal_naive(s, 3, season_length=12), [13.0, 14.0, 15.0])
    ma = forecast_moving_average(s, 2, window=3)
    # Step 1: mean(22, 23, 24) = 23.0; Step 2: mean(23, 24, 23) = 23.3333
    assert pytest.approx(ma[0], rel=1e-5) == 23.0
    assert pytest.approx(ma[1], rel=1e-5) == (23.0 + 24.0 + 23.0) / 3.0


def test_recursive_forecast_ml():
    class DummyPipe:
        def predict(self, X):
            # Return lag_1 + 1 to verify recursive buffer update
            return np.array([float(X["lag_1"].iloc[0]) + 1.0])

    hist = _make_sample_df(15)
    future_dates = pd.date_range("2023-04-01", periods=3, freq="MS")
    preds = recursive_forecast_ml(
        pipeline=DummyPipe(),
        history_df=hist,
        future_dates=future_dates,
        meta={"product_name": "ProdA", "category": "Anxiolytic"},
        target_col="total_units_sold",
        min_date=pd.Timestamp("2022-01-01"),
        cat_cols=["product_name", "category"],
    )
    # Last hist value is 114 -> step 1=115, step 2=116, step 3=117
    assert np.allclose(preds, [115.0, 116.0, 117.0])


def test_inventory_optimizer_with_and_without_stock():
    fc_df = pd.DataFrame({"forecast": [1000.0, 1000.0, 1000.0]})
    hist_df = pd.DataFrame({"actual": [950.0, 1000.0, 1050.0], "stockout_events": [0, 0, 1]})

    plan_no_stock = compute_inventory_plan(fc_df, hist_df, lead_time_months=1.0, service_level=0.95, current_stock=None)
    assert plan_no_stock["suggested_replenishment_qty"] is None
    assert plan_no_stock["lead_time_demand"] == 1000.0
    assert plan_no_stock["safety_stock"] > 0
    assert plan_no_stock["reorder_point"] > 1000.0
    assert plan_no_stock["historical_stockouts"] == 1

    plan_with_stock = compute_inventory_plan(fc_df, hist_df, lead_time_months=1.0, service_level=0.95, current_stock=50.0)
    assert plan_with_stock["suggested_replenishment_qty"] > 0
    assert "High" in plan_with_stock["stockout_risk"]


def test_date_time_series_split_no_same_month_leakage():
    dates = pd.Series(np.repeat(pd.date_range("2022-01-01", periods=12, freq="MS"), 4))
    splitter = DateTimeSeriesSplit(dates, n_splits=3)
    for train_idx, val_idx in splitter.split():
        train_dates = set(dates.iloc[train_idx])
        val_dates = set(dates.iloc[val_idx])
        assert train_dates.isdisjoint(val_dates)
        assert max(train_dates) < min(val_dates)


def test_baseline_no_fabricated_intervals():
    res = generate_forecast("Clonazap-0.5", "All Regions", "Naive", horizon=3, project_root=PROJECT_ROOT)
    assert res["forecast_df"]["lower_80"].isna().all()
    assert res["forecast_df"]["upper_80"].isna().all()
    assert "Not supported" in res["interval_method"]
