"""
Statistical time-series forecasting models:
- SARIMAX (with automatic fallback orders for short series)
- Holt-Winters Exponential Smoothing
- Prophet (with Indian pharmaceutical holidays)
"""

from __future__ import annotations

import logging
import warnings
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def get_indian_pharma_holidays() -> pd.DataFrame:
    """Return Diwali and Holi holiday calendar used in the original Prophet pipeline."""
    return pd.DataFrame(
        {
            "holiday": [
                "Diwali", "Diwali", "Diwali", "Diwali",
                "Holi", "Holi", "Holi", "Holi",
            ],
            "ds": pd.to_datetime([
                "2022-10-24", "2023-11-12", "2024-11-01", "2025-10-20",
                "2022-03-18", "2023-03-08", "2024-03-25", "2025-03-14",
            ]),
            "lower_window": [-2, -2, -2, -2, -1, -1, -1, -1],
            "upper_window": [1, 1, 1, 1, 1, 1, 1, 1],
        }
    )


def fit_predict_sarimax(
    history: pd.Series,
    horizon: int,
    alpha: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit SARIMAX on a monthly series and return (mean, lower_ci, upper_ci).
    Tries primary (1,1,1)(1,1,0,12) order first, then simpler fallbacks if convergence fails.
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    series = history.copy().astype(float)
    if not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("SARIMAX requires a DatetimeIndex.")
    series = series.asfreq("MS")

    candidate_orders = [
        ((1, 1, 1), (1, 1, 0, 12)),
        ((1, 1, 0), (1, 0, 0, 12)),
        ((1, 1, 1), (0, 0, 0, 0)),
        ((0, 1, 1), (0, 0, 0, 0)),
    ]

    last_err = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for order, seasonal_order in candidate_orders:
            # Skip seasonal s=12 if fewer than 24 points
            if seasonal_order[3] == 12 and len(series) < 24:
                continue
            try:
                model = SARIMAX(
                    series,
                    order=order,
                    seasonal_order=seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                fit = model.fit(disp=False)
                fc = fit.get_forecast(steps=horizon)
                mean = np.clip(fc.predicted_mean.to_numpy(dtype=float), 0.0, None)
                ci = fc.conf_int(alpha=alpha)
                lower = np.clip(ci.iloc[:, 0].to_numpy(dtype=float), 0.0, None)
                upper = np.clip(ci.iloc[:, 1].to_numpy(dtype=float), 0.0, None)
                if np.any(np.isnan(mean)):
                    continue
                return mean, lower, upper
            except Exception as exc:
                last_err = exc
                continue

    raise RuntimeError(f"SARIMAX failed for all candidate orders: {last_err}")


def fit_predict_holt_winters(
    history: pd.Series,
    horizon: int,
    alpha: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit Holt-Winters Exponential Smoothing and return (mean, lower_ci, upper_ci).
    Uses residual std for approximate prediction intervals.
    """
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    series = history.copy().astype(float)
    if not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("Holt-Winters requires a DatetimeIndex.")
    series = series.asfreq("MS")

    configs = []
    if len(series) >= 24 and (series > 0).all():
        configs.extend([
            {"trend": "add", "seasonal": "mul", "seasonal_periods": 12, "damped_trend": True},
            {"trend": "add", "seasonal": "add", "seasonal_periods": 12, "damped_trend": True},
            {"trend": "add", "seasonal": "add", "seasonal_periods": 12, "damped_trend": False},
        ])
    configs.extend([
        {"trend": "add", "seasonal": None, "damped_trend": True},
        {"trend": None, "seasonal": None, "damped_trend": False},
    ])

    z = 1.2816 if abs(alpha - 0.2) < 1e-6 else 1.96
    last_err = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for cfg in configs:
            try:
                model = ExponentialSmoothing(
                    series,
                    trend=cfg["trend"],
                    seasonal=cfg["seasonal"],
                    seasonal_periods=cfg.get("seasonal_periods"),
                    damped_trend=cfg["damped_trend"],
                )
                fit = model.fit(optimized=True)
                pred = np.clip(fit.forecast(horizon).to_numpy(dtype=float), 0.0, None)
                if np.any(np.isnan(pred)):
                    continue
                resid_std = float(np.std(fit.resid)) if len(fit.resid) > 1 else float(np.std(series) * 0.1)
                steps = np.sqrt(np.arange(1, horizon + 1))
                lower = np.clip(pred - z * resid_std * steps, 0.0, None)
                upper = np.clip(pred + z * resid_std * steps, 0.0, None)
                return pred, lower, upper
            except Exception as exc:
                last_err = exc
                continue

    raise RuntimeError(f"Holt-Winters failed for all configurations: {last_err}")


def fit_predict_prophet(
    history: pd.Series,
    horizon: int,
    interval_width: float = 0.80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit Prophet with Indian pharma holidays and return (mean, lower_ci, upper_ci).
    Preserves the existing project's Prophet configuration.
    """
    from prophet import Prophet

    df_p = pd.DataFrame({"ds": pd.to_datetime(history.index), "y": history.to_numpy(dtype=float)})
    holidays = get_indian_pharma_holidays()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = Prophet(
            seasonality_mode="multiplicative",
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            holidays=holidays,
            changepoint_prior_scale=0.05,
            seasonality_prior_scale=10,
            interval_width=interval_width,
        )
        model.fit(df_p)
        future = model.make_future_dataframe(periods=horizon, freq="MS")
        fc = model.predict(future).tail(horizon)

    mean = np.clip(fc["yhat"].to_numpy(dtype=float), 0.0, None)
    lower = np.clip(fc["yhat_lower"].to_numpy(dtype=float), 0.0, None)
    upper = np.clip(fc["yhat_upper"].to_numpy(dtype=float), 0.0, None)
    return mean, lower, upper


STATISTICAL_MODELS = {
    "SARIMAX": fit_predict_sarimax,
    "Holt_Winters": fit_predict_holt_winters,
    "Prophet": fit_predict_prophet,
}
