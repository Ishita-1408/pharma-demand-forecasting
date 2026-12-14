"""
Baseline forecasting models: Naive, Seasonal Naive, and Moving Average.
All models operate strictly on historical observations without future leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def forecast_naive(history: pd.Series, horizon: int) -> np.ndarray:
    """Repeat the last observed value for `horizon` steps."""
    if len(history) == 0:
        raise ValueError("History series is empty.")
    last_val = float(history.iloc[-1])
    return np.full(horizon, max(0.0, last_val), dtype=float)


def forecast_seasonal_naive(history: pd.Series, horizon: int, season_length: int = 12) -> np.ndarray:
    """Repeat the value from `season_length` periods ago; falls back to Naive if too short."""
    if len(history) == 0:
        raise ValueError("History series is empty.")
    if len(history) < season_length:
        return forecast_naive(history, horizon)

    vals = history.to_numpy(dtype=float)
    preds = []
    for step in range(horizon):
        idx = len(vals) - season_length + (step % season_length)
        preds.append(max(0.0, float(vals[idx])))
    return np.asarray(preds, dtype=float)


def forecast_moving_average(history: pd.Series, horizon: int, window: int = 3) -> np.ndarray:
    """Recursive trailing moving average forecast over `horizon` steps."""
    if len(history) == 0:
        raise ValueError("History series is empty.")
    buf = list(history.to_numpy(dtype=float))
    preds = []
    for _ in range(horizon):
        w = min(window, len(buf))
        next_val = max(0.0, float(np.mean(buf[-w:])))
        preds.append(next_val)
        buf.append(next_val)
    return np.asarray(preds, dtype=float)


BASELINE_MODELS = {
    "Naive": lambda hist, h: forecast_naive(hist, h),
    "Seasonal_Naive": lambda hist, h: forecast_seasonal_naive(hist, h, season_length=12),
    "Moving_Average_3M": lambda hist, h: forecast_moving_average(hist, h, window=3),
}
