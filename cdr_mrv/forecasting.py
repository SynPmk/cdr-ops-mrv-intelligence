"""Time-ordered, one-step-ahead forecast evaluation against a seasonal baseline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


@dataclass(frozen=True)
class ForecastEvaluation:
    predictions: pd.DataFrame
    model_mae: float
    model_rmse: float
    baseline_mae: float
    baseline_rmse: float
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def evaluate_capture_forecast(
    frame: pd.DataFrame, train_fraction: float = 0.8
) -> ForecastEvaluation:
    """Fit on the earlier portion and score later daily observations chronologically."""
    required = {"date", "captured_co2_tonnes"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing forecast columns: {', '.join(sorted(missing))}.")
    if not 0.5 <= train_fraction < 1:
        raise ValueError("train_fraction must be at least 0.5 and less than 1.")

    data = frame[["date", "captured_co2_tonnes"]].copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["captured_co2_tonnes"] = pd.to_numeric(
        data["captured_co2_tonnes"], errors="coerce"
    )
    if data.isna().any().any():
        raise ValueError("Forecast inputs must contain valid dates and capture values.")
    if not np.isfinite(data["captured_co2_tonnes"].to_numpy(dtype=float)).all():
        raise ValueError("Forecast capture values must be finite.")
    if (data["captured_co2_tonnes"] < 0).any():
        raise ValueError("Forecast capture values cannot be negative.")
    data = data.sort_values("date").reset_index(drop=True)
    if data["date"].duplicated().any():
        raise ValueError("Forecast dates must be unique.")

    target = data["captured_co2_tonnes"].astype(float)
    dates = data["date"]
    features = pd.DataFrame(index=data.index)
    features["lag_1"] = target.shift(1)
    features["lag_7"] = target.shift(7)
    features["previous_7_day_mean"] = target.shift(1).rolling(7, min_periods=7).mean()
    day_of_week = dates.dt.day_of_week
    day_of_year = dates.dt.day_of_year
    features["weekday_sin"] = np.sin(2 * np.pi * day_of_week / 7)
    features["weekday_cos"] = np.cos(2 * np.pi * day_of_week / 7)
    features["year_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    features["year_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)

    usable = features.notna().all(axis=1)
    features = features.loc[usable]
    target = target.loc[usable]
    dates = dates.loc[usable]
    if len(features) < 40:
        raise ValueError("At least 47 daily observations are needed for evaluation.")

    split_index = int(len(features) * train_fraction)
    if split_index < 30 or len(features) - split_index < 7:
        raise ValueError("The chronological split needs at least 30 train and 7 test rows.")

    model = RandomForestRegressor(
        n_estimators=120,
        min_samples_leaf=4,
        random_state=7,
        n_jobs=1,
    )
    model.fit(features.iloc[:split_index], target.iloc[:split_index])
    model_predictions = model.predict(features.iloc[split_index:])
    test_target = target.iloc[split_index:].to_numpy()
    baseline_predictions = features.iloc[split_index:]["lag_7"].to_numpy()
    model_mae = float(mean_absolute_error(test_target, model_predictions))
    baseline_mae = float(mean_absolute_error(test_target, baseline_predictions))
    model_rmse = float(np.sqrt(mean_squared_error(test_target, model_predictions)))
    baseline_rmse = float(
        np.sqrt(mean_squared_error(test_target, baseline_predictions))
    )
    predictions = pd.DataFrame(
        {
            "date": dates.iloc[split_index:].to_numpy(),
            "actual": test_target,
            "random_forest": model_predictions,
            "lag_7_baseline": baseline_predictions,
        }
    )

    return ForecastEvaluation(
        predictions=predictions,
        model_mae=model_mae,
        model_rmse=model_rmse,
        baseline_mae=baseline_mae,
        baseline_rmse=baseline_rmse,
        train_end=pd.Timestamp(dates.iloc[split_index - 1]),
        test_start=pd.Timestamp(dates.iloc[split_index]),
        test_end=pd.Timestamp(dates.iloc[-1]),
    )
