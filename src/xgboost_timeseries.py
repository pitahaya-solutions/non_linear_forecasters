"""Leakage-safe direct-horizon XGBoost forecasts with prediction intervals.

XGBoost is not a sequence model, so the history available at a timestamp is
expressed as lag, trailing-window and calendar features. Each row is a forecast
origin whose target is the h-step-ahead log return ``log(Close[t+h] / Close[t])``;
price forecasts are ``Close[t] * exp(return)``. Splits use the *forecast*
timestamp, matching the LSTM/GP pipeline.

Intervals come from XGBoost's native quantile regression (``reg:quantileerror``):
one model returns the lower, median and upper quantiles. Optionally the band is
widened or narrowed by split conformal calibration (conformalized quantile
regression) on a held-out validation period. These are *prediction* intervals
for the future price, not confidence intervals for a model parameter.

Note: torch and xgboost each ship an OpenMP runtime, and on macOS using both in
one process can crash with a segmentation fault (in xgboost if torch was imported
first, in torch's linear algebra if xgboost was). Import order cannot fix it, so
models are fitted single-threaded when torch is already loaded; pass ``n_jobs``
explicitly to override.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from src.data_preprocessor import calendar_end


@dataclass(frozen=True)
class TimeSeriesDataset:
    """Feature frame and the names needed to train or inspect it."""

    frame: pd.DataFrame
    feature_columns: list[str]
    horizon: int


def build_time_series_dataset(
    data: pd.DataFrame,
    *,
    interval: str,
    input_features: Sequence[str] = (),
    horizon: int = 1,
    lags: Sequence[int] = (1, 2, 3, 6, 12, 24),
    rolling_windows: Sequence[int] = (6, 12, 24),
) -> TimeSeriesDataset:
    """Build one causally valid row per forecast origin and symbol.

    ``input_features`` are contemporaneous observations at the origin (for
    example Volume). ``Log_Returns`` is always computed here from Close, with
    returns across missing bars set to NaN. Origins whose forecast timestamp is
    not exactly ``horizon`` intervals ahead (a gap) are dropped.
    """
    required = {"Date", "Symbol", "Close"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    if not lags or min(lags) < 1:
        raise ValueError("lags must contain positive integers")
    if not rolling_windows or min(rolling_windows) < 2:
        raise ValueError("rolling_windows must contain integers >= 2 (a std needs two points)")
    input_features = list(dict.fromkeys(input_features))
    if "Close" in input_features:
        raise ValueError("Close is a non-stationary level that trees cannot extrapolate; "
                         "use Log_Returns instead")
    extra = [name for name in input_features if name != "Log_Returns"]
    missing_features = set(extra).difference(data.columns)
    if missing_features:
        raise ValueError(f"Missing input features: {sorted(missing_features)}")
    non_numeric = [name for name in extra if not pd.api.types.is_numeric_dtype(data[name])]
    if non_numeric:
        raise ValueError(f"Input features must be numeric: {non_numeric}")

    step = pd.Timedelta(interval)
    frame = data[["Date", "Symbol", "Close", *extra]].copy()
    frame["Date"] = pd.to_datetime(frame["Date"])
    frame = frame.sort_values(["Symbol", "Date"]).reset_index(drop=True)
    if frame.duplicated(["Symbol", "Date"]).any():
        raise ValueError("Duplicate symbol/date observations")
    if not np.isfinite(frame["Close"]).all() or (frame["Close"] <= 0).any():
        raise ValueError("Close must be finite and positive")

    group = frame.groupby("Symbol", group_keys=False)
    frame["Log_Returns"] = np.log(frame["Close"]).groupby(frame["Symbol"]).diff()
    frame.loc[group["Date"].diff() != step, "Log_Returns"] = np.nan
    group = frame.groupby("Symbol", group_keys=False)
    returns = frame["Log_Returns"].groupby(frame["Symbol"])

    feature_columns: list[str] = []
    for name in input_features:
        frame[f"current_{name}"] = frame[name]
        feature_columns.append(f"current_{name}")
    for lag in lags:
        frame[f"return_lag_{lag}"] = returns.shift(lag)
        feature_columns.append(f"return_lag_{lag}")
    for window in rolling_windows:
        frame[f"return_rolling_mean_{window}"] = returns.transform(
            lambda values: values.rolling(window, min_periods=window).mean())
        frame[f"return_rolling_std_{window}"] = returns.transform(
            lambda values: values.rolling(window, min_periods=window).std())
        feature_columns.extend([f"return_rolling_mean_{window}", f"return_rolling_std_{window}"])

    # Cyclical variables avoid treating 23:00 and 00:00 as far apart.
    date = frame["Date"]
    frame["hour_sin"] = np.sin(2 * np.pi * date.dt.hour / 24)
    frame["hour_cos"] = np.cos(2 * np.pi * date.dt.hour / 24)
    frame["day_of_week_sin"] = np.sin(2 * np.pi * date.dt.dayofweek / 7)
    frame["day_of_week_cos"] = np.cos(2 * np.pi * date.dt.dayofweek / 7)
    feature_columns.extend(["hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos"])

    # Target and split assignment both refer to the forecast date t+h.
    frame["ForecastDate"] = group["Date"].shift(-horizon)
    frame["BaseClose"] = frame["Close"]
    frame["ActualClose"] = group["Close"].shift(-horizon)
    frame["Target"] = np.log(frame["ActualClose"] / frame["BaseClose"])
    on_grid = frame["ForecastDate"] == frame["Date"] + horizon * step
    frame = frame.loc[on_grid].replace([np.inf, -np.inf], np.nan).dropna(
        subset=feature_columns + ["Target"])
    return TimeSeriesDataset(frame=frame.reset_index(drop=True),
                             feature_columns=feature_columns, horizon=horizon)


def split_by_forecast_date(
    dataset: TimeSeriesDataset, date_splits: Mapping[str, Mapping[str, str]]
) -> dict[str, pd.DataFrame]:
    """Return train/validation/test frames using the target's timestamp.

    A date-only ``end`` includes that whole calendar day, as in the LSTM pipeline.
    """
    result: dict[str, pd.DataFrame] = {}
    for name in ("train", "validation", "test"):
        if name not in date_splits:
            raise ValueError(f"date_splits is missing '{name}'")
        start = pd.Timestamp(date_splits[name]["start"])
        end = calendar_end(date_splits[name]["end"])
        rows = dataset.frame["ForecastDate"]
        result[name] = dataset.frame.loc[(rows >= start) & (rows <= end)].copy()
        if result[name].empty:
            raise ValueError(f"No {name} rows fall inside the requested forecast-date range")
    return result


def quantile_levels(confidence: float) -> list[float]:
    """Lower, median and upper quantile for a central ``confidence`` interval."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    tail = (1 - confidence) / 2
    return [tail, 0.5, 1 - tail]


def conformal_width(lower: np.ndarray, upper: np.ndarray, target: np.ndarray,
                    confidence: float) -> float:
    """Split-conformal correction for a quantile band (CQR, Romano et al. 2019).

    Adding the returned value to the upper bound and subtracting it from the
    lower bound gives marginal coverage of about ``confidence`` on exchangeable
    data. The value is negative when the raw band is too wide.
    """
    count = len(target)
    if count == 0:
        raise ValueError("Calibration needs at least one row")
    scores = np.maximum(lower - target, target - upper)
    rank = min(int(np.ceil((count + 1) * confidence)), count)
    return float(np.sort(scores)[rank - 1])


@dataclass
class QuantileForecaster:
    """One XGBoost quantile model plus its optional conformal correction."""

    model: object
    feature_columns: list[str]
    confidence: float
    conformal_correction: float = 0.0
    best_iteration: Optional[int] = field(default=None)

    def predict_returns(self, frame: pd.DataFrame):
        """Return (lower, median, upper) log-return arrays, correction applied."""
        raw = np.sort(np.asarray(self.model.predict(frame[self.feature_columns])), axis=1)
        return (raw[:, 0] - self.conformal_correction, raw[:, 1],
                raw[:, 2] + self.conformal_correction)

    def calibrate(self, frame: pd.DataFrame) -> float:
        """Fit the conformal correction on a period not used to fit the model."""
        self.conformal_correction = 0.0
        lower, _, upper = self.predict_returns(frame)
        self.conformal_correction = conformal_width(
            lower, upper, frame["Target"].to_numpy(), self.confidence)
        return self.conformal_correction

    def predict_prices(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Price forecasts: ``BaseClose * exp(return quantile)``."""
        lower, median, upper = self.predict_returns(frame)
        base = frame["BaseClose"].to_numpy()
        return pd.DataFrame({
            "price_lower": base * np.exp(lower),
            "price_median": base * np.exp(median),
            "price_upper": base * np.exp(upper),
        }, index=frame.index)


def fit_quantile_forecaster(
    train: pd.DataFrame,
    feature_columns: Sequence[str],
    *,
    horizon: int,
    confidence: float = 0.95,
    early_stopping_fraction: float = 0.1,
    random_state: int = 42,
    **model_params: object,
) -> QuantileForecaster:
    """Fit XGBoost quantile regression for ONE symbol (rows sorted by Date).

    The last ``early_stopping_fraction`` of the training rows (after an embargo of
    ``horizon`` rows, because targets look ``horizon`` steps ahead) is used only
    to stop boosting. Validation and test periods are never touched here.
    """
    try:
        from xgboost import XGBRegressor
    except ImportError as error:  # pragma: no cover - depends on environment
        raise ImportError("Install xgboost with `pip install -r requirements.txt`.") from error

    train = train.sort_values("Date")
    cut = int(len(train) * (1 - early_stopping_fraction))
    fit_rows, stop_rows = train.iloc[:max(cut - horizon, 1)], train.iloc[cut:]
    params = {
        "objective": "reg:quantileerror",
        "quantile_alpha": np.asarray(quantile_levels(confidence)),
        "tree_method": "hist", "n_estimators": 1000, "learning_rate": 0.03,
        "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.8,
        "random_state": random_state,
        # See the module note: multi-threaded xgboost can crash next to torch.
        "n_jobs": 1 if "torch" in sys.modules else -1,
    }
    params.update(model_params)
    rounds = params.pop("early_stopping_rounds", 50)
    columns = list(feature_columns)
    if len(stop_rows) > 0 and rounds:
        model = XGBRegressor(**params, early_stopping_rounds=rounds)
        model.fit(fit_rows[columns], fit_rows["Target"],
                  eval_set=[(stop_rows[columns], stop_rows["Target"])], verbose=False)
    else:
        model = XGBRegressor(**params)
        model.fit(train[columns], train["Target"], verbose=False)
    return QuantileForecaster(model=model, feature_columns=columns, confidence=confidence,
                              best_iteration=getattr(model, "best_iteration", None))


def evaluate_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Per-symbol price accuracy, persistence baseline, direction and coverage.

    ``predictions`` needs Symbol, BaseClose, ActualClose, price_lower,
    price_median and price_upper. Persistence forecasts the last observed Close.
    """
    rows = {}
    for symbol, group in predictions.groupby("Symbol"):
        error = (group["ActualClose"] - group["price_median"]).abs()
        naive = (group["ActualClose"] - group["BaseClose"]).abs()
        moved = group["ActualClose"] != group["BaseClose"]
        predicted_sign = np.sign(group["price_median"] - group["BaseClose"])[moved]
        actual_sign = np.sign(group["ActualClose"] - group["BaseClose"])[moved]
        inside = (group["ActualClose"] >= group["price_lower"]) & (
            group["ActualClose"] <= group["price_upper"])
        rows[symbol] = {
            "n": len(group),
            "mae_price": error.mean(),
            "persistence_mae_price": naive.mean(),
            "mape_pct": 100 * (error / group["ActualClose"]).mean(),
            "skill": (1 - error.mean() / naive.mean()) if naive.mean() > 0 else np.nan,
            "direction_acc_pct": 100 * (predicted_sign == actual_sign).mean() if moved.any() else np.nan,
            "actual_up_pct": 100 * (actual_sign > 0).mean() if moved.any() else np.nan,
            "coverage_pct": 100 * inside.mean(),
            "mean_width_pct": 100 * ((group["price_upper"] - group["price_lower"])
                                     / group["BaseClose"]).mean(),
        }
    return pd.DataFrame(rows).T.rename_axis("symbol")


def summarize_horizon(by_symbol: pd.DataFrame, training_means: pd.Series) -> pd.Series:
    """Cross-symbol summary; MAE is normalized by each symbol's training-mean Close."""
    means = training_means.reindex(by_symbol.index)
    if means.isna().any():
        raise ValueError("training_means is missing symbols present in the predictions")
    model = (by_symbol["mae_price"] / means).mean()
    naive = (by_symbol["persistence_mae_price"] / means).mean()
    return pd.Series({
        "normalized_mae": model, "naive_normalized_mae": naive,
        "skill": 1 - model / naive,
        "direction_acc_pct": by_symbol["direction_acc_pct"].mean(),
        "coverage_pct": by_symbol["coverage_pct"].mean(),
    })


def select_horizon(summary: pd.DataFrame, min_skill: float = 0.0) -> tuple[int, bool]:
    """Longest horizon h such that skill > min_skill for every listed horizon <= h.

    Returns ``(horizon, beats_persistence)``. If even the shortest horizon fails,
    the horizon with the highest skill is returned with ``beats_persistence=False``.
    """
    ordered = summary.sort_index()
    best = None
    for horizon, skill in ordered["skill"].items():
        if skill > min_skill:
            best = int(horizon)
        else:
            break
    if best is None:
        return int(ordered["skill"].idxmax()), False
    return best, True
