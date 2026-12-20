import numpy as np
import pandas as pd
import pytest

from src.xgboost_timeseries import (
    build_time_series_dataset,
    conformal_width,
    evaluate_predictions,
    fit_quantile_forecaster,
    quantile_levels,
    select_horizon,
    split_by_forecast_date,
    summarize_horizon,
)

SYMBOLS = ["BTCUSDT", "ETHUSDT"]


def _data(periods=96, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-01-01", periods=periods, freq="h")
    frames = []
    for symbol, start in zip(SYMBOLS, (100.0, 50.0)):
        close = start * np.exp(np.cumsum(rng.normal(0, 0.01, periods)))
        frames.append(pd.DataFrame({"Date": dates, "Symbol": symbol, "Close": close,
                                    "Volume": rng.uniform(1, 2, periods)}))
    return pd.concat(frames, ignore_index=True)


def test_target_is_future_log_return_and_features_are_causal():
    data = _data()
    dataset = build_time_series_dataset(data, interval="1h", input_features=["Volume"],
                                        horizon=3, lags=(1, 2), rolling_windows=(2,))
    row = dataset.frame[dataset.frame["Symbol"] == "BTCUSDT"].iloc[0]
    btc = data[data["Symbol"] == "BTCUSDT"].set_index("Date")["Close"]
    assert row["ForecastDate"] == row["Date"] + pd.Timedelta(hours=3)
    assert row["Target"] == pytest.approx(np.log(btc[row["ForecastDate"]] / btc[row["Date"]]))
    assert row["BaseClose"] == btc[row["Date"]]
    assert row["return_lag_1"] == pytest.approx(
        np.log(btc[row["Date"] - pd.Timedelta(hours=1)] / btc[row["Date"] - pd.Timedelta(hours=2)]))
    assert "current_Volume" in dataset.feature_columns


def test_future_data_cannot_change_a_past_features():
    data = _data()
    changed = data.copy()
    changed.loc[(changed["Date"] > "2026-01-03 12:00"), "Close"] *= 5.0
    kwargs = dict(interval="1h", input_features=["Volume"], horizon=1, lags=(1, 2), rolling_windows=(3,))
    a = build_time_series_dataset(data, **kwargs)
    b = build_time_series_dataset(changed, **kwargs)
    cutoff = pd.Timestamp("2026-01-03 11:00")
    left = a.frame[a.frame["Date"] <= cutoff].set_index(["Symbol", "Date"])[a.feature_columns]
    right = b.frame[b.frame["Date"] <= cutoff].set_index(["Symbol", "Date"])[b.feature_columns]
    pd.testing.assert_frame_equal(left, right)


def test_gaps_drop_origins_and_returns_across_them():
    data = _data()
    gapped = data[~((data["Symbol"] == "BTCUSDT") & (data["Date"] == "2026-01-02 06:00"))]
    dataset = build_time_series_dataset(gapped, interval="1h", horizon=2, lags=(1,), rolling_windows=(2,))
    btc = dataset.frame[dataset.frame["Symbol"] == "BTCUSDT"]
    assert (btc["ForecastDate"] - btc["Date"] == pd.Timedelta(hours=2)).all()
    # origin at 05:00 would forecast 07:00 across the missing bar; 06:00 is absent
    assert pd.Timestamp("2026-01-02 05:00") not in set(btc["Date"])
    assert pd.Timestamp("2026-01-02 07:00") not in set(btc["Date"])  # lag-1 return spans the gap


def test_rolling_windows_below_two_are_rejected():
    with pytest.raises(ValueError, match="rolling_windows"):
        build_time_series_dataset(_data(), interval="1h", rolling_windows=(1,))


def test_close_level_is_rejected_as_a_feature():
    with pytest.raises(ValueError, match="Close"):
        build_time_series_dataset(_data(), interval="1h", input_features=["Close"])


def test_split_uses_forecast_date_and_includes_whole_end_day():
    dataset = build_time_series_dataset(_data(), interval="1h", horizon=1, lags=(1,), rolling_windows=(2,))
    splits = split_by_forecast_date(dataset, {
        "train": {"start": "2026-01-01", "end": "2026-01-01"},
        "validation": {"start": "2026-01-02", "end": "2026-01-02"},
        "test": {"start": "2026-01-03", "end": "2026-01-03"},
    })
    assert splits["train"]["ForecastDate"].max() == pd.Timestamp("2026-01-01 23:00")
    assert splits["validation"]["ForecastDate"].min() == pd.Timestamp("2026-01-02 00:00")
    assert splits["validation"]["ForecastDate"].max() == pd.Timestamp("2026-01-02 23:00")
    assert splits["train"]["Date"].max() < splits["validation"]["ForecastDate"].min()


def test_quantile_levels_and_conformal_width():
    assert quantile_levels(0.9) == pytest.approx([0.05, 0.5, 0.95])
    rng = np.random.default_rng(1)
    target = rng.normal(size=2000)
    # a band that is too narrow needs widening, one that is too wide can shrink
    assert conformal_width(np.full(2000, -0.5), np.full(2000, 0.5), target, 0.9) > 0
    assert conformal_width(np.full(2000, -5.0), np.full(2000, 5.0), target, 0.9) < 0
    width = conformal_width(np.full(2000, -0.5), np.full(2000, 0.5), target, 0.9)
    assert ((target >= -0.5 - width) & (target <= 0.5 + width)).mean() >= 0.9


def test_quantile_forecaster_gives_ordered_calibrated_bands():
    pytest.importorskip("xgboost")
    rng = np.random.default_rng(0)
    count = 3000
    frame = pd.DataFrame({"Date": pd.date_range("2026-01-01", periods=count, freq="h"),
                          "x": rng.normal(size=count)})
    frame["Target"] = 0.5 * frame["x"] + rng.normal(0, 0.3, count)
    frame["BaseClose"] = 100.0
    frame["ActualClose"] = 100.0 * np.exp(frame["Target"])
    train, calibration, test = frame.iloc[:2000], frame.iloc[2000:2500], frame.iloc[2500:]
    forecaster = fit_quantile_forecaster(train, ["x"], horizon=1, confidence=0.9,
                                         n_estimators=200, early_stopping_rounds=20)
    forecaster.calibrate(calibration)
    lower, median, upper = forecaster.predict_returns(test)
    assert (lower <= median).all() and (median <= upper).all()
    coverage = ((test["Target"] >= lower) & (test["Target"] <= upper)).mean()
    assert 0.84 <= coverage <= 0.96
    prices = forecaster.predict_prices(test)
    assert (prices["price_lower"] <= prices["price_median"]).all()
    assert (prices["price_median"] <= prices["price_upper"]).all()


def test_evaluation_metrics_and_horizon_selection():
    predictions = pd.DataFrame({
        "Symbol": ["A", "A", "A", "A"],
        "BaseClose": [100.0, 100.0, 100.0, 100.0],
        "ActualClose": [110.0, 90.0, 100.0, 120.0],
        "price_median": [105.0, 95.0, 101.0, 90.0],
        "price_lower": [100.0, 92.0, 99.0, 85.0],
        "price_upper": [111.0, 99.0, 103.0, 95.0],
    })
    metrics = evaluate_predictions(predictions).loc["A"]
    assert metrics["mae_price"] == pytest.approx((5 + 5 + 1 + 30) / 4)
    assert metrics["persistence_mae_price"] == pytest.approx((10 + 10 + 0 + 20) / 4)
    assert metrics["direction_acc_pct"] == pytest.approx(100 * 2 / 3)  # the tie is skipped
    assert metrics["coverage_pct"] == pytest.approx(50.0)
    summary = summarize_horizon(evaluate_predictions(predictions), pd.Series({"A": 100.0}))
    assert summary["normalized_mae"] == pytest.approx(metrics["mae_price"] / 100)

    table = pd.DataFrame({"skill": [0.1, 0.05, -0.02, 0.2]}, index=pd.Index([1, 3, 6, 12], name="horizon"))
    assert select_horizon(table) == (3, True)
    assert select_horizon(table.assign(skill=[-0.3, -0.1, -0.5, -0.2])) == (3, False)
