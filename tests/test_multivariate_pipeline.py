import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.multitask_screener import main as screener_main, save_correlation_pdf, screen_group
from src.binance_data_collector import BinanceDataCollector
from src.data_preprocessor import DataPreprocessor, hourly_date_splits
from src.classical_model_search import _main as classical_main, build_model, run_var_experiment, search_classical_model


def make_data():
    rng = np.random.default_rng(42)
    index = pd.date_range("2024-01-01", periods=144, freq="h")
    returns = rng.normal(0, 0.01, (len(index), 3))
    returns[:, 1] = 0.8 * returns[:, 0] + 0.2 * returns[:, 1]
    prices = pd.DataFrame(100 * np.exp(np.cumsum(returns, axis=0)),
                          index=index, columns=["BTC", "ETH", "SOL"])
    dates = [
        (index[0], index[95]),
        (index[96], index[119]),
        (index[120], index[-1]),
    ]
    return prices, dates


def test_screener_uses_correlation_and_joint_coverage():
    prices, _ = make_data()
    result = screen_group(prices, "BTC", 2, 1)
    assert result["symbols"] == ["BTC", "ETH"]
    prices.loc[prices.index[::3], "ETH"] = np.nan
    result = screen_group(prices, "BTC", 2, 0.9)
    assert result["symbols"] == ["BTC", "SOL"]
    assert result["shared_coverage"] == 1
    with pytest.raises(ValueError, match="Not enough candidates"):
        screen_group(prices, "BTC", 3, 0.9)


def test_spearman_cli_changes_selection_and_pdf_consistently(tmp_path, monkeypatch):
    from matplotlib.backends.backend_pdf import PdfPages

    returns = np.array([
        [1, 1, 1], [2, 2, 2], [3, 3, 3],
        [4, 4, 4], [5, 5, 6], [6, 60, 5],
    ]) * 0.01
    prices = pd.DataFrame(
        100 * np.exp(np.vstack([np.zeros(3), np.cumsum(returns, axis=0)])),
        index=pd.date_range("2024-01-01", periods=7, freq="h"),
        columns=["ANCHOR", "OUTLIER", "SWAP"],
    )
    assert screen_group(prices, "ANCHOR", 2, 1)["symbols"] == ["ANCHOR", "SWAP"]
    input_path = tmp_path / "prices.csv"
    prices.rename_axis("Date").reset_index().melt(
        id_vars="Date", var_name="Symbol", value_name="Close"
    ).to_csv(input_path, index=False)
    date_path = tmp_path / "dates.json"
    date_path.write_text(json.dumps({
        "train": {"start": "2024-01-01", "end": "2024-01-01"},
        "validation": {"start": "2024-01-02", "end": "2024-01-02"},
        "test": {"start": "2024-01-03", "end": "2024-01-03"},
    }))
    captured = []
    original_savefig = PdfPages.savefig

    def capture(self, figure, **kwargs):
        axes = figure.axes[0]
        captured.append((axes.get_title(), [text.get_text() for text in axes.texts]))
        return original_savefig(self, figure, **kwargs)

    monkeypatch.setattr(PdfPages, "savefig", capture)
    output = tmp_path / "group.json"
    monkeypatch.setattr(sys, "argv", [
        "screener", "--symbols", "ANCHOR", "OUTLIER", "SWAP",
        "--anchor", "ANCHOR", "--group-size", "2", "--min-coverage", "0.25",
        "--correlation-method", "spearman", "--data", str(input_path),
        "--date-config", str(date_path), "--out", str(output),
    ])
    screener_main()
    result = json.loads(output.read_text())
    assert result["symbols"] == ["ANCHOR", "OUTLIER"]
    assert result["correlation_method"] == "spearman"
    assert result["return_correlation_with_anchor"]["OUTLIER"] == pytest.approx(1.0)
    assert "Spearman" in captured[0][0]
    assert captured[0][1][1] == "1.00"
    assert (tmp_path / "group_correlation.pdf").read_bytes().startswith(b"%PDF-")


def test_spearman_handles_pairwise_missing_values_and_invalid_method(tmp_path, monkeypatch):
    from matplotlib.backends.backend_pdf import PdfPages

    prices, _ = make_data()
    prices.loc[prices.index[::4], "ETH"] = np.nan
    prices["MISSING"] = np.nan
    returns = np.log(prices).diff()
    paired = returns[["BTC", "ETH"]].dropna()
    result = screen_group(prices, "BTC", 2, 0.5, method="spearman")
    expected = paired["BTC"].corr(paired["ETH"], method="spearman")
    captured = []
    original_savefig = PdfPages.savefig

    def capture(self, figure, **kwargs):
        captured.extend(text.get_text() for text in figure.axes[0].texts)
        return original_savefig(self, figure, **kwargs)

    monkeypatch.setattr(PdfPages, "savefig", capture)
    save_correlation_pdf(prices, tmp_path / "spearman.pdf", method="spearman")
    assert captured[1] == f"{expected:.2f}"
    assert captured[3] == "N/A"
    if "ETH" in result["symbols"]:
        assert result["return_correlation_with_anchor"]["ETH"] == pytest.approx(expected)
    with pytest.raises(ValueError, match="Correlation method"):
        screen_group(prices, "BTC", 2, 0.5, method="invalid")
    with pytest.raises(ValueError, match="Correlation method"):
        save_correlation_pdf(prices, tmp_path / "invalid.pdf", method="invalid")


def test_correlation_pdf_contains_pairwise_values_and_unavailable_entries(tmp_path, monkeypatch):
    from matplotlib.backends.backend_pdf import PdfPages

    prices, _ = make_data()
    prices["MISSING"] = np.nan
    expected = np.log(prices).diff().corr(min_periods=2)
    pages = []
    original_savefig = PdfPages.savefig

    def capture(self, figure, **kwargs):
        axes = figure.axes[0]
        pages.append({
            "labels": [tick.get_text() for tick in axes.get_xticklabels()],
            "values": [text.get_text() for text in axes.texts],
        })
        return original_savefig(self, figure, **kwargs)

    monkeypatch.setattr(PdfPages, "savefig", capture)
    output = tmp_path / "correlations.pdf"
    save_correlation_pdf(prices, output)
    assert output.read_bytes().startswith(b"%PDF-")
    assert pages[0]["labels"] == ["BTC", "ETH", "SOL", "MISSING"]
    assert pages[0]["values"][1] == f"{expected.loc['BTC', 'ETH']:.2f}"
    assert pages[0]["values"][3] == "N/A"


def test_correlation_pdf_paginates_all_candidates(tmp_path, monkeypatch):
    from matplotlib.backends.backend_pdf import PdfPages

    prices, _ = make_data()
    prices = pd.concat([prices["BTC"].rename(f"S{i}") for i in range(21)], axis=1)
    labels = []
    original_savefig = PdfPages.savefig

    def capture(self, figure, **kwargs):
        axes = figure.axes[0]
        labels.append((
            [tick.get_text() for tick in axes.get_yticklabels()],
            [tick.get_text() for tick in axes.get_xticklabels()],
        ))
        return original_savefig(self, figure, **kwargs)

    monkeypatch.setattr(PdfPages, "savefig", capture)
    save_correlation_pdf(prices, tmp_path / "matrix.pdf")
    assert len(labels) == 4
    assert labels[1][0][0] == "S0" and labels[1][1] == ["S20"]
    assert labels[2][0] == ["S20"] and labels[2][1][0] == "S0"


def test_screener_rejects_existing_pdf_before_loading_data(tmp_path, monkeypatch):
    output = tmp_path / "group.json"
    pdf = tmp_path / "group_correlation.pdf"
    pdf.write_bytes(b"existing")
    monkeypatch.setattr(sys, "argv", ["screener", "--out", str(output)])
    with pytest.raises(FileExistsError, match="group_correlation.pdf"):
        screener_main()
    assert pdf.read_bytes() == b"existing"
    assert not output.exists()


def test_var_forecasts_and_validation_do_not_use_test_values():
    prices, dates = make_data()
    prices = prices[["BTC", "ETH"]]
    prediction, metrics = run_var_experiment(prices, dates, max_lag=2, horizon=4, folds=3, trials=4)
    changed = prices.copy()
    changed.loc[dates[2][0]:] *= 2
    prediction_changed, metrics_changed = run_var_experiment(
        changed, dates, max_lag=2, horizon=4, folds=3, trials=4
    )
    assert len(prediction) == 8
    assert set(prediction["horizon"]) == {1, 2, 3, 4}
    assert set(prediction["symbol"]) == {"BTC", "ETH"}
    np.testing.assert_allclose(prediction["forecast"], prediction_changed["forecast"])
    assert metrics["validation_mape"] == metrics_changed["validation_mape"]
    assert metrics["best_params"] == metrics_changed["best_params"]
    assert metrics["test_mape"] != metrics_changed["test_mape"]
    assert all(pd.Timestamp(origin) <= dates[1][1] for origin in metrics["validation_origins"])


def test_missing_hour_is_rejected():
    prices, dates = make_data()
    with pytest.raises(ValueError, match="without gaps"):
        run_var_experiment(prices.drop(prices.index[20]), dates, max_lag=1, horizon=3, folds=2, trials=1)
    prices.iloc[20, 1] = np.nan
    with pytest.raises(ValueError, match="missing timestamps or symbols"):
        run_var_experiment(prices, dates, max_lag=1, horizon=3, folds=2, trials=1)


def test_var_model_uses_classical_fit_forecast_and_signal_interface():
    prices, _ = make_data()
    model = build_model("var", {"lag": 1})
    result = model.fit(prices.iloc[:100, :2]).forecast(4)
    assert result.mean.shape == (4, 2)
    assert result.variance.shape == (4, 2)
    assert (result.variance.to_numpy() > 0).all()
    signals = result.decision_signals()
    assert set(signals["symbol"]) == {"BTC", "ETH"}
    assert len(signals) == 8


def test_var_study_rejects_reuse_with_different_training_data(tmp_path):
    prices, _ = make_data()
    prices = prices.iloc[:120, :2]
    storage = f"sqlite:///{tmp_path / 'study.db'}"
    study = search_classical_model(
        prices, "var", origins=[96], horizon=4, max_lag=1, trials=1,
        storage=storage, study_name="test-var",
    )
    assert study.best_params == {"lag": 1}
    changed = prices.copy()
    changed.iloc[0, 0] *= 1.01
    with pytest.raises(ValueError, match="different data"):
        search_classical_model(
            changed, "var", origins=[96], horizon=4, max_lag=1, trials=1,
            storage=storage, study_name="test-var",
        )


def test_preprocessor_aligns_and_train_filter_excludes_future():
    prices, dates = make_data()
    raw = prices.rename_axis("Date").reset_index().melt(
        id_vars="Date", var_name="Symbol", value_name="Close"
    )
    train = DataPreprocessor().prepare_multivariate_prices(raw, ["BTC", "ETH"], *dates[0])
    assert train.index[-1] == dates[0][1]
    assert len(train) == 96
    np.testing.assert_allclose(train, prices.iloc[:96, :2])
    raw = pd.concat([raw, raw.iloc[[0]]])
    with pytest.raises(ValueError, match="Duplicate"):
        DataPreprocessor().prepare_multivariate_prices(raw, ["BTC", "ETH"], *dates[0])


def test_config_includes_last_hour_of_date_only_ends(tmp_path):
    config = {
        "train": {"start": "2024-01-01", "end": "2024-01-01"},
        "validation": {"start": "2024-01-02", "end": "2024-01-02"},
        "test": {"start": "2024-01-03", "end": "2024-01-03"},
    }
    dates = hourly_date_splits(config)
    assert dates[0][1] == pd.Timestamp("2024-01-01 23:00")
    config["test"]["start"] = "2024-01-04"
    config["test"]["end"] = "2024-01-04"
    with pytest.raises(ValueError, match="consecutive"):
        hourly_date_splits(config)


def test_screener_and_var_cli_with_local_data(tmp_path):
    prices, _ = make_data()
    data = prices.rename_axis("Date").reset_index().melt(
        id_vars="Date", var_name="Symbol", value_name="Close"
    )
    data_path = tmp_path / "prices.csv"
    data.to_csv(data_path, index=False)
    date_path = tmp_path / "dates.json"
    date_path.write_text(json.dumps({
        "train": {"start": "2024-01-01", "end": "2024-01-04"},
        "validation": {"start": "2024-01-05", "end": "2024-01-05"},
        "test": {"start": "2024-01-06", "end": "2024-01-06"},
    }))
    group_path = tmp_path / "group.json"
    output = tmp_path / "var"
    subprocess.run([
        sys.executable, "-m", "src.multitask_screener",
        "--symbols", "BTC", "ETH", "SOL", "--anchor", "BTC",
        "--group-size", "2", "--data", str(data_path),
        "--date-config", str(date_path), "--out", str(group_path),
    ], check=True, capture_output=True, text=True)
    assert json.loads(group_path.read_text())["symbols"] == ["BTC", "ETH"]
    assert (tmp_path / "group_correlation.pdf").read_bytes().startswith(b"%PDF-")
    subprocess.run([
        sys.executable, "-m", "src.classical_model_search", "--model", "var",
        "--symbols-file", str(group_path),
        "--data", str(data_path), "--date-config", str(date_path),
        "--max-lag", "2", "--horizon", "4", "--folds", "2", "--trials", "4",
        "--out", str(output),
    ], check=True, capture_output=True, text=True)
    predictions = pd.read_csv(output / "forecasts.csv")
    metrics = json.loads((output / "metrics.json").read_text())
    assert len(predictions) == 8
    assert set(predictions["symbol"]) == {"BTC", "ETH"}
    assert metrics["best_params"]["lag"] in (1, 2)


def test_screener_and_var_fetch_using_existing_collector(monkeypatch, tmp_path):
    prices, _ = make_data()
    data = prices.rename_axis("Date").reset_index().melt(
        id_vars="Date", var_name="Symbol", value_name="Close"
    )
    date_path = tmp_path / "dates.json"
    date_path.write_text(json.dumps({
        "train": {"start": "2024-01-01", "end": "2024-01-04"},
        "validation": {"start": "2024-01-05", "end": "2024-01-05"},
        "test": {"start": "2024-01-06", "end": "2024-01-06"},
    }))
    calls = []

    def fetch(self, **kwargs):
        calls.append(kwargs)
        return data

    monkeypatch.setattr(BinanceDataCollector, "__init__", lambda self: None)
    monkeypatch.setattr(BinanceDataCollector, "fetch_crypto_data", fetch)
    monkeypatch.setattr(sys, "argv", [
        "screener", "--symbols", "BTC", "ETH", "--anchor", "BTC",
        "--group-size", "2", "--date-config", str(date_path),
        "--out", str(tmp_path / "group.json"),
    ])
    screener_main()
    monkeypatch.setattr(sys, "argv", [
        "classical", "--model", "var", "--symbols", "BTC", "ETH",
        "--date-config", str(date_path), "--max-lag", "1",
        "--horizon", "4", "--folds", "2", "--trials", "1",
    ])
    classical_main()
    assert [call["interval"] for call in calls] == ["1h", "1h"]
    assert calls[0]["end_date"] == "2024-01-04 23:00:00"
    assert calls[1]["end_date"] == "2024-01-06 23:00:00"


def test_screener_discovers_active_spot_candidates(monkeypatch, tmp_path):
    prices, _ = make_data()
    data = prices.rename_axis("Date").reset_index().melt(
        id_vars="Date", var_name="Symbol", value_name="Close"
    )
    date_path = tmp_path / "dates.json"
    date_path.write_text(json.dumps({
        "train": {"start": "2024-01-01", "end": "2024-01-04"},
        "validation": {"start": "2024-01-05", "end": "2024-01-05"},
        "test": {"start": "2024-01-06", "end": "2024-01-06"},
    }))
    markets = [
        {"symbol": symbol, "baseAsset": symbol, "quoteAsset": "USDT",
         "status": status, "isSpotTradingAllowed": spot}
        for symbol, status, spot in [
            ("BTC", "TRADING", True), ("ETH", "TRADING", True),
            ("SOL", "TRADING", True), ("OLD", "BREAK", True),
            ("FUTURES", "TRADING", False), ("COINUP", "TRADING", True),
        ]
    ]
    tickers = [
        {"symbol": symbol, "quoteVolume": str(volume)}
        for symbol, volume in [
            ("OLD", 10000), ("FUTURES", 9000), ("COINUP", 8000),
            ("BTC", 300), ("ETH", 200), ("SOL", 100),
        ]
    ]
    calls = []
    monkeypatch.setattr(BinanceDataCollector, "__init__", lambda self: None)
    monkeypatch.setattr(BinanceDataCollector, "get_exchange_info", lambda self: {"symbols": markets})
    monkeypatch.setattr(BinanceDataCollector, "get_24hr_ticker", lambda self: tickers)

    def fetch(self, **kwargs):
        calls.append(kwargs)
        return data

    monkeypatch.setattr(BinanceDataCollector, "fetch_crypto_data", fetch)
    output = tmp_path / "group.json"
    monkeypatch.setattr(sys, "argv", [
        "screener", "--limit", "3", "--group-size", "2",
        "--date-config", str(date_path), "--out", str(output),
    ])
    screener_main()
    result = json.loads(output.read_text())
    assert calls[0]["symbols"] == ["BTC", "ETH", "SOL"]
    assert result["symbols"] == ["BTC", "ETH"]
    assert result["candidate_source"] == "current_binance_24h_quote_volume"


def test_screener_discovers_candidates_from_local_training_data(monkeypatch, tmp_path):
    prices, _ = make_data()
    data = prices.rename_axis("Date").reset_index().melt(
        id_vars="Date", var_name="Symbol", value_name="Close"
    )
    data_path = tmp_path / "prices.csv"
    data.to_csv(data_path, index=False)
    date_path = tmp_path / "dates.json"
    date_path.write_text(json.dumps({
        "train": {"start": "2024-01-01", "end": "2024-01-04"},
        "validation": {"start": "2024-01-05", "end": "2024-01-05"},
        "test": {"start": "2024-01-06", "end": "2024-01-06"},
    }))
    output = tmp_path / "group.json"
    monkeypatch.setattr(sys, "argv", [
        "screener", "--data", str(data_path), "--group-size", "2",
        "--date-config", str(date_path), "--out", str(output),
    ])
    screener_main()
    result = json.loads(output.read_text())
    assert result["symbols"] == ["BTC", "ETH"]
    assert result["candidate_source"] == "local_training_history"


def test_screener_discovery_skips_missing_anchor_history(monkeypatch, tmp_path):
    prices, _ = make_data()
    data = prices.rename_axis("Date").reset_index().melt(
        id_vars="Date", var_name="Symbol", value_name="Close"
    )
    date_path = tmp_path / "dates.json"
    date_path.write_text(json.dumps({
        "train": {"start": "2024-01-01", "end": "2024-01-04"},
        "validation": {"start": "2024-01-05", "end": "2024-01-05"},
        "test": {"start": "2024-01-06", "end": "2024-01-06"},
    }))
    monkeypatch.setattr(BinanceDataCollector, "__init__", lambda self: None)
    monkeypatch.setattr(BinanceDataCollector, "get_exchange_info", lambda self: {"symbols": [
        {"symbol": symbol, "baseAsset": symbol, "quoteAsset": "USDT",
         "status": "TRADING", "isSpotTradingAllowed": True}
        for symbol in ["MISSING", "BTC", "ETH"]
    ]})
    monkeypatch.setattr(BinanceDataCollector, "get_24hr_ticker", lambda self: [
        {"symbol": symbol, "quoteVolume": str(volume)}
        for symbol, volume in [("MISSING", 300), ("BTC", 200), ("ETH", 100)]
    ])
    monkeypatch.setattr(BinanceDataCollector, "fetch_crypto_data", lambda self, **kwargs: data)
    output = tmp_path / "group.json"
    monkeypatch.setattr(sys, "argv", [
        "screener", "--group-size", "2", "--date-config", str(date_path),
        "--out", str(output),
    ])
    screener_main()
    assert json.loads(output.read_text())["symbols"] == ["BTC", "ETH"]


def test_drop_sparse_candidates_leaves_no_undefined_correlations():
    from src.multitask_screener import drop_sparse_candidates

    index = pd.date_range("2024-01-01", periods=100, freq="h")
    rng = np.random.default_rng(0)
    prices = pd.DataFrame(
        {name: 100 * np.exp(rng.normal(size=100).cumsum() / 50) for name in "ABC"}, index=index
    )
    prices.loc[index[:60], "C"] = np.nan
    kept = drop_sparse_candidates(prices, 0.95)
    assert list(kept.columns) == ["A", "B"]
    assert not np.log(kept).diff().corr().isna().any().any()
