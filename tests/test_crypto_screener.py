import requests
import pytest
import pandas as pd

from crypto_screener import main, spot_usdt_markets
from src.binance_data_collector import BinanceDataCollector, NoDataCollectedError


def test_spot_usdt_markets_excludes_non_spot_and_inactive_markets():
    exchange_info = {
        "symbols": [
            {
                "symbol": "BTCUSDT",
                "baseAsset": "BTC",
                "quoteAsset": "USDT",
                "status": "TRADING",
                "isSpotTradingAllowed": True,
            },
            {
                "symbol": "ETHUSDT",
                "baseAsset": "ETH",
                "quoteAsset": "USDT",
                "status": "TRADING",
                "isSpotTradingAllowed": False,
            },
            {
                "symbol": "BTCUSDT",
                "baseAsset": "BTC",
                "quoteAsset": "USDT",
                "status": "TRADING",
                "contractType": "PERPETUAL",
            },
            {
                "symbol": "SOLUSDC",
                "baseAsset": "SOL",
                "quoteAsset": "USDC",
                "status": "TRADING",
                "isSpotTradingAllowed": True,
            },
        ]
    }

    markets = spot_usdt_markets(exchange_info)

    assert list(markets) == ["BTCUSDT"]
    assert markets["BTCUSDT"]["baseAsset"] == "BTC"


def test_make_request_includes_binance_api_error(monkeypatch, tmp_path):
    response = requests.Response()
    response.status_code = 400
    response.url = "https://api.binance.com/api/v3/klines"
    response._content = b'{"code":-1121,"msg":"Invalid symbol."}'

    def fake_get(*args, **kwargs):
        return response

    monkeypatch.setattr("src.binance_data_collector.requests.get", fake_get)
    collector = BinanceDataCollector(data_dir=str(tmp_path))

    try:
        collector._make_request("/api/v3/klines")
    except requests.exceptions.HTTPError as error:
        assert "Binance API error -1121: Invalid symbol." in str(error)
    else:
        raise AssertionError("Expected Binance API error to be raised")


def test_fetch_klines_does_not_swallow_http_error(monkeypatch, tmp_path):
    collector = BinanceDataCollector(data_dir=str(tmp_path))
    api_error = requests.exceptions.HTTPError(
        "Binance API error -1121: Invalid symbol."
    )

    def fail_request(*args, **kwargs):
        raise api_error

    monkeypatch.setattr(collector, "_make_request", fail_request)

    try:
        collector.fetch_klines("NOTREALUSDT")
    except requests.exceptions.HTTPError as error:
        assert error is api_error
    else:
        raise AssertionError("Expected the HTTP error to propagate")


def test_screener_continues_after_api_error_and_empty_history(monkeypatch, tmp_path, capsys):
    symbols = [f"COIN{i}USDT" for i in range(40)]
    markets = [
        {"symbol": symbol, "baseAsset": f"COIN{i}", "quoteAsset": "USDT",
         "status": "TRADING", "isSpotTradingAllowed": True}
        for i, symbol in enumerate(symbols)
    ]
    monkeypatch.setattr(BinanceDataCollector, "get_exchange_info", lambda self: {"symbols": markets})
    monkeypatch.setattr(BinanceDataCollector, "get_24hr_ticker", lambda self: [
        {"symbol": symbol, "quoteVolume": "1000"} for symbol in symbols
    ])

    def request(self, endpoint, params=None, signed=False):
        symbol = params["symbol"]
        if symbol == symbols[0]:
            raise requests.HTTPError("Binance API error -1121: Invalid symbol.")
        if symbol == symbols[1]:
            return []
        return [
            [1704067200000 + i * 86400000, "1", "2", "1", "1.5", "10",
             1704153599999 + i * 86400000, "15", 10, "5", "7", "0"]
            for i in range(14)
        ]

    monkeypatch.setattr(BinanceDataCollector, "_make_request", request)
    output = tmp_path / "screen.csv"
    monkeypatch.setattr("sys.argv", [
        "crypto_screener.py", "--limit", "40", "--data-dir", str(tmp_path),
        "--out", str(output),
    ])
    main()
    captured = capsys.readouterr()
    assert f"Skipping {symbols[0]}: Binance API request failed:" in captured.out
    assert "Binance API error -1121: Invalid symbol." in captured.out
    assert f"Skipping {symbols[1]}:" in captured.out
    assert len(pd.read_csv(output)) == 38


def test_single_symbol_fetch_preserves_network_error(monkeypatch, tmp_path):
    collector = BinanceDataCollector(data_dir=str(tmp_path))
    error = requests.ConnectionError("Connection failed")

    def fail_request(*args, **kwargs):
        raise error

    monkeypatch.setattr(collector, "_make_request", fail_request)
    with pytest.raises(requests.ConnectionError, match="Connection failed"):
        collector.fetch_crypto_data(["BTCUSDT"], days_back=14)


def test_single_symbol_empty_history_has_specific_error(monkeypatch, tmp_path):
    collector = BinanceDataCollector(data_dir=str(tmp_path))
    monkeypatch.setattr(collector, "_make_request", lambda *args, **kwargs: [])
    with pytest.raises(NoDataCollectedError, match="No data was successfully collected"):
        collector.fetch_crypto_data(["BTCUSDT"], days_back=14)


@pytest.mark.parametrize("interval", ["1h", "1d"])
def test_fetch_checks_later_batches_after_empty_initial_batches(monkeypatch, tmp_path, interval):
    collector = BinanceDataCollector(data_dir=str(tmp_path))
    calls = []

    def fetch_klines(symbol, **kwargs):
        calls.append(kwargs["start_time"])
        if len(calls) <= 2:
            return pd.DataFrame()
        return pd.DataFrame({"Date": [kwargs["start_time"]], "Symbol": [symbol]})

    monkeypatch.setattr(collector, "fetch_klines", fetch_klines)
    end = "2024-01-01 04:00:00" if interval == "1h" else "2024-01-05"
    result = collector.fetch_crypto_data(
        ["LATEUSDT"], interval=interval, start_date="2024-01-01",
        end_date=end, limit_per_request=1,
    )
    assert len(calls) == 4
    assert result["Date"].tolist() == [pd.Timestamp(calls[2]), pd.Timestamp(calls[3])]
    assert result["Symbol"].tolist() == ["LATEUSDT", "LATEUSDT"]


def test_empty_full_range_raises_only_after_checking_all_batches(monkeypatch, tmp_path):
    collector = BinanceDataCollector(data_dir=str(tmp_path))
    calls = []

    def fetch_klines(symbol, **kwargs):
        calls.append(kwargs["start_time"])
        return pd.DataFrame()

    monkeypatch.setattr(collector, "fetch_klines", fetch_klines)
    with pytest.raises(NoDataCollectedError, match="No data was successfully collected"):
        collector.fetch_crypto_data(
            ["NONEUSDT"], interval="1h", start_date="2024-01-01",
            end_date="2024-01-01 03:00:00", limit_per_request=1,
        )
    assert len(calls) == 3


def test_fetch_rejects_non_positive_batch_size(monkeypatch, tmp_path):
    collector = BinanceDataCollector(data_dir=str(tmp_path))
    monkeypatch.setattr(collector, "fetch_klines", lambda *args, **kwargs: pd.DataFrame())
    with pytest.raises(ValueError, match="limit_per_request must be positive"):
        collector.fetch_crypto_data(["BTCUSDT"], days_back=1, limit_per_request=0)


def test_multiple_symbols_return_successful_data_despite_request_failure(monkeypatch, tmp_path):
    collector = BinanceDataCollector(data_dir=str(tmp_path))

    def fetch_klines(symbol, **kwargs):
        if symbol == "BADUSDT":
            raise requests.HTTPError("Invalid symbol")
        return pd.DataFrame({"Date": [pd.Timestamp("2024-01-01")], "Symbol": [symbol]})

    monkeypatch.setattr(collector, "fetch_klines", fetch_klines)
    result = collector.fetch_crypto_data(["BADUSDT", "BTCUSDT"], days_back=14)
    assert result["Symbol"].tolist() == ["BTCUSDT"]


def test_multiple_symbols_all_fail_report_each_request_error(monkeypatch, tmp_path):
    collector = BinanceDataCollector(data_dir=str(tmp_path))

    def fetch_klines(symbol, **kwargs):
        raise requests.HTTPError(f"Invalid symbol {symbol}")

    monkeypatch.setattr(collector, "fetch_klines", fetch_klines)
    with pytest.raises(ValueError) as error:
        collector.fetch_crypto_data(["BADUSDT", "OTHERUSDT"], days_back=14)
    assert "BADUSDT: Invalid symbol BADUSDT" in str(error.value)
    assert "OTHERUSDT: Invalid symbol OTHERUSDT" in str(error.value)
