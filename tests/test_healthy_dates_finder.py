import numpy as np
import pandas as pd
import pytest

from src.healthy_dates_finder import find_healthy_dates, healthy_runs, split_run

SYMBOLS = ['BTCUSDT', 'ETHUSDT']


def make_data(days=20):
    hours = pd.date_range('2024-01-01', periods=days * 24, freq='h')
    return pd.DataFrame([(d, s, 100.0) for s in SYMBOLS for d in hours],
                        columns=['Date', 'Symbol', 'Close'])


def test_longest_contiguous_run_is_split_consecutively():
    data = make_data()
    # Jan 8: ETH loses 5 hours. Jan 3: BTC has a non-positive Close.
    data = data[~((data['Symbol'] == 'ETHUSDT')
                  & (data['Date'] >= '2024-01-08 03:00') & (data['Date'] < '2024-01-08 08:00'))]
    data.loc[(data['Symbol'] == 'BTCUSDT') & (data['Date'] == '2024-01-03 05:00'), 'Close'] = 0.0

    result, runs = find_healthy_dates(data, SYMBOLS, '1h', ratios=(0.5, 0.25, 0.25))

    assert [r[2] for r in runs] == [2, 4, 12]
    assert result['healthy_run'] == {'start': '2024-01-09', 'end': '2024-01-20', 'count': 12}
    assert result['train'] == {'start': '2024-01-09', 'end': '2024-01-14', 'count': 6}
    assert result['validation'] == {'start': '2024-01-15', 'end': '2024-01-17', 'count': 3}
    assert result['test'] == {'start': '2024-01-18', 'end': '2024-01-20', 'count': 3}


def test_missing_symbol_has_no_healthy_days():
    with pytest.raises(ValueError, match='No healthy day'):
        find_healthy_dates(make_data(), SYMBOLS + ['SOLUSDT'], '1h')


def test_tolerance_and_short_runs():
    data = make_data(10)
    data = data[data['Date'] != '2024-01-05 03:00']  # one of 24 bars missing, ETH and BTC
    strict, _ = find_healthy_dates(data, SYMBOLS, '1h', min_completeness=1.0)
    assert strict['healthy_run']['count'] == 5
    tolerant, _ = find_healthy_dates(data, SYMBOLS, '1h', min_completeness=0.9)
    assert tolerant['healthy_run']['count'] == 10
    with pytest.raises(ValueError, match='too short'):
        split_run('2024-01-01', '2024-01-02', (0.6, 0.2, 0.2))
    with pytest.raises(ValueError, match='min_days'):
        find_healthy_dates(data, SYMBOLS, '1h', min_completeness=1.0, min_days=6)


def test_runs_helper():
    days = pd.date_range('2024-01-01', periods=5)
    runs = healthy_runs(pd.Series([True, True, False, True, True], index=days))
    assert [(r[0].day, r[1].day, r[2]) for r in runs] == [(1, 2, 2), (4, 5, 2)]
