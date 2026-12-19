import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import MinMaxScaler

from src import multi_task_horizon_search as search
from src.help_functions.multisymbol_recursive_predictor import recursive_multitask_forecast

SYMBOLS = ['BTC', 'ETH']
LENGTH, HORIZON, STEP = 4, 3, pd.Timedelta('1h')


def fake_predict(model, likelihood, window, batch_size=256):
    window = torch.as_tensor(window)
    return window[:, -1, :] * 0.9 + 0.05, torch.full((len(window), 2), 0.01)


@pytest.fixture(autouse=True)
def patch_predict(monkeypatch):
    for module in ('src.multi_task_horizon_search',
                   'src.help_functions.multisymbol_recursive_predictor'):
        monkeypatch.setattr(f'{module}.predict_with_trained_model', fake_predict)


@pytest.mark.parametrize('target', ['Close', 'Log_Returns'])
def test_batched_rollout_matches_recursive_multitask_forecast(target):
    rng = np.random.default_rng(0)
    dates = pd.date_range('2024-01-01', periods=12, freq='h')
    close = pd.DataFrame({'BTC': 100 + rng.random(12).cumsum(),
                          'ETH': 50 + rng.random(12).cumsum()}, index=dates)
    series = close if target == 'Close' else np.log(close).diff().fillna(0.0)
    scaler = MinMaxScaler().fit(pd.DataFrame(
        {target: [series.min().min() - 1, series.max().max() + 1]}))

    origins = [0, 3, 5]
    windows = np.stack([
        scaler.transform(pd.DataFrame(
            {target: series.iloc[i:i + LENGTH][s].to_numpy()})).reshape(-1)
        for i in origins for s in SYMBOLS
    ]).reshape(len(origins), len(SYMBOLS), LENGTH).transpose(0, 2, 1)
    target_dates = dates[[i + LENGTH for i in origins]]
    base = close.reindex(target_dates - STEP).to_numpy()

    mean_s, var_s = search.rollout(None, None, windows, HORIZON)
    median, lower, upper = search.rollout_prices(
        mean_s, var_s, scaler, target, base, target_dates, STEP, SYMBOLS)

    for n, i in enumerate(origins):
        histories = {s: series.iloc[i:i + LENGTH][[s]].rename(columns={s: target})
                     for s in SYMBOLS}
        expected = recursive_multitask_forecast(
            None, None, histories, SYMBOLS, scaler, scaler, [target], HORIZON,
            target=target, initial_close=close.iloc[i + LENGTH - 1].to_dict())
        for h in range(HORIZON):
            for s, symbol in enumerate(SYMBOLS):
                row = expected.loc[(dates[i + LENGTH - 1] + (h + 1) * STEP, symbol)]
                assert median[n, h, s] == pytest.approx(row['price_median'])
                assert lower[n, h, s] == pytest.approx(row['price_lower'])
                assert upper[n, h, s] == pytest.approx(row['price_upper'])


def test_select_horizon_requires_contiguous_skill():
    table = pd.DataFrame({'skill': [0.3, 0.1, -0.2, 0.4]},
                         index=pd.Index([1, 2, 3, 4], name='horizon'))
    assert search.select_horizon(table) == (2, 4)


def test_by_symbol_table_reports_price_units_and_percent():
    median = np.array([[[110., 55.]]])
    actual = np.array([[[100., 50.]]])
    base = np.array([[90., 40.]])
    table = search.horizon_metrics(median, actual, base, SYMBOLS,
                                   pd.Series([100., 50.], index=SYMBOLS))
    long = search.by_symbol_table(table, SYMBOLS)
    assert long.loc[('BTC', 1), 'mae_price'] == pytest.approx(10.0)
    assert long.loc[('ETH', 1), 'mae_price'] == pytest.approx(5.0)
    assert long.loc[('BTC', 1), 'mape_pct'] == pytest.approx(10.0)
    assert long.loc[('BTC', 1), 'persistence_mae_price'] == pytest.approx(10.0)


def test_direction_accuracy_counts_sign_vs_last_close_and_skips_ties():
    base = np.array([[100., 50.], [100., 50.], [100., 50.], [100., 50.]])
    actual = np.array([[[110., 45.]], [[90., 55.]], [[100., 60.]], [[120., 40.]]])
    median = np.array([[[105., 49.]], [[95., 52.]], [[101., 55.]], [[90., 45.]]])
    table = search.horizon_metrics(median, actual, base, SYMBOLS,
                                   pd.Series([100., 50.], index=SYMBOLS))
    # BTC: hit, hit, tie skipped, miss -> 2/3. ETH: all four directions right -> 1.
    assert table.loc[1, 'dir_acc_BTC'] == pytest.approx(2 / 3)
    assert table.loc[1, 'dir_acc_ETH'] == pytest.approx(1.0)
    assert table.loc[1, 'up_share_BTC'] == pytest.approx(2 / 3)
    assert table.loc[1, 'directional_accuracy'] == pytest.approx((2 / 3 + 1.0) / 2)
    long = search.by_symbol_table(table, SYMBOLS)
    assert long.loc[('BTC', 1), 'direction_acc_pct'] == pytest.approx(100 * 2 / 3)
