import importlib
import sys

import numpy as np
import optuna
import pandas as pd
import pytest
import torch

from src.help_functions.multitask_metrics import multitask_price_mae, training_mean_close


def test_training_mean_close_excludes_later_dates():
    data = pd.DataFrame({
        'Date': pd.to_datetime([
            '2024-01-01 00:00', '2024-01-01 23:00', '2024-01-02 00:00',
            '2024-01-01 00:00', '2024-01-01 23:00', '2024-01-02 00:00',
        ]),
        'Symbol': ['BTC', 'BTC', 'BTC', 'ETH', 'ETH', 'ETH'],
        'Close': [100, 300, 9000, 10, 30, 9000],
    })
    means = training_mean_close(
        data, ['ETH', 'BTC'], {'start': '2024-01-01', 'end': '2024-01-01'}
    )
    assert means.to_dict() == {'ETH': 20, 'BTC': 200}


def test_normalized_mae_gives_each_symbol_equal_weight():
    prices = pd.DataFrame({
        'mean': [110, 14, 310, 34],
        'actual': [100, 10, 300, 30],
    }, index=pd.MultiIndex.from_product(
        [pd.date_range('2024-01-01', periods=2, freq='h'), ['BTC', 'ETH']],
        names=['date', 'symbol'],
    ))
    metrics = multitask_price_mae(prices, pd.Series({'BTC': 200.0, 'ETH': 20.0}))
    assert metrics['raw_mae'].to_dict() == {'BTC': 10, 'ETH': 4}
    assert metrics['normalized_mae'].to_dict() == {'BTC': 0.05, 'ETH': 0.2}
    assert metrics['normalized_mae'].mean() == pytest.approx(0.125)


@pytest.mark.parametrize('means', [
    pd.Series({'BTC': 100.0}),
    pd.Series({'BTC': 100.0, 'ETH': 0.0}),
    pd.Series({'BTC': 100.0, 'ETH': np.nan}),
])
def test_normalized_mae_rejects_missing_or_invalid_denominators(means):
    prices = pd.DataFrame(
        {'mean': [1.0, 2.0], 'actual': [1.0, 3.0]},
        index=pd.MultiIndex.from_tuples(
            [('2024-01-01', 'BTC'), ('2024-01-01', 'ETH')],
            names=['date', 'symbol'],
        ),
    )
    with pytest.raises(ValueError):
        multitask_price_mae(prices, means)


def test_objective_uses_normalized_close_mae_for_selection_and_trial(monkeypatch, caplog):
    monkeypatch.setattr(sys, 'argv', ['trial', '--symbols', 'BTC', 'ETH', '--device', 'cpu'])
    module = importlib.import_module('src.optuna_trial_multi_task_hourly')
    monkeypatch.setattr(module, 'SYMBOLS', ['BTC', 'ETH'])
    monkeypatch.setattr(module, 'TASK_NUMBER', 2)
    monkeypatch.setattr(module, 'DEVICE', 'cpu')
    monkeypatch.setattr(module, 'TARGET_COLUMN', 'Close')
    monkeypatch.setattr(module, 'INPUT_STUDY_FEATURES', ['Volume'])
    monkeypatch.setattr(module, 'config_dates', {
        'train': {'start': '2024-01-01', 'end': '2024-01-01'},
        'validation': {'start': '2024-01-02', 'end': '2024-01-02'},
        'test': {'start': '2024-01-03', 'end': '2024-01-03'},
    })
    dates = pd.date_range('2024-01-01', periods=72, freq='h')
    data = pd.concat([
        pd.DataFrame({
            'Date': dates, 'Symbol': symbol, 'Close': base + np.arange(72),
            'Volume': base * 2 + np.arange(72),
        })
        for symbol, base in [('BTC', 1000), ('ETH', 10)]
    ], ignore_index=True)

    class Collector:
        def fetch_crypto_data(self, **kwargs):
            return data.copy()

    monkeypatch.setattr(module, 'BinanceDataCollector', Collector)
    monkeypatch.setattr(
        module.DataPreprocessor, 'prepare_features',
        lambda self, frame, **kwargs: frame,
    )
    captured = {}

    def fake_train(model, train_data, val_data, likelihood, validation_metric, **kwargs):
        assert train_data.tensors[0].shape[-1] == 2
        actual = val_data.tensors[1]
        mean = actual + torch.tensor([0.01, 0.02])
        captured['mean'] = mean
        captured['likelihood'] = likelihood
        captured['model'] = model
        captured['inputs'] = val_data.tensors[0]
        captured['first_selection'] = validation_metric(actual + torch.tensor([0.02, 0.01]))
        captured['selection'] = validation_metric(mean)
        return model, likelihood, {}, {'best_selection_metric': captured['selection']}

    def fake_predict(model, likelihood, X_test):
        assert model is captured['model']
        assert likelihood is captured['likelihood']
        torch.testing.assert_close(X_test, captured['inputs'])
        return captured['mean'], torch.zeros_like(captured['mean'])

    monkeypatch.setattr(module, 'train_with_gp', fake_train)
    monkeypatch.setattr(module, 'predict_with_trained_model', fake_predict)
    trial = optuna.trial.FixedTrial({
        'lstm_shape_lag': 5, 'lstm_hidden_size': 3, 'latent_dimensions': 1,
        'batch_size': 16, 'num_layers': 1, 'dropout': 0.0,
        'starting_learning_rate': 0.001, 'max_epochs_per_cycle': 10,
        'inducing_points': 50,
    })

    with caplog.at_level('INFO'):
        result = module.objective(trial)

    assert trial.user_attrs['training_mean_close_by_symbol'] == {'BTC': 1011.5, 'ETH': 21.5}
    expected = ((10.13 / 1011.5) + (20.26 / 21.5)) / 2
    assert result == pytest.approx(expected, rel=1e-5)
    assert captured['selection'] == pytest.approx(result)
    assert trial.user_attrs['validation_mae_by_symbol'] == pytest.approx(
        {'BTC': 10.13, 'ETH': 20.26}, rel=1e-5
    )
    assert trial.user_attrs['validation_normalized_mae_by_symbol']['BTC'] == pytest.approx(
        10.13 / 1011.5, rel=1e-5
    )
    history = trial.user_attrs['validation_mae_by_epoch']
    assert [entry['epoch'] for entry in history] == [1, 2]
    assert history[0]['normalized_mae'] == pytest.approx(captured['first_selection'])
    assert history[0]['symbols']['BTC']['raw_mae'] == pytest.approx(20.26, rel=1e-5)
    assert history[0]['symbols']['ETH']['raw_mae'] == pytest.approx(10.13, rel=1e-5)
    assert history[1]['normalized_mae'] == pytest.approx(result)
    assert history[1]['symbols']['BTC']['normalized_mae'] == pytest.approx(10.13 / 1011.5, rel=1e-5)
    assert 'Epoch 1 validation BTC: Close MAE=' in caplog.text
    assert 'Epoch 2 validation ETH: Close MAE=' in caplog.text


def test_log_return_objective_uses_separate_price_context_and_excludes_gaps(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['trial', '--symbols', 'BTC', 'ETH', '--device', 'cpu'])
    module = importlib.import_module('src.optuna_trial_multi_task_hourly')
    monkeypatch.setattr(module, 'SYMBOLS', ['BTC', 'ETH'])
    monkeypatch.setattr(module, 'TASK_NUMBER', 2)
    monkeypatch.setattr(module, 'DEVICE', 'cpu')
    monkeypatch.setattr(module, 'TARGET_COLUMN', 'Log_Returns')
    monkeypatch.setattr(module, 'INPUT_STUDY_FEATURES', ['Volume'])
    monkeypatch.setattr(module, 'config_dates', {
        'train': {'start': '2024-01-01', 'end': '2024-01-01'},
        'validation': {'start': '2024-01-02', 'end': '2024-01-02'},
        'test': {'start': '2024-01-03', 'end': '2024-01-03'},
    })
    dates = pd.date_range('2024-01-01', periods=72, freq='h')
    data = pd.concat([
        pd.DataFrame({
            'Date': dates, 'Symbol': symbol, 'Close': base + np.arange(72),
            'Volume': base * 2 + np.arange(72),
        })
        for symbol, base in [('BTC', 1000), ('ETH', 10)]
    ], ignore_index=True)
    data = data.loc[~((data['Date'] == pd.Timestamp('2024-01-02 10:00')) &
                      (data['Symbol'] == 'ETH'))].copy()
    data['Log_Returns'] = data.groupby('Symbol')['Close'].transform(lambda x: np.log(x).diff())

    class Collector:
        def fetch_crypto_data(self, **kwargs):
            return data.copy()

    monkeypatch.setattr(module, 'BinanceDataCollector', Collector)
    monkeypatch.setattr(module.DataPreprocessor, 'prepare_features', lambda self, frame, **kwargs: frame)
    captured = {}

    def fake_train(model, train_data, val_data, likelihood, validation_metric, **kwargs):
        assert train_data.tensors[0].shape[-1] == 2
        assert len(val_data) == 18
        captured['mean'] = val_data.tensors[1]
        score = validation_metric(captured['mean'])
        return model, likelihood, {}, {'best_selection_metric': score}

    monkeypatch.setattr(module, 'train_with_gp', fake_train)
    monkeypatch.setattr(
        module, 'predict_with_trained_model',
        lambda model, likelihood, X_test: (captured['mean'], torch.zeros_like(captured['mean'])),
    )
    trial = optuna.trial.FixedTrial({
        'lstm_shape_lag': 5, 'lstm_hidden_size': 3, 'latent_dimensions': 1,
        'batch_size': 16, 'num_layers': 1, 'dropout': 0.0,
        'starting_learning_rate': 0.001, 'max_epochs_per_cycle': 10,
        'inducing_points': 50,
    })

    # The trial casts validation targets to float32, so rounding is amplified by the
    # price level (BTC ~1000): allow float32-sized error, not exact zero.
    assert module.objective(trial) == pytest.approx(0.0, abs=1e-6)
    assert trial.user_attrs['validation_mae_by_symbol'] == pytest.approx({'BTC': 0, 'ETH': 0}, abs=1e-3)
