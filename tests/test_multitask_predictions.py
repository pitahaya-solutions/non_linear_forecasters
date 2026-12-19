import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.help_functions.multisymbol_recursive_predictor import recursive_multitask_forecast
from src.help_functions.predictor import (
    forecast_multitask_targets,
    multitask_target_prices,
)


def test_target_forecasts_preserve_task_rows_without_input_features():
    scaler = MinMaxScaler().fit(pd.DataFrame({'Close': [10.0, 40.0]}))
    dates = pd.date_range('2024-01-01', periods=2, freq='h')
    mean = np.array([[0.0, 0.5], [0.5, 1.0]])
    actual = np.array([[0.25, 0.75], [0.75, 0.25]])

    result = forecast_multitask_targets(
        pd.DataFrame(mean), pd.DataFrame(np.full_like(mean, 0.01)),
        pd.DataFrame(actual), dates,
        ['BTC', 'ETH'], scaler, 'Close',
    )

    assert result.index.tolist() == [
        (dates[0], 'BTC'), (dates[0], 'ETH'),
        (dates[1], 'BTC'), (dates[1], 'ETH'),
    ]
    np.testing.assert_allclose(result['target_mean'], [10, 25, 25, 40])
    np.testing.assert_allclose(result['target_actual'], [17.5, 32.5, 32.5, 17.5])
    prices = multitask_target_prices(result, 'Close')
    np.testing.assert_allclose(prices['price_median'], prices['target_mean'])


def test_target_forecasts_reject_mismatched_shapes():
    scaler = MinMaxScaler().fit(pd.DataFrame({'Close': [10.0, 20.0]}))
    with pytest.raises(ValueError, match='task count'):
        forecast_multitask_targets(
            pd.DataFrame(np.zeros((2, 3))),
            pd.DataFrame(np.zeros((2, 3))),
            pd.DataFrame(np.zeros((2, 3))),
            [1, 2], ['BTC', 'ETH'], scaler, 'Close',
        )


def test_log_return_price_conversion_uses_keyed_previous_close_and_variance():
    scaler = MinMaxScaler().fit(pd.DataFrame({'Log_Returns': [-0.1, 0.1]}))
    dates = pd.date_range('2024-01-01', periods=2, freq='h')
    mean = np.full((2, 2), 0.5)
    forecasts = forecast_multitask_targets(
        pd.DataFrame(mean), pd.DataFrame(np.ones_like(mean)),
        pd.DataFrame(mean), dates, ['BTC', 'ETH'], scaler, 'Log_Returns',
    )
    close_history = pd.DataFrame({
        'Date': [dates[0] - pd.Timedelta(hours=1)] * 2 + [dates[1] - pd.Timedelta(hours=1)] * 2,
        'Symbol': ['ETH', 'BTC', 'ETH', 'BTC'],
        'Close': [200., 100., 180., 120.],
    })
    close_history['Date'] += pd.Timedelta(hours=1)
    previous_close = close_history.set_index(['Date', 'Symbol'])['Close']

    result = multitask_target_prices(forecasts, 'Log_Returns', previous_close)

    np.testing.assert_allclose(result['price_median'], [100, 200, 120, 180])
    np.testing.assert_allclose(result['price_actual'], result['price_median'])
    np.testing.assert_allclose(result['price_lower'], result['price_median'] * np.exp(-1.959963984540054 * 0.2))
    np.testing.assert_allclose(result['price_upper'], result['price_median'] * np.exp(1.959963984540054 * 0.2))
    with pytest.raises(ValueError, match='Previous Close'):
        multitask_target_prices(forecasts, 'Log_Returns', previous_close.iloc[:-1])


def test_recursive_multitask_uses_joint_window_and_forecasts_as_inputs(monkeypatch):
    features = ['Log_Returns', 'Volume']
    feature_scaler = MinMaxScaler().fit(pd.DataFrame({
        'Log_Returns': [0.0, 0.1], 'Volume': [0.0, 10.0],
    }))
    target_scaler = MinMaxScaler().fit(pd.DataFrame({'Log_Returns': [0.0, 0.1]}))
    dates = pd.date_range('2024-01-01', periods=2, freq='h')
    histories = {
        'BTC': pd.DataFrame([[0., 1.], [0., 2.]], columns=features, index=dates),
        'ETH': pd.DataFrame([[0., 3.], [0., 4.]], columns=features, index=dates),
    }
    inputs = []

    def fake_predict(model, likelihood, X_test):
        inputs.append(X_test.numpy())
        return torch.tensor([[0.5, 1.0]]), torch.tensor([[0.04, 0.01]])

    monkeypatch.setattr(
        'src.help_functions.multisymbol_recursive_predictor.predict_with_trained_model', fake_predict
    )
    forecasts = recursive_multitask_forecast(
        None, None, histories, ['ETH', 'BTC'], feature_scaler, target_scaler,
        features, 2, target='Log_Returns', initial_close={'BTC': 100, 'ETH': 200},
        future_covariates={
            'BTC': pd.DataFrame({'Volume': [6.]}),
            'ETH': pd.DataFrame({'Volume': [5.]}),
        },
    )

    np.testing.assert_allclose(inputs[0][0, -1], [0, 0.4, 0, 0.2])
    np.testing.assert_allclose(inputs[1][0, -1], [0.5, 0.5, 1, 0.6])
    first_date = dates[-1] + pd.Timedelta('1h')
    second_date = first_date + pd.Timedelta('1h')
    assert forecasts.loc[(first_date, 'ETH'), 'price_median'] == pytest.approx(200 * np.exp(0.05))
    assert forecasts.loc[(second_date, 'ETH'), 'price_median'] == pytest.approx(200 * np.exp(0.1))
    assert forecasts.loc[(second_date, 'BTC'), 'price_median'] == pytest.approx(100 * np.exp(0.2))
    assert 'previous_close' not in forecasts
    assert 'target_actual' not in forecasts


def test_recursive_log_returns_without_close_support_standard_scaler(monkeypatch):
    features = ['Log_Returns']
    scaler = StandardScaler().fit(pd.DataFrame({'Log_Returns': [-0.1, 0.1]}))
    dates = pd.date_range('2024-01-01', periods=2, freq='h')
    histories = {
        symbol: pd.DataFrame({'Log_Returns': [0., 0.]}, index=dates)
        for symbol in ['BTC', 'ETH']
    }
    inputs = []

    def fake_predict(model, likelihood, window):
        inputs.append(window.numpy())
        return torch.tensor([[0.5, 1.0]]), torch.tensor([[0.04, 0.01]])

    monkeypatch.setattr(
        'src.help_functions.multisymbol_recursive_predictor.predict_with_trained_model', fake_predict
    )
    result = recursive_multitask_forecast(
        None, None, histories, ['BTC', 'ETH'], scaler, scaler, features,
        2, target='Log_Returns',
    )

    np.testing.assert_allclose(inputs[1][0, -1], [0.5, 1.0])
    np.testing.assert_allclose(result['target_mean'], [0.05, 0.1, 0.05, 0.1])
    assert 'price_median' not in result


def test_recursive_multitask_requires_future_covariates_and_uses_hourly_alignment(monkeypatch):
    scaler = MinMaxScaler().fit(pd.DataFrame({'Volume': [0., 10.]}))
    target_scaler = MinMaxScaler().fit(pd.DataFrame({'Close': [0., 100.]}))
    dates = pd.date_range('2024-01-01', periods=2, freq='h')
    histories = {
        symbol: pd.DataFrame({'Volume': [1., 2.]}, index=dates)
        for symbol in ['BTC', 'ETH']
    }
    monkeypatch.setattr(
        'src.help_functions.multisymbol_recursive_predictor.predict_with_trained_model',
        lambda model, likelihood, inputs: (torch.tensor([[0.5, 0.6]]), torch.zeros((1, 2))),
    )
    with pytest.raises(ValueError, match='Missing future covariates'):
        recursive_multitask_forecast(None, None, histories, ['BTC', 'ETH'], scaler,
                                     target_scaler, ['Volume'], 2)
    one_step = recursive_multitask_forecast(None, None, histories, ['BTC', 'ETH'], scaler,
                                            target_scaler, ['Volume'], 1)
    assert one_step['price_median'].to_numpy() == pytest.approx([50., 60.])
    histories['ETH'].index = dates + pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match='same hourly timestamps'):
        recursive_multitask_forecast(None, None, histories, ['BTC', 'ETH'], scaler,
                                     target_scaler, ['Volume'], 1)


def test_recursive_multitask_runs_with_real_gp():
    from gpytorch.kernels import RBFKernel
    from gpytorch.likelihoods import MultitaskGaussianLikelihood
    from src.deep_kernel import LstmExtractorSameSizeLayers
    from src.gpytorch_model import DeepKernelSVGP, MultiTaskLatentSVGP

    scaler = MinMaxScaler().fit(pd.DataFrame({'Close': [10., 100.]}))
    dates = pd.date_range('2024-01-01', periods=2, freq='h')
    histories = {
        'BTC': pd.DataFrame({'Close': [50., 51.]}, index=dates),
        'ETH': pd.DataFrame({'Close': [20., 21.]}, index=dates),
    }
    extractor = LstmExtractorSameSizeLayers(input_size=2, output_size=1, hidden_size=3,
                                             num_layers=1, dropout=0.)
    gp = MultiTaskLatentSVGP(
        inducing_points=torch.randn(3, 3),
        base_kernel=RBFKernel(batch_shape=torch.Size([1])),
        num_latents=1, num_tasks=2, use_natural_gradient=False,
    )
    model = DeepKernelSVGP(extractor, gp)
    result = recursive_multitask_forecast(
        model, MultitaskGaussianLikelihood(num_tasks=2), histories, ['BTC', 'ETH'],
        scaler, scaler, ['Close'], 2,
    )
    assert result.shape[0] == 4
    assert np.isfinite(result.to_numpy()).all()
