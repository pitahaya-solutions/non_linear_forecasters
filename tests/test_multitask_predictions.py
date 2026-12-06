import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.help_functions.predictor import forecast_multitask_prices


def test_forecast_multitask_prices_preserves_task_rows():
    scaler = MinMaxScaler().fit(pd.DataFrame({'Close': [10.0, 20.0, 30.0, 40.0]}))
    dates = pd.date_range('2024-01-01', periods=2, freq='h')
    mean = np.array([[0.0, 0.5], [0.5, 1.0]])
    actual = np.array([[0.25, 0.75], [0.75, 0.25]])
    variance = np.full_like(mean, 0.01)
    inputs = np.zeros((2, 3, 2))

    result = forecast_multitask_prices(
        mean, variance, actual, inputs, dates, ['BTC', 'ETH'],
        ['Close'], scaler, 'Close',
    )

    assert result.index.names == ['date', 'symbol']
    assert result.index.tolist() == [
        (dates[0], 'BTC'), (dates[0], 'ETH'),
        (dates[1], 'BTC'), (dates[1], 'ETH'),
    ]
    np.testing.assert_allclose(result['mean'], [10, 25, 25, 40])
    np.testing.assert_allclose(result['actual'], [17.5, 32.5, 32.5, 17.5])


def test_forecast_multitask_prices_rejects_mismatched_shapes():
    scaler = MinMaxScaler().fit(pd.DataFrame({'Close': [10.0, 20.0]}))
    with np.testing.assert_raises_regex(ValueError, 'task count'):
        forecast_multitask_prices(
            np.zeros((2, 3)), np.zeros((2, 3)), np.zeros((2, 3)),
            np.zeros((2, 1, 2)), [1, 2], ['BTC', 'ETH'],
            ['Close'], scaler, 'Close',
        )


def test_forecast_multitask_log_returns_use_each_tasks_close():
    scaler = MinMaxScaler().fit(pd.DataFrame({
        'Close': [100.0, 200.0],
        'Log_Returns': [-0.1, 0.1],
    }))
    dates = pd.date_range('2024-01-01', periods=2, freq='h')
    scaled_inputs = np.zeros((2, 3, 4))
    scaled_inputs[:, -1, :] = [
        [0.0, 0.5, 1.0, 0.5],
        [0.2, 0.5, 0.8, 0.5],
    ]
    mean = np.full((2, 2), 0.5)
    actual = np.full((2, 2), 0.5)

    result = forecast_multitask_prices(
        mean, np.zeros_like(mean), actual, scaled_inputs, dates,
        ['BTC', 'ETH'], ['Close', 'Log_Returns'], scaler, 'Log_Returns',
    )

    np.testing.assert_allclose(result['mean'], result['baseline'])
    np.testing.assert_allclose(result['actual'], result['baseline'])
