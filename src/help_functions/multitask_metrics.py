"""Metrics for multi-task price forecasts."""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from src.data_preprocessor import calendar_end


def training_mean_close(data, symbols, train_dates):
    """Mean observed Close per symbol within the training date range."""
    dates = pd.to_datetime(data['Date'])
    in_train = dates.between(pd.Timestamp(train_dates['start']), calendar_end(train_dates['end']))
    train = data.loc[in_train & data['Symbol'].isin(symbols), ['Symbol', 'Close']].copy()
    train['Close'] = pd.to_numeric(train['Close'], errors='raise')
    if not np.isfinite(train['Close']).all() or (train['Close'] <= 0).any():
        raise ValueError('Training Close values must be finite and positive')
    means = train.groupby('Symbol')['Close'].mean().reindex(symbols)
    if means.isna().any():
        raise ValueError(f"No training Close values for symbols: {means[means.isna()].index.tolist()}")
    return means


def multitask_price_mae(prices, training_means, prediction_col='mean', actual_col='actual'):
    """Return per-symbol raw and training-mean-normalized Close MAE."""
    if prices.empty:
        raise ValueError('No validation price predictions')
    values = prices[[prediction_col, actual_col]].to_numpy()
    if not np.isfinite(values).all():
        raise ValueError('Validation prices must be finite')
    raw_mae = prices.groupby(level='symbol').apply(
        lambda group: mean_absolute_error(group[actual_col], group[prediction_col])
    )
    if not training_means.index.is_unique:
        raise ValueError('Training Close means must have unique symbols')
    if set(raw_mae.index) != set(training_means.index):
        raise ValueError('Prediction symbols do not match training Close means')
    means = training_means.reindex(raw_mae.index)
    if not np.isfinite(means).all() or (means <= 0).any():
        raise ValueError('Training Close means must be finite and positive')
    return pd.DataFrame({
        'raw_mae': raw_mae,
        'normalized_mae': raw_mae / means,
        'training_mean_close': means,
    })
