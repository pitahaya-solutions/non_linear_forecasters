"""Recursive multi-symbol forecasting for shared LSTM/GP models.

The model is shared across symbols, but each symbol owns an independent
rolling input window.  At every horizon the windows are batched for one model
call, then updated independently with that symbol's forecast.
"""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

from src.help_functions.predictor import predict_with_trained_model


def _inverse_scale(values, feature, scaler):
    """Invert one feature without requiring values for every scaler column."""
    feature_index = list(scaler.feature_names_in_).index(feature)
    values = np.asarray(values, dtype=float)
    if hasattr(scaler, 'min_'):  # MinMaxScaler
        return (values - scaler.min_[feature_index]) / scaler.scale_[feature_index]
    if hasattr(scaler, 'mean_'):  # StandardScaler
        return values * scaler.scale_[feature_index] + scaler.mean_[feature_index]
    if hasattr(scaler, 'center_'):  # RobustScaler
        return values * scaler.scale_[feature_index] + scaler.center_[feature_index]
    raise TypeError(f'Unsupported scaler type: {type(scaler).__name__}')


def _future_value(future_covariates, symbol, step, feature):
    if future_covariates is None or symbol not in future_covariates:
        raise ValueError(
            f'Missing future covariates for {symbol!r}; supply {feature!r} for recursive step {step}'
        )
    covariates = future_covariates[symbol]
    if step >= len(covariates) or feature not in covariates:
        raise ValueError(
            f'Missing {feature!r} for {symbol!r} at recursive step {step}'
        )
    value = covariates.iloc[step][feature]
    if not np.isfinite(value):
        raise ValueError(f'Non-finite {feature!r} for {symbol!r} at recursive step {step}')
    return float(value)


def recursive_multisymbol_forecast(
    model,
    likelihood,
    histories: Mapping[str, pd.DataFrame],
    scaler,
    feature_names: Sequence[str],
    horizon: int,
    target: str = 'Close',
    future_covariates: Mapping[str, pd.DataFrame] | None = None,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Forecast several symbols recursively with one shared model.

    Args:
        histories: Raw (unscaled) per-symbol observations. Each frame must
            contain ``feature_names`` and at least one complete input window.
            The model's sequence length is inferred from the number of rows in
            each frame; use equally long histories for all symbols.
        scaler: Fitted feature scaler. Its columns must be exactly
            ``feature_names`` in the same order.
        feature_names: Ordered model inputs. ``Close`` is mandatory when
            forecasting ``Log_Returns``.
        horizon: Number of recursive steps.
        target: Either ``Close`` or ``Log_Returns``.
        future_covariates: Known future values, indexed by symbol. At each
            step, values are required for every input feature that cannot be
            derived from the forecast (for example Volume or calendar inputs).

    Returns:
        A DataFrame indexed by ``symbol`` and one-based ``horizon``. Intervals
        are conditional one-step intervals along the mean recursive path; they
        are not joint multi-step uncertainty intervals.
    """
    if target not in {'Close', 'Log_Returns'}:
        raise ValueError("target must be 'Close' or 'Log_Returns'")
    if not 0 < confidence < 1:
        raise ValueError('confidence must be between 0 and 1')
    if not histories:
        raise ValueError('histories must contain at least one symbol')
    if list(scaler.feature_names_in_) != list(feature_names):
        raise ValueError('feature_names must match the fitted scaler columns and order')
    if target not in feature_names:
        raise ValueError('target must be a model input feature')
    if target == 'Log_Returns' and 'Close' not in feature_names:
        raise ValueError('Log_Returns forecasting requires Close in feature_names')

    symbols = list(histories)
    sequence_length = len(histories[symbols[0]])
    if sequence_length == 0:
        raise ValueError('histories cannot be empty')
    windows = {}
    for symbol, history in histories.items():
        if len(history) != sequence_length:
            raise ValueError('all histories must have the same sequence length')
        missing = set(feature_names) - set(history.columns)
        if missing:
            raise ValueError(f'{symbol!r} history is missing: {sorted(missing)}')
        window = history.loc[:, feature_names].copy().reset_index(drop=True)
        if not np.isfinite(window.to_numpy(dtype=float)).all():
            raise ValueError(f'{symbol!r} history contains non-finite values')
        windows[symbol] = window

    z_score = norm.ppf(0.5 + confidence / 2)
    records = []
    for step in range(horizon):
        model_input = np.stack([
            np.asarray(scaler.transform(windows[symbol]), dtype=np.float32)
            for symbol in symbols
        ])
        mean, variance = predict_with_trained_model(
            model, likelihood, torch.from_numpy(model_input)
        )
        raw_target = _inverse_scale(mean.detach().cpu().numpy().reshape(-1), target, scaler)
        raw_std = np.sqrt(variance.detach().cpu().numpy().reshape(-1)) / abs(
            scaler.scale_[list(scaler.feature_names_in_).index(target)]
        )
        if not np.isfinite(raw_target).all() or not np.isfinite(raw_std).all():
            raise FloatingPointError('Model produced non-finite predictions or variance')

        for index, symbol in enumerate(symbols):
            prior_close = float(windows[symbol].iloc[-1]['Close'])
            if target == 'Log_Returns':
                log_return = float(raw_target[index])
                lower_return = log_return - z_score * raw_std[index]
                upper_return = log_return + z_score * raw_std[index]
                close = prior_close * np.exp(log_return)
                lower_close = prior_close * np.exp(lower_return)
                upper_close = prior_close * np.exp(upper_return)
            else:
                close = float(raw_target[index])
                if close <= 0:
                    raise ValueError('Close forecasts must be positive to derive Log_Returns')
                log_return = float(np.log(close / prior_close))
                lower_close = close - z_score * raw_std[index]
                upper_close = close + z_score * raw_std[index]

            next_row = {}
            for feature in feature_names:
                if feature == 'Close':
                    next_row[feature] = close
                elif feature == 'Log_Returns':
                    next_row[feature] = log_return
                elif feature == target:
                    next_row[feature] = float(raw_target[index])
                else:
                    next_row[feature] = _future_value(future_covariates, symbol, step, feature)
            windows[symbol] = pd.concat(
                [windows[symbol].iloc[1:], pd.DataFrame([next_row])], ignore_index=True
            )
            records.append({
                'symbol': symbol,
                'horizon': step + 1,
                'baseline_close': prior_close,
                'log_return_mean': log_return,
                'close_mean': close,
                'close_lower': lower_close,
                'close_upper': upper_close,
            })

    return pd.DataFrame(records).set_index(['symbol', 'horizon']).sort_index()
