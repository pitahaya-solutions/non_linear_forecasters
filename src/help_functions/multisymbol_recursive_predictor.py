"""Recursive forecasting for shared and joint multi-symbol LSTM/GP models.

The model is shared across symbols, but each symbol owns an independent
rolling input window.  At every horizon the windows are batched for one model
call, then updated independently with that symbol's forecast.
"""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

from src.help_functions.predictor import (
    forecast_multitask_targets, multitask_target_prices,
    predict_with_trained_model,
)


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
        scaled_target = mean.detach().cpu().numpy().reshape(-1)
        scaled_std = np.sqrt(variance.detach().cpu().numpy().reshape(-1))
        scaled_bounds = pd.DataFrame(
            0.0, index=range(len(symbols) * 3), columns=scaler.feature_names_in_
        )
        scaled_bounds[target] = np.concatenate([
            scaled_target,
            scaled_target - z_score * scaled_std,
            scaled_target + z_score * scaled_std,
        ])
        target_bounds = pd.DataFrame(
            scaler.inverse_transform(scaled_bounds),
            columns=scaler.feature_names_in_,
        )[target]
        raw_target = target_bounds.iloc[:len(symbols)].to_numpy()
        lower_target = target_bounds.iloc[len(symbols):2 * len(symbols)].to_numpy()
        upper_target = target_bounds.iloc[2 * len(symbols):].to_numpy()
        if not np.isfinite(
            np.concatenate([raw_target, lower_target, upper_target])
        ).all():
            raise FloatingPointError('Model produced non-finite predictions or variance')

        for index, symbol in enumerate(symbols):
            prior_close = float(windows[symbol].iloc[-1]['Close'])
            if target == 'Log_Returns':
                log_return = float(raw_target[index])
                lower_return = float(lower_target[index])
                upper_return = float(upper_target[index])
                close = prior_close * np.exp(log_return)
                lower_close = prior_close * np.exp(lower_return)
                upper_close = prior_close * np.exp(upper_return)
            else:
                close = float(raw_target[index])
                if close <= 0:
                    raise ValueError('Close forecasts must be positive to derive Log_Returns')
                log_return = float(np.log(close / prior_close))
                lower_close = float(lower_target[index])
                upper_close = float(upper_target[index])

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


def recursive_multitask_forecast(
    model,
    likelihood,
    histories: Mapping[str, pd.DataFrame],
    symbols: Sequence[str],
    feature_scaler,
    target_scaler,
    feature_names: Sequence[str],
    horizon: int,
    target: str = 'Close',
    initial_close: Mapping[str, float] | None = None,
    future_covariates: Mapping[str, pd.DataFrame] | None = None,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Forecast a joint multi-task model recursively.

    ``symbols`` must be in the model's training order. Histories contain raw
    inputs on the same consecutive hourly DatetimeIndex. ``initial_close``
    contains the last observed Close per symbol, separately from model inputs.
    Future covariate row 0 is for the first forecast hour; values are needed
    only when another prediction follows and the feature cannot be derived
    from the target and initial Close.

    The point forecast is fed back at each step. For log returns, price
    conversion uses the conditional median price path. Intervals are
    conditional one-step intervals along that path, not multi-step coverage
    intervals. Target forecasts do not require initial Close.
    """
    symbols = list(symbols)
    feature_names = list(feature_names)
    if not symbols or len(set(symbols)) != len(symbols) or set(histories) != set(symbols):
        raise ValueError('histories must contain each distinct symbol in training order')
    if not feature_names or len(set(feature_names)) != len(feature_names):
        raise ValueError('feature_names must contain distinct features')
    if list(feature_scaler.feature_names_in_) != feature_names:
        raise ValueError('feature_names must match the fitted feature scaler columns and order')
    if target not in {'Close', 'Log_Returns'}:
        raise ValueError("target must be 'Close' or 'Log_Returns'")
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError('horizon must be a positive integer')
    if not 0 < confidence < 1:
        raise ValueError('confidence must be between 0 and 1')

    windows = {}
    dates = histories[symbols[0]].index
    if not isinstance(dates, pd.DatetimeIndex) or dates.empty or dates.has_duplicates:
        raise ValueError('histories must have a non-empty unique DatetimeIndex')
    if len(dates) > 1 and not (dates[1:] - dates[:-1] == pd.Timedelta('1h')).all():
        raise ValueError('history dates must be consecutive hourly timestamps')
    for symbol in symbols:
        history = histories[symbol]
        if not history.index.equals(dates):
            raise ValueError('all histories must have the same hourly timestamps')
        window = history.loc[:, feature_names].copy()
        if not np.isfinite(window.to_numpy(dtype=float)).all():
            raise ValueError(f'{symbol!r} history contains non-finite values')
        windows[symbol] = window

    closes = None
    if initial_close is not None:
        if set(initial_close) != set(symbols):
            raise ValueError('initial_close must contain every symbol')
        closes = {symbol: float(initial_close[symbol]) for symbol in symbols}
        if not all(np.isfinite(value) and value > 0 for value in closes.values()):
            raise ValueError('initial_close values must be finite and positive')
    if horizon > 1 and closes is None and (
        (target == 'Log_Returns' and 'Close' in feature_names)
        or (target == 'Close' and 'Log_Returns' in feature_names)
    ):
        raise ValueError('initial_close is required to update Close or Log_Returns inputs')

    forecasts = []
    for step in range(horizon):
        scaled = [feature_scaler.transform(windows[symbol]) for symbol in symbols]
        model_input = torch.tensor(np.concatenate(scaled, axis=1)[None, :, :], dtype=torch.float32)
        mean, variance = predict_with_trained_model(model, likelihood, model_input)
        if mean.shape != (1, len(symbols)) or variance.shape != mean.shape:
            raise ValueError(f'Expected prediction shape (1, {len(symbols)}), got {tuple(mean.shape)} and {tuple(variance.shape)}')
        forecast_date = dates[-1] + (step + 1) * pd.Timedelta('1h')
        forecast = forecast_multitask_targets(
            pd.DataFrame(mean.detach().cpu().numpy()),
            pd.DataFrame(variance.detach().cpu().numpy()),
            None,
            [forecast_date],
            symbols,
            target_scaler,
            target,
            confidence,
        )
        if target == 'Close' or closes is not None:
            previous_close = None if closes is None else pd.Series(
                [closes[symbol] for symbol in symbols], index=forecast.index
            )
            forecast = multitask_target_prices(forecast, target, previous_close)
            if 'previous_close' in forecast:
                forecast = forecast.drop(columns='previous_close')
        forecast.insert(0, 'horizon', step + 1)
        forecasts.append(forecast)
        if step + 1 == horizon:
            continue
        for symbol in symbols:
            row = forecast.loc[(forecast_date, symbol)]
            value = row['target_mean']
            price = row['price_median'] if 'price_median' in row else None
            prior_close = closes[symbol] if closes is not None else None
            log_return = (value if target == 'Log_Returns' else
                          np.log(price / prior_close) if prior_close is not None and price > 0 else None)
            if closes is not None:
                if price is None or price <= 0:
                    raise ValueError('A positive Close forecast is required for recursion')
                closes[symbol] = price
            next_row = {}
            for feature in feature_names:
                if feature == target:
                    next_row[feature] = value
                elif feature == 'Close' and price is not None:
                    next_row[feature] = price
                elif feature == 'Log_Returns' and log_return is not None:
                    next_row[feature] = log_return
                else:
                    next_row[feature] = _future_value(future_covariates, symbol, step, feature)
            windows[symbol] = pd.concat([
                windows[symbol].iloc[1:],
                pd.DataFrame([next_row], index=[forecast_date]),
            ])

    return pd.concat(forecasts)
