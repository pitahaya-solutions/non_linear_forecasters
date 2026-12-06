import pandas as pd
from gpytorch import Module
from gpytorch.likelihoods import Likelihood
from scipy.stats import norm
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from scipy import stats
from sympy import Union
import torch
import plotly
import numpy as np

def predict_with_trained_model(model: Module, likelihood: Likelihood, X_test: torch.Tensor,
                               batch_size: int = 256):
    """
    Predicts the output using the trained model and likelihood.

    Args:
        model: The trained model.
        likelihood: The likelihood function.
        X_test: The input data for prediction.
    """
    model.eval()
    likelihood.eval()
    device = next(model.parameters()).device

    with torch.no_grad():
        mean = []
        variance = []
        for batch in torch.utils.data.DataLoader(X_test, batch_size=batch_size):
            # Get the predictive distribution
            predictive_dist = likelihood(model(batch.to(device)))

            # Get the mean and variance of the predictions
            mean.append(predictive_dist.mean.cpu())
            variance.append(predictive_dist.variance.cpu())

    mean = torch.cat(mean)
    variance = torch.cat(variance)

    return mean, variance

def predict_with_torch_model(model: Module, X_test: torch.Tensor):
    """
    Predicts the output using the trained PyTorch model.

    Args:
        model: The trained PyTorch model.
        X_test: The input data for prediction.
    """
    model.eval()

    with torch.no_grad():
        mean = []
        variance = []
        for batch in torch.utils.data.DataLoader(X_test):
            # Get the predictions
            predictions = model(batch)

            # Get the mean and variance of the predictions
            mean.append(predictions)
            variance.append(torch.zeros_like(predictions))  # Assuming no variance for standard PyTorch models

    mean = torch.cat(mean)
    variance = torch.cat(variance)

    return mean, variance

def create_df_from_predictions(mean, variance, indexing, actual=None):
    """
    Creates a DataFrame from the predictions.

    Args:
        mean: The mean predictions.
        variance: The variance of the predictions.
        indexing: The index for the DataFrame.
        actual: Optional observed target values.
    """
    predictions_df = pd.DataFrame({
        'mean': mean,
        'variance': variance
    }, index=indexing)
    if actual is not None:
        predictions_df['actual'] = np.asarray(actual).reshape(-1)

    return predictions_df


def log_return_forecast(predictions, inputs, features, scaler, confidence=0.95):
    """Unscale one-step log-return forecasts and reconstruct Close prices.

    ``predictions`` must contain scaled ``mean`` and ``variance`` columns, plus
    an optional scaled ``actual`` column.  The final observed Close in each
    input sequence is used as the price baseline:

    ``next_close = previous_close * exp(next_log_return)``.

    The GP interval is formed in log-return space before exponentiation, which
    preserves the strictly-positive support of prices.
    """
    columns = list(scaler.feature_names_in_)
    if 'Log_Returns' not in columns:
        raise ValueError("Scaler must include the 'Log_Returns' feature")
    if 'Close' not in features:
        raise ValueError("Log-return forecasts require Close as an input feature")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")

    target_index = columns.index('Log_Returns')
    scale = scaler.scale_[target_index]
    if scale == 0:
        raise ValueError("Log_Returns scaler scale must be non-zero")
    mean = (predictions['mean'].to_numpy() - scaler.min_[target_index]) / scale
    std = np.sqrt(predictions['variance'].to_numpy()) / abs(scale)
    if not np.isfinite(np.column_stack([mean, std])).all() or (std < 0).any():
        raise ValueError("Non-finite GP predictions or variance")

    close_index = columns.index('Close')
    last_close = ((inputs[:, -1, features.index('Close')] - scaler.min_[close_index]) /
                  scaler.scale_[close_index])
    if not np.isfinite(last_close).all() or (last_close <= 0).any():
        raise ValueError("Previous close must be finite and positive")

    z_score = norm.ppf(0.5 + confidence / 2)
    lower_return, upper_return = mean - z_score * std, mean + z_score * std
    result = pd.DataFrame({
        'baseline': last_close,
        'log_return_mean': mean,
        'log_return_std': std,
        'log_return_lower': lower_return,
        'log_return_upper': upper_return,
        'mean': last_close * np.exp(mean),
        'lower_95': last_close * np.exp(lower_return),
        'upper_95': last_close * np.exp(upper_return),
    }, index=predictions.index)
    if 'actual' in predictions:
        actual_return = (predictions['actual'].to_numpy() - scaler.min_[target_index]) / scale
        result['actual_log_return'] = actual_return
        result['actual'] = last_close * np.exp(actual_return)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Non-finite price predictions or intervals")
    return result


def forecast_prices(predictions, inputs, features, scaler, target):
    """Return raw Close forecasts for either a Close or Log_Returns target.

    For ``Log_Returns``, this is a backwards-compatible wrapper around
    :func:`log_return_forecast`; it also exposes the unscaled return columns.
    """
    if target == 'Log_Returns':
        return log_return_forecast(predictions, inputs, features, scaler)

    columns = list(scaler.feature_names_in_)
    target_index = columns.index(target)
    scale = scaler.scale_[target_index]
    mean = (predictions['mean'].to_numpy() - scaler.min_[target_index]) / scale
    actual = (predictions['actual'].to_numpy() - scaler.min_[target_index]) / scale
    std = np.sqrt(predictions['variance'].to_numpy()) / abs(scale)
    if not np.isfinite(np.column_stack([mean, actual, std])).all():
        raise ValueError("Non-finite GP predictions or variance")
    lower, upper = mean - 1.959963984540054 * std, mean + 1.959963984540054 * std
    result = pd.DataFrame(index=predictions.index)
    if 'Close' in features:
        close_index = columns.index('Close')
        last_close = (inputs[:, -1, features.index('Close')] - scaler.min_[close_index]) / scaler.scale_[close_index]
        if not np.isfinite(last_close).all() or (last_close <= 0).any():
            raise ValueError("Previous close must be finite and positive")
        result['baseline'] = last_close
    result['mean'], result['actual'] = mean, actual
    result['lower_95'], result['upper_95'] = lower, upper
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Non-finite price predictions or intervals")
    return result


def forecast_multitask_prices(mean, variance, actual, inputs, indexing, symbols,
                              features, scaler, target, confidence=0.95):
    """Convert ``(samples, tasks)`` scaled predictions into price forecasts."""
    if target not in {'Close', 'Log_Returns'}:
        raise ValueError("target must be 'Close' or 'Log_Returns'")
    if not 0 < confidence < 1:
        raise ValueError('confidence must be between 0 and 1')

    arrays = {
        name: np.asarray(value.detach().cpu() if isinstance(value, torch.Tensor) else value)
        for name, value in {
            'mean': mean,
            'variance': variance,
            'actual': actual,
        }.items()
    }
    if arrays['mean'].ndim != 2:
        raise ValueError(
            f"mean must have shape (samples, tasks), got {arrays['mean'].shape}"
        )
    sample_count, task_count = arrays['mean'].shape
    if task_count != len(symbols):
        raise ValueError(
            f'Prediction task count {task_count} does not match '
            f'{len(symbols)} symbols'
        )
    expected_shape = (sample_count, task_count)
    for name, values in arrays.items():
        if values.shape != expected_shape:
            raise ValueError(
                f'{name} shape {values.shape} does not match prediction shape '
                f'{expected_shape}'
            )
    if len(indexing) != sample_count:
        raise ValueError(
            f'Index has {len(indexing)} rows, expected {sample_count}'
        )
    inputs = np.asarray(inputs)
    if inputs.ndim != 3 or inputs.shape[0] != sample_count:
        raise ValueError(
            f'inputs shape {inputs.shape} does not match {sample_count} samples'
        )

    scaler_features = list(scaler.feature_names_in_)
    feature_names = list(features)
    target_index = scaler_features.index(target)
    target_scale = scaler.scale_[target_index]
    if target_scale == 0:
        raise ValueError(f'{target} scaler scale must be non-zero')

    raw_mean = (arrays['mean'] - scaler.min_[target_index]) / target_scale
    raw_actual = (arrays['actual'] - scaler.min_[target_index]) / target_scale
    raw_std = np.sqrt(arrays['variance']) / abs(target_scale)
    if not np.isfinite(np.stack([raw_mean, raw_actual, raw_std])).all():
        raise ValueError('Non-finite multitask predictions or variance')
    if (raw_std < 0).any():
        raise ValueError('Predictive variance must be non-negative')

    task_rows = np.repeat(np.asarray(indexing), task_count)
    task_labels = np.tile(np.asarray(symbols), sample_count)
    result = pd.DataFrame(
        index=pd.MultiIndex.from_arrays(
            [task_rows, task_labels], names=['date', 'symbol']
        )
    )
    result['target_mean'] = raw_mean.reshape(-1)
    result['target_actual'] = raw_actual.reshape(-1)
    result['target_std'] = raw_std.reshape(-1)
    z_score = norm.ppf(0.5 + confidence / 2)

    if target == 'Close':
        result['mean'] = result['target_mean']
        result['actual'] = result['target_actual']
        result['lower_95'] = raw_mean.reshape(-1) - z_score * raw_std.reshape(-1)
        result['upper_95'] = raw_mean.reshape(-1) + z_score * raw_std.reshape(-1)
    else:
        if 'Close' not in feature_names:
            raise ValueError(
                'Log_Returns forecasts require Close in input features'
            )
        close_index = scaler_features.index('Close')
        close_offsets = (
            np.arange(task_count) * len(feature_names)
            + feature_names.index('Close')
        )
        if inputs.shape[-1] != task_count * len(feature_names):
            raise ValueError(
                f'Expected {task_count * len(feature_names)} input columns, '
                f'got {inputs.shape[-1]}'
            )
        baseline = (
            inputs[:, -1, close_offsets] - scaler.min_[close_index]
        ) / scaler.scale_[close_index]
        if not np.isfinite(baseline).all() or (baseline <= 0).any():
            raise ValueError('Previous close must be finite and positive')
        lower_return = raw_mean - z_score * raw_std
        upper_return = raw_mean + z_score * raw_std
        result['baseline'] = baseline.reshape(-1)
        result['mean'] = (baseline * np.exp(raw_mean)).reshape(-1)
        result['actual'] = (baseline * np.exp(raw_actual)).reshape(-1)
        result['lower_95'] = (baseline * np.exp(lower_return)).reshape(-1)
        result['upper_95'] = (baseline * np.exp(upper_return)).reshape(-1)

    if not np.isfinite(result.to_numpy()).all():
        raise ValueError('Non-finite multitask price predictions or intervals')
    return result


# Kept for callers outside this repository that imported the former name.
hourly_price_predictions = forecast_prices

def plot_predictions(predictions_df, title="Predictions", confidence=0.95):
    """
    Plots the predictions using Plotly.

    Args:
        predictions_df: DataFrame containing the mean and variance of predictions.
        title: Title of the plot.
        confidence: Confidence level for the shaded interval (default 0.95 for a 95% CI).
    """
    fig = plotly.graph_objects.Figure()

    # Add mean predictions
    fig.add_trace(plotly.graph_objects.Scatter(
        x=predictions_df.index,
        y=predictions_df['mean'],
        mode='lines',
        name='Mean Prediction'
    ))

    # Compute the confidence interval from the standard deviation
    z = norm.ppf(0.5 + confidence / 2)
    std = predictions_df['variance'] ** 0.5
    upper = predictions_df['mean'] + z * std
    lower = predictions_df['mean'] - z * std

    x_index = predictions_df.index.to_series()

    # Add confidence interval as shaded area
    fig.add_trace(plotly.graph_objects.Scatter(
        x=pd.concat([x_index, x_index[::-1]]),
        y=pd.concat([upper, lower[::-1]]),
        fill='toself',
        fillcolor='rgba(0,100,80,0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        name=f'{int(confidence * 100)}% CI'
    ))

    fig.update_layout(title=title,
                      xaxis_title='Index',
                      yaxis_title='Predicted Value',
                      template='plotly_white')

    fig.show()

def lstm_prediction(model: torch.nn.Module, X_test: torch.Tensor, likelihood: Likelihood, indexing: pd.Index):
    """
    Predicts the output using the trained LSTM model and likelihood.

    Args:
        model: The trained LSTM model.
        X_test: The input data for prediction.
        likelihood: The likelihood function.
        indexing: The index for the DataFrame.
    """
    mean, variance = predict_with_trained_model(model, likelihood, X_test)
    predictions_df = create_df_from_predictions(mean, variance, indexing)
    return predictions_df

def compute_huber_delta(predictions_df: pd.DataFrame, 
                        prediction_col: str,
                        actuals_col: str, k: float = 1.345, 
                        metric: str = 'mae') -> float:
    """
    Computes the Huber delta for the predictions.

    Args:
        predictions_df: DataFrame containing the mean and variance of predictions.
        prediction_col: The column name for the predictions.
        actuals_col: The column name for the actual values.
        k: The parameter for the Huber loss (default is 1.345).
        metric: The metric to use for computing the residuals (default is 'mae' for Mean Absolute Error).
    """
    residuals = predictions_df[actuals_col] - predictions_df[prediction_col]
    if metric == 'mae':
        sigma = 1.345 * residuals.std()  # Common choice for delta in Huber loss
    elif metric == 'mse':
        sigma = 1.345 * (residuals ** 2).std()  # Adjusted for MSE
    elif metric == 'mad':
        mad = np.median(np.abs(residuals - np.median(residuals)))
        sigma = 1.4826 * mad  # Adjusted for MAD
    else:
        raise ValueError("Invalid metric. Please choose 'mae', 'mse', or 'mad'.")

    delta = k * sigma  # Common choice for delta in Huber loss
    return delta

def re_scale_predictions(predictions_df: pd.DataFrame, 
                         scaler, 
                         feature_position_in_scaler: int, confidence: float):
    """Re-Scales according to the scaler provided. It rescales only the output, the input
    can be retrieved.

    Args:
        predictions_df (pd.DataFrame): dataframe with predictions
        scaler (Union[StandardScaler, MinMaxScaler]): scaler
        feature_position_in_scaler (int): position of the feature in the scaler
        confidence (float): confidence interval

    Returns:
        _type_: _description_
    """
    predictions_df['upper_bound'] = predictions_df['mean'] + (stats.norm.ppf(1 - (1 - confidence) / 2) * (predictions_df['variance']**0.5))
    predictions_df['lower_bound'] = predictions_df['mean'] - (stats.norm.ppf(1 - (1 - confidence) / 2) * (predictions_df['variance']**0.5))
    if scaler.__class__ == StandardScaler:
        predictions_df['mean'] = (predictions_df['mean'] * scaler.scale_[feature_position_in_scaler]) + \
            scaler.mean_[feature_position_in_scaler]
        predictions_df['upper_bound'] = (predictions_df['upper_bound'] * scaler.scale_[feature_position_in_scaler]) + \
            scaler.mean_[feature_position_in_scaler]
        predictions_df['lower_bound'] = (predictions_df['lower_bound'] * scaler.scale_[feature_position_in_scaler]) + \
            scaler.mean_[feature_position_in_scaler]

    elif scaler.__class__ == MinMaxScaler:
        # MinMaxScaler transforms with ``scaled = value * scale_ + min_``.
        # Undo that affine transform before evaluating against raw prices.
        predictions_df['mean'] = (predictions_df['mean'] - scaler.min_[feature_position_in_scaler]) / \
            scaler.scale_[feature_position_in_scaler]
        predictions_df['upper_bound'] = (predictions_df['upper_bound'] - scaler.min_[feature_position_in_scaler]) / \
            scaler.scale_[feature_position_in_scaler]
        predictions_df['lower_bound'] = (predictions_df['lower_bound'] - scaler.min_[feature_position_in_scaler]) / \
            scaler.scale_[feature_position_in_scaler]
    
    return predictions_df
        
