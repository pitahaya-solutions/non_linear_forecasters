"""Validation-set prediction and forecasting-horizon search for the multitask model.

Rebuilds the data pipeline and model exactly as ``src/multi_task_trainer.py`` does,
loads the checkpoint it saved, rolls the model forward recursively over the
validation set for horizons 1..max_horizon, and picks the longest horizon at
which the model still beats a persistence (last observed Close) baseline.

Run from the repository root:

    python -m src.multi_task_horizon_search --symbols BTC-USD ETH-USD \
        --frequency 1d --target_col Close --input_study_features Close \
        --max_horizon 30

Outputs (in --output_dir): horizon_search_validation.csv, best_horizon.json,
predictions_validation_h<best>.parquet.
"""
import argparse
import json
import logging
import os

import numpy as np
import pandas as pd
import torch
from gpytorch.kernels import PeriodicKernel, RBFKernel
from gpytorch.likelihoods import MultitaskGaussianLikelihood

from src.binance_data_collector import BinanceDataCollector
from src.data_preprocessor import DataPreprocessor
from src.deep_kernel import LstmExtractorSameSizeLayers
from src.gpytorch_model import DeepKernelSVGP, MultiTaskLatentSVGP
from src.help_functions.multitask_metrics import training_mean_close
from src.help_functions.predictor import (
    forecast_multitask_targets, multitask_target_prices,
    predict_with_trained_model,
)


def build_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--symbols', nargs='+', required=True)
    parser.add_argument('--frequency', required=True, help='e.g. 1h, 1d')
    parser.add_argument('--target_col', required=True, choices=['Close', 'Log_Returns'])
    parser.add_argument('--input_study_features', nargs='+', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--checkpoint', default='checkpoints/best_model.pt')
    parser.add_argument('--attributes', default='optuna_best_attributes.json')
    parser.add_argument('--dates', default='validation/healthy_dates.json')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--confidence', type=float, default=0.95)
    parser.add_argument('--output_dir', default='validation/horizon_search')
    return parser


def build_context(args):
    """Recreate data, scalers and the trained model the way the trainer did."""
    with open(args.attributes) as f:
        attrs = json.load(f)
    with open(args.dates) as f:
        dates = json.load(f)

    raw = BinanceDataCollector().fetch_crypto_data(
        symbols=args.symbols, interval=args.frequency,
        start_date=dates['train']['start'], end_date=dates['test']['end'],
    )
    preprocessor = DataPreprocessor()
    processed = preprocessor.prepare_features(
        raw, target_col=args.target_col, drop_bad_values=False)
    indexed = processed.set_index(['Date', 'Symbol'])

    scaled = preprocessor.scale_for_date_splits(
        indexed, features=[args.target_col], train_dates=dates['train'])
    scaler = preprocessor.scaler_used

    lstm_data = preprocessor.prepare_lstm_data(
        scaled.reset_index(), symbols=args.symbols,
        sequence_length=attrs['lstm_shape_lag'], target_col=args.target_col,
        prediction_horizon=1,
        date_splits={k: dates[k] for k in ('train', 'validation', 'test')},
        input_study_features=list(args.input_study_features),
        expected_interval=args.frequency, drop_unavailable_features=False,
    )

    n_tasks = len(args.symbols)
    n_features = lstm_data['X_train'].shape[2]
    if n_features != n_tasks:
        # The recursive rollout can only feed the target back into the window.
        raise NotImplementedError(
            f'Recursive rollout supports target-only inputs ({n_tasks} columns); '
            f'got {n_features}. Other input features need known future covariates.'
        )

    device = args.device
    extractor = LstmExtractorSameSizeLayers(
        input_size=n_features, output_size=1, num_layers=attrs['num_layers'],
        hidden_size=attrs['lstm_hidden_size'], dropout=attrs['dropout'])
    base_kernel = (RBFKernel(batch_shape=torch.Size([attrs['latent_dimensions']]))
                   + PeriodicKernel(batch_shape=torch.Size([attrs['latent_dimensions']])))
    inducing = torch.randn(attrs['inducing_points'], lstm_data['X_train'].shape[1],
                           n_features, device=device)
    gp = MultiTaskLatentSVGP(
        inducing_points=extractor(inducing), base_kernel=base_kernel,
        num_latents=attrs['latent_dimensions'], device=torch.device(device),
        num_tasks=n_tasks, use_natural_gradient=False)
    model = DeepKernelSVGP(feature_extractor=extractor, inferential_model=gp).to(device)
    likelihood = MultitaskGaussianLikelihood(num_tasks=n_tasks).to(device)

    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state['model'])
    likelihood.load_state_dict(state['likelihood'])
    model.eval()
    likelihood.eval()

    close_wide = (indexed['Close'].unstack('Symbol')[args.symbols]
                  .rename_axis(index='Date'))
    close_wide.index = pd.to_datetime(close_wide.index)
    return {
        'lstm_data': lstm_data, 'model': model, 'likelihood': likelihood,
        'scaler': scaler, 'close_wide': close_wide,
        'training_means': training_mean_close(
            processed, args.symbols, dates['train']),
    }


def rollout(model, likelihood, X, horizon, batch_size=256):
    """Recursive forecast from every window; the mean is fed back as input.

    Returns scaled mean and variance, each (N, horizon, n_tasks). Variances are
    conditional one-step variances along the mean path, not joint multi-step ones.
    """
    window = torch.as_tensor(X, dtype=torch.float32)
    means, variances = [], []
    for _ in range(horizon):
        mean, var = predict_with_trained_model(model, likelihood, window, batch_size)
        means.append(mean)
        variances.append(var)
        window = torch.cat([window[:, 1:, :], mean.unsqueeze(1)], dim=1)
    return (torch.stack(means, 1).numpy(), torch.stack(variances, 1).numpy())


def rollout_prices(mean_s, var_s, scaler, target, base, dates, step, symbols,
                   confidence=0.95):
    """Unscale a rollout into median/lower/upper Close paths, each (N, H, T).

    Uses the repo's ``forecast_multitask_targets`` / ``multitask_target_prices``
    one horizon at a time. For Log_Returns the previous Close of step h is the
    median price of step h-1 (``base`` at h=1), the same recursion as
    ``recursive_multitask_forecast``.
    """
    n, horizon, tasks = mean_s.shape
    dates = pd.DatetimeIndex(dates)
    paths = {name: np.empty((n, horizon, tasks))
             for name in ('price_median', 'price_lower', 'price_upper')}
    previous = base
    for h in range(horizon):
        forecast = forecast_multitask_targets(
            pd.DataFrame(mean_s[:, h, :]), pd.DataFrame(var_s[:, h, :]), None,
            dates + h * step, symbols, scaler, target, confidence)
        previous_close = None
        if target == 'Log_Returns':
            previous_close = pd.Series(previous.reshape(-1), index=forecast.index)
        prices = multitask_target_prices(forecast, target, previous_close)
        for name, path in paths.items():
            path[:, h, :] = prices[name].to_numpy().reshape(n, tasks)
        previous = paths['price_median'][:, h, :]
    return paths['price_median'], paths['price_lower'], paths['price_upper']


def actual_and_base(dates, close_wide, horizon, step):
    """Observed Close at each forecast date, and Close at the last input date."""
    dates = pd.DatetimeIndex(dates)
    base = close_wide.reindex(dates - step).to_numpy()
    actual = np.stack([close_wide.reindex(dates + h * step).to_numpy()
                       for h in range(horizon)], axis=1)
    return actual, base


def horizon_metrics(median, actual, base, symbols, training_means):
    """Per-horizon MAE (model vs persistence), normalized by training mean Close."""
    means = training_means.reindex(symbols).to_numpy()
    rows = []
    for h in range(median.shape[1]):
        row = {'horizon': h + 1}
        model_n, naive_n = [], []
        for s, sym in enumerate(symbols):
            ok = np.isfinite(actual[:, h, s]) & np.isfinite(base[:, s])
            mae = np.abs(actual[ok, h, s] - median[ok, h, s]).mean()
            naive = np.abs(actual[ok, h, s] - base[ok, s]).mean()
            row[f'mae_{sym}'], row[f'naive_mae_{sym}'] = mae, naive
            moved = ok & (actual[:, h, s] != base[:, s])  # ties carry no direction
            hit = np.sign(median[moved, h, s] - base[moved, s]) == np.sign(
                actual[moved, h, s] - base[moved, s])
            row[f'dir_acc_{sym}'] = float(hit.mean()) if moved.any() else np.nan
            row[f'up_share_{sym}'] = float((actual[moved, h, s] > base[moved, s]).mean()) if moved.any() else np.nan
            row[f'mape_{sym}'] = float(
                np.mean(np.abs(actual[ok, h, s] - median[ok, h, s]) / actual[ok, h, s]))
            row[f'n_{sym}'] = int(ok.sum())
            model_n.append(mae / means[s])
            naive_n.append(naive / means[s])
        row['directional_accuracy'] = float(np.nanmean(
            [row[f'dir_acc_{sym}'] for sym in symbols]))
        row['normalized_mae'] = float(np.mean(model_n))
        row['naive_normalized_mae'] = float(np.mean(naive_n))
        row['skill'] = 1.0 - row['normalized_mae'] / row['naive_normalized_mae']
        rows.append(row)
    return pd.DataFrame(rows).set_index('horizon')


def by_symbol_table(table, symbols):
    """Long table (horizon, symbol): price MAE in quote currency, persistence, MAPE.

    ``mae_price`` is in the units of Close (e.g. USDT); ``mape_pct`` is the mean
    absolute error as a percentage of the actual price.
    """
    rows = []
    for h, row in table.iterrows():
        for sym in symbols:
            rows.append({
                'horizon': h, 'symbol': sym, 'mae_price': row[f'mae_{sym}'],
                'persistence_mae_price': row[f'naive_mae_{sym}'],
                'mape_pct': 100 * row[f'mape_{sym}'],
                'skill': 1 - row[f'mae_{sym}'] / row[f'naive_mae_{sym}'],
                'direction_acc_pct': 100 * row[f'dir_acc_{sym}'],
                'actual_up_pct': 100 * row[f'up_share_{sym}'],
                'n_origins': row[f'n_{sym}'],
            })
    return pd.DataFrame(rows).set_index(['symbol', 'horizon'])


def print_by_symbol(table, symbols, title):
    long = by_symbol_table(table, symbols)
    print(f'\n{title}: price MAE per symbol (Close units), persistence, MAPE %, skill, direction')
    for sym in symbols:
        print(f'\n{sym}')
        print(long.loc[sym].drop(columns='n_origins').to_string(float_format='{:.4f}'.format))


def select_horizon(table, min_skill=0.0):
    """Longest horizon h such that skill > min_skill for every horizon 1..h."""
    best = 0
    for h, skill in table['skill'].items():
        if skill > min_skill:
            best = h
        else:
            break
    if best == 0:
        logging.warning('Model never beats persistence at horizon 1; defaulting to 1')
        best = 1
    return int(best), int(table['skill'].idxmax())


def main():
    parser = build_parser('Search the best forecasting horizon on the validation set')
    parser.add_argument('--max_horizon', type=int, default=24)
    parser.add_argument('--min_skill', type=float, default=0.0,
                        help='Required skill vs persistence (1 - MAE/MAE_naive)')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    ctx = build_context(args)
    data, symbols = ctx['lstm_data'], args.symbols
    step = pd.Timedelta(args.frequency)
    mean_s, var_s = rollout(ctx['model'], ctx['likelihood'], data['X_val'],
                            args.max_horizon, args.batch_size)
    actual, base = actual_and_base(data['dates_val'], ctx['close_wide'],
                                   args.max_horizon, step)
    median, lower, upper = rollout_prices(
        mean_s, var_s, ctx['scaler'], args.target_col, base,
        data['dates_val'], step, symbols, args.confidence)
    table = horizon_metrics(median, actual, base, symbols, ctx['training_means'])
    best, peak = select_horizon(table, args.min_skill)

    os.makedirs(args.output_dir, exist_ok=True)
    table.to_csv(os.path.join(args.output_dir, 'horizon_search_validation.csv'))
    by_symbol_table(table, symbols).to_csv(
        os.path.join(args.output_dir, 'horizon_mae_by_symbol_validation.csv'))
    with open(os.path.join(args.output_dir, 'best_horizon.json'), 'w') as f:
        json.dump({
            'best_horizon': best, 'peak_skill_horizon': peak,
            'min_skill': args.min_skill, 'max_horizon_searched': args.max_horizon,
            'symbols': symbols, 'frequency': args.frequency,
            'target_col': args.target_col, 'checkpoint': args.checkpoint,
            'rule': 'longest h with skill > min_skill for all horizons 1..h',
        }, f, indent=2)

    h = best - 1
    index = pd.MultiIndex.from_product(
        [pd.DatetimeIndex(data['dates_val']) + h * step, symbols],
        names=['date', 'symbol'])
    pd.DataFrame({
        'price_median': median[:, h, :].reshape(-1),
        'price_lower': lower[:, h, :].reshape(-1),
        'price_upper': upper[:, h, :].reshape(-1),
        'price_actual': actual[:, h, :].reshape(-1),
        'persistence': base.reshape(-1),
    }, index=index).to_parquet(
        os.path.join(args.output_dir, f'predictions_validation_h{best}.parquet'))

    print_by_symbol(table, symbols, 'Validation')
    print('\nAll symbols (normalized by training-mean Close, used for selection):')
    print(table[['normalized_mae', 'naive_normalized_mae', 'skill',
                 'directional_accuracy']].to_string())
    print(f'\nBest horizon: {best} (peak skill at {peak}). Saved to {args.output_dir}')


if __name__ == '__main__':
    main()
