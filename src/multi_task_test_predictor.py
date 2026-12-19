"""Test-set prediction for the multitask model at the horizon chosen on validation.

Run ``src/multi_task_horizon_search.py`` first; this script reads its
``best_horizon.json`` (override with --horizon) and rolls the trained model
forward over the test set. The horizon is never tuned on test data.

    python -m src.multi_task_test_predictor --symbols BTC-USD ETH-USD \
        --frequency 1d --target_col Close --input_study_features Close

Outputs (in --output_dir): horizon_metrics_test.csv, predictions_test_h<H>.parquet.
"""
import json
import logging
import os

import numpy as np
import pandas as pd

from src.multi_task_horizon_search import (
    actual_and_base, build_context, build_parser, by_symbol_table, horizon_metrics,
    print_by_symbol, rollout, rollout_prices,
)


def main():
    parser = build_parser('Predict the test set at the validation-selected horizon')
    parser.add_argument('--horizon', type=int, default=None,
                        help='Overrides best_horizon.json from the validation search')
    parser.add_argument('--best_horizon_file',
                        default='validation/horizon_search/best_horizon.json')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    if args.horizon is None:
        with open(args.best_horizon_file) as f:
            selection = json.load(f)
        if selection['symbols'] != args.symbols or selection['target_col'] != args.target_col:
            raise ValueError('best_horizon.json was produced for different symbols/target')
        horizon = selection['best_horizon']
    else:
        horizon = args.horizon

    ctx = build_context(args)
    data, symbols = ctx['lstm_data'], args.symbols
    step = pd.Timedelta(args.frequency)
    mean_s, var_s = rollout(ctx['model'], ctx['likelihood'], data['X_test'],
                            horizon, args.batch_size)
    actual, base = actual_and_base(data['dates_test'], ctx['close_wide'], horizon, step)
    median, lower, upper = rollout_prices(
        mean_s, var_s, ctx['scaler'], args.target_col, base,
        data['dates_test'], step, symbols, args.confidence)
    table = horizon_metrics(median, actual, base, symbols, ctx['training_means'])

    # Interval coverage along the mean path (conditional one-step intervals).
    covered = (actual >= lower) & (actual <= upper)
    valid = np.isfinite(actual)
    table['interval_coverage'] = [
        covered[:, h, :][valid[:, h, :]].mean() for h in range(horizon)]

    os.makedirs(args.output_dir, exist_ok=True)
    table.to_csv(os.path.join(args.output_dir, 'horizon_metrics_test.csv'))
    by_symbol_table(table, symbols).to_csv(
        os.path.join(args.output_dir, 'horizon_mae_by_symbol_test.csv'))

    h = horizon - 1
    index = pd.MultiIndex.from_product(
        [pd.DatetimeIndex(data['dates_test']) + h * step, symbols],
        names=['date', 'symbol'])
    pd.DataFrame({
        'price_median': median[:, h, :].reshape(-1),
        'price_lower': lower[:, h, :].reshape(-1),
        'price_upper': upper[:, h, :].reshape(-1),
        'price_actual': actual[:, h, :].reshape(-1),
        'persistence': base.reshape(-1),
    }, index=index).to_parquet(
        os.path.join(args.output_dir, f'predictions_test_h{horizon}.parquet'))

    print_by_symbol(table, symbols, 'Test')
    print('\nAll symbols (normalized):')
    print(table[['normalized_mae', 'naive_normalized_mae', 'skill',
                 'directional_accuracy', 'interval_coverage']].to_string())
    print(f'\nTest horizon: {horizon}. Saved to {args.output_dir}')


if __name__ == '__main__':
    main()
