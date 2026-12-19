"""Find the longest period of healthy data and write the train/validation/test dates.

A UTC calendar day is *healthy* when every symbol has at least
``--min_completeness`` of that day's expected bars, all with a finite positive
Close. The longest contiguous run of healthy days (ties go to the most recent
run) is split chronologically by ``--ratios``. The output has the schema of
``validation/healthy_dates.json`` that ``main.py``, ``multi_task_trainer.py``
and ``multitask_screener.py`` read, and is checked with ``hourly_date_splits``.

    python -m src.healthy_dates_finder --symbols BTCUSDT ETHUSDT --frequency 1h \
        --history_days 1460 --out validation/healthy_dates.json --overwrite

Binance is queried unless ``--data`` (CSV or parquet with Date, Symbol, Close)
is given. The current, still incomplete UTC day is never used.
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_preprocessor import hourly_date_splits


def daily_health(data, symbols, interval, min_completeness=0.99):
    """Return (healthy, completeness): per-day bool and bar share per symbol."""
    if not 0 < min_completeness <= 1:
        raise ValueError('min_completeness must be in (0, 1]')
    expected = pd.Timedelta('1D') / pd.Timedelta(interval)
    if expected != int(expected) or expected < 1:
        raise ValueError(f'interval {interval!r} must divide one day')
    missing = {'Date', 'Symbol', 'Close'} - set(data.columns)
    if missing:
        raise ValueError(f'Data is missing columns: {sorted(missing)}')

    bars = data.loc[data['Symbol'].isin(symbols), ['Date', 'Symbol', 'Close']].copy()
    bars['Date'] = pd.to_datetime(bars['Date'], utc=True).dt.tz_localize(None)
    close = pd.to_numeric(bars['Close'], errors='coerce')
    bars = bars[np.isfinite(close) & (close > 0)].drop_duplicates(['Symbol', 'Date'])
    if bars.empty:
        raise ValueError('No valid bars for the requested symbols')
    counts = (bars.groupby(['Symbol', bars['Date'].dt.floor('D')]).size()
              .unstack('Symbol').reindex(columns=list(symbols)))
    counts = counts.reindex(pd.date_range(counts.index.min(), counts.index.max(), freq='D'))
    completeness = counts.fillna(0) / expected
    return (completeness >= min_completeness).all(axis=1), completeness


def healthy_runs(healthy):
    """Contiguous runs of healthy days as (start, end, length), in time order."""
    runs, start, previous = [], None, None
    for day, ok in healthy.items():
        if ok and start is None:
            start = day
        if not ok and start is not None:
            runs.append((start, previous, (previous - start).days + 1))
            start = None
        previous = day
    if start is not None:
        runs.append((start, previous, (previous - start).days + 1))
    return runs


def split_run(start, end, ratios=(0.6, 0.2, 0.2)):
    """Chronological, consecutive train/validation/test day ranges."""
    if len(ratios) != 3 or any(r <= 0 for r in ratios) or not np.isclose(sum(ratios), 1):
        raise ValueError('ratios must be three positive numbers summing to 1')
    days = pd.date_range(start, end, freq='D')
    n_train, n_val = int(len(days) * ratios[0]), int(len(days) * ratios[1])
    parts = {'train': days[:n_train], 'validation': days[n_train:n_train + n_val],
             'test': days[n_train + n_val:]}
    if any(len(part) == 0 for part in parts.values()):
        raise ValueError(f'A healthy run of {len(days)} days is too short for ratios {ratios}')
    return {name: {'start': part[0].date().isoformat(), 'end': part[-1].date().isoformat(),
                   'count': len(part)} for name, part in parts.items()}


def find_healthy_dates(data, symbols, interval, min_completeness=0.99,
                       ratios=(0.6, 0.2, 0.2), min_days=0):
    healthy, _ = daily_health(data, symbols, interval, min_completeness)
    runs = healthy_runs(healthy)
    if not runs:
        raise ValueError('No healthy day found; lower --min_completeness or change symbols')
    start, end, length = max(runs, key=lambda run: (run[2], run[1]))
    if length < min_days:
        raise ValueError(f'Longest healthy run is {length} days, below --min_days {min_days}')
    result = {
        'symbols': list(symbols), 'frequency': interval,
        'min_completeness': min_completeness, 'ratios': list(ratios),
        'total_unique_dates': int(len(healthy)),
        'healthy_run': {'start': start.date().isoformat(), 'end': end.date().isoformat(),
                        'count': length},
        **split_run(start, end, ratios),
    }
    hourly_date_splits(result)  # the same consecutiveness check the readers apply
    return result, runs


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--symbols', nargs='+', required=True)
    parser.add_argument('--frequency', default='1h')
    parser.add_argument('--history_days', type=int, default=1460,
                        help='Calendar days searched, ending at the last complete UTC day')
    parser.add_argument('--min_completeness', type=float, default=0.99)
    parser.add_argument('--ratios', type=float, nargs=3, default=(0.6, 0.2, 0.2),
                        metavar=('TRAIN', 'VAL', 'TEST'))
    parser.add_argument('--min_days', type=int, default=0,
                        help='Fail if the longest healthy run is shorter than this')
    parser.add_argument('--data', type=Path, help='CSV/parquet instead of Binance')
    parser.add_argument('--out', type=Path, default=Path('validation/healthy_dates.json'))
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.out.exists() and not args.overwrite:
        raise FileExistsError(f'{args.out} exists; pass --overwrite to replace it')

    if args.data:
        read = pd.read_csv if args.data.suffix.lower() == '.csv' else pd.read_parquet
        data = read(args.data)
    else:
        from src.binance_data_collector import BinanceDataCollector
        today = pd.Timestamp.now(tz='UTC').tz_localize(None).normalize()
        data = BinanceDataCollector().fetch_crypto_data(
            symbols=args.symbols, interval=args.frequency,
            start_date=(today - pd.Timedelta(days=args.history_days)).date().isoformat(),
            end_date=today.date().isoformat())
    # Never use a day that may still be filling up.
    today = pd.Timestamp.now(tz='UTC').tz_localize(None).normalize()
    data = data[pd.to_datetime(data['Date'], utc=True).dt.tz_localize(None) < today]

    result, runs = find_healthy_dates(data, args.symbols, args.frequency,
                                      args.min_completeness, tuple(args.ratios), args.min_days)
    result['history_days'] = args.history_days
    for start, end, length in sorted(runs, key=lambda run: -run[2])[:5]:
        logging.info('healthy run %s to %s (%d days)', start.date(), end.date(), length)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ('healthy_run', 'train', 'validation', 'test')}, indent=2))


if __name__ == '__main__':
    main()
