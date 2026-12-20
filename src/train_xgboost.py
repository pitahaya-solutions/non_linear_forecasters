"""Train and evaluate direct-horizon XGBoost quantile forecasters.

For every horizon a separate model per symbol is fitted on the training period
(one XGBoost model returns the lower, median and upper quantile). The interval is
optionally calibrated on the validation period with split conformal prediction.
The horizon is chosen on validation only (the longest horizon that beats the
persistence forecast); the test period is reported but never used for selection.

    python -m src.train_xgboost --symbols BTCUSDT ETHUSDT --interval 1h \
        --horizons 1 3 6 12 24

Outputs (in --output-dir): horizon_summary.csv, by_symbol.csv, best_horizon.json,
predictions_{validation,test}_h<best>.parquet and models/<symbol>_h<best>.joblib.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Mapping, Optional, Sequence

import joblib
import pandas as pd

from src.help_functions.multitask_metrics import training_mean_close
from src.xgboost_timeseries import (
    build_time_series_dataset,
    evaluate_predictions,
    fit_quantile_forecaster,
    select_horizon,
    split_by_forecast_date,
    summarize_horizon,
)

PREDICTION_COLUMNS = ["Symbol", "Date", "ForecastDate", "BaseClose", "ActualClose", "Target"]


def run_pipeline(
    data: pd.DataFrame,
    *,
    symbols: Sequence[str],
    interval: str,
    horizons: Sequence[int],
    input_features: Sequence[str],
    date_splits: Mapping[str, Mapping[str, str]],
    confidence: float = 0.95,
    conformal: bool = True,
    min_skill: float = 0.0,
    model_params: Optional[Mapping[str, object]] = None,
) -> dict:
    """Fit, calibrate and evaluate every (horizon, symbol); select on validation."""
    symbols = list(symbols)
    data = data.loc[data["Symbol"].isin(symbols)]
    missing = set(symbols).difference(data["Symbol"].unique())
    if missing:
        raise ValueError(f"No data for symbols: {sorted(missing)}")
    training_means = training_mean_close(data, symbols, date_splits["train"])

    by_symbol_rows, summary_rows = [], []
    forecasters, predictions = {}, {}
    for horizon in sorted(set(horizons)):
        dataset = build_time_series_dataset(
            data, interval=interval, input_features=input_features, horizon=horizon)
        splits = split_by_forecast_date(dataset, date_splits)
        parts = {name: [] for name in splits}
        for symbol in symbols:
            rows = {name: frame[frame["Symbol"] == symbol] for name, frame in splits.items()}
            for name, frame in rows.items():
                if frame.empty:
                    raise ValueError(f"No {name} rows for {symbol} at horizon {horizon}")
            forecaster = fit_quantile_forecaster(
                rows["train"], dataset.feature_columns, horizon=horizon,
                confidence=confidence, **dict(model_params or {}))
            if conformal:
                forecaster.calibrate(rows["validation"])
            forecasters[(horizon, symbol)] = forecaster
            for name, frame in rows.items():
                parts[name].append(frame[PREDICTION_COLUMNS].join(forecaster.predict_prices(frame)))
        for name, chunks in parts.items():
            frame = pd.concat(chunks)
            predictions[(horizon, name)] = frame
            by_symbol = evaluate_predictions(frame)
            by_symbol_rows.append(by_symbol.assign(split=name, horizon=horizon).reset_index())
            summary_rows.append({"split": name, "horizon": horizon,
                                 **summarize_horizon(by_symbol, training_means).to_dict()})
        logging.info("horizon %d done", horizon)

    summary = pd.DataFrame(summary_rows)
    best, beats_persistence = select_horizon(
        summary[summary["split"] == "validation"].set_index("horizon"), min_skill)
    return {
        "summary": summary, "by_symbol": pd.concat(by_symbol_rows, ignore_index=True),
        "best_horizon": best, "beats_persistence": beats_persistence,
        "forecasters": forecasters, "predictions": predictions,
    }


def load_data(args: argparse.Namespace, date_splits: Mapping[str, Mapping[str, str]]) -> pd.DataFrame:
    if args.data:
        read = pd.read_csv if args.data.suffix.lower() == ".csv" else pd.read_parquet
        data = read(args.data)
    else:
        from src.binance_data_collector import BinanceDataCollector
        # The collector's end date is exclusive; add a day so the last test day is included.
        end = (pd.Timestamp(date_splits["test"]["end"]) + pd.Timedelta(days=1)).date().isoformat()
        data = BinanceDataCollector().fetch_crypto_data(
            symbols=args.symbols, interval=args.interval,
            start_date=date_splits["train"]["start"], end_date=end)
    data = data.copy()
    data["Date"] = pd.to_datetime(data["Date"], utc=True).dt.tz_localize(None)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--symbols", nargs="+", required=True, help="Binance pairs, e.g. BTCUSDT ETHUSDT")
    parser.add_argument("--interval", default="1h")
    parser.add_argument("--horizons", nargs="+", type=int, default=[1, 3, 6, 12, 24])
    parser.add_argument("--features", nargs="*", default=["Log_Returns", "Volume", "Count"],
                        help="Contemporaneous inputs; Log_Returns is computed from Close")
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--no-conformal", action="store_true",
                        help="Skip the conformal calibration of the interval on validation")
    parser.add_argument("--min-skill", type=float, default=0.0)
    parser.add_argument("--n-estimators", type=int, default=1000)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--dates", type=Path, default=Path("validation/healthy_dates.json"))
    parser.add_argument("--data", type=Path, help="CSV/parquet with Date, Symbol, Close, ... instead of Binance")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/xgboost"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    date_splits = json.loads(args.dates.read_text())
    data = load_data(args, date_splits)
    features = [name for name in args.features if name == "Log_Returns" or name in data.columns]
    for name in set(args.features) - set(features):
        logging.warning("Input feature %r is not in the data and is skipped", name)

    result = run_pipeline(
        data, symbols=args.symbols, interval=args.interval, horizons=args.horizons,
        input_features=features, date_splits=date_splits, confidence=args.confidence,
        conformal=not args.no_conformal, min_skill=args.min_skill,
        model_params={"n_estimators": args.n_estimators, "max_depth": args.max_depth,
                      "learning_rate": args.learning_rate},
    )
    best = result["best_horizon"]
    if not result["beats_persistence"]:
        logging.warning("No horizon beats persistence on validation; using the best-skill horizon %d", best)

    out = args.output_dir
    (out / "models").mkdir(parents=True, exist_ok=True)
    result["summary"].to_csv(out / "horizon_summary.csv", index=False)
    result["by_symbol"].to_csv(out / "by_symbol.csv", index=False)
    for split in ("validation", "test"):
        result["predictions"][(best, split)].to_parquet(out / f"predictions_{split}_h{best}.parquet")
    for symbol in args.symbols:
        joblib.dump(result["forecasters"][(best, symbol)], out / "models" / f"{symbol}_h{best}.joblib")
    (out / "best_horizon.json").write_text(json.dumps({
        "best_horizon": best, "beats_persistence": result["beats_persistence"],
        "selected_on": "validation", "min_skill": args.min_skill, "symbols": args.symbols,
        "interval": args.interval, "horizons": sorted(set(args.horizons)), "features": features,
        "confidence": args.confidence, "conformal": not args.no_conformal,
        "conformal_correction": {s: result["forecasters"][(best, s)].conformal_correction
                                 for s in args.symbols},
    }, indent=2))

    pd.set_option("display.width", 200)
    print("\nSummary by horizon (MAE normalized by training-mean Close):")
    print(result["summary"].round(4).to_string(index=False))
    columns = ["mae_price", "persistence_mae_price", "mape_pct", "skill",
               "direction_acc_pct", "actual_up_pct", "coverage_pct", "mean_width_pct"]
    for split in ("validation", "test"):
        table = result["by_symbol"].query("split == @split and horizon == @best").set_index("symbol")
        print(f"\n{split.capitalize()} at horizon {best} (price units; coverage target "
              f"{100 * args.confidence:.0f}%):")
        print(table[columns].round(4).to_string())
    print(f"\nBest horizon {best} (chosen on validation). Saved to {out}")


if __name__ == "__main__":
    main()
