"""Select a group of hourly series for a multi-task forecasting experiment."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from src.binance_data_collector import BinanceDataCollector
from src.data_preprocessor import DataPreprocessor, hourly_date_splits
from crypto_screener import liquid_spot_candidates


def save_correlation_pdf(prices, path, method="pearson"):
    """Plot all candidate return correlations, using pairwise available hours."""
    if method not in ("pearson", "spearman"):
        raise ValueError("Correlation method must be 'pearson' or 'spearman'")
    correlations = np.log(prices).diff().corr(method=method, min_periods=2)
    page_size = 20
    with path.open("xb") as file, PdfPages(file) as pdf:
        for row_start in range(0, len(correlations), page_size):
            for col_start in range(0, len(correlations), page_size):
                block = correlations.iloc[
                    row_start:row_start + page_size, col_start:col_start + page_size
                ]
                figure = Figure(figsize=(12, 11), layout="constrained")
                axes = figure.subplots()
                values = block.to_numpy()
                image = axes.imshow(np.ma.masked_invalid(values), cmap="RdBu_r", vmin=-1, vmax=1)
                axes.set_xticks(range(len(block.columns)), block.columns, rotation=90, fontsize=8)
                axes.set_yticks(range(len(block.index)), block.index, fontsize=8)
                for row in range(len(block.index)):
                    for column in range(len(block.columns)):
                        value = values[row, column]
                        axes.text(
                            column, row, f"{value:.2f}" if np.isfinite(value) else "N/A",
                            ha="center", va="center", fontsize=7,
                            color="white" if np.isfinite(value) and abs(value) > 0.6 else "black",
                        )
                axes.set_title(
                    f"Candidate hourly log-return correlations ({method.capitalize()})\n"
                    f"Training data: {prices.index.min()} to {prices.index.max()} UTC"
                )
                figure.colorbar(image, ax=axes, label="Correlation", shrink=0.8)
                pdf.savefig(figure)


def drop_sparse_candidates(prices, min_coverage, method="pearson"):
    """Drop candidates lacking history so every pairwise correlation is defined."""
    prices = prices.loc[:, prices.notna().mean() >= min_coverage]
    while len(prices.columns) > 1:
        correlations = np.log(prices).diff().corr(method=method, min_periods=2)
        undefined = correlations.isna().sum()
        if not undefined.any():
            break
        prices = prices.drop(columns=undefined.idxmax())
    return prices


def screen_group(prices, anchor, group_size, min_coverage, method="pearson"):
    if method not in ("pearson", "spearman"):
        raise ValueError("Correlation method must be 'pearson' or 'spearman'")
    if anchor not in prices.columns:
        raise ValueError("Anchor must be among the candidate symbols")
    if not 2 <= group_size <= len(prices.columns):
        raise ValueError("Group size must be between 2 and the number of candidates")
    if not 0 < min_coverage <= 1:
        raise ValueError("Minimum coverage must be in (0, 1]")
    if len(prices) < 3:
        raise ValueError("At least three hourly observations are required")

    returns = np.log(prices).diff()
    anchor_returns = returns[anchor]
    candidates = []
    for symbol in prices.columns:
        if symbol == anchor:
            continue
        paired = returns[[anchor, symbol]].dropna()
        correlation = paired[anchor].corr(paired[symbol], method=method) if len(paired) >= 2 else np.nan
        if np.isfinite(correlation):
            candidates.append((symbol, float(correlation)))
    candidates.sort(key=lambda item: (-item[1], item[0]))
    selected = [anchor]
    correlations = {anchor: 1.0}
    for symbol, correlation in candidates:
        group = selected + [symbol]
        if prices[group].notna().all(axis=1).mean() >= min_coverage:
            selected.append(symbol)
            correlations[symbol] = correlation
            if len(selected) == group_size:
                break
    if len(selected) != group_size:
        raise ValueError("Not enough candidates with finite correlations and required shared coverage")
    return {
        "symbols": selected,
        "anchor": anchor,
        "correlation_method": method,
        "return_correlation_with_anchor": correlations,
        "shared_coverage": float(prices[selected].notna().all(axis=1).mean()),
        "observations": len(prices),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", help="Optional explicit candidate symbols")
    parser.add_argument("--anchor", help="Anchor symbol (default: first usable candidate)")
    parser.add_argument("--limit", type=int, default=20, help="Maximum discovered candidates (default: 20)")
    parser.add_argument("--group-size", type=int, default=3)
    parser.add_argument("--min-coverage", type=float, default=0.95)
    parser.add_argument("--correlation-method", choices=("pearson", "spearman"), default="pearson",
                        help="Correlation method for screening and PDF (default: pearson)")
    parser.add_argument("--date-config", type=Path, default=Path("validation/healthy_dates.json"))
    parser.add_argument("--data", type=Path, help="Optional hourly CSV or parquet instead of Binance")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON symbol group")
    parser.add_argument("--correlation-pdf", type=Path, help="Correlation PDF path (default: <out>_correlation.pdf)")
    args = parser.parse_args()
    pdf_path = args.correlation_pdf or args.out.with_name(f"{args.out.stem}_correlation.pdf")
    if pdf_path.resolve() == args.out.resolve():
        parser.error("--out and --correlation-pdf must be different paths")
    if pdf_path.suffix.lower() != ".pdf":
        parser.error("--correlation-pdf must have a .pdf extension")
    for path in (args.out, pdf_path):
        if path.exists():
            raise FileExistsError(f"Output already exists: {path}")
    if args.limit < 2 or args.group_size < 2 or not 0 < args.min_coverage <= 1:
        parser.error("--limit and --group-size must be at least 2; --min-coverage must be in (0, 1]")
    with args.date_config.open(encoding="utf-8") as file:
        train, _, _ = hourly_date_splits(json.load(file))
    if args.data:
        if args.data.suffix.lower() == ".csv":
            data = pd.read_csv(args.data)
        elif args.data.suffix.lower() in {".parquet", ".pq"}:
            data = pd.read_parquet(args.data)
        else:
            parser.error("--data must be CSV or parquet")
        if args.symbols:
            symbols = args.symbols
        else:
            if not {"Date", "Symbol"}.issubset(data.columns):
                raise ValueError("Input data must contain Date and Symbol columns")
            dates = pd.to_datetime(data["Date"], utc=True).dt.tz_localize(None)
            counts = data.loc[dates.between(*train), "Symbol"].value_counts()
            symbols = sorted(counts.index, key=lambda symbol: (-counts[symbol], symbol))[:args.limit]
            if args.anchor and args.anchor in counts and args.anchor not in symbols:
                symbols[-1] = args.anchor
        source = "local_training_history" if not args.symbols else "explicit"
    else:
        collector = BinanceDataCollector()
        if args.symbols:
            symbols = args.symbols
            source = "explicit"
        else:
            symbols = liquid_spot_candidates(
                collector.get_exchange_info(), collector.get_24hr_ticker(), args.limit
            )
            source = "current_binance_24h_quote_volume"
            logging.warning(
                "Candidate discovery uses current Binance markets and volume, not historical "
                "training-period information; it can introduce look-ahead and survivorship bias."
            )
        if len(symbols) < args.group_size:
            raise ValueError("Fewer candidate symbols than the requested group size")
        if args.anchor and args.anchor not in symbols:
            raise ValueError("Anchor must be among the candidate symbols; increase --limit or specify --symbols")
        data = collector.fetch_crypto_data(
            symbols=symbols, interval="1h", start_date=str(train[0]), end_date=str(train[1])
        )
    if len(symbols) < args.group_size:
        raise ValueError("Fewer candidate symbols than the requested group size")
    if args.anchor and args.anchor not in symbols:
        raise ValueError("Anchor must be among the candidate symbols; increase --limit or specify --symbols")
    prices = DataPreprocessor().prepare_multivariate_prices(data, symbols, *train)
    prices = drop_sparse_candidates(prices, args.min_coverage, args.correlation_method)
    dropped = [symbol for symbol in symbols if symbol not in prices.columns]
    if dropped:
        logging.warning("Dropped candidates without enough training history: %s", ", ".join(dropped))
    symbols = list(prices.columns)
    if args.anchor and args.anchor not in symbols:
        raise ValueError(f"Anchor {args.anchor} lacks the required training history")
    if len(symbols) < args.group_size:
        raise ValueError("Too few candidates with enough training history for the requested group size")
    if args.anchor:
        result = screen_group(prices, args.anchor, args.group_size, args.min_coverage, args.correlation_method)
    else:
        result = None
        for anchor in symbols:
            try:
                result = screen_group(prices, anchor, args.group_size, args.min_coverage, args.correlation_method)
                break
            except ValueError as error:
                if str(error) != "Not enough candidates with finite correlations and required shared coverage":
                    raise
                logging.info("Skipping anchor %s: %s", anchor, error)
        if result is None:
            raise ValueError("No candidate anchor produced a group with the required shared coverage")
    result["candidate_source"] = source
    result["candidate_symbols"] = symbols
    result["dropped_symbols"] = dropped
    result["training_start"] = str(train[0])
    result["training_end"] = str(train[1])
    save_correlation_pdf(prices, pdf_path, args.correlation_method)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print(f"Selected {', '.join(result['symbols'])}; wrote {args.out} and {pdf_path}")


if __name__ == "__main__":
    main()
