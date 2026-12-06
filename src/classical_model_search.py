"""Assumption-aware Optuna search for the classical forecasting models.

The objective is rolling-origin MAE.  A candidate is pruned when the training
transformation is not stationary, or when fitted residuals retain material
serial correlation.  Volatility models additionally require no remaining ARCH
effect in standardized residuals.  These checks deliberately happen inside
each training fold, so a configuration cannot pass by relying on future data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from src.classical_models import (
    APARCH,
    MeanVolatilityModel,
    ARFIMA,
    ARIMA,
    GARCH,
    SARFIMA,
    SARIMA,
    ExponentialSmoothingModel,
    MovingAverage,
    VectorAutoregression,
    fractional_difference,
)

from src.help_functions.seasonal_period_searchers import find_seasonal_period


@dataclass(frozen=True)
class AssumptionReport:
    """Result of the diagnostics used to accept a search candidate."""

    passed: bool
    checks: Dict[str, float | bool | str]


def _finite_series(values: Sequence[float]) -> pd.Series:
    series = pd.Series(values, dtype="float64").dropna().reset_index(drop=True)
    if len(series) < 24 or not np.isfinite(series.to_numpy()).all():
        raise ValueError("Search requires at least 24 finite observations")
    return series


def _adf_pvalue(values: pd.Series) -> float:
    from statsmodels.tsa.stattools import adfuller

    # ADF can use only a small number of lags on short rolling folds.
    max_lag = min(10, max(0, len(values) // 5 - 1))
    return float(adfuller(values, maxlag=max_lag, autolag="AIC")[1])


def _ljung_box_pvalue(residuals: np.ndarray) -> float:
    from statsmodels.stats.diagnostic import acorr_ljungbox

    residuals = residuals[np.isfinite(residuals)]
    if len(residuals) < 12:
        return 0.0
    lag = min(10, len(residuals) // 5)
    return float(acorr_ljungbox(residuals, lags=[lag], return_df=True)["lb_pvalue"].iloc[0])


def _arch_lm_pvalue(residuals: np.ndarray) -> float:
    from statsmodels.stats.diagnostic import het_arch

    residuals = residuals[np.isfinite(residuals)]
    if len(residuals) < 20:
        return 0.0
    lags = min(10, len(residuals) // 5)
    return float(het_arch(residuals, nlags=lags)[1])


def check_assumptions(model: Any, values: Sequence[float], alpha: float = 0.05) -> AssumptionReport:
    """Fit ``model`` and test the assumptions relevant to its family.

    The ADF test is applied to returns for volatility models, to the configured
    differenced/fractionally-differenced series for ARIMA-family models, and is
    not imposed on level/trend smoothing models.  A non-significant Ljung-Box
    test is required of all fitted residuals.  GARCH/APARCH also require a
    non-significant ARCH-LM test on standardized residuals.
    """
    series = _finite_series(values)
    checks: Dict[str, float | bool | str] = {}
    is_volatility = isinstance(model, (GARCH, APARCH, MeanVolatilityModel))
    is_composite = isinstance(model, MeanVolatilityModel)
    is_fractional = isinstance(model, (ARFIMA, SARFIMA))
    is_arima = isinstance(model, (ARIMA, SARIMA))

    if is_volatility:
        if (series <= 0).any():
            return AssumptionReport(False, {"positive_prices": False})
        transformed = 100 * np.log(series / series.shift(1)).dropna()
    elif is_composite:
        transformed = 100 * np.log(series / series.shift(1)).dropna()
    elif is_fractional:
        transformed = fractional_difference(series, model.d)
    elif is_arima:
        d = model.order[1]
        transformed = series.diff(d).dropna() if d else series
        seasonal_d = model.seasonal_order[1]
        seasonal_period = model.seasonal_order[3]
        if seasonal_d and seasonal_period:
            transformed = transformed.diff(seasonal_period * seasonal_d).dropna()
    else:
        transformed = pd.Series(dtype="float64")

    if is_volatility or is_fractional or is_arima:
        if len(transformed) < 20:
            return AssumptionReport(False, {"enough_transformed_data": False})
        try:
            checks["stationarity_adf_pvalue"] = _adf_pvalue(transformed)
        except (ValueError, np.linalg.LinAlgError):
            return AssumptionReport(False, {"stationarity_test": "failed"})
        if checks["stationarity_adf_pvalue"] >= alpha:
            return AssumptionReport(False, checks)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(series)
    except (ValueError, np.linalg.LinAlgError, OverflowError):
        return AssumptionReport(False, {**checks, "fit": "failed"})

    if isinstance(model, MovingAverage):
        # This baseline has no likelihood fit object; residuals around its
        # training level are the relevant whiteness diagnostic.
        residuals = (series - model._level).to_numpy(dtype="float64")
    else:
        fitted = model._volatility_fit if is_composite else model._fit
        residuals = np.asarray(
            getattr(fitted, "std_resid", getattr(fitted, "resid", [])), dtype="float64"
        )
    checks["residual_ljung_box_pvalue"] = _ljung_box_pvalue(residuals)
    if checks["residual_ljung_box_pvalue"] < alpha:
        return AssumptionReport(False, checks)

    if is_volatility:
        checks["standardized_residual_arch_lm_pvalue"] = _arch_lm_pvalue(residuals)
        if checks["standardized_residual_arch_lm_pvalue"] < alpha:
            return AssumptionReport(False, checks)
    return AssumptionReport(True, checks)


def build_model(model_name: str, params: Dict[str, Any]) -> Any:
    """Instantiate one supported classical model from Optuna parameters."""
    params = dict(params)
    params.pop("seasonal_period", None)
    factories: Dict[str, Callable[..., Any]] = {
        "moving_average": MovingAverage,
        "exponential_smoothing": ExponentialSmoothingModel,
        "arima": ARIMA,
        "sarima": SARIMA,
        "arfima": ARFIMA,
        "sarfima": SARFIMA,
        "garch": GARCH,
        "aparch": APARCH,
        "var": VectorAutoregression,
    }
    if "_" in model_name:
        mean_model, volatility_model = model_name.split("_", 1)
        if mean_model in {"arima", "sarima", "arfima", "sarfima"} and volatility_model in {"garch", "aparch"}:
            return MeanVolatilityModel(
                mean_model=mean_model,
                volatility_model=volatility_model,
                **params,
            )
    try:
        return factories[model_name](**params)
    except KeyError as error:
        raise ValueError(f"Unknown classical model: {model_name}") from error


def suggest_parameters(
    trial: Any,
    model_name: str,
    possible_seasonal_periods: Sequence[int] = (),
) -> Dict[str, Any]:
    """Define deliberately compact, statistically valid search spaces."""
    seasonal_period = (
        trial.suggest_categorical("seasonal_period", possible_seasonal_periods)
        if possible_seasonal_periods
        else 0
    )
    if model_name == "moving_average":
        return {"window": trial.suggest_int("window", 2, 60)}
    if model_name == "exponential_smoothing":
        trend = trial.suggest_categorical("trend", [None, "add"])
        seasonal = trial.suggest_categorical(
            "seasonal", [None, "add"] if seasonal_period else [None]
        )
        if seasonal and seasonal_period < 2:
            raise ValueError("seasonal_period must be at least 2 for seasonal smoothing")
        return {"trend": trend, "seasonal": seasonal, "seasonal_periods": seasonal_period if seasonal else None}

    if model_name in {"arima", "sarima"}:
        order = (
            trial.suggest_int("p", 0, 10),
            trial.suggest_int("d", 0, 2),
            trial.suggest_int("q", 0, 10),
        )
        if model_name == "arima":
            return {"order": order}
        if seasonal_period < 2:
            raise ValueError("SARIMA search requires a seasonal_period of at least 2")
        return {
            "order": order,
            "seasonal_order": (
                trial.suggest_int("P", 0, 2),
                trial.suggest_int("D", 0, 1),
                trial.suggest_int("Q", 0, 2),
                seasonal_period,
            ),
        }
    if model_name in {"arfima", "sarfima"}:
        params: Dict[str, Any] = {
            "d": trial.suggest_float("fractional_d", 0.05, 0.95, step=0.05),
            # Fractional differencing already handles integration; do not
            # introduce a second integer differencing operation.
            "order": (trial.suggest_int("p", 0, 10), 0, trial.suggest_int("q", 0, 10)),
        }
        if model_name == "sarfima":
            if seasonal_period < 2:
                raise ValueError("SARFIMA search requires a seasonal_period of at least 2")
            params["seasonal_order"] = (
                trial.suggest_int("P", 0, 10), 0, trial.suggest_int("Q", 0, 10), seasonal_period
            )
        return params
    if model_name == "garch":
        return {"p": trial.suggest_int("p", 1, 3), "q": trial.suggest_int("q", 1, 3),
                "distribution": trial.suggest_categorical("distribution", ["t", "ged", "normal"])}
    if model_name == "aparch":
        p = trial.suggest_int("p", 1, 3)
        return {"p": p, "o": trial.suggest_int("o", 1, 3), "q": trial.suggest_int("q", 1, 3),
                "distribution": trial.suggest_categorical("distribution", ["t", "ged", "normal"])}
    if "_" in model_name:
        mean_model, volatility_model = model_name.split("_", 1)
        if mean_model in {"arima", "sarima", "arfima", "sarfima"} and volatility_model in {"garch", "aparch"}:
            p = trial.suggest_int("vol_p", 1, 3)
            mean_params = {
                "order": (
                    trial.suggest_int("mean_p", 0, 10),
                    0,
                    trial.suggest_int("mean_q", 0, 10),
                ),
            }
            if mean_model in {"arfima", "sarfima"}:
                mean_params["d"] = trial.suggest_float("fractional_d", 0.05, 0.95, step=0.05)
            if mean_model in {"sarima", "sarfima"}:
                if seasonal_period < 2:
                    raise ValueError("Seasonal composite search requires a seasonal_period of at least 2")
                mean_params["seasonal_order"] = (
                    trial.suggest_int("mean_P", 0, 10),
                    0,
                    trial.suggest_int("mean_Q", 0, 10),
                    seasonal_period,
                )
            if volatility_model == "garch":
                asymmetry = 0
            else:
                asymmetry = trial.suggest_int("vol_o", 1, p)
            return {
                **mean_params,
                "p": p,
                "o": asymmetry,
                "q": trial.suggest_int("vol_q", 1, 3),
                "distribution": trial.suggest_categorical("distribution", ["t", "ged", "normal"]),
            }
    raise ValueError(f"Unknown classical model: {model_name}")


def rolling_origins(n_observations: int, horizon: int, folds: int) -> Iterable[int]:
    """Return expanding-window forecast origins for chronological validation.

    Every origin leaves one non-overlapping ``horizon``-sized test window after
    it. The earliest origin is chosen so that all requested test windows fit at
    the end of the series and the initial training window is large enough for
    model fitting.
    """
    if n_observations < 1:
        raise ValueError("n_observations must be positive")
    if horizon < 1 or folds < 1:
        raise ValueError("horizon and folds must be positive")
    first_end = n_observations - folds * horizon
    if first_end < max(24, horizon * 3):
        raise ValueError("Not enough observations for the requested rolling validation")
    origins = tuple(range(first_end, n_observations - horizon + 1, horizon))
    if len(origins) != folds:
        raise ValueError("Could not create the requested number of rolling folds")
    return origins


def calendar_validation_origins(
    dates: Sequence[pd.Timestamp],
    date_splits: Dict[str, Dict[str, Any]],
    horizon: int,
    folds: int,
) -> list[int]:
    """Return origins relative to the train-plus-validation date series."""
    timestamps = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    validation_start = pd.Timestamp(date_splits["validation"]["start"])
    validation_end = pd.Timestamp(date_splits["validation"]["end"])
    test_start = pd.Timestamp(date_splits["test"]["start"])

    if validation_end >= test_start:
        raise ValueError("Validation must end before the test window starts")

    train_validation = timestamps[timestamps <= validation_end]
    validation_positions = np.flatnonzero(
        (
            (train_validation >= validation_start)
            & (train_validation <= validation_end)
        ).to_numpy()
    )
    if len(validation_positions) < horizon * folds:
        raise ValueError("Validation window is too short for the requested folds")

    origin_offsets = np.linspace(
        0, len(validation_positions) - horizon, folds, dtype=int
    )
    return [int(validation_positions[offset]) for offset in origin_offsets]


def search_var_model(
    prices: pd.DataFrame,
    *,
    origins: Sequence[int],
    horizon: int = 1,
    max_lag: int = 5,
    trials: int = 50,
    storage: Optional[str] = None,
    study_name: Optional[str] = None,
) -> Any:
    """Search VAR lags on expanding validation folds, pruning failed diagnostics."""
    import optuna

    if max_lag < 1 or horizon < 1 or trials < 1 or not origins:
        raise ValueError("max_lag, horizon, trials and the number of origins must be positive")
    if any(origin < 24 or origin + horizon > len(prices) for origin in origins):
        raise ValueError("Validation origins must leave enough training and validation data")
    signature = hashlib.sha256(
        pd.util.hash_pandas_object(prices, index=True).to_numpy().tobytes()
        + repr((list(prices.columns), list(origins), horizon, max_lag)).encode()
    ).hexdigest()
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=storage is not None,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    existing_signature = study.user_attrs.get("var_search_signature")
    if existing_signature is None:
        if study.trials:
            raise ValueError("Cannot reuse a non-VAR or unsigned study")
        study.set_user_attr("var_search_signature", signature)
    elif existing_signature != signature:
        raise ValueError("Existing study uses different data or VAR search settings")

    def objective(trial: Any) -> float:
        lag = trial.suggest_int("lag", 1, max_lag)
        errors = []
        reports = []
        for origin in origins:
            history = prices.iloc[:origin]
            returns = np.log(history).diff().dropna()
            checks: Dict[str, Any] = {}
            try:
                checks["stationarity_adf_pvalues"] = {
                    symbol: _adf_pvalue(returns[symbol]) for symbol in returns.columns
                }
                if any(
                    not np.isfinite(value) or value >= 0.05
                    for value in checks["stationarity_adf_pvalues"].values()
                ):
                    trial.set_user_attr("assumption_failure", checks)
                    raise optuna.TrialPruned("return stationarity test failed")
                model = build_model("var", {"lag": lag}).fit(history)
                checks["stable"] = bool(model._fit.is_stable())
                checks["residual_whiteness_pvalue"] = float(
                    model._fit.test_whiteness(nlags=max(10, lag + 1)).pvalue
                )
            except (ValueError, np.linalg.LinAlgError, OverflowError) as error:
                trial.set_user_attr("assumption_failure", {**checks, "error": str(error)})
                raise optuna.TrialPruned("VAR fit or diagnostic failed") from error
            reports.append(checks)
            if (
                not checks["stable"]
                or not np.isfinite(checks["residual_whiteness_pvalue"])
                or checks["residual_whiteness_pvalue"] < 0.05
            ):
                trial.set_user_attr("assumption_failure", checks)
                raise optuna.TrialPruned("VAR stability or residual whiteness test failed")
            prediction = model.forecast(horizon).mean.to_numpy()
            actual = prices.iloc[origin:origin + horizon].to_numpy()
            errors.append(np.mean(np.abs(prediction - actual) / actual))
        trial.set_user_attr("assumption_reports", reports)
        return float(np.mean(errors))

    study.optimize(objective, n_trials=trials)
    if not any(trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials):
        raise ValueError("No VAR lag passed the validation-fold assumption checks; inspect the study trials")
    return study


def run_var_experiment(
    prices: pd.DataFrame,
    dates: Sequence[tuple],
    *,
    max_lag: int,
    horizon: int,
    folds: int,
    trials: int,
    storage: Optional[str] = None,
    study_name: Optional[str] = None,
) -> tuple:
    """Search, refit on train and validation, and evaluate a VAR on test."""
    if max_lag < 1 or horizon < 1 or folds < 1 or trials < 1:
        raise ValueError("max-lag, horizon, folds and trials must be positive")
    if len(prices.columns) < 2 or not prices.columns.is_unique:
        raise ValueError("VAR requires at least two distinct series")
    train, validation, test = dates
    expected_index = pd.date_range(train[0], test[1], freq="h")
    if not prices.index.equals(expected_index):
        raise ValueError("Price index must cover the configured hourly periods without gaps")
    if prices.isna().any().any():
        raise ValueError("Hourly price history has missing timestamps or symbols")
    if not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any().any():
        raise ValueError("Close prices must be finite and positive")
    val_positions = np.flatnonzero((prices.index >= validation[0]) & (prices.index <= validation[1]))
    test_positions = np.flatnonzero((prices.index >= test[0]) & (prices.index <= test[1]))
    if len(val_positions) < horizon * folds or len(test_positions) < horizon:
        raise ValueError("Validation or test window is too short for the requested horizon and folds")
    origins = val_positions[np.linspace(0, len(val_positions) - horizon, folds, dtype=int)]
    test_origin = int(test_positions[0])
    study = search_classical_model(
        prices.iloc[:test_origin], "var", origins=origins.tolist(), horizon=horizon,
        max_lag=max_lag, trials=trials, storage=storage, study_name=study_name,
    )
    result = build_model("var", study.best_params).fit(prices.iloc[:test_origin]).forecast(horizon)
    prediction = result.mean.to_numpy()
    actual = prices.iloc[test_origin:test_origin + horizon]
    output = pd.DataFrame(
        [
            {"Date": date, "symbol": symbol, "horizon": step + 1,
             "forecast": float(prediction[step, column]),
             "variance": float(result.variance.iloc[step, column]),
             "actual": float(actual.iloc[step, column])}
            for step, date in enumerate(actual.index)
            for column, symbol in enumerate(prices.columns)
        ]
    )
    metrics = {
        "validation_mape": study.best_value,
        "best_params": study.best_params,
        "test_mape": float(np.mean(np.abs(prediction - actual.to_numpy()) / actual.to_numpy())),
        "test_mae_by_symbol": {
            symbol: float(np.mean(np.abs(prediction[:, i] - actual.iloc[:, i].to_numpy())))
            for i, symbol in enumerate(prices.columns)
        },
        "validation_origins": [str(prices.index[i]) for i in origins],
        "test_origin": str(actual.index[0]),
        "horizon": horizon,
    }
    return output, metrics


def search_classical_model(
    values: Sequence[float] | pd.DataFrame,
    model_name: str,
    *,
    horizon: int = 1,
    folds: int = 3,
    trials: int = 50,
    seasonal_period: int = 0,
    seasonal_periods: Sequence[int] = (),
    storage: Optional[str] = None,
    study_name: Optional[str] = None,
    origins: Optional[Sequence[int]] = None,
    max_lag: int = 5,
) -> Any:
    """Run an assumption-aware, expanding-window Optuna search.

    The returned study stores each accepted trial's diagnostics in user
    attributes and minimizes mean absolute error across chronological folds.
    For VAR, it minimizes percentage error across multiple price scales.
    """
    import optuna

    if model_name == "var":
        if not isinstance(values, pd.DataFrame):
            raise ValueError("VAR search requires a multivariate price DataFrame")
        validation_origins = list(origins) if origins is not None else list(
            rolling_origins(len(values), horizon, folds)
        )
        return search_var_model(
            values, origins=validation_origins, horizon=horizon, max_lag=max_lag,
            trials=trials, storage=storage, study_name=study_name,
        )
    series = _finite_series(values)
    validation_origins = list(origins) if origins is not None else list(
        rolling_origins(len(series), horizon, folds)
    )
    if not validation_origins:
        raise ValueError("At least one validation origin is required")
    if any(
        origin < 24 or origin + horizon > len(series)
        for origin in validation_origins
    ):
        raise ValueError("Validation origins must leave enough training and test data")

    possible_seasonal_periods: list[int] = []
    if (
        model_name == "exponential_smoothing"
        or "sarima" in model_name
        or "sarfima" in model_name
    ):
        requested_periods = list(seasonal_periods)
        if seasonal_period:
            requested_periods.append(seasonal_period)
        if any(period < 2 for period in requested_periods):
            raise ValueError("Seasonal periods must be at least 2")

        _, table = find_seasonal_period(series, verbose=False)
        detected_periods = table.loc[table["seasonal"], "s"].to_list()
        possible_seasonal_periods = sorted(
            set(map(int, [*detected_periods, *requested_periods]))
        )
        if not possible_seasonal_periods and model_name != "exponential_smoothing":
            raise ValueError("No valid seasonal period was found")

    def objective(trial: Any) -> float:
        params = suggest_parameters(trial, model_name, possible_seasonal_periods)
        # Optuna requires a fixed distribution for each parameter name.  Keep
        # the o range fixed, then prune combinations invalid for APARCH.
        if model_name == "aparch" and params["o"] > params["p"]:
            trial.set_user_attr("assumption_failure", {"aparch_order": "o exceeds p"})
            raise optuna.TrialPruned("invalid APARCH order")
        errors = []
        reports = []
        for origin in validation_origins:
            train = series.iloc[:origin]
            report = check_assumptions(build_model(model_name, params), train)
            reports.append(report.checks)
            if not report.passed:
                trial.set_user_attr("assumption_failure", report.checks)
                raise optuna.TrialPruned("model assumptions failed")
            model = build_model(model_name, params).fit(train)
            prediction = model.forecast(horizon).mean.to_numpy(dtype="float64")
            actual = series.iloc[origin : origin + horizon].to_numpy(dtype="float64")
            if len(prediction) != len(actual) or not np.isfinite(prediction).all():
                raise optuna.TrialPruned("invalid forecast")
            errors.extend(np.abs(prediction - actual))
        trial.set_user_attr("assumption_reports", reports)
        return float(np.mean(errors))

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=storage is not None,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    study.optimize(objective, n_trials=trials)
    return study


def _main() -> None:
    parser = argparse.ArgumentParser(description="Search classical forecasting model parameters")
    parser.add_argument("--symbols", nargs="+", default=["BTC-USD"])
    parser.add_argument("--interval", default="1h")
    parser.add_argument("--date-config", type=Path, default=Path("validation/healthy_dates.json"))
    parser.add_argument("--column", default="Close")
    parser.add_argument(
        "--model",
        choices=[
            "moving_average",
            "exponential_smoothing",
            "arima",
            "sarima",
            "arfima",
            "sarfima",
            "garch",
            "aparch",
            "arima_garch",
            "arima_aparch",
            "sarima_garch",
            "sarima_aparch",
            "arfima_garch",
            "arfima_aparch",
            "sarfima_garch",
            "sarfima_aparch",
            "var",
        ],
        required=True,
    )
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument(
        "--seasonal-period",
        type=int,
        nargs="+",
        default=[],
        help="Additional seasonal periods to include in the search",
    )
    parser.add_argument("--storage", help="Optuna storage URL, e.g. sqlite:///classical.db")
    parser.add_argument("--study-name")
    parser.add_argument("--symbols-file", type=Path, help="VAR symbol group JSON from the multitask screener")
    parser.add_argument("--data", type=Path, help="VAR input CSV or parquet instead of Binance")
    parser.add_argument("--max-lag", type=int, default=5, help="Maximum lag for VAR search")
    parser.add_argument("--out", type=Path, help="New directory for VAR predictions and metrics")
    args = parser.parse_args()
    from src.binance_data_collector import BinanceDataCollector

    if args.model == "var":
        from src.data_preprocessor import DataPreprocessor, hourly_date_splits

        if args.interval != "1h" or args.column != "Close":
            parser.error("VAR currently requires --interval 1h and --column Close")
        if args.symbols_file:
            with args.symbols_file.open(encoding="utf-8") as file:
                symbols = json.load(file)["symbols"]
            if not isinstance(symbols, list) or not all(isinstance(s, str) and s for s in symbols):
                raise ValueError("Symbol file must contain a 'symbols' list of strings")
        else:
            symbols = args.symbols
        with args.date_config.open(encoding="utf-8") as file:
            dates = hourly_date_splits(json.load(file))
        if args.data:
            if args.data.suffix.lower() == ".csv":
                data = pd.read_csv(args.data)
            elif args.data.suffix.lower() in {".parquet", ".pq"}:
                data = pd.read_parquet(args.data)
            else:
                parser.error("--data must be CSV or parquet")
        else:
            data = BinanceDataCollector().fetch_crypto_data(
                symbols=symbols, interval="1h",
                start_date=str(dates[0][0]), end_date=str(dates[2][1]),
            )
        prices = DataPreprocessor().prepare_multivariate_prices(data, symbols, dates[0][0], dates[2][1])
        predictions, metrics = run_var_experiment(
            prices, dates, max_lag=args.max_lag, horizon=args.horizon, folds=args.folds,
            trials=args.trials, storage=args.storage, study_name=args.study_name,
        )
        if args.out:
            args.out.mkdir(parents=True, exist_ok=False)
            predictions.to_csv(args.out / "forecasts.csv", index=False)
            with (args.out / "metrics.json").open("x", encoding="utf-8") as file:
                json.dump(metrics, file, indent=2, allow_nan=False)
        print(metrics)
        return

    with args.date_config.open() as file:
        date_splits = json.load(file)
    data = BinanceDataCollector().fetch_crypto_data(
        symbols=args.symbols,
        interval=args.interval,
        start_date=date_splits["train"]["start"],
        end_date=date_splits["test"]["end"],
    )
    symbol_data = (
        data[data["Symbol"] == args.symbols[0]]
        .sort_values("Date")
        .reset_index(drop=True)
    )
    if args.column not in symbol_data:
        raise ValueError(f"Column {args.column!r} was not found in Binance data")
    timestamps = pd.to_datetime(symbol_data["Date"]).reset_index(drop=True)
    validation_end = pd.Timestamp(date_splits["validation"]["end"])
    test_start = pd.Timestamp(date_splits["test"]["start"])
    test_end = pd.Timestamp(date_splits["test"]["end"])
    train_validation = symbol_data[timestamps <= validation_end].reset_index(drop=True)
    origins = calendar_validation_origins(
        train_validation["Date"],
        date_splits,
        horizon=args.horizon,
        folds=args.folds,
    )
    values = train_validation[args.column]
    study = search_classical_model(
        values, args.model, horizon=args.horizon, folds=args.folds,
        trials=args.trials, seasonal_periods=args.seasonal_period,
        storage=args.storage, study_name=args.study_name, origins=origins,
    )
    test_data = symbol_data[
        (timestamps >= test_start) & (timestamps <= test_end)
    ]
    model = build_model(args.model, study.best_params).fit(values)
    forecast = model.forecast(len(test_data)).mean().to_numpy(dtype="float64")
    actual = test_data[args.column].to_numpy(dtype="float64")
    test_mae = float(np.mean(np.abs(forecast - actual)))
    print(
        {
            "validation_mae": study.best_value,
            "test_mae": test_mae,
            "best_params": study.best_params,
            "date_config": str(args.date_config),
        }
    )


if __name__ == "__main__":
    _main()