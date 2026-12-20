# Non-Linear Forecasters

An experimental time-series forecasting repository. Its main model combines an LSTM feature extractor with a sparse variational Gaussian process; the repository also includes LSTM-only and TimeFM experiments. The work began with market data because it is readily available at several frequencies, but the code is intended as a starting point for forecasting experiments rather than a trading system.

The idea started as an initial project to use LSTMs and Gaussian Processes. The idea is to, given the embeddings of the LSTM, help with the estimation of the second moment. With these it is meant to have a covariance estimation of the final tasks in order to provide a proper analytical result. 

During the development of this tool, Google also published TimeFM 3.0. Due to it's capacity to provide quantiles it was also implemented in a naïve way, for future benchmarks.

The idea is to also implement other non-linear forecasters and be capable of comparing them with ARIMA-ARFIMA and ARCH methdologies. 

## What is here

- An LSTM + Gaussian-process model, implemented with PyTorch and GPyTorch.
- LSTM-only training and prediction scripts.
- Optuna studies for the LSTM/GP, LSTM-only, price, and TimeFM experiments.
- Binance and Yahoo Finance data collectors.
- Preprocessing for OHLCV data, returns, scaling, and fixed-length sequences.
- Notebooks and tests used while developing the models.

The Gaussian-process model is sparse and variational, so it can work with learned LSTM features without requiring an exact GP over the full training set. Its outputs include a predictive distribution, rather than only a point estimate.

## Repository layout

Scripts run from the repository root, as modules (`python -m src.<name>`); many
read their inputs by relative path, so keep the root as the working directory.

```
.
├── main.py                           # Single-symbol LSTM + GP training and prediction
├── crypto_screener.py                # Rank liquid Binance USDT spot pairs
├── requirements.txt
├── optuna_best_attributes.json       # Hyperparameters read by the multi-task trainer
├── src/
│   │  # Data
│   ├── binance_data_collector.py     # Binance OHLCV collection
│   ├── stock_data_collector.py       # Yahoo Finance OHLCV collection
│   ├── data_preprocessor.py          # Features, scaling, and sequence creation
│   ├── healthy_dates_finder.py       # Build validation/healthy_dates.json from complete days
│   │  # Models
│   ├── lstm_model.py                 # LSTM models
│   ├── gpytorch_model.py             # Sparse variational GP models (single and multi-task)
│   ├── deep_kernel.py                # LSTM feature extractors for the GP
│   ├── mean_functions.py             # LSTM mean functions for the GP
│   ├── hourly_gp_model.py            # Hourly GP builder
│   ├── classical_models.py           # ARIMA, GARCH and other classical models
│   ├── xgboost_timeseries.py         # XGBoost quantile features, intervals, evaluation
│   ├── timefm_functions.py           # TimeFM setup and forecasting helpers
│   │  # Training and evaluation
│   ├── training_functions.py         # Training and evaluation helpers
│   ├── multi_task_trainer.py         # Train the multi-task LSTM + GP model
│   ├── multi_task_horizon_search.py  # Validation forecasts and horizon search (multi-task)
│   ├── multi_task_test_predictor.py  # Test forecasts at the validation-chosen horizon
│   ├── train_xgboost.py              # Train and evaluate the XGBoost quantile baseline
│   ├── best_value_lstm_trainer.py    # Train the best LSTM-only model
│   ├── predict_best_lstm.py          # Predictions from the best LSTM-only model
│   ├── hourly_paired_search.py       # Paired hourly feature search
│   │  # Hyperparameter search
│   ├── optuna_trial_*.py             # Optuna trial functions (one per model family)
│   ├── study_start*.py               # Create the matching Optuna studies
│   ├── study_mean_function.py        # Study for the LSTM mean function
│   ├── classical_model_search.py     # Assumption-aware search for classical models
│   ├── calculate_huber_delta.py      # Huber delta from LSTM predictions
│   │  # Multi-task screening
│   ├── multitask_screener.py         # Pick a correlated group of hourly series
│   └── help_functions/
│       ├── predictor.py              # Prediction, unscaling, price conversion
│       ├── multisymbol_recursive_predictor.py  # Recursive multi-step forecasts
│       ├── multitask_metrics.py      # Price MAE for multi-task forecasts
│       └── seasonal_period_searchers.py        # Seasonal period search
├── validation/
│   ├── healthy_dates.json            # Train/validation/test calendar splits
│   └── create_healthy_validation_dataset.ipynb  # Older notebook version of the date finder
├── tests/                            # Tests and exploratory test notebooks
├── plotter.ipynb, plotting_hyperparameters*.ipynb   # Analysis and plotting notebooks
└── artifacts/                        # Generated outputs (git-ignored), e.g. artifacts/multitask/,
                                      # artifacts/xgboost/, artifacts/earlier_runs/
```

Generated files (Optuna `*.db`, Parquet, CSV, plots, checkpoints) are git-ignored.
The exceptions that are tracked are `optuna_best_attributes.json` and
`validation/healthy_dates.json`. Because scripts and notebooks load several root
files by name (the Optuna databases, `lstm_only_best_params.json`,
`best_trial_params_1h.json`, `best_lstm_predictions_*.parquet`), do not move them
without updating those references.

## Setup

Python 3.10 is the intended environment. Create a virtual environment, then install the dependencies:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

PyTorch uses the CPU by default unless a compatible CUDA build is installed. If you are working on a machine without CUDA, pass `--device cpu` to scripts that take a device argument.

## Running the LSTM + GP experiment

`main.py` reads the date split from `validation/healthy_dates.json`, downloads hourly data from Binance, prepares one-hour-ahead Close sequences, and trains the deep-kernel GP. It requires the existing local `best_trial_params_1h.json` file; this file is not tracked by Git. Choose an empty output directory so existing artifacts are not overwritten.

```bash
python main.py --symbols BTC-USD --device cpu --artifacts_dir artifacts/hourly-run
```

The input features default to `Log_Returns`. You can supply a different set when the corresponding columns are available:

```bash
python main.py \
  --symbols BTC-USD \
  --input_study_features Log_Returns Volume Count \
  --artifacts_dir artifacts/hourly-features \
  --device cpu
```

The scripts were written for specific studies and some settings, such as the Binance interval and model parameters, remain in the source. Treat the command-line arguments as overrides, not as a complete configuration system.

The restored hourly scripts fit their scaler before the date split, so validation
and test statistics can affect scaling. Their reported scores should not be used
as leakage-free comparisons until that behavior is changed.

This is mainly for test purposes.

## Hyperparameter searches

The Optuna scripts keep their studies in local SQLite files. Start the relevant study before launching trials:

```bash
# LSTM + GP
python -m src.study_start
python -m src.optuna_trial_function --symbols BTC-USD --device cpu

# Hourly LSTM + GP Close-price search
python -m src.study_start_price_hourly
python -m src.optuna_trial_function_price_hourly --symbols BTC-USD --device cpu --trials 40

# LSTM only
python -m src.optuna_trial_lstm_function --symbols BTC-USD --device cpu

# TimeFM
python -m src.study_start_timefm
python -m src.optuna_trial_timefm_function --symbols BTC-USD --interval 1h
```

The hourly Close-price search uses `Log_Returns` as its default input feature.
Pass `--input_study_features Close` or a list of features to choose different
inputs; the search does not automatically compare feature sets. It uses cosine
annealing, with `max_epochs_per_cycle` selected by Optuna. The search loads an
existing study and enqueues the parameters from `best_trial_params_1h.json`.
`--study_name` and `--storage` can select another existing study.

The TimeFM search can optionally receive historical columns as covariates:

```bash
python -m src.optuna_trial_timefm_function \
  --symbols BTC-USD \
  --interval 1h \
  --covariates Volume Count
```

Running several trial processes against the same SQLite study is possible, but it is worth checking the database and hardware setup first. The experiments can download a substantial amount of intraday data and, in the LSTM/GP case, benefit from a GPU.

## Multi-task screening and VAR baseline

Discover active Binance USDT spot markets and inspect the 20 most liquid by
current 24-hour quote volume (change this with `--limit`). Select a group
using hourly training-period log-return correlation with an anchor. Candidates are added in descending
correlation order only when the group's shared timestamp coverage meets the
threshold; this is a heuristic, not evidence of predictive performance.
The JSON contains the selected symbols and screening statistics:

```bash
python -m src.multitask_screener --group-size 2 --min-coverage 0.95 --out group.json
```

The command also writes `group_correlation.pdf`, a heatmap of pairwise Pearson
correlations of hourly log returns for all screened candidates during the
training period. Each pair uses its available shared return timestamps; missing
or constant histories show `N/A`. Large matrices span multiple pages. Use
`--correlation-pdf` to choose another PDF path; existing outputs are not overwritten.
Pass `--correlation-method spearman` to use Spearman rank correlation for both
selection and the PDF; `pearson` is the default. The JSON records the method.

The first candidate that can form a group is used as anchor. Pass `--anchor`
to choose one or `--symbols BTCUSDT ETHUSDT SOLUSDT` to supply a candidate
universe. With local `--data` and no `--symbols`, candidates are ranked by
training-period observation count (ties alphabetically). The current Binance
market list and 24-hour volume are not historical: discovery can introduce
look-ahead and survivorship bias into retrospective experiments. Supply a
historically chosen universe with `--symbols` for such comparisons. The
screen does not test cointegration or demonstrate a multi-task improvement.
The Binance collector checks the entire requested date range even when early
batches are empty, so newer listings can contribute later history. This may
require additional API requests for symbols without data.

The multi-task Optuna search accepts symbol names via `--symbols`. It fits its
input-feature and target scalers separately on training dates only. The model
uses the features supplied by `--input_study_features`; Close is kept separately
for converting log-return forecasts to prices and need not be an input.
Sequences must have consecutive hourly timestamps. Forecasts include target
mean and interval bounds; price forecasts identify both the median and mean.
The search minimizes the mean across symbols of
validation Close MAE divided by each symbol's mean training Close. Raw and
normalized per-symbol validation MAEs and the training means are logged and
stored in trial user attributes. Each epoch's aggregate and per-symbol
validation MAEs are logged and stored in the `validation_mae_by_epoch` trial
user attribute after training completes (epoch numbers start at 1). For log
returns, price MAE uses the median price forecast. Both checkpoint selection and
trial ranking use this normalized metric. The calendar date ranges remain those
in `validation/healthy_dates.json`. The starter and trial script currently use
different study names; check their names and storage before running them.
Changed inputs or sequence filtering can make trials incomparable with earlier
ones; use a separate study when comparing the revised pipeline.

For recursive forecasts with a fitted multi-task model, use
`recursive_multitask_forecast` from `src.help_functions.multisymbol_recursive_predictor`.
Pass the trained model and likelihood, the fitted feature and target scalers,
and raw feature histories indexed by consecutive hourly timestamps:

```python
forecasts = recursive_multitask_forecast(
    model, likelihood, histories, symbols, feature_scaler, target_scaler,
    feature_names, horizon=24, target='Log_Returns',
    initial_close={'BTCUSDT': btc_close, 'ETHUSDT': eth_close},
    future_covariates=future_covariates,
)
```

`symbols` must match training order. Each history has the same dates and input
columns. `initial_close` supplies the last observed Close separately; it is
optional for target-only log-return predictions unless Close must be fed back
as an input. Supply future covariates per symbol for input features not derived
from the forecast, starting at the first forecast hour; the final step does not
need them. The output is indexed by date and symbol. Intervals are conditional
one-step intervals along the recursive point path, not multi-step intervals.
The Optuna script does not invoke this function or save the fitted scalers.

Run a VAR baseline on the same group:

```bash
python -m src.classical_model_search --model var --symbols-file group.json \
  --max-lag 5 --trials 50 --horizon 24 --folds 3 --out artifacts/var-run
```

Both commands accept `--date-config` and `--data hourly.csv` (or parquet),
with `Date`, `Symbol`, and `Close` columns; otherwise they download Binance
hourly prices. Timestamps are UTC. The VAR requires complete consecutive
hourly observations for all symbols across the configured periods and fails
on gaps rather than treating missing hours as adjacent observations. A group
passing a coverage threshold below 1 may therefore need additional data.
It fits log returns and uses an Optuna study to select a lag from 1 through
`--max-lag` by expanding validation-origin mean absolute percentage error.
Trials are pruned when training-fold return ADF, stability, or multivariate
residual whiteness checks fail. It then refits on train plus
validation and forecasts the first `--horizon` hours of test without using
test prices. `forecasts.csv` contains prices, variances, and actuals for each
symbol and step; `metrics.json` contains validation and test errors. The
exponentiated return point forecasts are conditional medians, not bias-adjusted
expected prices. Variance assumes Gaussian innovations and fixed fitted
parameters. Statistical tests do not certify the model's assumptions.

## Multi-task evaluation

After training with `src.multi_task_trainer`, evaluate the checkpoint in two steps.
The first script rolls the model forward over the validation period for horizons
1 to `--max_horizon`, reports price MAE, MAPE, skill against the persistence
forecast (`1 - MAE / persistence MAE`) and direction accuracy per symbol, and picks
the longest horizon that beats persistence. The second script predicts the test
period at that horizon; the test set is never used to choose it.

```bash
python -m src.multi_task_horizon_search --symbols BTCUSDT ETHUSDT --frequency 1h --target_col Close --input_study_features Close --max_horizon 48
python -m src.multi_task_test_predictor --symbols BTCUSDT ETHUSDT --frequency 1h --target_col Close --input_study_features Close
```

The arguments must match the trainer's. The trainer only supports target-only
inputs (`--input_study_features` equal to `--target_col`). Results go to
`artifacts/multitask/` (`--output_dir`). Build the date splits with
`python -m src.healthy_dates_finder --symbols BTCUSDT ETHUSDT --frequency 1h --overwrite`.

## XGBoost quantile baseline

A tabular baseline that forecasts price intervals without a neural network.
For each horizon `h` and symbol, XGBoost's native quantile regression
(`reg:quantileerror`) fits one model that returns the lower, median and upper
quantile of the `h`-step log return `log(Close[t+h] / Close[t])`; prices are
`Close[t] * exp(return)`. Features come only from history (return lags, trailing
mean/std, optional Volume/Count, hour and weekday), returns across missing bars
are dropped, and splits use the forecast timestamp with whole end days included.

By default the interval is calibrated on the validation period with split
conformal prediction (CQR); pass `--no-conformal` for the raw quantile band.
These are prediction intervals for the future price, not confidence intervals
for a parameter. Early stopping uses only the tail of the training period.

```bash
python -m src.train_xgboost --symbols BTCUSDT ETHUSDT --interval 1h --horizons 1 3 6 12 24
```

The horizon is chosen on validation only: the longest listed horizon that beats
the persistence forecast (last Close) at every shorter listed horizon. Test
results are reported at that horizon but never used to choose it. Output goes to
`artifacts/xgboost/` (`horizon_summary.csv`, `by_symbol.csv`, `best_horizon.json`,
predictions as parquet, and the fitted models). `by_symbol.csv` has price MAE,
persistence MAE, MAPE, skill (`1 - MAE / persistence MAE`), direction accuracy,
the share of actual up-moves, interval coverage and mean interval width.

## Data and outputs

The Binance collector accepts symbols such as `BTC-USD` and converts them to the format used by the exchange. The stock collector uses Yahoo Finance tickers. Both return the common OHLCV-style schema consumed by `DataPreprocessor`.

Training and search runs may create model checkpoints, metrics, Optuna SQLite databases, and plotting artefacts in the repository directory. Keep results you care about outside the working tree or add an experiment-specific output path before running large batches.

## Tests

There are regular Python tests alongside exploratory notebook tests. Run the Python tests with. These are under the ```/tests``` directory. You can run them as 

```bash
python test_lstm
```

## Notes and limitations

This is research code under active development. The scripts and notebooks reflect individual experiments, so naming and configuration are not yet fully uniform. A clean run also depends on data availability from the upstream providers.

Market data is used here as a forecasting dataset. It does not make the models suitable for trading or investment decisions, and no result in this repository should be interpreted as financial advice or a claim of reliable market prediction.

Please be mindful that 1) This is not developed by experts in finance. 2) This is entirely a personal project for intellectual and fun purposes. 3) I don't believe in the entirety of the cryptocurrencies project, but their data is quite extensive.
