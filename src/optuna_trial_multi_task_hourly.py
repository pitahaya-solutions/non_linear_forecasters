"""
hyperparameter search for LSTM Multi-Task model.
author: @fjaraavila
"""

import json

import optuna
import logging
import pandas as pd
import torch
from gpytorch.kernels import RBFKernel, MaternKernel, PeriodicKernel
from src.gpytorch_model import LatentSVGP, DeepKernelSVGP, MultiTaskLatentSVGP
from src.binance_data_collector import BinanceDataCollector
from src.data_preprocessor import DataPreprocessor
from src.deep_kernel import LstmExtractorSameSizeLayers
from src.training_functions import train_with_gp
from src.mean_functions import LSTMPreTrainedMeanFunction, LSTMMean_function
from src.lstm_model import LSTMGeneralized_Output_SameSize
import argparse
from gpytorch import optim
from gpytorch.likelihoods import GaussianLikelihood, MultitaskGaussianLikelihood
from src.help_functions.predictor import (
    forecast_multitask_targets, multitask_target_prices,
    predict_with_trained_model,
)
from src.help_functions.multitask_metrics import multitask_price_mae, training_mean_close

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

with open('validation/healthy_dates.json', 'r') as f:
    config_dates = json.load(f)

parser = argparse.ArgumentParser(
    description = "hard-coded arguments for the lstm hyper-parameter search"
)
parser.add_argument('--symbols', nargs='+', default=['BTCUSDT', 'ETHUSDT'], help='List of symbols to fetch data for')
parser.add_argument('--input_study_features', nargs='+',
                    default=['Close'], help='List of features to use in the study')
parser.add_argument('--target_column', type=str, help='Name of the target column')
parser.add_argument('--device' , type=str, default='cuda',
                    help='Device to use for training (e.g., "cuda" or "cpu")')
parser.add_argument('--pretrained_mean_function', type=str, default=None,
                    help='Path to a pretrained mean function model (optional)')
parser.add_argument('--trials', type=int, default=40, help='Number of Optuna trials to run (default: 40)')
parser.add_argument('--storage', default='sqlite:///mydb_lstm_crypto_raw_GP_1h_multitask.db',
                    help='Optuna storage URL')
parser.add_argument('--use_natural_gradients', action='store_true', default=False, help='Whether to use natural gradients for optimization')
parser.add_argument('--use_learning_rate_schedulers', action='store_true', default=False, help='Whether to use learning rate schedulers for optimization')

DATES_START_STUDY = config_dates['train']['start']
DATES_END_STUDY = config_dates['test']['end']
SYMBOLS = parser.parse_args().symbols
INPUT_STUDY_FEATURES = parser.parse_args().input_study_features
DEVICE = parser.parse_args().device
TARGET_COLUMN = parser.parse_args().target_column or 'Close'
PRETRAINED_MEAN_FUNCTION = parser.parse_args().pretrained_mean_function
TASK_NUMBER = len(SYMBOLS)

study_name = f'lstm_cryptoraw_study_PeriodicMaternKernel_1h_{SYMBOLS}_{TARGET_COLUMN}'


def objective(trial):
    #Define hyperparameters to optimize
    lstm_shape_lag = trial.suggest_int('lstm_shape_lag', 5, 300)
    lstm_hidden_size = trial.suggest_int('lstm_hidden_size', 3, 20)
    latent_dimensions = trial.suggest_int('latent_dimensions', 1, 10)
    batch_size = trial.suggest_int('batch_size', 16, 2500)
    num_layers = trial.suggest_int('num_layers', 1, 20)
    dropout_sug = trial.suggest_float('dropout', 0.0, 0.5)
    if parser.parse_args().use_natural_gradients:
        natural_gradient_lr = trial.suggest_float('natural_gradient_lr', 0.001, 0.05)
    starting_learning_rate = trial.suggest_float('starting_learning_rate', 0.001, 0.01)
    max_epochs_per_cycle = trial.suggest_int('max_epochs_per_cycle', 10, 1000)


    #start the data collector
    collector = BinanceDataCollector()
    interval = '1h'
    crypto_raw_data = collector.fetch_crypto_data(symbols = SYMBOLS,
                                                  interval = interval,
                                                  start_date = DATES_START_STUDY,
                                                  end_date = DATES_END_STUDY)
    logging.info(f"Fetching data for symbols: {SYMBOLS} from {DATES_START_STUDY} to {DATES_END_STUDY} with frequency {interval}")
    preprocessor = DataPreprocessor()
    processed_data = preprocessor.prepare_features(crypto_raw_data, target_col=TARGET_COLUMN, drop_bad_values=False)
    logging.info(f'Target column: {TARGET_COLUMN}')
    if TARGET_COLUMN not in ('Close', 'Log_Returns'):
        raise ValueError("target_column must be 'Close' or 'Log_Returns'")
    columns = list(INPUT_STUDY_FEATURES)
    if not columns or len(columns) != len(set(columns)):
        raise ValueError('input_study_features must contain distinct feature names')
    print(f"Columns used for LSTM: {columns}")

    train_means = training_mean_close(processed_data, SYMBOLS, config_dates['train'])
    close_history = processed_data[['Date', 'Symbol', 'Close']].copy()
    if 'Log_Returns' in processed_data:
        processed_data = preprocessor.remove_gap_returns(processed_data, interval)
    processed_data = processed_data.set_index(['Date', 'Symbol'])
    if processed_data.index.has_duplicates:
        raise ValueError('Duplicate symbol/date observations in input data')
    target_preprocessor = DataPreprocessor()
    scaled_features = preprocessor.scale_for_date_splits(
        processed_data, columns, config_dates['train']
    )
    scaled_target = target_preprocessor.scale_for_date_splits(
        processed_data, [TARGET_COLUMN], config_dates['train']
    )
    scaled_features[TARGET_COLUMN] = scaled_target[TARGET_COLUMN]
    # Build training and validation splits here from the API-fetched dataframe.

    lstm_data = preprocessor.prepare_lstm_data(scaled_features.reset_index(), symbols = SYMBOLS,
                                               sequence_length = lstm_shape_lag,
                                               target_col = TARGET_COLUMN,
                                               prediction_horizon=1,
                                               date_splits =  {
                                                   'train': config_dates['train'],
                                                   'validation': config_dates['validation'],
                                                   'test': config_dates['test']
                                                   },
                                               input_study_features = columns,
                                               expected_interval=interval,
                                               drop_unavailable_features=False,
                                               )

    logging.info(f'LSTM matrix is of shape {str(lstm_data["X_train"].shape)}')

    previous_close = None
    if TARGET_COLUMN == 'Log_Returns':
        close_history['Date'] = pd.to_datetime(close_history['Date']) + pd.Timedelta(interval)
        previous_close = close_history.set_index(['Date', 'Symbol'])['Close']

    del crypto_raw_data
    del processed_data
    inducing_points_n = trial.suggest_int('inducing_points', 50, 1000)
    inducing_points = torch.randn(inducing_points_n, lstm_data['X_train'].shape[1],
                                  lstm_data['X_train'].shape[2], device=DEVICE).float()

    feature_extractor = LstmExtractorSameSizeLayers(
        input_size = lstm_data['X_train'].shape[2],
        output_size = 1,
        hidden_size = lstm_hidden_size,
        num_layers = num_layers,
        dropout = dropout_sug
    ).float().to(DEVICE)

    base_kernel = RBFKernel(batch_shape=torch.Size([latent_dimensions])) \
        + PeriodicKernel(batch_shape=torch.Size([latent_dimensions]))

    inferential_process = MultiTaskLatentSVGP(
        inducing_points = feature_extractor(inducing_points),
        base_kernel = base_kernel,
        num_latents =  latent_dimensions,
        device = torch.device(DEVICE),
        num_tasks = TASK_NUMBER,
        use_natural_gradient = False
    )
    compiled_model = DeepKernelSVGP(
        feature_extractor = feature_extractor,
        inferential_model = inferential_process
    ).to(DEVICE)
    likelihood = MultitaskGaussianLikelihood(num_tasks=TASK_NUMBER).to(DEVICE)
    optimizer = torch.optim.Adam([
        {'params': compiled_model.feature_extractor.parameters()},
        {'params': compiled_model.inferential_process.parameters()},
        {'params': likelihood.parameters()}
    ], lr = starting_learning_rate)
    
    train_data = torch.utils.data.TensorDataset(
        torch.from_numpy(lstm_data['X_train']).float(),
        torch.from_numpy(lstm_data['y_train']).float(),
    )

    val_data = torch.utils.data.TensorDataset(
        torch.from_numpy(lstm_data['X_val']).float(),
        torch.from_numpy(lstm_data['y_val']).float()
    )

    validation_mae_by_epoch = []

    def validation_price_mae(scaled_mean):
        """Select by mean per-symbol normalized Close MAE."""
        forecasts = forecast_multitask_targets(
            mean=pd.DataFrame(scaled_mean.detach().cpu().numpy()),
            variance=pd.DataFrame(torch.zeros_like(scaled_mean).cpu().numpy()),
            actual=pd.DataFrame(lstm_data['y_val']),
            indexing=lstm_data['dates_val'],
            symbols=lstm_data['symbols'],
            scaler=target_preprocessor.scaler_used,
            target=TARGET_COLUMN,
        )
        prices = multitask_target_prices(forecasts, TARGET_COLUMN, previous_close)
        symbol_metrics = multitask_price_mae(
            prices, train_means, prediction_col='price_median', actual_col='price_actual'
        )
        score = float(symbol_metrics['normalized_mae'].mean())
        epoch = len(validation_mae_by_epoch) + 1
        per_symbol = {
            symbol: {
                'raw_mae': float(row['raw_mae']),
                'normalized_mae': float(row['normalized_mae']),
            }
            for symbol, row in symbol_metrics.iterrows()
        }
        validation_mae_by_epoch.append({
            'epoch': epoch,
            'normalized_mae': score,
            'symbols': per_symbol,
        })
        logging.info("Epoch %d validation normalized Close MAE: %.6f", epoch, score)
        for symbol, symbol_mae in per_symbol.items():
            logging.info(
                "Epoch %d validation %s: Close MAE=%.6f, normalized MAE=%.6f",
                epoch, symbol, symbol_mae['raw_mae'], symbol_mae['normalized_mae'],
            )
        return score


    if parser.parse_args().use_natural_gradients:
        logging.info(f"Starting training with the following hyperparameters: \
                    lstm_shape_lag={lstm_shape_lag}, lstm_hidden_size={lstm_hidden_size}, batch_size={batch_size}, \
                    num_layers={num_layers}, dropout={dropout_sug}, natural_gradient_lr={natural_gradient_lr}, \
                    starting_learning_rate={starting_learning_rate}, max_epochs_per_cycle={max_epochs_per_cycle},\
                    inducing_points={inducing_points_n}")
        raise NotImplementedError("Training with natural gradients is not implemented yet.")
    else:
        logging.info(f"Starting training with the following hyperparameters: \
                    lstm_shape_lag={lstm_shape_lag}, lstm_hidden_size={lstm_hidden_size}, batch_size={batch_size}, \
                    num_layers={num_layers}, dropout={dropout_sug}, starting_learning_rate={starting_learning_rate}, \
                    max_epochs_per_cycle={max_epochs_per_cycle}, inducing_points={inducing_points_n}")
    
    trained_model, likelihood, metrics, best_metrics = train_with_gp(
        compiled_model,
        train_data,
        val_data,
        batch_size=batch_size,
        epochs=10000,
        likelihood=likelihood,
        optimizer=optimizer,
        natural_gradient_optimizer = None,
        learning_scheduler = None,
        min_delta=1e-5,
        patience=50,
        monitor='val',
        validation_metric=validation_price_mae,
        save_metrics=False,
        device=torch.device(DEVICE)
    )
    trial.set_user_attr('validation_mae_by_epoch', validation_mae_by_epoch)
    logging.info("Best validation normalized Close MAE: %.6f",
                 best_metrics['best_selection_metric'])
    prediction_mean, prediction_variance = predict_with_trained_model(
        model=trained_model,
        likelihood=likelihood,
        X_test=torch.from_numpy(lstm_data['X_val']).float(),
    )
    target_predictions = forecast_multitask_targets(
        mean=pd.DataFrame(prediction_mean.detach().cpu().numpy()),
        variance=pd.DataFrame(prediction_variance.detach().cpu().numpy()),
        actual=pd.DataFrame(lstm_data['y_val']),
        indexing=lstm_data['dates_val'],
        symbols=lstm_data['symbols'],
        scaler=target_preprocessor.scaler_used,
        target=TARGET_COLUMN,
    )
    price_predictions = multitask_target_prices(target_predictions, TARGET_COLUMN, previous_close)
    symbol_metrics = multitask_price_mae(
        price_predictions, train_means, prediction_col='price_median', actual_col='price_actual'
    )
    validation_mae = float(symbol_metrics['normalized_mae'].mean())
    trial.set_user_attr('validation_mae_by_symbol', {
        symbol: float(row['raw_mae']) for symbol, row in symbol_metrics.iterrows()
    })
    trial.set_user_attr('validation_normalized_mae_by_symbol', {
        symbol: float(row['normalized_mae']) for symbol, row in symbol_metrics.iterrows()
    })
    trial.set_user_attr('training_mean_close_by_symbol', {
        symbol: float(row['training_mean_close']) for symbol, row in symbol_metrics.iterrows()
    })
    print(price_predictions.head(10))
    for symbol, row in symbol_metrics.iterrows():
        logging.info("Validation %s: Close MAE=%.6f, normalized MAE=%.6f, training mean Close=%.6f",
                     symbol, row['raw_mae'], row['normalized_mae'], row['training_mean_close'])
    logging.info('Best validation normalized Close MAE from %s forecast: %.6f',
                 TARGET_COLUMN, validation_mae)
    return validation_mae

if __name__ == "__main__":
    args = parser.parse_args()
    if args.trials < 1:
        parser.error('--trials must be positive')
    study = optuna.load_study(
        study_name=study_name, storage=args.storage
    )
    #with open('best_trial_params_1h.json', 'r') as f:
    #    best_params = json.load(f)
    #study.enqueue_trial(best_params)
    study.optimize(objective, n_trials=args.trials)




