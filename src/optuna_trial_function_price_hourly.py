"""
hyperparameter search for LSTM model using Optuna, with logging and error handling
author: @fjaraavila
"""

import json

import optuna
import logging
import torch
from gpytorch.kernels import RBFKernel, MaternKernel, PeriodicKernel
from src.gpytorch_model import LatentSVGP, DeepKernelSVGP
from src.binance_data_collector import BinanceDataCollector
from src.data_preprocessor import DataPreprocessor
from src.deep_kernel import LstmExtractorSameSizeLayers
from src.training_functions import train_with_gp
from src.mean_functions import LSTMPreTrainedMeanFunction, LSTMMean_function
from src.lstm_model import LSTMGeneralized_Output_SameSize
import argparse
from gpytorch import optim
from gpytorch.likelihoods import GaussianLikelihood
from src.help_functions.predictor import (
    create_df_from_predictions, forecast_prices, lstm_prediction,
)
from sklearn.metrics import mean_absolute_error

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

with open('validation/healthy_dates.json', 'r') as f:
    config_dates = json.load(f)

parser = argparse.ArgumentParser(
    description = "hard-coded arguments for the lstm hyper-parameter search"
)
parser.add_argument('--symbols', nargs='+', default=['BTCUSDT'], help='List of symbols to fetch data for')
parser.add_argument('--input_study_features', nargs='+',
                    default=['Close'], help='List of features to use in the study')
parser.add_argument('--target_column', type=str, help='Name of the target column')
parser.add_argument('--device' , type=str, default='cuda',
                    help='Device to use for training (e.g., "cuda" or "cpu")')
parser.add_argument('--pretrained_mean_function', type=str, default=None,
                    help='Path to a pretrained mean function model (optional)')
parser.add_argument('--trials', type=int, default=40, help='Number of Optuna trials to run (default: 40)')
parser.add_argument('--storage', default='sqlite:///mydb_lstm_crypto_raw_GP_1h.db',
                    help='Optuna storage URL')

DATES_START_STUDY = config_dates['train']['start']
DATES_END_STUDY = config_dates['test']['end']
SYMBOLS = parser.parse_args().symbols
INPUT_STUDY_FEATURES = parser.parse_args().input_study_features
DEVICE = parser.parse_args().device
TARGET_COLUMN = parser.parse_args().target_column or 'Close'
PRETRAINED_MEAN_FUNCTION = parser.parse_args().pretrained_mean_function

study_name = f'lstm_cryptoraw_study_PeriodicMaternKernel_1h_{SYMBOLS[0]}'

def objective(trial):
    #Define hyperparameters to optimize
    lstm_shape_lag = trial.suggest_int('lstm_shape_lag', 5, 300)
    lstm_hidden_size = trial.suggest_int('lstm_hidden_size', 3, 20)
    batch_size = trial.suggest_int('batch_size', 16, 2500)
    num_layers = trial.suggest_int('num_layers', 1, 20)
    dropout_sug = trial.suggest_float('dropout', 0.0, 0.5)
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
    if TARGET_COLUMN == 'Log_Returns':
        # The final Close in every sequence is required to turn the predicted
        # return into its corresponding next Close.
        columns = list(dict.fromkeys([*INPUT_STUDY_FEATURES, 'Log_Returns', 'Close']))
    elif TARGET_COLUMN == 'Close':
        columns = list(dict.fromkeys([*INPUT_STUDY_FEATURES, 'Close']))
    else:
        raise ValueError("target_column must be 'Close' or 'Log_Returns'")
    print(f"Columns used for LSTM: {columns}")

    processed_data = preprocessor.scale_features(processed_data.set_index(['Date', 'Symbol'])[columns].dropna(),
                                                 scaler = 'minmax')
    # Build training and validation splits here from the API-fetched dataframe.

    lstm_data = preprocessor.prepare_lstm_data(processed_data.reset_index(), symbols = SYMBOLS,
                                               sequence_length = lstm_shape_lag,
                                               target_col = TARGET_COLUMN,
                                               prediction_horizon=1,
                                               date_splits =  {
                                                   'train': config_dates['train'],
                                                   'validation': config_dates['validation'],
                                                   'test': config_dates['test']
                                                   },
                                               input_study_features = columns
                                               )

    logging.info(f'LSTM matrix is of shape {str(lstm_data["X_train"].shape)}')

    del crypto_raw_data
    del processed_data

    if PRETRAINED_MEAN_FUNCTION is not None:
        mean_function_configs = torch.load(PRETRAINED_MEAN_FUNCTION, map_location=DEVICE)
        lstm_configs = mean_function_configs["model_config"]
        mean_function = LSTMGeneralized_Output_SameSize(
            input_size=lstm_data['X_train'].shape[2],
            hidden_size=lstm_configs["lstm_hidden_size"],
            num_layers=lstm_configs["num_layers"],
            dropout=lstm_configs["dropout"],
            output_size=1,
            )
        mean_function.load_state_dict(mean_function_configs["model_state_dict"])
        mean_function.to(DEVICE)
        mean_function.eval()
        mean_function = LSTMPreTrainedMeanFunction(
            pretrained_model=mean_function,
            device=torch.device(DEVICE)
            )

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
    base_kernel = MaternKernel() + PeriodicKernel()
    if PRETRAINED_MEAN_FUNCTION is not None:
        inferential_model = LatentSVGP(
            inducing_points = feature_extractor(inducing_points.float()),
            base_kernel = base_kernel,
            mean_function = mean_function,
            device = torch.device(DEVICE),
            learn_inducing_locations=True
            )
    else:
        inferential_model = LatentSVGP(
            inducing_points = feature_extractor(inducing_points.float()),
            base_kernel = base_kernel,
            mean_function = None,
            device = torch.device(DEVICE),
            learn_inducing_locations=True
            )

    compiled_model = DeepKernelSVGP(
        feature_extractor = feature_extractor,
        inferential_model = inferential_model,
        ).to(DEVICE)
    likelihood = GaussianLikelihood().to(DEVICE)

    natural_gradient_optimizer = optim.NGD(
        compiled_model.inferential_process.variational_parameters(),
        num_data = lstm_data['X_train'].shape[0],
        lr = natural_gradient_lr
        )

    optimizer = torch.optim.Adam([
        {'params': compiled_model.feature_extractor.parameters()},
        {'params': compiled_model.inferential_process.hyperparameters()},
        {'params': likelihood.parameters()},
    ], lr=starting_learning_rate)

    learning_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max_epochs_per_cycle,
            eta_min=0.0
        )

    train_data = torch.utils.data.TensorDataset(
        torch.from_numpy(lstm_data['X_train']).float(),
        torch.from_numpy(lstm_data['y_train']).float(),

    )
    val_data = torch.utils.data.TensorDataset(
        torch.from_numpy(lstm_data['X_val']).float(),
        torch.from_numpy(lstm_data['y_val']).float()
    )

    def validation_price_mae(scaled_mean):
        """Select the checkpoint by raw Close MAE, not scaled-return MAE."""
        predictions = create_df_from_predictions(
            scaled_mean.detach().cpu().numpy(),
            variance=torch.zeros(len(scaled_mean)),
            indexing=lstm_data['dates_val'],
            actual=lstm_data['y_val'],
        )
        if TARGET_COLUMN == 'Log_Returns':
            # ``forecast_prices`` unscales the return, then applies
            # Close[t + 1] = Close[t] * exp(log_return[t + 1]).
            prices = forecast_prices(
                predictions, lstm_data['X_val'], columns,
                preprocessor.scaler_used, 'Log_Returns',
            )
        else:
            # A Close target is only inverse-scaled; no compounding occurs.
            prices = forecast_prices(
                predictions, lstm_data['X_val'], columns,
                preprocessor.scaler_used, 'Close',
            )
        return float(mean_absolute_error(prices['actual'], prices['mean']))

    logging.info(f"Starting training with the following hyperparameters: \
                 lstm_shape_lag={lstm_shape_lag}, lstm_hidden_size={lstm_hidden_size}, batch_size={batch_size}, \
                 num_layers={num_layers}, dropout={dropout_sug}, natural_gradient_lr={natural_gradient_lr}, \
                 starting_learning_rate={starting_learning_rate}, max_epochs_per_cycle={max_epochs_per_cycle},\
                 inducing_points={inducing_points_n}")
    trained_model, likelihood, metrics, best_metrics = train_with_gp(
        compiled_model,
        train_data,
        val_data,
        batch_size=batch_size,
        epochs=10000,
        likelihood=likelihood,
        optimizer=optimizer,
        natural_gradient_optimizer=natural_gradient_optimizer,
        learning_scheduler=learning_scheduler,
        min_delta=1e-5,
        patience=50,
        monitor='val',
        validation_metric=validation_price_mae,
        save_metrics=False,
        device=torch.device(DEVICE)
    )
    logging.info(f"Best validation MAE: {best_metrics['mae_val']}")

    predictions_df_validation = lstm_prediction(
        trained_model,
        torch.from_numpy(lstm_data['X_val']).float(),
        likelihood,
        indexing=lstm_data['dates_val'],
    )
    # ``y_val`` is scaled.  The conversion helper first unscales it and, for
    # log returns, reconstructs the observed Close from the input baseline.
    predictions_df_validation['actual'] = lstm_data['y_val']
    if TARGET_COLUMN == 'Log_Returns':
        price_predictions = forecast_prices(
            predictions_df_validation, lstm_data['X_val'], columns,
            preprocessor.scaler_used, 'Log_Returns',
        )
    else:
        price_predictions = forecast_prices(
            predictions_df_validation, lstm_data['X_val'], columns,
            preprocessor.scaler_used, 'Close',
        )
    validation_mae = mean_absolute_error(price_predictions['actual'], price_predictions['mean'])
    logging.info('Best validation Close MAE from %s forecast: %.6f',
                 TARGET_COLUMN, validation_mae)
    return validation_mae

if __name__ == "__main__":
    args = parser.parse_args()
    if args.trials < 1:
        parser.error('--trials must be positive')
    study = optuna.load_study(
        study_name=study_name, storage=args.storage
    )
    with open('best_trial_params_1h.json', 'r') as f:
        best_params = json.load(f)
    study.enqueue_trial(best_params)
    study.optimize(objective, n_trials=args.trials)
