import logging
import torch
from gpytorch.likelihoods import MultitaskGaussianLikelihood
from gpytorch.kernels import MaternKernel, PeriodicKernel
from src.gpytorch_model import LatentSVGP, DeepKernelSVGP, MultiTaskLatentSVGP
from gpytorch.kernels import RBFKernel, PeriodicKernel
from src.binance_data_collector import BinanceDataCollector
from src.data_preprocessor import DataPreprocessor
from src.deep_kernel import LstmExtractorSameSizeLayers
from src.training_functions import train_with_gp
from src.help_functions.predictor import predict_with_trained_model, create_df_from_predictions
from src.training_functions import train_with_gp
from gpytorch.likelihoods import GaussianLikelihood, MultitaskGaussianLikelihood
from src.help_functions.predictor import (
    forecast_multitask_targets, multitask_target_prices,
    predict_with_trained_model,
)
from src.help_functions.multitask_metrics import multitask_price_mae, training_mean_close
import argparse
import json
from pathlib import Path

import joblib

with open("optuna_best_attributes.json") as f:
    optuna_best_attributes = json.load(f)

with open("validation/healthy_dates.json") as f:
    healthy_dates = json.load(f)

parser = argparse.ArgumentParser(description="Train a multitask model")
parser.add_argument('--symbols', nargs='+', help='List of symbols to train on')
parser.add_argument('--frequency', help='Frequency of the data, e.g., 1h, 1d')
parser.add_argument('--target_col', help='Target column for prediction')
parser.add_argument('--device', help='Device to use for training, e.g., cpu or cuda', default='cpu')
parser.add_argument('--input_study_features', help='Input study features for the model', nargs='+')



if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    args = parser.parse_args()
    if list(args.input_study_features or []) != [args.target_col]:
        # Only the target column is scaled below, so any other input feature would
        # fail later with "Missing feature columns". Scaling and the model's
        # input size for several features still need to be implemented here.
        raise NotImplementedError(
            'multi_task_trainer only supports target-only inputs: pass '
            f'--input_study_features {args.target_col} (got {args.input_study_features})'
        )
    data_collector = BinanceDataCollector()
    raw_data = data_collector.fetch_crypto_data(
        symbols=args.symbols,
        interval = args.frequency,
        start_date=healthy_dates['train']['start'],
        end_date=healthy_dates['test']['end']
    )
    preprocessor = DataPreprocessor()
    processed_data = preprocessor.prepare_features(raw_data, 
                                                   target_col = args.target_col, 
                                                   drop_bad_values = False)
    TARGET_COLUMN = args.target_col
    DEVICE = args.device 
    INPUT_STUDY_FEATURES = args.input_study_features

    close_history = processed_data.set_index(['Date', 'Symbol'])[[TARGET_COLUMN]]

    scaled_features = preprocessor.scale_for_date_splits(
        processed_data.set_index(['Date', 'Symbol']),
        features = [TARGET_COLUMN],
        train_dates = healthy_dates['train']
    )

    scaled_target = preprocessor.scale_for_date_splits(
        processed_data.set_index(['Date', 'Symbol']),
        features = [TARGET_COLUMN],
        train_dates = healthy_dates['train']
    )

    scaled_features[TARGET_COLUMN] = scaled_target[TARGET_COLUMN]

    artifact_dir = Path('checkpoints')
    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor.scaler_used, artifact_dir / 'scaler.joblib')
    with (artifact_dir / 'preprocessing_metadata.json').open('w') as file:
        json.dump(
            {
                'input_features': INPUT_STUDY_FEATURES,
                'target_column': TARGET_COLUMN,
                'symbols': list(args.symbols),
                'frequency': args.frequency,
                'sequence_length': optuna_best_attributes['lstm_shape_lag'],
                'prediction_horizon': 1,
                'date_splits': healthy_dates,
            },
            file,
            indent=2,
        )

    lstm_data = preprocessor.prepare_lstm_data(
        scaled_features.reset_index(),
        symbols = args.symbols,
        sequence_length = optuna_best_attributes['lstm_shape_lag'],
        target_col = TARGET_COLUMN,
        prediction_horizon = 1,
        date_splits = {
            'train': healthy_dates['train'],
            'validation': healthy_dates['validation'],
            'test': healthy_dates['test']
            },
        input_study_features = list(INPUT_STUDY_FEATURES),
        expected_interval=args.frequency,
        drop_unavailable_features=False,
        
    )

    inducing_points = torch.randn(optuna_best_attributes['inducing_points'],
                                  lstm_data['X_train'].shape[1],
                                  lstm_data['X_train'].shape[2], device = DEVICE)

    feature_extractor = LstmExtractorSameSizeLayers(
        input_size = lstm_data['X_train'].shape[2],
        output_size = 1,
        num_layers = optuna_best_attributes['num_layers'],
        hidden_size = optuna_best_attributes['lstm_hidden_size'],
        dropout = optuna_best_attributes['dropout']
    )

    base_kernel = RBFKernel(batch_shape = torch.Size([optuna_best_attributes['latent_dimensions']]))\
                  + PeriodicKernel(batch_shape = torch.Size([optuna_best_attributes['latent_dimensions']]))

    inferential_process = MultiTaskLatentSVGP(
        inducing_points = feature_extractor(inducing_points),
        base_kernel = base_kernel,
        num_latents = optuna_best_attributes['latent_dimensions'],
        device = torch.device(DEVICE),
        num_tasks = len(args.symbols),
        use_natural_gradient=False
    )

    compiled_model = DeepKernelSVGP(
        feature_extractor = feature_extractor,
        inferential_model = inferential_process
    ).to(DEVICE)

    likelihood = MultitaskGaussianLikelihood(num_tasks=len(args.symbols)).to(DEVICE)

    optimizer = torch.optim.Adam([
        {'params': compiled_model.parameters()},
        {'params': likelihood.parameters()}
    ], lr=optuna_best_attributes['starting_learning_rate'])

    train_data = torch.utils.data.TensorDataset(
        torch.from_numpy(lstm_data['X_train']).float(),
        torch.from_numpy(lstm_data['y_train']).float()
    )

    val_data = torch.utils.data.TensorDataset(
        torch.from_numpy(lstm_data['X_val']).float(),
        torch.from_numpy(lstm_data['y_val']).float()
    )

    trained_model, likelihood, metrics, best_metrics = train_with_gp(
        compiled_model,
        train_data,
        val_data,
        batch_size = optuna_best_attributes['batch_size'],
        epochs = 10000,
        likelihood = likelihood,
        optimizer = optimizer,
        natural_gradient_optimizer = None,
        learning_scheduler = None,
        min_delta = 1e-5,
        patience = 50,
        validation_metric = None,
        save_metrics = False,
        device = torch.device(DEVICE),
        checkpoint_path = 'checkpoints/best_model.pt'
    )


    #feature_extractor = LstmExtractorSameSizeLayers(
    #    input_size = 
    #    output_size = len(args.symbols)
    #)


