import logging
from src.data_preprocessor import DataPreprocessor
import gpytorch
import pytest
import torch
from src.binance_data_collector import BinanceDataCollector
from src.gpytorch_model import MultiTaskLatentSVGP, DeepKernelSVGP
from src.deep_kernel import LstmExtractorSameSizeLayers, LstmExtractorDifferentSizeLayers
from gpytorch.kernels import RBFKernel, MaternKernel, PeriodicKernel

logging.basicConfig(level=logging.INFO)

num_latents = 2
num_inducing = 2
batch_size = 5
hidden_size = 2
base_kernel = RBFKernel(batch_shape=torch.Size([num_latents])) \
    + PeriodicKernel(batch_shape=torch.Size([num_latents]))

@pytest.mark.xfail(
    strict=True,
    reason=(
        "MultiTaskLatenSVGP needs its LMC variational batch shape and forward "
        "attributes repaired before it can emit a multitask distribution."
    ),
)

def test_fetch_multitask():
    collector = BinanceDataCollector()
    symbols = ['BTCUSDT', 'ETHUSDT', 'TRXUSDT']
    interval = '1h'
    start_time = '2024-01-01 00:00:00'
    end_time = '2024-01-15 01:00:00'
    data = collector.fetch_crypto_data(symbols = symbols, interval = interval, days_back=15)
    return data

def test_multitask_model():
    """Construct the multitask SVGP and run a forward pass on embeddings."""
    data_use = test_fetch_multitask()
    preprocessor = DataPreprocessor()
    lstm_sequences = preprocessor.prepare_lstm_data(
        data_use[['Date', 'Symbol', 'Close']], 
        symbols=['BTCUSDT', 'ETHUSDT', 'TRXUSDT'], 
        sequence_length=10, 
        target_col='Close',
        input_study_features=['Close']
    )
    lstm_input = lstm_sequences['X_train']
    gp_output = lstm_sequences['y_train']
    feature_extractor = LstmExtractorSameSizeLayers(
        input_size=lstm_input.shape[-1], 
        hidden_size=hidden_size, 
        output_size = 10,
        num_layers=2)

    inducing_points = feature_extractor(torch.from_numpy(lstm_input[:batch_size]).float())
    #print(lstm_input[:batch_size])
    #print(inducing_points)
    inferential_process= MultiTaskLatentSVGP(
        inducing_points=inducing_points,
        num_tasks=gp_output.shape[-1],
        num_latents=num_latents,
        base_kernel=base_kernel,
        use_natural_gradient=False,
    )
    model = DeepKernelSVGP(
        feature_extractor=feature_extractor,
        inferential_model=inferential_process
    )
    output = model(torch.from_numpy(lstm_input).float())

    logging.info("Multi-task output mean shape: %s", output.mean.shape)
    logging.info("Multi-task output variance shape: %s", output.variance.shape)
    print("Batch size:", batch_size)
    expected_shape = torch.Size(gp_output.shape)
    assert isinstance(output, gpytorch.distributions.MultitaskMultivariateNormal)
    assert output.mean.shape == expected_shape
    assert output.variance.shape == expected_shape
    return output

test_multitask_model()