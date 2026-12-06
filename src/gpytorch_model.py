"""
GPyTorch Multi-Task Sparse Variational Gaussian Process for Cryptocurrency Volatility

This module implements a Multi-Task SVGP that can work alongside or instead of
the LSTM model for volatility prediction with uncertainty quantification.

author: @fjaraavila
"""

import logging
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import gpytorch
from gpytorch import kernels
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from gpytorch.kernels import Kernel, ScaleKernel
from gpytorch.models import ApproximateGP
from gpytorch.means import ConstantMean
from gpytorch.variational import (
    CholeskyVariationalDistribution,
    MultitaskVariationalStrategy,
    LMCVariationalStrategy,
    VariationalStrategy,
    NaturalVariationalDistribution,
)
from src.mean_functions import LSTMMean_function

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

class LatentSVGP(ApproximateGP):
    def __init__(
        self,
        inducing_points: torch.Tensor,
        base_kernel: Kernel,
        device: torch.device = torch.device("cpu"),
        mean_function: gpytorch.means.Mean = None,
        learn_inducing_locations: bool = True,
        use_mean_function_features: bool = False,
        use_natural_gradient: bool = True,
    ):
        """
        This is the inferential system that uses the features extracted from the lstm.
        In this specific case this is considered the hidden states

        Args:
            inducing_points (torch.Tensor): Embeddings that are considered hidden states
            base_kernel (Kernel): Usage Kernel. Preferred RBF or Matern52
            device (torch.device, optional): _description_. Defaults to torch.device('cpu').
            learn_inducing_locations (bool, optional): Whether inducing points are learnable parameters.
            if not True, provide good inducing points.
            use_natural_gradient (bool, optional): Whether to use natural gradient descent.
        """
        if use_natural_gradient:
            variational_distribution = NaturalVariationalDistribution(
                inducing_points.size(0)
            )
        else:
            variational_distribution = CholeskyVariationalDistribution(
                inducing_points.size(0)
            )

        variational_strategy = VariationalStrategy(
            self,
            inducing_points,
            variational_distribution,
            learn_inducing_locations=learn_inducing_locations,
        )
        super().__init__(variational_strategy)

        self.mean_module = mean_function if mean_function is not None else ConstantMean()
        logging.info(f"Mean function used in SVGP: {self.mean_module.__class__.__name__}")
        self.mean_pretrained = mean_function is not None
        self.use_mean_function_features = use_mean_function_features

        self.covar_module = ScaleKernel(base_kernel)
        self.to(device)

    def forward(self, z, x_seq=None):
        if x_seq is not None:
            test_mean = self.mean_module(x_seq)
            if z.size(-2) == x_seq.size(0):
                mean_z = test_mean
            else:
                num_inducing = z.size(-2) - x_seq.size(0)
                inducing_mean = torch.zeros(
                    num_inducing,
                    device=test_mean.device,
                    dtype=test_mean.dtype,
                )
                mean_z = torch.cat([inducing_mean, test_mean], dim=0)
        else: 
            mean_z = self.mean_module(z)
        ###This is a trick to work with LSTM meanwhile
        if self.use_mean_function_features:
            z = self.mean_module.provide_embedding(z)
        covar_z = self.covar_module(z)
        return gpytorch.distributions.MultivariateNormal(mean_z, covar_z)

class MultiTaskLatentSVGP(ApproximateGP):
    def __init__(
        self,
        inducing_points: torch.Tensor,
        num_tasks: int,
        use_natural_gradient: bool = True,
        mean_function: gpytorch.means.Mean = None,
        num_latents: int = 1,
        learn_inducing_locations: bool = True,
        base_kernel: kernels.Kernel = None,
        device: torch.device = torch.device('cpu'),
    ):
        self.mean_pretrained = mean_function is not None
        if use_natural_gradient:
            variational_distribution = NaturalVariationalDistribution(
                inducing_points.size(-2), batch_shape=torch.Size([num_latents])
            )
        else:
            variational_distribution = CholeskyVariationalDistribution(
                inducing_points.size(-2), batch_shape=torch.Size([num_latents])
            )
        variational_strategy = VariationalStrategy(
            self,
            inducing_points,
            variational_distribution,
            learn_inducing_locations=learn_inducing_locations,
        )
        multitask_variational_strategy = LMCVariationalStrategy(
            variational_strategy, num_tasks=num_tasks, num_latents=num_latents
        )
        super().__init__(multitask_variational_strategy)
        self.mean_module = mean_function if mean_function is not None else ConstantMean(batch_shape = torch.Size([num_latents]))
        self.covar_module = ScaleKernel(base_kernel, batch_shape = torch.Size([num_latents]))
        self.to(device)

    def forward(self, z, x_seq=None):
        if x_seq is not None:
            test_mean = self.mean_module(x_seq)
            if z.size(-2) == x_seq.size(0):
                mean_z = test_mean
            else:
                num_inducing = z.size(-2) - x_seq.size(0)
                inducing_mean = torch.zeros(
                    num_inducing,
                    device=test_mean.device,
                    dtype=test_mean.dtype,
                )
                mean_z = torch.cat([inducing_mean, test_mean], dim=0)
        else: 
            mean_z = self.mean_module(z)
        if hasattr(self.mean_module, "provide_embedding"):
            z = self.mean_module.provide_embedding(z)
        covar_z = self.covar_module(z)
        return gpytorch.distributions.MultivariateNormal(mean_z, covar_z)

class DeepKernelSVGP(gpytorch.Module):
    def __init__(self, feature_extractor: nn.Module, inferential_model: LatentSVGP):
        super(DeepKernelSVGP, self).__init__()
        self.feature_extractor = feature_extractor
        self.inferential_process = inferential_model

    def forward(self, x_seq) -> gpytorch.distributions.MultivariateNormal:
        output = self.feature_extractor(x_seq)
        #print(f"Features extracted by LSTM: {output.shape}")
        if self.inferential_process.mean_pretrained:
            output = self.inferential_process(output, x_seq=x_seq)
        else:
            output = self.inferential_process(output)
        #print(f"Output from SVGP: {output.mean.shape}, {output.covariance_matrix.shape}")
        return output

