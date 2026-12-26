# Custom RMSProp, Losses & Regularization (California Housing)

**Notebook:** [custom_rmsprop_california_housing.ipynb](custom_rmsprop_california_housing.ipynb)

## Overview

Implements core regression training components from scratch in PyTorch — including a custom `RMSProp` optimizer, loss functions, evaluation metrics, and L1/L2 regularization — and benchmarks them against `torch.optim.RMSprop` on the California Housing dataset.

## Dataset

- **California Housing** (`sklearn.datasets.fetch_california_housing`): 20,640 samples, 8 features
- Split: 70% train (14,448) / 15% validation (3,096) / 15% test (3,096), standardized with `StandardScaler` fit on the training split

## What Is Implemented

- `HousingNet`: `8 → 64 (ReLU) → 32 (ReLU) → 1`
- Custom `RMSPropOptimizer` subclassing `torch.optim.Optimizer`
- From-scratch functions: `mse_loss`, `mae_loss`, `rmse_loss`, `r2_score`, `l1_regularization_loss`, `l2_regularization_loss`
- Training loop with `ReduceLROnPlateau` (`factor=0.1`, `patience=3`) and early stopping (`patience=10`)
- Conceptual discussion of R² vs. Adjusted R²

## Key Results

| Model | Optimizer & Objective | Val MSE | Test MSE | Test RMSE | Test MAE | Test R² |
| --- | --- | --- | --- | --- | --- | --- |
| Model 1 | Custom RMSProp (MSE + L2=0.01) | 0.3961 | 0.3580 | 0.5984 | 0.4293 | 0.7292 |
| Model 2 | Custom RMSProp (RMSE + L1=0.01) | 0.4486 | 0.4107 | 0.6408 | 0.4620 | 0.6894 |
| Model 3 | Custom RMSProp (MSE + L1=0.01 + L2=0.01) | 0.4585 | 0.4269 | 0.6533 | 0.4657 | 0.6772 |
| Model 4 | PyTorch `optim.RMSprop` (MSE + L2=0.01) | **0.3910** | **0.3550** | **0.5959** | **0.4268** | **0.7315** |

## Post-Submission Fixes

- Corrected a stale comment in the dataset-loading cell (digits → California Housing).
- Updated `RMSPropOptimizer` to store running squared gradients in PyTorch's standard `self.state[p]` dictionary instead of keying by `id(p)`, and aligned `zero_grad(set_to_none=False)` with `Optimizer.zero_grad`.
