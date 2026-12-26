# ANN Regression on the UCI Wine Dataset

**Notebook:** [ann_regression_wine.ipynb](ann_regression_wine.ipynb)

## Overview

Explores training fully connected Artificial Neural Networks (ANNs) in PyTorch for continuous regression, comparing network depth, activation functions, and batch sizes.

## Dataset

- Loaded via `ucimlrepo.fetch_ucirepo(id=109)` — **UCI Wine dataset** (178 samples, 13 features, target values 1–3; note: the prompt header references Wine Quality while linking to dataset `id=109`).
- Split: 70% train / 15% validation / 15% test with `StandardScaler` fit strictly on the training set.

## Architectures Compared

- **ANN1:** `13 → 64 (ReLU) → 32 (ReLU) → 1`
- **ANN2:** `13 → 64 (Tanh) → 32 (Tanh) → 1`
- **ANN3:** `13 → 128 (ReLU) → 64 (ReLU) → 32 (ReLU) → 1`
- **ANN4:** `13 → 512 (ReLU) → 256 (LeakyReLU) → 128 (Tanh) → 64 (Sigmoid) → 1`

Trained with `MSELoss`, `Adam (lr=1e-3)` for 50 epochs across batch sizes `16`, `32`, and `64`.

## Key Results (Test Set)

| Model | Batch 16 (MSE / MAE) | Batch 32 (MSE / MAE) | Batch 64 (MSE / MAE) |
| --- | --- | --- | --- |
| ANN1 | 0.0585 / 0.1630 | 0.0733 / 0.1901 | 0.0671 / 0.1846 |
| ANN2 | 0.0403 / 0.1536 | 0.0448 / 0.1641 | 0.0595 / 0.1999 |
| ANN3 | 0.0475 / 0.1497 | 0.0430 / 0.1431 | 0.0738 / 0.2067 |
| ANN4 | 0.0098 / 0.0490 | **0.0079 / 0.0433** | 0.0271 / 0.1335 |

## Post-Submission Fixes

- Replaced `torch.tensor(y_train, ...)` / `torch.tensor(y_test, ...)` with `.detach().clone().float()` to eliminate PyTorch copy-construct warnings.
- Corrected the conceptual explanation for why `ReLU` (`[0, ∞)`) and `Softmax` (`(0, 1)`, summing to 1) should not be used for unbounded regression outputs.
