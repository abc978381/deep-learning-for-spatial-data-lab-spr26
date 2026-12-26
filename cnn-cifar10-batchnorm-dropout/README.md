# CNN Classification on CIFAR-10 with BatchNorm & Dropout

**Notebook:** [cnn_cifar10_batchnorm_dropout.ipynb](cnn_cifar10_batchnorm_dropout.ipynb)

## Overview

Builds and compares three Convolutional Neural Network variants for 10-class image classification on CIFAR-10, examining the effects of Batch Normalization and Dropout on convergence speed, generalization, and class confusion.

## Dataset

- **CIFAR-10** (`torchvision.datasets.CIFAR10`): 50,000 train (`80/20` train/val split), 10,000 test (`32×32×3` RGB)
- Normalized with mean `(0.5, 0.5, 0.5)` and std `(0.5, 0.5, 0.5)`

## Architectures Compared

- **Baseline (`CNN`):** 3 conv blocks (`16 → 32 → 64`, ReLU, MaxPool) + FC(128) + FC(10)
- **Variant 1 (`CNN2`):** Baseline + `BatchNorm2d` after ReLU in all 3 conv blocks
- **Variant 2 (`CNN3`):** Baseline + `Dropout(0.6)` after the FC(128) hidden layer

Trained with `CrossEntropyLoss`, `Adam (lr=1e-3)`, batch size `64`, up to `10` epochs with early stopping (`patience=3`).

## Key Results (Test Set)

| Model | Epochs Run | Accuracy | Weighted Precision | Weighted Recall | Weighted F1 |
| --- | --- | --- | --- | --- | --- |
| Baseline (`CNN`) | 8 (early stopped) | 0.6980 | 0.7008 | 0.6980 | 0.6976 |
| Variant 1 (`CNN2`, +BatchNorm) | 7 (early stopped) | **0.7142** | **0.7175** | **0.7142** | **0.7146** |
| Variant 2 (`CNN3`, +Dropout 0.6) | 10 | 0.7014 | 0.7075 | 0.7014 | 0.7020 |

Confusion matrix analysis highlights **cat** and **dog** as the most frequently confused classes.

## Post-Submission Fixes

- Fixed `print(model)` to `print(model2)` and `print(model3)` in the Variant 1 and Variant 2 inspection cells (cleared those stale print outputs).
- Passed `dropout_prob` into `nn.Dropout(dropout_prob)` in `CNN3.__init__` instead of hardcoding `0.6`.
