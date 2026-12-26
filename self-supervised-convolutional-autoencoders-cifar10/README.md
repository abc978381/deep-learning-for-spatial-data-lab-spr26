# Self-Supervised Learning with Convolutional Autoencoders (CIFAR-10)

**Notebook:** [ssl_convolutional_autoencoders_cifar10.ipynb](ssl_convolutional_autoencoders_cifar10.ipynb)

## Overview

Builds a self-supervised denoising autoencoder pipeline on **CIFAR-10** to compare two upsampling strategies (`ConvTranspose2d` vs. nearest-neighbor `Upsample + Conv2d`) under two corruption schemes (Gaussian noise and random pixel masking), then extracts bottleneck representations for downstream tasks.

## Dataset

- **CIFAR-10** (`torchvision.datasets.CIFAR10`): 42,500 train / 7,500 val / 10,000 test (`32×32×3` RGB), normalized to `[-1, 1]`
- Corruptions:
  - **Gaussian noise:** `σ = 0.3`, clamped to `[-1, 1]`
  - **Random masking:** `20%` of elements zeroed per image

## Architectures Compared

- **`ConvAE`:** 2 strided conv encoder layers + 2 `ConvTranspose2d` decoder layers (`10,147` params)
- **`ConvAE_Upsample`:** identical encoder + 2 `Upsample(scale_factor=2, mode='nearest') + Conv2d` decoder layers (`10,147` params)
- Extracted latent feature vector shape: `(42500, 2048)` on the training split

## Key Results (Test MSE, 50 Epochs)

| Architecture | Gaussian Noise | Random Masking |
| --- | --- | --- |
| `ConvAE` (`ConvTranspose2d`) | **0.1438** | **0.1180** |
| `ConvAE_Upsample` (`Upsample + Conv2d`) | 0.1455 | 0.1250 |
