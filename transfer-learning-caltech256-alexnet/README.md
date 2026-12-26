# Transfer Learning on Caltech-256 with AlexNet

**Notebook:** [transfer_learning_caltech256_alexnet.ipynb](transfer_learning_caltech256_alexnet.ipynb)

## Overview

Compares training a CNN from scratch against two transfer learning strategies using pretrained **AlexNet** (`IMAGENET1K_V1`) on the 257-category Caltech-256 dataset: full backbone freezing and partial fine-tuning with differential learning rates.

## Dataset

- **Caltech-256** (`jessicali9530/caltech256` via `kagglehub`): 257 classes (256 object categories + clutter)
- Split: 70% train / 15% validation / 15% test, resized to `224×224` and normalized with ImageNet mean/std
- Train augmentations: random horizontal flip, random rotation (15°), color jitter

## Models Compared

1. **Baseline `CNNModel` (from scratch):** 3 conv-BN-ReLU-MaxPool blocks + AdaptiveAvgPool(4×4) + MLP head (`lr=1e-4`, 15 epochs)
2. **AlexNet (frozen backbone):** All `features` frozen, custom 3-layer classifier head (`lr=1e-4`, 15 epochs)
3. **AlexNet (partially fine-tuned):** Last 3 conv blocks unfrozen, differential Adam learning rates (`1e-4` head, `1e-5` unfrozen backbone, 15 epochs)

## Key Results (Test Set, Original Colab Run)

| Model | Accuracy | Weighted F1 |
| --- | --- | --- |
| CNN from Scratch | 0.3190 | 0.2785 |
| AlexNet (Frozen Backbone) | 0.5449 | 0.5114 |
| AlexNet (Partially Fine-Tuned) | **0.5727** | **0.5427** |

## Post-Submission Fixes

- Separated `ImageFolder` instances for train, val, and test `Subset`s so assigning `val_test_transform` no longer overwrites `train_ds`'s data augmentations.
- Compressed the 257-class sample grid output from a 62.8 MB PNG (`1250×51354`) to a 1.84 MB JPEG (`600×24650`) so the notebook drops from 63.3 MB to ~3 MB and renders reliably on GitHub.
- Saved training/evaluation metrics reflect the original Colab run.
