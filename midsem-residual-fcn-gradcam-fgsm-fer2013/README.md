# Midsem (Section B): Residual FCN, Grad-CAM & FGSM (FER-2013)

**Notebook:** [residual_fcn_gradcam_fgsm_fer2013.ipynb](residual_fcn_gradcam_fgsm_fer2013.ipynb)

## Overview

Designs a lightweight, fully convolutional 2-layer **residual CNN** (no FC layers, input-dimension flexible) for facial expression recognition on **FER-2013**, visualizes saliency with **Grad-CAM**, and evaluates robustness with a targeted **FGSM** adversarial attack (`sad → happy`).

## Dataset

- **FER-2013** (`msambare/fer2013` via `kagglehub`): 7 emotion classes (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`)
- Split: 22,967 train / 5,742 validation / 7,178 test (`48×48`, converted to 1-channel grayscale during forward passes)

## Architecture

- **`CustomCNN`:** 2 residual conv blocks (`in → 32 → 64`, `1×1` shortcut projections, `BatchNorm2d`, `ReLU`) + `AdaptiveAvgPool2d(1×1)` + `1×1` `Conv2d` classifier (`21,639` trainable params)

## Key Results (Original Colab Run, 10 epochs, `Adam lr=1e-3`)

- Test Accuracy: **0.3186** | Weighted Precision: **0.2600** | Weighted Recall: **0.3186**
- Targeted FGSM (`ε=0.01`, `sad → happy`): **0.1620** success rate (`46 / 284`)

## Post-Submission Fixes

- Removed `nn.Softmax(dim=1)` from `CustomCNN.forward` so raw logits are passed directly to `nn.CrossEntropyLoss()` (avoiding double-softmax, which suppressed gradients and capped accuracy in the original run).
- Fixed the Grad-CAM target layer from non-existent `model.layer4[-1]` to `'conv2'`.
- Removed redundant `* 255` scaling before `Image.fromarray` on an already `uint8` array in the Grad-CAM overlay loop.
- Saved outputs reflect the original Colab run.
