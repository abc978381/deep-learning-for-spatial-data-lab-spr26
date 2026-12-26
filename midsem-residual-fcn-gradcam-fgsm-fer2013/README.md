# Midsem (Section B): Residual FCN, Grad-CAM & FGSM (FER-2013)

**Notebook:** [residual_fcn_gradcam_fgsm_fer2013.ipynb](residual_fcn_gradcam_fgsm_fer2013.ipynb)

## Overview

Designs a lightweight, fully convolutional 2-layer **residual CNN** (no FC layers, input-dimension flexible) for facial expression recognition on **FER-2013**, visualizes saliency with **Grad-CAM**, and evaluates robustness with a targeted **FGSM** adversarial attack (`sad → happy`).

## Dataset

- **FER-2013** (`msambare/fer2013` via `kagglehub`): 7 emotion classes (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`)
- Split: 22,967 train / 5,742 validation / 7,178 test (`48×48`, converted to 1-channel grayscale during forward passes)

## Architecture

- **`CustomCNN`:** 2 residual conv blocks (`in → 32 → 64`, `1×1` shortcut projections, `BatchNorm2d`, `ReLU`) + `AdaptiveAvgPool2d(1×1)` + `1×1` `Conv2d` classifier (`21,639` trainable params)

## Key Results (10 epochs, `Adam lr=1e-3`)

- Test Accuracy: **0.3186** | Weighted Precision: **0.2600** | Weighted Recall: **0.3186**
- Targeted FGSM (`ε=0.01`, `sad → happy`): **0.1620** success rate (`46 / 284`)
