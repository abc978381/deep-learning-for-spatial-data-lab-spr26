# ResNet-18 Fine-Tuning, Grad-CAM & Targeted FGSM (Oxford-IIIT Pet)

**Notebook:** [resnet18_gradcam_fgsm_oxford_pets.ipynb](resnet18_gradcam_fgsm_oxford_pets.ipynb)

## Overview

Fine-tunes a pretrained **ResNet-18** with a custom `1×1` convolutional classifier head on the 37-breed Oxford-IIIT Pet dataset, interprets predictions using **Grad-CAM** (`torchcam`), and evaluates vulnerability via a **targeted FGSM adversarial attack** (`American Bulldog → Pug`).

## Dataset

- **Oxford-IIIT Pet** (`torchvision.datasets.OxfordIIITPet`): 37 pet breeds
- Train/Val split from `trainval` (80% / 20% = 2,944 / 736); official `test` split (3,669 images), resized to `224×224`

## Key Results (Original Colab Run)

- **Classification (30 epochs, SGD `lr=1e-3, momentum=0.9`):**
  - Test Accuracy: **0.8874**
  - Test Weighted F1: **0.8862**
  - Confusion matrix plotted across all 37 classes
- **Explainability:** Grad-CAM heatmaps extracted from `model.layer4[-1]` and overlaid on 5 random test samples
- **Adversarial Robustness (Targeted FGSM, `ε=0.01`, `American Bulldog → Pug`):**
  - Success Rate: **0.6067** (`54 / 89` correctly classified samples fooled)

## Post-Submission Fixes

- Fixed `generate_adversarial_samples` to stop applying `(0.5, 0.5)` denormalization/re-normalization to images that were only processed with `ToTensor()` (already scaled to `[0, 1]`). Saved attack results reflect the original Colab run.
