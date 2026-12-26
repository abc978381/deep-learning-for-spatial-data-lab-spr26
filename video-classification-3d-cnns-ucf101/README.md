# 3D CNNs for Video Classification (UCF101 Subset)

**Notebook:** [3d_cnn_video_classification_ucf101.ipynb](3d_cnn_video_classification_ucf101.ipynb)

## Overview

Investigates spatiotemporal video modeling on a 10-class UCF101 subset: reproducing C3D's data-scarcity challenges from scratch, measuring temporal sensitivity vs. a 2D frame-averaged CNN, implementing factorized **R(2+1)D** from scratch, and evaluating pretrained **R3D-18** (`KINETICS400_V1`) zero-shot under temporal corruptions and with frozen-backbone fine-tuning.

## Dataset

- **UCF101 Subset** (`aisuko/ucf101-subset` via Hugging Face Hub): 10 action classes, 300 train clips / 75 test clips
- Uniformly sampled `16` frames per clip at `112×112`, normalized with ImageNet mean/std → shape `(3, 16, 112, 112)`

## Key Results

### Scratch Models (15 epochs, `AdamW lr=1e-4`)

| Model | Params | Final Test Accuracy |
| --- | --- | --- |
| C3D (`lr=1e-3` / `1e-4` / `1e-5` sweep) | 13.63M | 8.00% / 45.33% / 37.33% |
| C3D (comparison run) | 13.63M | 53.33% |
| **R(2+1)D** (64.9% fewer params) | **4.78M** | **64.00%** |

### Temporal Sensitivity (Feature Cosine Similarity vs. Clean)

| Corruption | 2D CNN | C3D |
| --- | --- | --- |
| Half Shuffle | 1.0000 | 0.9950 |
| Reversed | 1.0000 | 0.9975 |
| Static (repeated middle frame) | 0.9987 | 0.8126 |

### Pretrained R3D-18 (Zero-Shot Temporal Corruptions & Frozen-Backbone Fine-Tuning)

- Zero-shot: Clean `30.7%` | Reverse `34.7%` (`+4.0%`) | Shuffle `32.0%` (`+1.3%`) | Speed2x `28.0%` (`-2.7%`) | Static `25.3%` (`-5.3%`)
- Frozen-backbone fine-tuning (5 epochs, `5,130 / 33.17M` trainable params): **98.67%** test accuracy (vs. `41.33%` for 15-epoch C3D baseline)

## Post-Submission Fixes

- Corrected the final bar-chart print label for C3D from `20 epochs` to `15 epochs` (matching `EPOCHS_1A = 15`).
- Updated the R3D-18 temporal corruption discussion cell so it accurately matches the printed table (`reverse` highest at 34.7%, `shuffle` 32.0%, `speed2x` smallest drop at -2.7%, `static` largest drop at -5.3%).
