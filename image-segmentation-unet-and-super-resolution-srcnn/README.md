# Image Segmentation (U-Net) & Super-Resolution (SRCNN)

**Notebook:** [unet_segmentation_and_srcnn_super_resolution.ipynb](unet_segmentation_and_srcnn_super_resolution.ipynb)

## Overview

Explores two dense pixel-level prediction tasks on the Oxford-IIIT Pet dataset: **binary semantic segmentation** (progression from plain encoder-decoder CNN to U-Net, deeper U-Net, and simplified U-Net++ skip refinement) and **2× image super-resolution** (SRCNN kernel-size/learning-rate ablations and VDSR-style residual learning).

## Dataset

- **Oxford-IIIT Pet** (`torchvision.datasets.OxfordIIITPet`, `target_types='segmentation'`): 2,944 train / 736 val / 3,669 test images resized to `128×128`
- **Segmentation:** binary pet foreground mask (`mask == 1`), evaluated with **IoU**
- **Super-Resolution:** `2×` bicubic downscale/upscale (`64×64 → 128×128`), evaluated with **PSNR (dB)**

## Key Results

### Segmentation (30 epochs, `BCELoss`, `Adam lr=1e-3`)

| Model | Final Val IoU |
| --- | --- |
| Baseline `SimpleSegNet` | 0.2354 |
| `MiniUNet` (2 encoder/decoder blocks + skips) | 0.4691 |
| `RefinedUNet` (simplified U-Net++, conv-refined skips) | 0.5159 |
| `DeeperUNet` (3 encoder/decoder blocks + skips) | **0.6020** |

### Super-Resolution (30 epochs, `MSELoss`, `Adam`)

| Model | Final Val PSNR (dB) |
| --- | --- |
| SRCNN Model A (`9×9, 5×5, 5×5`, `lr=1e-3`) | 30.45 |
| SRCNN Model B (`5×5, 3×3, 3×3`, `lr=1e-3`) | 30.77 |
| SRCNN (`lr=1e-3`) | 31.06 |
| SRCNN (`lr=1e-4`) | 28.44 |
| **Residual SRCNN (`lr=1e-3`)** | **32.57** |

Includes qualitative side-by-side visualizations of segmentation masks and super-resolved reconstructions, plus written analyses of all ablation experiments.
