# Unpaired Image-to-Image Translation with CycleGAN

**Notebook:** [cyclegan_summer2winter_translation.ipynb](cyclegan_summer2winter_translation.ipynb)

## Overview

Implements **CycleGAN** in PyTorch for unpaired **Summer ↔ Winter** landscape translation on the Yosemite dataset, combining adversarial LSGAN loss, cycle-consistency L1 loss, and identity mapping loss with linear learning-rate decay.

## Dataset

- **Summer2Winter Yosemite** (`efrosgans.eecs.berkeley.edu`): 1,231 train pairs (max of domains A/B) / 309 test pairs
- Images resized to `128×128` and normalized to `[-1, 1]`

## Architecture & Training

- **Generators (`G_AB`, `G_BA`):** ResNet-based encoder-decoder with reflection padding, `InstanceNorm2d`, 2 downsampling layers, `4` residual blocks, 2 `ConvTranspose2d` upsampling layers, and `Tanh` output
- **Discriminators (`D_A`, `D_B`):** PatchGAN discriminators with `InstanceNorm2d` and `LeakyReLU(0.2)`
- **Objectives:** LSGAN (`MSELoss`), Cycle Consistency (`λ_cycle = 10.0`, L1), Identity Loss (`λ_identity = 5.0`, L1)
- **Optimization:** `Adam (lr=2e-4, betas=(0.5, 0.999))`, `50` epochs with linear LR decay starting at epoch `25`, batch size `2`

## Key Results (Test Set)

- Final Epoch 50 Losses — `G: 2.4120 | D_A: 0.1933 | D_B: 0.1842`
- **Mean Cycle Consistency L1 Error (20 test batches):** Domain A: **0.0922** | Domain B: **0.0977**
- Includes side-by-side `Real | Translated | Reconstructed` visual grids, loss curves, and discussion of strengths and failure modes

## Post-Submission Fixes

- Reduced DataLoader `num_workers` from `4` to `2` to match Colab's recommended worker count and remove runtime warnings.
