# Endsem (Section A): VAE-GAN with Jigsaw SSL for Anomaly Detection (EuroSAT)

**Notebook:** [vaegan_jigsaw_anomaly_detection_eurosat.ipynb](vaegan_jigsaw_anomaly_detection_eurosat.ipynb)

## Overview

Builds a **VAE-GAN** augmented with dual **2×2 Jigsaw puzzle self-supervised pretext heads** (on both the encoder and discriminator) for one-class satellite-image anomaly detection on **EuroSAT** (treating `Forest` as normal and all other 9 land-cover classes as anomalies).

## Dataset

- **EuroSAT** (`torchvision.datasets.EuroSAT`, `64×64×3` RGB, normalized to `[-1, 1]`)
- Normal (`Forest`): 3,000 samples (2,400 train / 600 val)
- Anomalous (other 9 classes): 24,000 samples (200 normal + 200 anomalous sampled for anomaly scoring evaluation)
- Pretext task: 4 quadrants (`32×32`) randomly permuted across all `4! = 24` permutations

## Key Results (Original Colab Run)

### Ablation Study

| Variant | Val Recon Loss | Jigsaw Val Acc |
| --- | --- | --- |
| Full VAE-GAN + SSL (25 epochs) | **0.0583** | 0.0333 |
| Variant A: No SSL (`λ_2 = 0`, 5 epochs) | 0.0907 | 0.0350 |
| Variant B: SSL Only (5 epochs) | N/A | 0.0267 |

### Anomaly Detection Evaluation (200 Normal vs. 200 Anomalous)

- **Standard Score `Score(x)` (L1 recon + discriminator feature L2):** ROC-AUC = **0.9222**
- **SSL-Augmented Score `Score_SSL(x)`:** ROC-AUC = **0.9217**
- Includes score distribution box plots, ROC curve, threshold analysis at ≥90% recall, and top-5 anomaly reconstruction visualizations

## Post-Submission Fixes

- Removed `nn.Sigmoid()` from `Discriminator.discriminator_output` to pass raw logits to `nn.BCEWithLogitsLoss()` (avoiding double-sigmoid).
- Added `stitch_patches` and fed stitched `shuffled_patches` (instead of unshuffled `original_image`) to the encoder and discriminator Jigsaw SSL heads during training and validation (fixing why Jigsaw accuracy remained near random chance `1/24 ≈ 4.17%`).
- Fixed `find_threshold_for_recall` to sort candidate thresholds **descending** so it returns the highest threshold meeting ≥90% recall rather than the minimum score.
- Fixed top-5 anomaly visualization labels (the binary anomaly label `0/1` was previously indexed into `dataset.classes`).
- Saved metrics/plots reflect the original Colab run prior to these fixes.
