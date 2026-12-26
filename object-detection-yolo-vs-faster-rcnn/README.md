# Object Detection From Scratch: Custom YOLO vs. Faster R-CNN

**Notebook:** [yolo_vs_faster_rcnn_from_scratch.ipynb](yolo_vs_faster_rcnn_from_scratch.ipynb)

## Overview

Implements both a single-stage **grid-based YOLO** detector and a two-stage **Faster R-CNN** detector completely from scratch in PyTorch for license-plate detection, then compares them across precision, recall, mAP@0.5, inference speed (FPS/latency), and model size.

## Dataset

- **HelmetViolationsV2** (`pkdarabi/helmet` via `kagglehub`): pre-split into 963 train / 30 val / 11 test images, resized to `416×416`
- Remapped to binary detection: `0 = Plate` (985 train boxes), `1 = No Plate` (355 train boxes)
- Includes class distribution plot, bounding-box area histogram, annotated ground-truth samples, and custom augmentations (horizontal flip, brightness jitter, scaling, random crop)

## Architectures Implemented

- **Custom `SimpleYOLO`:** 4-block CNN backbone (`AdaptiveAvgPool2d(7×7)`) + FC head predicting a `7×7×(5 + C)` grid, BCE objectness loss + MSE box/class losses, IoU decoding & NMS
- **Custom `FasterRCNN`:** 4-block CNN backbone (`26×26` feature map), 9 anchors per cell (3 scales × 3 ratios), Region Proposal Network (RPN), IoU-based anchor labeling, `torchvision.ops.roi_pool` (`7×7`), classification + regression detection head, NMS

## Key Results (Test Set, Original Colab Run)

| Model | TP / FP / FN | Precision | Recall | mAP@0.5 |
| --- | --- | --- | --- | --- |
| Custom YOLO (10 epochs) | 2 / 8 / 13 | 0.2000 | 0.1333 | 0.2232 |
| Faster R-CNN (10 epochs) | 1 / 12 / 14 | 0.0769 | 0.0667 | 0.0833 |

Also includes Precision–Recall curves, IoU distribution histograms, and a FPS / latency / model-size comparison table.

## Post-Submission Fixes

- Updated `random_crop` to shift, rescale, and clip normalized bounding boxes into the crop window (keeping the uncropped image/boxes if a crop removes all boxes).
- Guarded `box_loss` in `yolo_loss` with `if obj_mask.any()` to prevent `NaN` on images with no ground-truth boxes.
- Saved metrics reflect the original Colab run.
