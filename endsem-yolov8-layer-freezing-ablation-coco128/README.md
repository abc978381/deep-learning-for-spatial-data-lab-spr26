# Endsem (Section B): YOLOv8n Layer Freezing Ablation (COCO128)

**Notebook:** [yolov8_layer_freezing_coco128.ipynb](yolov8_layer_freezing_coco128.ipynb)

## Overview

Fine-tunes a pretrained Ultralytics **YOLOv8n** (`yolov8n.pt`) object detector on **COCO128** under three backbone-freezing strategies to analyze the trade-off between accuracy, training time, loss convergence, and overfitting/underfitting.

## Dataset

- **COCO128** (`coco128.yaml`): compact 128-image subset across 80 object categories (class `person` most frequent with 61 images), using normalized YOLO `.txt` bounding-box annotations

## Key Results (5 Epochs, Tesla T4)

| Configuration | mAP@0.5 | mAP@0.5:0.95 | Training Time (s) |
| --- | --- | --- | --- |
| Model A (`freeze=10`, frozen backbone) | 0.6246 | 0.4582 | 18.26 |
| Model B (`freeze=5`, partial freeze) | 0.6444 | **0.4880** | **17.39** |
| Model C (`freeze=0`, full fine-tuning) | **0.6566** | 0.4851 | 18.26 |

Includes combined train/val loss convergence curves, prediction visualizations for all three models, and written analysis of freezing effects and failure cases (misclassification, poor localization, missed detections).

## Post-Submission Fixes

- Clarified the COCO128 annotation format description (Ultralytics consumes normalized per-image `.txt` YOLO labels via `coco128.yaml`, derived from COCO JSON annotations).
- Fixed minor typos in the comparative analysis markdown cell.
