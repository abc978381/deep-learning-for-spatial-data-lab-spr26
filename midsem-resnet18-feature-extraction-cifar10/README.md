# Midsem (Section A): ResNet-18 Pretrained Feature Extraction (CIFAR-10)

**Notebook:** [resnet18_feature_extraction_cifar10.ipynb](resnet18_feature_extraction_cifar10.ipynb)

## Overview

Compares two equivalent transfer learning workflows using a frozen ImageNet-pretrained **ResNet-18** on CIFAR-10: training a `1×1` convolutional classification head end-to-end (with frozen backbone) vs. pre-extracting `512`-D pooled embeddings and training a linear probe (`nn.Linear(512, 10)`).

## Dataset

- **CIFAR-10** (`torchvision.datasets.CIFAR10`): 50,000 train / 10,000 test images
- Resized to `224×224` and normalized with ImageNet mean/std

## Key Results (2 epochs, `SGD lr=1e-3, momentum=0.9`, batch size `64`)

| Approach | Final Train Loss | Test Accuracy |
| --- | --- | --- |
| Frozen ResNet-18 + `1×1` `ConvClassifierHead` | 0.6779 | 78.91% |
| Pre-extracted `512`-D features + Linear Classifier | 0.6500 | **79.05%** |
