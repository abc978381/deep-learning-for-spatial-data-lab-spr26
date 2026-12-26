# PyTorch Tensors, Broadcasting & Autograd

**Notebook:** [pytorch_tensors_broadcasting_autograd.ipynb](pytorch_tensors_broadcasting_autograd.ipynb)

## Overview

Covers foundational PyTorch tensor mechanics, implicit broadcasting, masked reductions, matrix multiplication, and computational graph / backpropagation reasoning.

## Topics Covered

- Creating 3D sequence tensors `(B=6, T=10, F=8)` sampled from a standard normal distribution with `requires_grad=True`
- Constructing binary padding masks `(B, T)` and expanding dimensions with `unsqueeze` for broadcasting
- Numerically stable masked mean reduction producing `(B, F)` tensors
- Implicit bias broadcasting in `Y = X @ W + b` and scalar loss construction `L = sum(Y^2)`
- Explaining gradient reduction along the batch dimension for biases and shape mismatches with `W.T`
- Identifying how `.detach()` breaks backpropagation and determining tensor and gradient shapes manually

## Post-Submission Fixes

- Replaced uninitialized `torch.BoolTensor(6, 10)` with `torch.randint(0, 2, (6, 10), dtype=torch.float32)`.
- Fixed the masked reduction from `X + mask` to numerically stable masked mean `(X * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-8)`.
- Cleared outputs for the two modified cells.
