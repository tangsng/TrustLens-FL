"""Model architectures.

All models are *normalisation-free* (no BatchNorm / running statistics) so that they
can be trained with ``torch.func.vmap`` over a stack of per-client parameters in a
single batched forward/backward pass. This vectorised multi-client training is what
keeps the full experimental campaign tractable on a shared GPU.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallCNN(nn.Module):
    """A compact CNN for 32x32 (CIFAR-10) or 28x28 (FMNIST) images.

    Architecture: Conv-GELU-Conv-GELU-MaxPool-Conv-GELU-GAP-FC.
    ~0.16M parameters for 10 classes; no normalisation layers (vmap-compatible).
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 10, width: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, width, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(width, width * 2, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(width * 2, width * 4, kernel_size=3, padding=1)
        self.fc = nn.Linear(width * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.conv1(x))
        x = F.gelu(F.max_pool2d(self.conv2(x), 2))
        x = F.gelu(F.max_pool2d(self.conv3(x), 2))
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)


def build_model(dataset: str) -> nn.Module:
    """Factory: pick channel width / input shape from the dataset name."""
    if dataset.lower() == "cifar10":
        return SmallCNN(in_channels=3, num_classes=10, width=32)
    if dataset.lower() == "fmnist":
        return SmallCNN(in_channels=1, num_classes=10, width=32)
    raise ValueError(f"unknown dataset {dataset}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
