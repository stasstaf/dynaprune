"""Compact CV classifier (SmallCNN).

The same architecture is used for Fashion-MNIST and CIFAR-10 — only the
input channel count differs. Roughly 80k parameters; trains in seconds
per epoch on a consumer GPU.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SmallCNN(nn.Module):
    """4-block CNN with adaptive avg-pool and a linear classification head."""

    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, image: torch.Tensor, labels: torch.Tensor | None = None,
                **_kwargs) -> dict[str, torch.Tensor]:
        feats = self.features(image).flatten(1)
        logits = self.classifier(feats)
        out: dict[str, torch.Tensor] = {"logits": logits}
        if labels is not None:
            out["loss"] = nn.functional.cross_entropy(logits, labels)
        return out


def build_cv_model(in_channels: int, num_classes: int,
                   device: torch.device | None = None) -> SmallCNN:
    model = SmallCNN(in_channels, num_classes)
    if device is not None:
        model = model.to(device)
    return model
