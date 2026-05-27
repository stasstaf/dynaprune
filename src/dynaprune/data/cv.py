"""Torchvision CV datasets, pre-materialized into tensors for speed."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import datasets as tv_datasets
from torchvision import transforms as tv_transforms

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CVSpec:
    torchvision_cls: str
    num_classes: int
    channels: int
    size: int


CV_REGISTRY: dict[str, CVSpec] = {
    "fashion_mnist": CVSpec("FashionMNIST", 10, 1, 28),
    "cifar10":       CVSpec("CIFAR10",       10, 3, 32),
}


def _materialize_torchvision(ds: Any) -> tuple[torch.Tensor, np.ndarray]:
    """Convert a torchvision dataset into a single (N, C, H, W) tensor.

    Pre-materialization removes the PIL→Tensor conversion per batch and is
    a 5-10× speedup for SmallCNN on Apple Silicon / consumer GPUs.
    """
    n = len(ds)
    x0, _ = ds[0]
    images = torch.empty((n, *x0.shape), dtype=torch.float32)
    labels = np.empty(n, dtype=np.int64)
    for i in range(n):
        x, y = ds[i]
        images[i] = x
        labels[i] = int(y)
    return images, labels


def load_cv_dataset(
    name: str,
    cache_dir: str | Path = "./cache",
    max_train: int | str | None = "default",
    max_train_defaults: dict[str, int | None] | None = None,
) -> dict[str, Any]:
    """Load and pre-materialize a torchvision CV dataset."""
    if name not in CV_REGISTRY:
        raise KeyError(f"Unknown CV dataset: {name}")
    spec = CV_REGISTRY[name]
    if max_train == "default":
        max_train = (max_train_defaults or {}).get(name)

    cls = getattr(tv_datasets, spec.torchvision_cls)
    transform = tv_transforms.Compose([tv_transforms.ToTensor()])
    root = str(Path(cache_dir) / "tv")
    raw_train = cls(root=root, train=True, download=True, transform=transform)
    raw_test = cls(root=root, train=False, download=True, transform=transform)

    t0 = time.time()
    train_x, train_y = _materialize_torchvision(raw_train)
    test_x, test_y = _materialize_torchvision(raw_test)
    logger.info("%s materialized in %.1fs", name, time.time() - t0)

    if max_train is not None and len(train_x) > max_train:
        idx = np.sort(np.random.RandomState(0).choice(len(train_x), max_train, replace=False))
        train_x = train_x[idx]
        train_y = train_y[idx]

    logger.info("%s: train=%d test=%d classes=%d", name, len(train_x), len(test_x), spec.num_classes)
    return dict(
        name=name,
        num_classes=spec.num_classes,
        domain="cv",
        primary_metric="accuracy",
        channels=spec.channels,
        size=spec.size,
        train_x=train_x,
        train_labels=train_y,
        test_x=test_x,
        test_labels=test_y,
    )


class IndexedTensorDataset(Dataset):
    """A tensor-backed dataset that returns (image, label, index) per item."""

    def __init__(
        self,
        x: torch.Tensor,
        y: np.ndarray,
        label_override: np.ndarray | None = None,
    ) -> None:
        self.x = x
        labels = label_override if label_override is not None else y
        self.y = torch.as_tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return dict(
            image=self.x[idx],
            labels=self.y[idx],
            index=torch.tensor(idx, dtype=torch.long),
        )
