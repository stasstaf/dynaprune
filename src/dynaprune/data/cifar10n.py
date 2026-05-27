"""CIFAR-10N noisy-label download utilities.

CIFAR-10N (Wei et al., 2022; https://github.com/UCSC-REAL/cifar-10-100n)
ships several noisy-label variants of CIFAR-10 collected via crowd workers.
Only the lightweight ``CIFAR-10_human.pt`` blob is needed for the transfer-
validation experiment.
"""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)

CIFAR10N_URL = (
    "https://github.com/UCSC-REAL/cifar-10-100n/raw/main/data/CIFAR-10_human.pt"
)


def maybe_download_cifar10n(cache_dir: str | Path = "./cache") -> Path:
    """Download ``CIFAR-10_human.pt`` if not present and return its path."""
    target = Path(cache_dir) / "cifar10n" / "CIFAR-10_human.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        logger.info("Downloading CIFAR-10N → %s", target)
        urllib.request.urlretrieve(CIFAR10N_URL, target)
    return target


def load_cifar10n_labels(cache_dir: str | Path = "./cache") -> dict[str, np.ndarray]:
    """Return all CIFAR-10N label variants as numpy arrays.

    Typical keys: ``aggre_label`` (~9% noise, consensus of 3 workers),
    ``random_label1/2/3`` (~17% each, single worker), ``worse_label``
    (~40% noise), ``clean_label``.
    """
    p = maybe_download_cifar10n(cache_dir)
    blob = torch.load(p, weights_only=False)
    return {k: np.asarray(v) for k, v in blob.items()}
