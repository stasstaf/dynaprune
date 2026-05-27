"""Dataset loading and indexed PyTorch wrappers."""

from .cv import (
    CV_REGISTRY,
    IndexedTensorDataset,
    load_cv_dataset,
)
from .nlp import (
    NLP_REGISTRY,
    DatasetSpec,
    NLPClassificationDataset,
    load_nlp_dataset,
)
from .cifar10n import load_cifar10n_labels, maybe_download_cifar10n

__all__ = [
    "DatasetSpec",
    "NLP_REGISTRY",
    "NLPClassificationDataset",
    "load_nlp_dataset",
    "CV_REGISTRY",
    "IndexedTensorDataset",
    "load_cv_dataset",
    "maybe_download_cifar10n",
    "load_cifar10n_labels",
]
