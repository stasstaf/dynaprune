"""Selection strategies: baselines + the two methods proposed in this work."""

from .baselines import (
    select_cartography,
    select_el2n,
    select_forgetting_top,
    select_moderate,
    select_random_stratified,
    select_sf_top,
    stratified_quotas,
)
from .fte import select_fte
from .noise_detector import (
    fit_noise_detector_full,
    select_noise_detector,
    train_noise_detector_cv,
)

__all__ = [
    # baselines
    "select_random_stratified",
    "select_forgetting_top",
    "select_sf_top",
    "select_cartography",
    "select_el2n",
    "select_moderate",
    "stratified_quotas",
    # proposed
    "select_fte",
    "select_noise_detector",
    "fit_noise_detector_full",
    "train_noise_detector_cv",
]
