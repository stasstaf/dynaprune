"""Discrete and smoothed forgetting signals (Toneva 2018, this thesis)."""

from __future__ import annotations

import numpy as np


def discrete_forgetting(correct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Count forgetting events and never-learned indicators.

    Parameters
    ----------
    correct : (N, T) array of {0, 1}
        Whether each example was correctly classified after each epoch.

    Returns
    -------
    F : (N,) int32
        Number of forgetting events (correct → incorrect transitions).
    NL : (N,) int8
        Indicator of "never learned": correct == 0 across all epochs.
    """
    F = ((correct[:, :-1] == 1) & (correct[:, 1:] == 0)).sum(axis=1).astype(np.int32)
    NL = (correct.sum(axis=1) == 0).astype(np.int8)
    return F, NL


def smooth_forgetting(p_true: np.ndarray, tau: float = 0.1) -> np.ndarray:
    """Continuous analogue of the forgetting count.

    Sums softplus(τ⁻¹·(p_true[t] − p_true[t+1])) over t. As τ → 0 this becomes
    a hinge-style "total drop" of confidence; as τ → ∞ it becomes a smooth
    sum of negative diffs. Numerically stabilised against overflow.
    """
    diffs = p_true[:, :-1] - p_true[:, 1:]
    z = diffs / tau
    safe = np.where(z > 30, diffs, tau * np.log1p(np.exp(np.clip(z, None, 30))))
    return safe.sum(axis=1)
