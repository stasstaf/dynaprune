"""Spectral / shape features of training-dynamics trajectories.

The central representation used by the noise-detector: the magnitude of the
first :math:`k` RFFT coefficients of the centered ``p_true(t)`` trajectory.
"""

from __future__ import annotations

import numpy as np


def rfft_features(p_true: np.ndarray, k: int = 6) -> np.ndarray:
    """Return the first *k* magnitudes of the RFFT of centered trajectories.

    Parameters
    ----------
    p_true : (N, T)
    k : number of non-zero harmonics to keep

    Returns
    -------
    phi : (N, k)
    """
    centered = p_true - p_true.mean(axis=1, keepdims=True)
    spec = np.fft.rfft(centered, axis=1)
    mags = np.abs(spec)
    # drop the zero-th harmonic (mean → 0 after centering, but kept for safety)
    mags = mags[:, 1:]
    if mags.shape[1] >= k:
        return mags[:, :k]
    out = np.zeros((mags.shape[0], k), dtype=mags.dtype)
    out[:, : mags.shape[1]] = mags
    return out


def shape_stats(p_true: np.ndarray) -> np.ndarray:
    """Simple summary statistics of a trajectory: mean, std, max-drop, monotonicity.

    Used in the feature-importance ablation as a competitor to ``rfft_features``.
    Returns an (N, 4) array.
    """
    mean = p_true.mean(axis=1)
    std = p_true.std(axis=1)
    diffs = p_true[:, 1:] - p_true[:, :-1]
    max_drop = np.minimum(diffs.min(axis=1), 0.0)
    monotonicity = (diffs >= 0).mean(axis=1)
    return np.stack([mean, std, max_drop, monotonicity], axis=1)
