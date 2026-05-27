"""Baseline subset-selection methods (Random, Forgetting top, Cartography, EL2N, Moderate)."""

from __future__ import annotations

import numpy as np

from ..signals.cartography import cartography_features, categorize_cartography
from ..signals.forgetting import discrete_forgetting, smooth_forgetting


# ---------------------------------------------------------------------------
# Quota helpers
# ---------------------------------------------------------------------------

def stratified_quotas(labels: np.ndarray, keep_size: int) -> dict[int, int]:
    """Compute per-class keep quotas summing exactly to ``keep_size``."""
    classes, counts = np.unique(labels, return_counts=True)
    n = len(labels)
    raw = counts * (keep_size / n)
    quotas = np.floor(raw).astype(int)
    leftover = keep_size - quotas.sum()
    if leftover > 0:
        fractional = raw - quotas
        order = np.argsort(-fractional)
        for i in order[:leftover]:
            quotas[i] += 1
    elif leftover < 0:
        order = np.argsort(quotas - raw)
        for i in order[: -leftover]:
            quotas[i] -= 1
    return {int(c): int(q) for c, q in zip(classes, quotas)}


def _stratified_topk(
    labels: np.ndarray,
    scores: np.ndarray,
    keep_size: int,
    largest: bool,
    seed: int = 0,
) -> np.ndarray:
    """Stratified top-k selection by ``scores`` (largest or smallest per class)."""
    quotas = stratified_quotas(labels, keep_size)
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    for c, q in quotas.items():
        if q == 0:
            continue
        idx_c = np.where(labels == c)[0]
        s = scores[idx_c]
        # Use a small jitter to break ties deterministically per seed.
        s = s + 1e-12 * rng.standard_normal(len(s))
        if largest:
            order = np.argsort(-s)
        else:
            order = np.argsort(s)
        chosen.extend(idx_c[order[:q]].tolist())
    return np.array(sorted(chosen), dtype=np.int64)


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------

def select_random_stratified(labels: np.ndarray, keep_size: int, seed: int = 0) -> np.ndarray:
    """Stratified-by-class random sample."""
    rng = np.random.default_rng(seed)
    quotas = stratified_quotas(labels, keep_size)
    chosen: list[int] = []
    for c, q in quotas.items():
        idx_c = np.where(labels == c)[0]
        if q >= len(idx_c):
            chosen.extend(idx_c.tolist())
        else:
            chosen.extend(rng.choice(idx_c, q, replace=False).tolist())
    return np.array(sorted(chosen), dtype=np.int64)


def select_forgetting_top(traj, keep_size: int, seed: int = 0) -> np.ndarray:
    """Keep examples with the *largest* forgetting count (Toneva 2018)."""
    F, NL = discrete_forgetting(traj.correct)
    # Boost never-learned examples to be at least as "important" as the maximum F.
    score = F.astype(np.float64) + NL.astype(np.float64) * (F.max() + 1)
    return _stratified_topk(traj.labels, score, keep_size, largest=True, seed=seed)


def select_sf_top(traj, keep_size: int, tau: float = 0.1, seed: int = 0) -> np.ndarray:
    """Same as :func:`select_forgetting_top` but with smoothed ``SF_i(tau)``."""
    sf = smooth_forgetting(traj.p_true, tau=tau)
    return _stratified_topk(traj.labels, sf, keep_size, largest=True, seed=seed)


def select_cartography(traj, keep_size: int, category: str = "ambiguous",
                       seed: int = 0) -> np.ndarray:
    """Stratified random sampling within the chosen cartography category.

    If the category yields too few examples per class, the shortfall is
    filled by random stratified sampling from the rest.
    """
    rng = np.random.default_rng(seed)
    conf, var, _ = cartography_features(traj.p_true, traj.correct)
    cat = categorize_cartography(conf, var)
    quotas = stratified_quotas(traj.labels, keep_size)
    chosen: list[int] = []
    for c, q in quotas.items():
        idx_c = np.where(traj.labels == c)[0]
        cat_c = cat[idx_c]
        in_cat = idx_c[cat_c == category]
        if len(in_cat) >= q:
            chosen.extend(rng.choice(in_cat, q, replace=False).tolist())
        else:
            chosen.extend(in_cat.tolist())
            need = q - len(in_cat)
            rest = np.setdiff1d(idx_c, in_cat, assume_unique=False)
            if len(rest) > 0:
                chosen.extend(rng.choice(rest, min(need, len(rest)), replace=False).tolist())
    return np.array(sorted(chosen), dtype=np.int64)


def select_el2n(traj, keep_size: int, seed: int = 0, early_epochs: int = 2) -> np.ndarray:
    """EL2N (Paul 2021): keep examples with the largest early-epoch prediction error.

    ``1 - p_true`` averaged over the first ``early_epochs`` epochs serves as a
    cheap proxy for the L2 norm of the early-epoch error.
    """
    t = min(early_epochs, traj.p_true.shape[1])
    err = (1.0 - traj.p_true[:, :t]).mean(axis=1)
    return _stratified_topk(traj.labels, err, keep_size, largest=True, seed=seed)


def select_moderate(traj, phi: np.ndarray, keep_size: int, seed: int = 0) -> np.ndarray:
    """Moderate Coreset (Xia 2023): keep examples *near* the per-class centroid.

    Distance is computed in the spectral feature space ``phi`` provided
    by the caller (typically RFFT features).
    """
    scores = np.empty(len(traj.labels), dtype=np.float64)
    for c in np.unique(traj.labels):
        idx_c = np.where(traj.labels == c)[0]
        centroid = phi[idx_c].mean(axis=0)
        scores[idx_c] = np.linalg.norm(phi[idx_c] - centroid, axis=1)
    return _stratified_topk(traj.labels, scores, keep_size, largest=False, seed=seed)
