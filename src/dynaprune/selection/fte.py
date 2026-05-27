"""Forgetting Trim Extremes (FTE) — one of the two methods proposed in this thesis.

Within each class, sort by forgetting count, then symmetrically discard the
lowest and highest tails so that only the central ``m_c`` examples remain.
Ties are broken deterministically by the original index.
"""

from __future__ import annotations

import numpy as np

from ..signals.forgetting import discrete_forgetting
from .baselines import stratified_quotas


def select_fte(traj, keep_size: int, seed: int = 0) -> np.ndarray:
    """Select the central ``keep_size`` examples by ``F_i`` within each class.

    ``seed`` is accepted for API consistency with the other selectors;
    selection itself is deterministic given the trajectory.
    """
    F, _NL = discrete_forgetting(traj.correct)
    quotas = stratified_quotas(traj.labels, keep_size)
    chosen: list[int] = []

    for c, m_c in quotas.items():
        idx_c = np.where(traj.labels == c)[0]
        n_c = len(idx_c)
        if m_c >= n_c:
            chosen.extend(idx_c.tolist())
            continue
        if m_c == 0:
            continue
        # Sort by (F_i, original index) for deterministic tie-breaking.
        order = sorted(idx_c.tolist(), key=lambda i: (int(F[i]), i))
        r = n_c - m_c
        lo = r // 2
        hi = r - lo  # asymmetric extra cut goes to the *upper* tail
        kept = order[lo : n_c - hi]
        chosen.extend(kept)

    return np.array(sorted(chosen), dtype=np.int64)
