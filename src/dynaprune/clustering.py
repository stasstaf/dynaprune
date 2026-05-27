"""K-means clustering of training-dynamics features + cluster statistics.

Clustering is used as a *diagnostic* tool only — it is not part of the
final selection rule. The most informative output is the per-cluster
share of synthetically-noised examples, which empirically concentrates
in clusters with unstable trajectories.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from .signals.forgetting import discrete_forgetting


def kmeans_phi(phi: np.ndarray, k: int = 4, seed: int = 0) -> np.ndarray:
    """K-means on spectral features. Returns cluster assignments."""
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    return km.fit_predict(phi)


def compute_cluster_stats(
    cluster: np.ndarray,
    p_true: np.ndarray,
    correct: np.ndarray,
    z: np.ndarray,
) -> pd.DataFrame:
    """Summarise each cluster: size, mean F, final p_true, NL share, noise share."""
    F, NL = discrete_forgetting(correct)
    p_final = p_true[:, -1]
    rows = []
    for c in sorted(np.unique(cluster)):
        mask = cluster == c
        rows.append({
            "cluster": int(c),
            "size": int(mask.sum()),
            "mean_F": float(F[mask].mean()) if mask.any() else float("nan"),
            "mean_p_true_final": float(p_final[mask].mean()) if mask.any() else float("nan"),
            "never_learned_share": float(NL[mask].mean()) if mask.any() else float("nan"),
            "noisy_share": float(z[mask].mean()) if mask.any() else float("nan"),
        })
    return pd.DataFrame(rows)
