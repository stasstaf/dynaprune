"""Sanity tests for clustering and cluster statistics."""

from __future__ import annotations

import numpy as np

from dynaprune.clustering import compute_cluster_stats, kmeans_phi


def test_kmeans_phi_assigns_each_point_to_some_cluster():
    rng = np.random.default_rng(0)
    phi = rng.standard_normal((30, 6)).astype(np.float32)
    labels = kmeans_phi(phi, k=4, seed=0)
    assert labels.shape == (30,)
    assert set(np.unique(labels).tolist()).issubset({0, 1, 2, 3})


def test_cluster_stats_contains_expected_columns():
    rng = np.random.default_rng(1)
    n, T = 40, 5
    cluster = np.array([0] * 20 + [1] * 20)
    p_true = rng.uniform(0, 1, size=(n, T)).astype(np.float32)
    correct = (p_true > 0.5).astype(np.int8)
    z = np.zeros(n, dtype=np.int8)
    z[5:10] = 1  # five noisy examples in cluster 0
    stats = compute_cluster_stats(cluster, p_true, correct, z)
    assert list(stats.columns) == [
        "cluster", "size", "mean_F", "mean_p_true_final",
        "never_learned_share", "noisy_share",
    ]
    # Cluster 0 has 5/20 noisy = 0.25
    assert abs(stats.loc[stats["cluster"] == 0, "noisy_share"].iloc[0] - 0.25) < 1e-9
