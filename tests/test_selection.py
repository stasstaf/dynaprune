"""Unit tests for selection methods."""

from __future__ import annotations

import numpy as np

from dynaprune.selection.baselines import (
    select_el2n,
    select_forgetting_top,
    select_random_stratified,
    stratified_quotas,
)
from dynaprune.selection.fte import select_fte
from dynaprune.training import Trajectories


def _make_trajectories(n_per_class: int = 10, n_classes: int = 4, T: int = 6, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = n_per_class * n_classes
    labels = np.repeat(np.arange(n_classes), n_per_class)
    p_true = rng.uniform(0.1, 0.9, size=(n, T)).astype(np.float32)
    correct = (p_true > 0.5).astype(np.int8)
    return Trajectories(p_true=p_true, correct=correct, labels=labels)


def test_stratified_quotas_sum_to_keep_size():
    labels = np.array([0, 0, 0, 0, 1, 1, 2, 2, 2])
    q = stratified_quotas(labels, keep_size=5)
    assert sum(q.values()) == 5


def test_random_stratified_preserves_class_proportions():
    traj = _make_trajectories(n_per_class=20, n_classes=5)
    idx = select_random_stratified(traj.labels, keep_size=25, seed=0)
    assert len(idx) == 25
    # Each class should get 5 examples.
    for c in range(5):
        assert (traj.labels[idx] == c).sum() == 5


def test_fte_trims_extremes_by_F():
    traj = _make_trajectories(n_per_class=10, n_classes=2, T=8)
    idx = select_fte(traj, keep_size=10, seed=0)
    assert len(idx) == 10
    # Each class should contribute 5 examples.
    for c in range(2):
        assert (traj.labels[idx] == c).sum() == 5


def test_forgetting_top_selects_high_F():
    # Synthetic trajectories: half with many forgetting events, half with none.
    n_per = 10
    labels = np.repeat([0, 1], n_per)
    correct = np.ones((2 * n_per, 6), dtype=np.int8)
    # First 5 of each class oscillate
    for i in list(range(5)) + list(range(n_per, n_per + 5)):
        correct[i, 1::2] = 0
    p_true = correct.astype(np.float32) * 0.9 + 0.05
    traj = Trajectories(p_true=p_true, correct=correct, labels=labels)
    idx = select_forgetting_top(traj, keep_size=10, seed=0)
    # The 10 chosen examples (5 per class) should all be the "oscillating" ones.
    oscillating = set(list(range(5)) + list(range(n_per, n_per + 5)))
    assert set(idx.tolist()).issubset(oscillating)


def test_el2n_handles_short_trajectories():
    traj = _make_trajectories(n_per_class=8, n_classes=2, T=1)
    idx = select_el2n(traj, keep_size=8, early_epochs=2, seed=0)
    assert len(idx) == 8
