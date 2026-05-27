"""Unit tests for signal extraction (forgetting, spectral, cartography)."""

from __future__ import annotations

import numpy as np

from dynaprune.signals import (
    cartography_features,
    categorize_cartography,
    discrete_forgetting,
    rfft_features,
    shape_stats,
    smooth_forgetting,
)


def test_discrete_forgetting_counts_transitions():
    # Three trajectories of 5 epochs:
    #   row 0: 1 1 1 1 1 → 0 events
    #   row 1: 1 0 1 0 1 → 2 events (transitions correct→incorrect at t=2 and t=4)
    #   row 2: 0 0 0 0 0 → 0 events, NL=1
    correct = np.array([
        [1, 1, 1, 1, 1],
        [1, 0, 1, 0, 1],
        [0, 0, 0, 0, 0],
    ], dtype=np.int8)
    F, NL = discrete_forgetting(correct)
    assert F.tolist() == [0, 2, 0]
    assert NL.tolist() == [0, 0, 1]


def test_smooth_forgetting_sign():
    # Monotone increasing trajectory ⇒ small (≈τ·log2) per step, but >= 0.
    p = np.tile(np.linspace(0.1, 0.9, 9, dtype=np.float32), (3, 1))
    sf = smooth_forgetting(p, tau=0.1)
    assert (sf >= 0).all()
    # Decreasing trajectory ⇒ larger SF
    p_drop = p[:, ::-1].copy()
    sf_drop = smooth_forgetting(p_drop, tau=0.1)
    assert (sf_drop > sf).all()


def test_rfft_features_shape_and_centering_invariance():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, size=(20, 10)).astype(np.float32)
    phi = rfft_features(p, k=6)
    assert phi.shape == (20, 6)
    # Shifting every trajectory by a constant must not change features (since we center).
    phi_shifted = rfft_features(p + 0.3, k=6)
    assert np.allclose(phi, phi_shifted, atol=1e-5)


def test_shape_stats_dimensions():
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 1, size=(7, 8)).astype(np.float32)
    s = shape_stats(p)
    assert s.shape == (7, 4)
    assert np.all((s[:, 3] >= 0) & (s[:, 3] <= 1))  # monotonicity in [0,1]


def test_cartography_categorization_buckets_examples():
    p = np.array([
        [0.95, 0.95, 0.95, 0.95],   # easy
        [0.1, 0.9, 0.1, 0.9],       # ambiguous (high variance)
        [0.1, 0.1, 0.1, 0.1],       # hard (low conf, low var)
    ], dtype=np.float32)
    correct = (p > 0.5).astype(np.int8)
    conf, var, _ = cartography_features(p, correct)
    cat = categorize_cartography(conf, var, high_var_quantile=0.5, high_conf_threshold=0.7)
    assert cat[0] == "easy"
    assert cat[1] == "ambiguous"
    assert cat[2] == "hard"
