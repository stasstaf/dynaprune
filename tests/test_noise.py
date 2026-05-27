"""Unit tests for synthetic label noise injection."""

from __future__ import annotations

import numpy as np

from dynaprune.noise import (
    build_similar_class_map_tfidf,
    inject_similar_class,
    inject_uniform_other,
)


def test_inject_uniform_other_flips_exact_fraction():
    labels = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0], dtype=np.int64)
    noisy, z = inject_uniform_other(labels, num_classes=3, rho=0.3, seed=42)
    assert z.sum() == 3
    assert (noisy[z == 1] != labels[z == 1]).all()
    assert (noisy[z == 0] == labels[z == 0]).all()


def test_inject_uniform_other_is_deterministic_with_seed():
    labels = np.arange(10) % 4
    out1 = inject_uniform_other(labels, num_classes=4, rho=0.5, seed=7)
    out2 = inject_uniform_other(labels, num_classes=4, rho=0.5, seed=7)
    np.testing.assert_array_equal(out1[0], out2[0])
    np.testing.assert_array_equal(out1[1], out2[1])


def test_inject_similar_class_uses_map():
    labels = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0], dtype=np.int64)
    sim_map = {0: 1, 1: 2, 2: 0}
    noisy, z = inject_similar_class(labels, sim_map, rho=0.5, seed=1)
    for i in np.where(z == 1)[0]:
        assert noisy[i] == sim_map[int(labels[i])]


def test_build_similar_class_map_tfidf_returns_other_class():
    texts = [
        "money transfer credit card",
        "payment account balance",
        "weather rain sunny cloud",
        "forecast temperature rain",
    ]
    labels = np.array([0, 0, 1, 1])
    m = build_similar_class_map_tfidf(texts, labels, num_classes=2)
    for c, t in m.items():
        assert t != c
