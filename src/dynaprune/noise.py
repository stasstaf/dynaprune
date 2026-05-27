"""Synthetic label-noise injection (uniform_other, similar_class).

The auxiliary noise-detector is supervised by a binary mask ``z`` that
indicates which examples had their labels flipped. Two injection regimes
are provided:

* :func:`inject_uniform_other` — flip to a uniformly random *other* class
  (the strongest distribution shift away from human errors).
* :func:`inject_similar_class` — flip to the class closest in feature
  space; closer to human confusions (cat ↔ dog rather than cat ↔ truck).
"""

from __future__ import annotations

import numpy as np


def inject_uniform_other(
    labels: np.ndarray,
    num_classes: int,
    rho: float,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Flip ``rho`` fraction of labels to a uniformly random other class.

    Returns
    -------
    noisy_labels : (N,) int64
    z : (N,) int8  — 1 if the label was changed, else 0.
    """
    rng = np.random.default_rng(seed)
    n = len(labels)
    noisy = labels.copy().astype(np.int64)
    z = np.zeros(n, dtype=np.int8)
    n_flip = int(round(rho * n))
    if n_flip == 0 or num_classes < 2:
        return noisy, z
    idx = rng.choice(n, n_flip, replace=False)
    for i in idx:
        choices = [c for c in range(num_classes) if c != labels[i]]
        noisy[i] = int(rng.choice(choices))
        z[i] = 1
    return noisy, z


def inject_similar_class(
    labels: np.ndarray,
    similar_class_map: dict[int, int],
    rho: float,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Flip ``rho`` fraction of labels to the pre-computed *most similar* class.

    ``similar_class_map`` maps ``class → most_similar_class``; see
    :func:`build_similar_class_map_tfidf` for a way to construct one.
    """
    rng = np.random.default_rng(seed)
    n = len(labels)
    noisy = labels.copy().astype(np.int64)
    z = np.zeros(n, dtype=np.int8)
    n_flip = int(round(rho * n))
    if n_flip == 0:
        return noisy, z
    idx = rng.choice(n, n_flip, replace=False)
    for i in idx:
        target = similar_class_map.get(int(labels[i]))
        if target is None or target == labels[i]:
            continue
        noisy[i] = int(target)
        z[i] = 1
    return noisy, z


def build_similar_class_map_tfidf(
    texts: list[str],
    labels: np.ndarray,
    num_classes: int,
) -> dict[int, int]:
    """Closest-other-class map built from TF-IDF centroids of each class."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vec = TfidfVectorizer(max_features=10_000)
    X = vec.fit_transform(texts)
    centroids = np.stack([
        np.asarray(X[labels == c].mean(axis=0)).ravel() for c in range(num_classes)
    ])
    sim = cosine_similarity(centroids)
    np.fill_diagonal(sim, -np.inf)
    return {c: int(np.argmax(sim[c])) for c in range(num_classes)}
