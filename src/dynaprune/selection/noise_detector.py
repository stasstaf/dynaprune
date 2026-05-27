"""Noise-detector: the central method proposed in the thesis.

Workflow:

1. Inject synthetic noise into a copy of training labels → mask ``z``.
2. Train an auxiliary classifier (default Random Forest) on ``(phi_i, z_i)``,
   using stratified K-fold CV so that each ``s_i`` is an out-of-fold prediction.
3. Within each class, keep the ``m_c`` examples with the *lowest* ``s_i``.

Out-of-fold prediction is essential — it removes the "RF memorises the
training rows" failure mode and provides a valid in-distribution AUC
estimate for the detector.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .baselines import stratified_quotas


def _build_classifier(name: str, seed: int):
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=600, class_weight="balanced_subsample",
            random_state=seed, n_jobs=-1,
        )
    if name == "logreg":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=2000, class_weight="balanced",
                                  random_state=seed, n_jobs=-1)
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=600, max_depth=6,
                             random_state=seed, n_jobs=-1, eval_metric="logloss")
    if name == "mlp":
        from sklearn.neural_network import MLPClassifier
        return MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200,
                             random_state=seed)
    raise ValueError(f"Unknown classifier: {name}")


def train_noise_detector_cv(
    phi: np.ndarray,
    z: np.ndarray,
    classifier: str = "rf",
    n_folds: int = 5,
    seed: int = 0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Cross-validated out-of-fold predictions and metrics.

    Returns
    -------
    s : (N,) array of OOF probabilities of class 1
    metrics : dict with keys ``roc_auc`` and ``average_precision``
    """
    if z.sum() == 0 or z.sum() == len(z):
        # Degenerate case — can't compute AUC.
        return np.zeros_like(z, dtype=np.float64), {"roc_auc": float("nan"),
                                                     "average_precision": float("nan")}

    s = np.zeros(len(z), dtype=np.float64)
    kf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for tr_idx, va_idx in kf.split(phi, z):
        clf = _build_classifier(classifier, seed)
        clf.fit(phi[tr_idx], z[tr_idx])
        s[va_idx] = clf.predict_proba(phi[va_idx])[:, 1]

    metrics = {
        "roc_auc": float(roc_auc_score(z, s)),
        "average_precision": float(average_precision_score(z, s)),
    }
    return s, metrics


def fit_noise_detector_full(
    phi: np.ndarray,
    z: np.ndarray,
    classifier: str = "rf",
    seed: int = 0,
) -> Any:
    """Fit a single detector on the whole supervised set (for OOD application)."""
    clf = _build_classifier(classifier, seed)
    clf.fit(phi, z)
    return clf


def select_noise_detector(
    traj,
    phi: np.ndarray,
    z: np.ndarray,
    keep_size: int,
    classifier: str = "rf",
    n_folds: int = 5,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Run CV detector training and pick the lowest-scoring examples per class.

    Returns
    -------
    chosen : (m,) selected indices
    s : (N,) per-example detector scores (OOF)
    metrics : detector in-distribution OOF metrics
    """
    s, metrics = train_noise_detector_cv(phi, z, classifier=classifier,
                                          n_folds=n_folds, seed=seed)

    quotas = stratified_quotas(traj.labels, keep_size)
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    for c, q in quotas.items():
        if q == 0:
            continue
        idx_c = np.where(traj.labels == c)[0]
        s_c = s[idx_c] + 1e-12 * rng.standard_normal(len(idx_c))  # deterministic tie-break
        order = np.argsort(s_c)  # lowest s first
        chosen.extend(idx_c[order[:q]].tolist())

    return np.array(sorted(chosen), dtype=np.int64), s, metrics
