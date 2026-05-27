"""Transfer validation: synthetic-noise detector applied to CIFAR-10N.

A detector trained on uniform synthetic noise (5% by default) is applied to
trajectories obtained from training under *real* human-labelling noise
(CIFAR-10N). The goal is to measure whether the synthetic→real transfer
holds.

In the thesis this transfer was found to be limited: the detector achieves
~0.5 ROC-AUC on CIFAR-10N because synthetic uniform_other at ρ=0.05 and
human errors at ρ≈9–40% produce qualitatively different trajectory shapes.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ..config import Config
from ..data.cifar10n import load_cifar10n_labels
from ..data.cv import load_cv_dataset
from ..noise import inject_uniform_other
from ..selection.noise_detector import fit_noise_detector_full, train_noise_detector_cv
from ..signals.spectral import rfft_features
from ..training import extract_trajectories
from ..utils import detect_device, save_json, set_seed

logger = logging.getLogger(__name__)


def cifar10n_score_vs_real_noise(
    detector,
    phi_under_real_noise: np.ndarray,
    is_noisy: np.ndarray,
) -> dict[str, float]:
    """Score the detector against the real-noise mask."""
    s = detector.predict_proba(phi_under_real_noise)[:, 1]
    out: dict[str, float] = {
        "roc_auc": float(roc_auc_score(is_noisy, s)),
        "average_precision": float(average_precision_score(is_noisy, s)),
        "rho_real": float(is_noisy.mean()),
    }
    for q in (0.05, 0.10, 0.20):
        thr = np.quantile(s, 1 - q)
        top = s >= thr
        out[f"precision_at_top_{int(q*100)}pct"] = float(is_noisy[top].mean())
    return out


def run_cifar10n_validation(cfg: Config) -> pd.DataFrame:
    """Full transfer-validation pipeline. Writes ``cifar10n_validation.csv``."""
    device = detect_device()
    logger.info("=== CIFAR-10N transfer validation ===")
    d = load_cv_dataset("cifar10", cache_dir=cfg.cache_dir,
                        max_train_defaults=cfg.cv_max_train_defaults)
    seed = cfg.seeds[0]

    # A. Detector on synthetic noise
    set_seed(seed)
    labels_synth, z_synth = inject_uniform_other(
        d["train_labels"], d["num_classes"], rho=cfg.noise_rate_for_detector, seed=seed,
    )
    traj_synth = extract_trajectories(d, cfg, device, labels_for_training=labels_synth, seed=seed)
    phi_synth = rfft_features(traj_synth.p_true, k=cfg.k_fft)
    _, det_cv = train_noise_detector_cv(phi_synth, z_synth, n_folds=cfg.rf_cv_folds, seed=seed)
    in_dist = float(det_cv["roc_auc"])
    logger.info("In-distribution out-of-fold ROC-AUC: %.3f", in_dist)
    if in_dist < 0.6:
        logger.warning("Detector itself is weak — interpret transfer results with care.")
    detector = fit_noise_detector_full(phi_synth, z_synth, seed=seed)

    # B+C. For each CIFAR-10N annotation, train on real-noise labels and transfer
    n_lab = load_cifar10n_labels(cache_dir=cfg.cache_dir)
    rows: list[dict[str, Any]] = []
    for key in cfg.cifar10n_label_keys:
        if key not in n_lab:
            logger.warning("Key '%s' missing in CIFAR-10N; available: %s", key, list(n_lab))
            continue
        real_noisy = n_lab[key][: len(d["train_labels"])].astype(np.int64)
        is_noisy = (real_noisy != d["train_labels"]).astype(np.int8)
        rho = float(is_noisy.mean())
        logger.info("Key %s: rho_real=%.3f — training auxiliary model under real noise", key, rho)
        traj_real = extract_trajectories(d, cfg, device, labels_for_training=real_noisy,
                                          seed=seed + 100)
        phi_real = rfft_features(traj_real.p_true, k=cfg.k_fft)
        m = cifar10n_score_vs_real_noise(detector, phi_real, is_noisy)
        m["cifar10n_key"] = key
        m["synth_rho"] = cfg.noise_rate_for_detector
        m["detector_oof_roc_auc"] = in_dist
        m["rho_mismatch"] = abs(rho - cfg.noise_rate_for_detector)
        rows.append(m)

    df = pd.DataFrame(rows)
    df.to_csv(cfg.tables_dir / "cifar10n_validation.csv", index=False)
    save_json(rows, cfg.raw_dir / "cifar10n_validation.json")
    logger.info("\n%s", df.to_string(index=False))
    return df
