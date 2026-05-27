"""Dataset Cartography features and categorisation (Swayamdipta 2020)."""

from __future__ import annotations

import numpy as np


def cartography_features(
    p_true: np.ndarray, correct: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-example (mean-confidence, variability, correctness)."""
    return p_true.mean(axis=1), p_true.std(axis=1), correct.mean(axis=1)


def categorize_cartography(
    confidence: np.ndarray,
    variability: np.ndarray,
    high_var_quantile: float = 0.66,
    high_conf_threshold: float = 0.7,
) -> np.ndarray:
    """Bucket examples into easy-to-learn / ambiguous / hard-to-learn.

    The thresholds are simple and per-dataset robust:
    * **ambiguous** — variability above ``high_var_quantile`` quantile;
    * **easy** — confidence above ``high_conf_threshold`` and not ambiguous;
    * **hard** — everything else.
    """
    var_thr = float(np.quantile(variability, high_var_quantile))
    cat = np.array(["hard"] * len(confidence), dtype=object)
    cat[variability > var_thr] = "ambiguous"
    cat[(variability <= var_thr) & (confidence >= high_conf_threshold)] = "easy"
    return cat
