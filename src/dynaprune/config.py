"""Configuration model for benchmark runs.

A single :class:`Config` dataclass collects every knob used by the
benchmark, ablation and validation scripts. Use :func:`load_config` to
read a YAML file (see ``configs/smoke.yaml`` and ``configs/main.yaml``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Config:
    """All configurable knobs for a benchmark run."""

    # --- Run identity -------------------------------------------------------
    run_name: str = "main"
    smoke_test: bool = False

    # --- Datasets ----------------------------------------------------------
    nlp_datasets: list[str] = field(
        default_factory=lambda: [
            "banking77", "ag_news", "cola", "rotten_tomatoes", "20_newsgroups",
        ]
    )
    cv_datasets: list[str] = field(default_factory=lambda: ["fashion_mnist", "cifar10"])

    # --- Pruning rates ------------------------------------------------------
    pruning_rates: list[float] = field(default_factory=lambda: [0.5, 0.7, 0.9])

    # --- Random seeds -------------------------------------------------------
    seeds: list[int] = field(default_factory=lambda: [1, 2, 3])

    # --- Epoch budgets ------------------------------------------------------
    t_trajectory_nlp: int = 8
    t_final_nlp: int = 4
    t_trajectory_cv: int = 6
    t_final_cv: int = 3

    # --- Noise injection ----------------------------------------------------
    noise_rates: list[float] = field(default_factory=lambda: [0.01, 0.05, 0.10])
    noise_rate_for_detector: float = 0.05

    # --- Spectral features --------------------------------------------------
    k_fft: int = 6
    tau_default: float = 0.1

    # --- Noise-detector (Random Forest) ------------------------------------
    rf_n_estimators: int = 600
    rf_max_depth: int | None = None
    rf_cv_folds: int = 5

    # --- Clustering ---------------------------------------------------------
    kmeans_k: int = 4

    # --- CV-specific --------------------------------------------------------
    cv_max_train_defaults: dict[str, int | None] = field(
        default_factory=lambda: {"fashion_mnist": 30_000, "cifar10": 25_000}
    )
    cv_batch_train: int = 256
    cv_batch_eval: int = 512

    # --- NLP-specific cap (heavy datasets) ---------------------------------
    nlp_max_train_defaults: dict[str, int | None] = field(
        default_factory=lambda: {
            "imdb": 20_000,
            "ag_news": 30_000,
            "yelp_polarity": 20_000,
        }
    )
    nlp_tokenizer: str = "distilbert-base-uncased"
    nlp_max_len: int = 64

    # --- DataLoader --------------------------------------------------------
    dataloader_num_workers: int = 0
    dataloader_pin_memory: bool = False

    # --- CIFAR-10N validation ---------------------------------------------
    run_cifar10n_validation: bool = True
    cifar10n_label_keys: list[str] = field(
        default_factory=lambda: ["aggre_label", "random_label1", "worse_label"]
    )

    # --- Toggles -----------------------------------------------------------
    run_cartography: bool = True
    run_clustering: bool = True
    run_ablations: bool = True
    run_plots: bool = True

    # --- Ablation grids ----------------------------------------------------
    ablation_k_values: list[int] = field(default_factory=lambda: [2, 4, 6, 8, 12])
    ablation_tau_values: list[float] = field(
        default_factory=lambda: [0.01, 0.05, 0.1, 0.3, 1.0]
    )
    ablation_classifiers: list[str] = field(
        default_factory=lambda: ["logreg", "rf", "xgboost", "mlp"]
    )
    ablation_clusterings: list[str] = field(
        default_factory=lambda: ["kmeans_phi", "hdbscan_phi", "kshape", "kmeans_dtw"]
    )
    ablation_similarity: list[str] = field(
        default_factory=lambda: ["tfidf", "sbert", "confusion"]
    )
    ablation_feature_subsets: list[str] = field(
        default_factory=lambda: [
            "p_final_only", "p_mean_only", "F_only",
            "shape_stats", "phi_only", "phi_plus_p_final",
        ]
    )

    # --- Output paths ------------------------------------------------------
    results_root: str = "./results"
    cache_dir: str = "./cache"

    # ---------- Derived helpers ----------
    @property
    def results_dir(self) -> Path:
        p = Path(self.results_root) / self.run_name
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def tables_dir(self) -> Path:
        p = self.results_dir / "tables"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def figures_dir(self) -> Path:
        p = self.results_dir / "figures"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def raw_dir(self) -> Path:
        p = self.results_dir / "raw"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_epochs(self, domain: str) -> tuple[int, int]:
        """Return (trajectory_epochs, final_epochs) for the given domain."""
        if domain == "nlp":
            return self.t_trajectory_nlp, self.t_final_nlp
        return self.t_trajectory_cv, self.t_final_cv

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)


def load_config(path: str | os.PathLike[str] | None = None, **overrides: Any) -> Config:
    """Load a Config from YAML, with optional keyword overrides.

    >>> cfg = load_config("configs/smoke.yaml", seeds=[42])
    """
    data: dict[str, Any] = {}
    if path is not None:
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    data.update(overrides)
    return Config(**data)
