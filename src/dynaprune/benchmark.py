"""Main benchmark runner.

For every (dataset, seed) pair:

1. Inject synthetic noise into the labels with ``rho = config.noise_rate_for_detector``.
2. Train an auxiliary model on noised labels for ``T_trajectory`` epochs and
   record per-example p_true(t) trajectories against the *true* labels.
3. Compute RFFT features ``phi_i`` of those trajectories.
4. Train the noise-detector via stratified K-fold CV; obtain OOF scores ``s_i``.
5. For each pruning rate ``p`` and each method, select a subset and retrain
   a fresh model on that subset to measure test-set score.

All intermediate artefacts (trajectories, masks, features, scores) are
persisted to ``raw/`` for later figure generation without re-running the
expensive pieces.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from .config import Config
from .data.cv import load_cv_dataset
from .data.nlp import load_nlp_dataset
from .noise import inject_uniform_other
from .selection import (
    select_cartography,
    select_el2n,
    select_forgetting_top,
    select_fte,
    select_moderate,
    select_noise_detector,
    select_random_stratified,
)
from .signals.spectral import rfft_features
from .training import extract_trajectories, train_eval_on_subset
from .utils import detect_device, save_json, set_seed

logger = logging.getLogger(__name__)


@dataclass
class ExpResult:
    dataset: str
    domain: str
    method: str
    pruning_rate: float
    seed: int
    test_score: float
    keep_size: int
    extra: dict[str, Any] = field(default_factory=dict)


def _all_method_selections(traj, phi: np.ndarray, z: np.ndarray,
                           keep_size: int, seed: int):
    """Compute subsets for every benchmarked method.

    Returns (subsets_dict, s_noise_detector, detector_metrics).
    """
    subsets: dict[str, np.ndarray] = {}
    subsets["random"] = select_random_stratified(traj.labels, keep_size, seed=seed)
    subsets["forgetting_top"] = select_forgetting_top(traj, keep_size, seed=seed)
    subsets["fte"] = select_fte(traj, keep_size, seed=seed)
    subsets["cartography"] = select_cartography(traj, keep_size, category="ambiguous", seed=seed)
    subsets["el2n"] = select_el2n(traj, keep_size, seed=seed)
    subsets["moderate"] = select_moderate(traj, phi, keep_size, seed=seed)
    chosen, s, det_metrics = select_noise_detector(traj, phi, z, keep_size, seed=seed)
    subsets["noise_detector"] = chosen
    return subsets, s, det_metrics


def _load(name: str, cfg: Config) -> dict:
    if name in cfg.cv_max_train_defaults:
        return load_cv_dataset(name, cache_dir=cfg.cache_dir,
                               max_train_defaults=cfg.cv_max_train_defaults)
    return load_nlp_dataset(name, max_train_defaults=cfg.nlp_max_train_defaults)


def run_dataset_seed(d: dict, seed: int, cfg: Config, device: torch.device) -> list[ExpResult]:
    """Run the full per-(dataset, seed) pipeline and return one row per (method, p)."""
    set_seed(seed)
    n = len(d["train_labels"])

    # 1. Noise injection
    labels_noisy, z = inject_uniform_other(
        d["train_labels"], d["num_classes"], rho=cfg.noise_rate_for_detector, seed=seed
    )
    # 2. Trajectories
    traj = extract_trajectories(d, cfg, device, labels_for_training=labels_noisy, seed=seed)
    # 3. Spectral features
    phi = rfft_features(traj.p_true, k=cfg.k_fft)

    results: list[ExpResult] = []

    # Full-set upper bound (per seed)
    full_score = train_eval_on_subset(d, np.arange(n), cfg, device, seed=seed)
    results.append(ExpResult(d["name"], d["domain"], "full", 0.0, seed,
                             full_score, n))

    # 4-5. For each pruning rate × method
    for p in cfg.pruning_rates:
        keep_size = int(round(n * (1 - p)))
        subsets, s_nd, det_metrics = _all_method_selections(traj, phi, z, keep_size, seed)
        for method, subset_idx in subsets.items():
            score = train_eval_on_subset(d, subset_idx, cfg, device, seed=seed)
            extra: dict[str, Any] = {}
            if method == "noise_detector":
                extra = {f"detector_{k}": v for k, v in det_metrics.items()}
            results.append(ExpResult(
                d["name"], d["domain"], method, p, seed, score, len(subset_idx), extra,
            ))

    # Persist raw artefacts for later figure generation.
    np.savez(
        cfg.raw_dir / f"traj_{d['name']}_seed{seed}.npz",
        p_true=traj.p_true, correct=traj.correct, labels=traj.labels,
        z=z, phi=phi, s=s_nd,
    )

    return results


def run_full_benchmark(cfg: Config) -> pd.DataFrame:
    """Run the full benchmark across all configured datasets, seeds and rates."""
    device = detect_device()
    logger.info("Device: %s", device)
    save_json(cfg.to_dict(), cfg.results_dir / "config.json")

    all_rows: list[ExpResult] = []
    datasets = list(cfg.nlp_datasets) + list(cfg.cv_datasets)
    for ds in tqdm(datasets, desc="datasets"):
        d = _load(ds, cfg)
        for seed in cfg.seeds:
            logger.info("=== %s | seed=%d ===", ds, seed)
            all_rows.extend(run_dataset_seed(d, seed, cfg, device))

    df = pd.DataFrame([r.__dict__ for r in all_rows])
    df.to_csv(cfg.tables_dir / "benchmark_raw.csv", index=False)
    return df


# ----------------------------------------------------------------------------
# Aggregations used by chapter-3 tables
# ----------------------------------------------------------------------------

def aggregate_for_chapter3(bench: pd.DataFrame, cfg: Config) -> dict[str, pd.DataFrame]:
    """Produce all CSV tables consumed by ``chapter3.tex``."""
    out: dict[str, pd.DataFrame] = {}

    def per_domain(domain: str) -> pd.DataFrame:
        sub = bench[bench["domain"] == domain]
        return (sub.groupby(["method", "pruning_rate"])["test_score"]
                    .agg(["mean", "std", "count"]).reset_index())

    out["final_nlp"] = per_domain("nlp")
    out["final_cv"] = per_domain("cv")

    # Delta-to-random per seed (paired)
    base = (bench[bench["method"] == "random"]
                  [["dataset", "pruning_rate", "seed", "test_score"]]
                  .rename(columns={"test_score": "score_base"}))
    merged = bench.merge(base, on=["dataset", "pruning_rate", "seed"])
    merged = merged[~merged["method"].isin(["random", "full"])].copy()
    merged["delta"] = (merged["test_score"] - merged["score_base"]) * 100

    name_map = {"forgetting_top": "Forgetting top", "fte": "FTE",
                "noise_detector": "Noise-detector"}
    stage = merged[merged["method"].isin(name_map.keys())].copy()
    stage["stage"] = stage["method"].map(name_map)
    out["method_evolution"] = stage.groupby("stage")["delta"].agg(["mean", "std"]).reset_index()
    out["cross_domain"] = (merged.groupby(["domain", "method"])["delta"]
                                   .agg(["mean", "std"]).reset_index())

    # Save everything
    for name, df in out.items():
        df.to_csv(cfg.tables_dir / f"{name}.csv", index=False)
    return out
