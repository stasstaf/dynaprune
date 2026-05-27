"""Minimal end-to-end example.

Trains an auxiliary noise-detector on Banking77 with 5% synthetic noise,
selects a subset, and prints the score of a model retrained on it.
"""

from __future__ import annotations

import logging

from dynaprune.benchmark import run_dataset_seed
from dynaprune.config import Config
from dynaprune.data.nlp import load_nlp_dataset
from dynaprune.utils import detect_device


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = Config(
        run_name="quickstart",
        smoke_test=True,
        nlp_datasets=["banking77"],
        cv_datasets=[],
        pruning_rates=[0.5],
        seeds=[1],
        t_trajectory_nlp=4,
        t_final_nlp=2,
    )
    device = detect_device()
    d = load_nlp_dataset("banking77", max_train_defaults=cfg.nlp_max_train_defaults)
    results = run_dataset_seed(d, seed=1, cfg=cfg, device=device)
    print("\nMethod          | p   | score   | n")
    print("-" * 44)
    for r in results:
        print(f"{r.method:<15} | {r.pruning_rate:.1f} | {r.test_score:.4f}  | {r.keep_size}")


if __name__ == "__main__":
    main()
