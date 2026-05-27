#!/usr/bin/env python3
"""Re-render figures from saved CSV/raw tables without re-running experiments."""

from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd

from dynaprune.config import load_config
from dynaprune.plotting import (
    plot_accuracy_vs_cost,
    plot_delta_vs_random,
    plot_method_curves,
)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%H:%M:%S")
    cfg = load_config(args.config)
    bench_path = cfg.tables_dir / "benchmark_raw.csv"
    if not bench_path.exists():
        print(f"[error] {bench_path} missing — run the benchmark first.")
        return 1
    bench = pd.read_csv(bench_path)

    for ds in sorted(bench["dataset"].unique()):
        fig = plot_method_curves(bench, ds)
        if fig:
            fig.savefig(cfg.figures_dir / f"curves_{ds}.pdf", bbox_inches="tight")
            fig.savefig(cfg.figures_dir / f"curves_{ds}.png", bbox_inches="tight", dpi=200)
    fig = plot_delta_vs_random(bench)
    if fig:
        fig.savefig(cfg.figures_dir / "delta_vs_random.pdf", bbox_inches="tight")
    cost_path = cfg.tables_dir / "compute_cost.csv"
    if cost_path.exists():
        fig = plot_accuracy_vs_cost(bench, pd.read_csv(cost_path), pruning_rate=0.9)
        if fig:
            fig.savefig(cfg.figures_dir / "accuracy_vs_cost.pdf", bbox_inches="tight")
    print(f"Figures saved to {cfg.figures_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
