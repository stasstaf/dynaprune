"""Command-line entry point: ``python -m dynaprune.cli``.

Usage::

    dynaprune benchmark --config configs/main.yaml
    dynaprune cifar10n --config configs/main.yaml
    dynaprune figures  --config configs/main.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import load_config


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s :: %(message)s",
        datefmt="%H:%M:%S",
    )


def _cmd_benchmark(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    from .benchmark import run_full_benchmark, aggregate_for_chapter3
    bench = run_full_benchmark(cfg)
    aggregate_for_chapter3(bench, cfg)
    return 0


def _cmd_cifar10n(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    from .validation import run_cifar10n_validation
    run_cifar10n_validation(cfg)
    return 0


def _cmd_figures(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    import pandas as pd
    from .plotting import plot_accuracy_vs_cost, plot_delta_vs_random, plot_method_curves

    bench_path = cfg.tables_dir / "benchmark_raw.csv"
    if not bench_path.exists():
        print(f"[error] {bench_path} not found — run the benchmark first.", file=sys.stderr)
        return 1
    bench = pd.read_csv(bench_path)
    cost_path = cfg.tables_dir / "compute_cost.csv"
    cost = pd.read_csv(cost_path) if cost_path.exists() else None

    for ds in sorted(bench["dataset"].unique()):
        fig = plot_method_curves(bench, ds)
        if fig:
            fig.savefig(cfg.figures_dir / f"curves_{ds}.pdf", bbox_inches="tight")
    fig = plot_delta_vs_random(bench)
    if fig:
        fig.savefig(cfg.figures_dir / "delta_vs_random.pdf", bbox_inches="tight")
    if cost is not None:
        fig = plot_accuracy_vs_cost(bench, cost, pruning_rate=0.9)
        if fig:
            fig.savefig(cfg.figures_dir / "accuracy_vs_cost.pdf", bbox_inches="tight")
    print(f"Figures saved to {cfg.figures_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dynaprune")
    p.add_argument("--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    bench = sub.add_parser("benchmark", help="Run full benchmark")
    bench.add_argument("--config", required=True, help="Path to YAML config")
    bench.set_defaults(fn=_cmd_benchmark)

    cif = sub.add_parser("cifar10n", help="CIFAR-10N transfer validation")
    cif.add_argument("--config", required=True)
    cif.set_defaults(fn=_cmd_cifar10n)

    figs = sub.add_parser("figures", help="Re-render figures from saved tables")
    figs.add_argument("--config", required=True)
    figs.set_defaults(fn=_cmd_figures)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
