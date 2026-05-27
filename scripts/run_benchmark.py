#!/usr/bin/env python3
"""Run the full benchmark.

Equivalent to ``dynaprune benchmark --config <path>`` once the package is
installed; provided here as a standalone script for environments without the
console-script entry point.
"""

from __future__ import annotations

import argparse
import logging
import sys

from dynaprune.benchmark import aggregate_for_chapter3, run_full_benchmark
from dynaprune.config import load_config


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="YAML config path")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s :: %(message)s",
        datefmt="%H:%M:%S",
    )
    cfg = load_config(args.config)
    bench = run_full_benchmark(cfg)
    aggregate_for_chapter3(bench, cfg)
    print(f"Results in {cfg.results_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
