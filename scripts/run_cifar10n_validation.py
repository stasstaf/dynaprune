#!/usr/bin/env python3
"""Run CIFAR-10N transfer validation."""

from __future__ import annotations

import argparse
import logging
import sys

from dynaprune.config import load_config
from dynaprune.validation import run_cifar10n_validation


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s :: %(message)s",
        datefmt="%H:%M:%S",
    )
    cfg = load_config(args.config)
    run_cifar10n_validation(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
