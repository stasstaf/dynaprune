"""dynaprune: data pruning via training dynamics.

A reproducible implementation of two data-pruning methods studied in the
master's thesis "Data selection strategies for training ML models with
minimal quality degradation":

* **Forgetting Trim Extremes (FTE)** — trims both ends of the forgetting-count
  ranking, keeping the central part.
* **Noise-detector** — an auxiliary classifier trained on the synthetic task
  of distinguishing artificially-noised examples from clean ones, using
  compact spectral features of the training-dynamics trajectory.

See :mod:`dynaprune.benchmark` for the main entry point and the README for
a quick-start example.
"""

from .config import Config, load_config

__all__ = ["Config", "load_config", "__version__"]
__version__ = "0.1.0"
