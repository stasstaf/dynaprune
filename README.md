# dynaprune

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

**Data pruning via training dynamics** — reproducible implementation of the
methods studied in the master's thesis *"Data selection strategies for
training machine-learning models with minimal quality degradation"*
(ITMO AI Talent Hub, 2026).

The package implements two pruning methods and benchmarks them against five
literature baselines on five NLP and two CV datasets:

* **Forgetting Trim Extremes (FTE)** — symmetric trim of the per-class
  ranking by forgetting count.
* **Noise-detector** — Random Forest trained to distinguish artificially
  noised examples from clean ones using compact spectral features (RFFT
  magnitudes) of the centered training-dynamics trajectory; the resulting
  out-of-fold scores rank the original training set.

A short method overview is in [`docs/method.md`](docs/method.md).

---

## Installation

```bash
git clone https://github.com/stasstaf/dynaprune.git
cd dynaprune
pip install -e .          # core
pip install -e .[dev]     # + pytest, ruff, mypy
pip install -e .[extra]   # + xgboost, sentence-transformers, hdbscan, tslearn
```

Python 3.10 or newer is required (uses PEP 604 union syntax). The package
detects CUDA → MPS (Apple Silicon) → CPU automatically.

## Quick start

```bash
# 30-minute end-to-end smoke test on Banking77 + Fashion-MNIST
dynaprune benchmark --config configs/smoke.yaml

# Full benchmark (5 NLP + 2 CV, 3 seeds, p in {0.5, 0.7, 0.9})
dynaprune benchmark --config configs/main.yaml

# CIFAR-10N transfer validation
dynaprune cifar10n --config configs/main.yaml

# Regenerate figures from saved tables
dynaprune figures --config configs/main.yaml
```

Or run a minimal in-process example:

```bash
python examples/quickstart.py
```

## Project layout

```
src/dynaprune/
├── config.py            # single Config dataclass + YAML loader
├── data/                # NLP + CV + CIFAR-10N dataset loaders
├── models/              # DistilBERT wrapper, SmallCNN
├── training/            # trajectory extraction, final retraining
├── signals/             # forgetting, RFFT spectral, cartography
├── noise.py             # synthetic noise injection
├── selection/           # baselines + FTE + noise-detector
├── clustering.py        # K-means + cluster statistics
├── validation/          # CIFAR-10N transfer validation
├── benchmark.py         # main pipeline + chapter-3 aggregations
├── plotting/            # styles + figure builders
├── stats.py             # Wilcoxon signed-rank
└── cli.py               # `dynaprune` console entry point
configs/                 # smoke.yaml, main.yaml
scripts/                 # standalone driver scripts
tests/                   # pytest suite for the core algorithms
docs/method.md           # method overview
examples/quickstart.py   # 30-line end-to-end demo
```

## Output artefacts

Every run writes to `./results/<run_name>/`:

* `tables/benchmark_raw.csv` — one row per `(dataset, method, p, seed)` with
  `test_score`. All downstream tables and figures are derived from this CSV.
* `tables/final_nlp.csv`, `final_cv.csv`, `method_evolution.csv`,
  `cross_domain.csv`, `cifar10n_validation.csv` — aggregated tables matching
  the corresponding tables in chapter 3 of the thesis.
* `raw/traj_<dataset>_seed<seed>.npz` — full trajectories, noise masks `z`,
  features `phi`, detector scores `s` for the dataset/seed pair. Enables
  recomputing figures or running ablations without touching the GPU.
* `figures/` — PNG/PDF outputs of `scripts/make_figures.py`.

## Reproducing the thesis numbers

The main configuration matches the thesis experiments:

```yaml
nlp_datasets: [banking77, ag_news, cola, rotten_tomatoes, 20_newsgroups]
cv_datasets:  [fashion_mnist, cifar10]
pruning_rates: [0.5, 0.7, 0.9]
seeds: [1, 2, 3]
t_trajectory_nlp: 8;  t_final_nlp: 4
t_trajectory_cv:  6;  t_final_cv:  3
noise_rate_for_detector: 0.05
k_fft: 6
```

Expected runtimes on a single consumer GPU (RTX 3090 / Apple M-series MPS):

| Stage                      | Smoke   | Main    |
| -------------------------- | ------- | ------- |
| Benchmark                  | 15–30 m | 6–12 h  |
| CIFAR-10N validation       | —       | 1–2 h   |
| Figures                    | <1 m    | <1 m    |

## Tests

```bash
pytest -q
```

Tests cover the core deterministic logic (signal extraction, noise injection,
selection quotas, clustering statistics). Heavy training is not exercised
in CI — that's what the `smoke` config is for.

## License

MIT — see [`LICENSE`](LICENSE).

## Citation

If you use this code in academic work, please cite the original thesis:

```bibtex
@mastersthesis{stafievskiy2026dynaprune,
  title  = {Data selection strategies for training machine-learning models with minimal quality degradation},
  author = {Stafievskiy, Stanislav},
  school = {ITMO University, AI Talent Hub},
  year   = {2026},
}
```

## Acknowledgements

The benchmark compares against published methods:

* Toneva et al., "An Empirical Study of Example Forgetting" (ICLR 2019)
* Swayamdipta et al., "Dataset Cartography" (EMNLP 2020)
* Paul et al., "Deep Learning on a Data Diet (EL2N / GraNd)" (NeurIPS 2021)
* Xia et al., "Moderate Coreset" (ICLR 2023)
* Wei et al., "CIFAR-10N: Learning with Noisy Labels Revisited" (ICLR 2022)
