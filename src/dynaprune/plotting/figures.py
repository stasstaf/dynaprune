"""Figure builders used by ``scripts/make_figures.py``."""

from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .styles import METHOD_RU, METHOD_STYLE


def _select_methods(sub: pd.DataFrame, top_k: int,
                    must_include: Sequence[str]) -> list[str]:
    rank = sub.groupby("method")["test_score"].mean().sort_values(ascending=False)
    chosen = list(dict.fromkeys(list(must_include) + list(rank.index[:top_k])))
    proposed = [m for m in ("fte", "noise_detector") if m in chosen]
    others = [m for m in rank.index if m in chosen and m not in proposed and m != "random"]
    tail = ["random"] if "random" in chosen else []
    return proposed + others + tail


def plot_method_curves(
    bench: pd.DataFrame,
    dataset: str,
    *,
    top_k: int = 3,
    title: str | None = None,
    must_include: Sequence[str] = ("random", "fte", "noise_detector"),
) -> plt.Figure | None:
    """Accuracy vs pruning-rate curves for the requested methods on one dataset."""
    sub = bench[(bench["dataset"] == dataset) & (bench["method"] != "full")]
    if sub.empty:
        return None
    methods = _select_methods(sub, top_k=top_k, must_include=must_include)
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for m in methods:
        g = sub[sub["method"] == m]
        if g.empty:
            continue
        agg = g.groupby("pruning_rate")["test_score"].agg(["mean", "std"]).reset_index()
        style = METHOD_STYLE.get(m, dict(marker="o", lw=1.4, ms=5))
        ax.errorbar(agg["pruning_rate"], agg["mean"], yerr=agg["std"],
                    capsize=3, label=METHOD_RU.get(m, m), **style)
    full = bench[(bench["dataset"] == dataset) & (bench["method"] == "full")]
    if not full.empty:
        ax.axhline(full["test_score"].mean(), color="black", ls="-", lw=0.8,
                   alpha=0.5, label="Full set")
    ax.set_xlabel("Pruning rate $p$")
    ax.set_ylabel("Test score")
    ax.set_title(title or dataset)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_delta_vs_random(bench: pd.DataFrame) -> plt.Figure | None:
    """Horizontal bar chart: average Δ to random per method (averaged over everything)."""
    base = (bench[bench["method"] == "random"]
                  [["dataset", "pruning_rate", "seed", "test_score"]]
                  .rename(columns={"test_score": "score_base"}))
    merged = bench.merge(base, on=["dataset", "pruning_rate", "seed"])
    merged = merged[~merged["method"].isin(["random", "full"])].copy()
    if merged.empty:
        return None
    merged["delta_pp"] = (merged["test_score"] - merged["score_base"]) * 100
    summary = (merged.groupby("method")["delta_pp"]
                      .agg(["mean", "std", "count"]).reset_index()
                      .sort_values("mean"))
    colors = [METHOD_STYLE.get(m, dict(color="gray"))["color"] for m in summary["method"]]
    fig, ax = plt.subplots(figsize=(7, max(3.5, 0.4 * len(summary) + 1)))
    ax.barh(summary["method"], summary["mean"], xerr=summary["std"],
            color=colors, edgecolor="black", capsize=3)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticklabels([METHOD_RU.get(m, m) for m in summary["method"]])
    ax.set_xlabel("Δ to Random, p. p. (mean ± std across all (dataset, p, seed))")
    ax.set_title("Average uplift over Random")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    return fig


def plot_accuracy_vs_cost(
    bench: pd.DataFrame,
    cost_df: pd.DataFrame,
    *,
    pruning_rate: float = 0.9,
    dataset: str | None = None,
) -> plt.Figure | None:
    """Accuracy-vs-compute-cost scatter at fixed ``pruning_rate``.

    The x-axis is categorical (one tick per distinct cost level) so that
    methods clustered at the same cost are visually separated by jitter.
    """
    sub = bench[bench["pruning_rate"] == pruning_rate]
    if dataset is not None:
        sub = sub[sub["dataset"] == dataset]
    sub = sub[sub["method"] != "full"]
    if sub.empty:
        return None
    agg = sub.groupby("method")["test_score"].agg(["mean", "std"]).reset_index()
    merged = agg.merge(cost_df[["method", "total"]], on="method", how="inner")
    if merged.empty:
        return None
    unique_costs = sorted(merged["total"].unique())
    idx = {c: i for i, c in enumerate(unique_costs)}
    merged["x"] = merged["total"].map(idx)
    merged = merged.sort_values(["x", "mean"], ascending=[True, False]).reset_index(drop=True)
    jitter = []
    for _, group in merged.groupby("x"):
        n = len(group)
        jitter.extend([0.0] if n == 1 else np.linspace(-0.25, 0.25, n).tolist())
    merged["x_jit"] = merged["x"] + np.array(jitter)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for _, r in merged.iterrows():
        style = METHOD_STYLE.get(r["method"], dict(color="gray", marker="o"))
        ax.errorbar(r["x_jit"], r["mean"], yerr=r.get("std", 0.0),
                    fmt=style.get("marker", "o"), color=style["color"],
                    markersize=10, markeredgecolor="black",
                    capsize=3)
        ax.annotate(METHOD_RU.get(r["method"], r["method"]),
                    (r["x_jit"], r["mean"]),
                    xytext=(0, 11), textcoords="offset points",
                    ha="center", fontsize=8.5)
    ax.set_xticks(range(len(unique_costs)))
    ax.set_xticklabels([f"{c:.1f}" for c in unique_costs])
    ax.set_xlabel("Total cost, epochs")
    ax.set_ylabel(f"Test score at p={pruning_rate}")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    return fig
