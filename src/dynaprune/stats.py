"""Statistical helpers: Wilcoxon signed-rank test on paired score differences."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def paired_wilcoxon(
    bench_df: pd.DataFrame,
    method: str,
    baseline: str = "random",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """For each (dataset, pruning_rate) compute Wilcoxon vs ``baseline``.

    Expects ``bench_df`` with columns:
    ``method, dataset, pruning_rate, seed, test_score``.
    """
    base = bench_df[bench_df["method"] == baseline][
        ["dataset", "pruning_rate", "seed", "test_score"]
    ].rename(columns={"test_score": "score_base"})
    sub = bench_df[bench_df["method"] == method].merge(
        base, on=["dataset", "pruning_rate", "seed"]
    )
    rows = []
    for (ds, p), g in sub.groupby(["dataset", "pruning_rate"]):
        diffs = g["test_score"].values - g["score_base"].values
        try:
            stat, pval = wilcoxon(diffs, zero_method="wilcox")
        except ValueError:
            stat, pval = np.nan, np.nan
        rows.append({
            "method": method,
            "dataset": ds,
            "pruning_rate": p,
            "median_diff": float(np.median(diffs)),
            "wilcoxon_stat": float(stat) if stat is not None else np.nan,
            "p_value": float(pval) if pval is not None else np.nan,
            "significant": bool(pval is not None and not np.isnan(pval) and pval < alpha),
            "n": int(len(diffs)),
        })
    return pd.DataFrame(rows)
