"""Centralised plotting styles for consistent figures."""

from __future__ import annotations

METHOD_STYLE = {
    "random":         dict(color="gray",    ls="--", marker="x", lw=1.0, ms=5, zorder=1),
    "fte":            dict(color="#d62728", ls="-",  marker="o", lw=2.2, ms=7, zorder=4),
    "noise_detector": dict(color="#1f77b4", ls="-",  marker="s", lw=2.2, ms=7, zorder=5),
    "forgetting_top": dict(color="#2ca02c", ls=":",  marker="^", lw=1.3, ms=5, zorder=2),
    "cartography":    dict(color="#9467bd", ls=":",  marker="v", lw=1.3, ms=5, zorder=2),
    "el2n":           dict(color="#ff7f0e", ls=":",  marker="D", lw=1.3, ms=5, zorder=2),
    "moderate":       dict(color="#8c564b", ls=":",  marker="P", lw=1.3, ms=5, zorder=2),
    "sf_top":         dict(color="#17becf", ls=":",  marker="X", lw=1.3, ms=5, zorder=2),
}

METHOD_RU = {
    "random": "Random",
    "fte": "FTE (ours)",
    "noise_detector": "Noise-detector (ours)",
    "forgetting_top": "Forgetting",
    "cartography": "Cartography",
    "el2n": "EL2N",
    "moderate": "Moderate",
    "sf_top": "SF",
}
