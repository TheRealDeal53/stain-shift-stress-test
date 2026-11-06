"""Plot helpers for stain-shift results (matplotlib).

Colours: a fixed categorical order (blue, orange, aqua, ...) assigned to
series by identity, a single-hue blue ramp for heatmaps, and recessive axes.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


def use_style():
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.labelcolor": INK_2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "legend.frameon": False, "lines.linewidth": 2.0, "lines.markersize": 5,
        "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def _sequential_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("blue_ramp", BLUE_RAMP)


def aggregate_seeds(frames: Sequence[pd.DataFrame], value: str = "accuracy") -> pd.DataFrame:
    """Mean and std of ``value`` over seeds, keyed by shift parameters."""
    keys = ["family", "h_scale", "e_scale", "h_bias", "e_bias", "factor"]
    stacked = pd.concat([f.assign(_seed=i) for i, f in enumerate(frames)])
    return stacked.groupby(keys, as_index=False)[value].agg(["mean", "std"]).fillna({"std": 0})


def plot_robustness_curve(ax, results: Dict[str, Sequence[pd.DataFrame]], family: str = "hematoxylin",
                          value: str = "accuracy", colors: Optional[Dict[str, str]] = None,
                          label_ends: bool = True):
    """Accuracy vs. stain factor for several models, with ±1 std bands over seeds.

    ``results`` maps a series name to that model's per-seed result frames.
    The clean point (factor 1.0) is included in every curve.
    """
    col = {"hematoxylin": "h_scale", "eosin": "e_scale"}.get(family, "factor")
    for i, (name, frames) in enumerate(results.items()):
        agg = aggregate_seeds(frames, value)
        curve = pd.concat([agg[agg.family == family], agg[agg.family == "clean"]]).sort_values(col)
        c = (colors or {}).get(name, SERIES[i % len(SERIES)])
        x, m, s = curve[col].to_numpy(), curve["mean"].to_numpy(), curve["std"].to_numpy()
        ax.fill_between(x, m - s, m + s, color=c, alpha=0.15, linewidth=0)
        ax.plot(x, m, color=c, marker=MARKERS[i % len(MARKERS)], label=name)
    ax.axvline(1.0, color=AXIS, linewidth=1, zorder=0)
    ax.set_xlabel({"h_scale": "Hematoxylin scale α_H", "e_scale": "Eosin scale α_E"}.get(col, f"{family} factor"))
    ax.set_ylabel(value.replace("_", " ").capitalize())
    return ax


def plot_shift_heatmap(ax, frames: Sequence[pd.DataFrame], value: str = "accuracy",
                       vmin: float = 0.0, vmax: float = 1.0, annotate: bool = True):
    """Mean ``value`` over the joint α_H x α_E grid."""
    agg = aggregate_seeds(frames, value)
    joint = agg[agg.family == "joint"].pivot(index="h_scale", columns="e_scale", values="mean")
    joint = joint.sort_index(ascending=False)
    im = ax.imshow(joint.to_numpy(), cmap=_sequential_cmap(), vmin=vmin, vmax=vmax, aspect="equal")
    ax.set_xticks(range(joint.shape[1]), [f"{v:g}" for v in joint.columns])
    ax.set_yticks(range(joint.shape[0]), [f"{v:g}" for v in joint.index])
    ax.set_xlabel("Eosin scale α_E")
    ax.set_ylabel("Hematoxylin scale α_H")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if annotate:
        mid = (vmin + vmax) / 2
        for (r, c), v in np.ndenumerate(joint.to_numpy()):
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="#ffffff" if v > mid else INK)
    return im


def plot_confusion(ax, confusion: np.ndarray, class_names: Sequence[str], normalize: bool = True):
    cm = confusion.astype(float)
    if normalize:
        cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(cm, cmap=_sequential_cmap(), vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for (r, c), v in np.ndenumerate(cm):
        if v >= 0.05:
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="#ffffff" if v > 0.5 else INK)
    return ax


def plot_reliability(ax, tables: Dict[str, pd.DataFrame], colors: Optional[Dict[str, str]] = None):
    """Reliability diagram: mean confidence vs. accuracy per bin (bins with data only)."""
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1, linestyle="--", zorder=0)
    for i, (name, t) in enumerate(tables.items()):
        t = t[t["count"] > 0]
        c = (colors or {}).get(name, SERIES[i % len(SERIES)])
        ax.plot(t.confidence, t.accuracy, color=c, marker=MARKERS[i % len(MARKERS)], label=name)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    return ax
