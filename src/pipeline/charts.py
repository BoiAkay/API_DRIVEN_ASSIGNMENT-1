"""EDA charts: target balance, distributions, correlations, target rates, importance.

Contract (docs/output_spec.md): make_charts(df, cfg, out_dir) -> list of PNG paths. The flow
gives this function the unscaled frame, so every axis is in real units. Charts are small
(about 700 x 500 px) so one run stays well inside the schedule interval. A chart that
cannot be built is logged and skipped; the other charts are still written.
"""
from __future__ import annotations

import itertools
import logging
import math
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from src.pipeline.eda_common import binary_target, class_label, eda_columns, text_labels
from src.pipeline.features import compute_feature_importance
from src.pipeline.statistics import binning_table

logger = logging.getLogger(__name__)

DPI = 90
SCATTER_ROWS = 3000
MAX_CATEGORIES = 8
MAX_WHOLE_BINS = 60  # up to this many whole numbers get one histogram bar each
BLUE, RED, ORANGE, GREY = "#4C78A8", "#E45756", "#F58518", "#9D9D9D"
RC = {
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
}


class _Data:
    """The columns, the target and the sample every chart builder works with."""

    def __init__(self, df: pd.DataFrame, cfg: dict):
        self.df = df.reset_index(drop=True)
        self.numeric, self.categorical, self.target = eda_columns(self.df, cfg)
        self.y, self.positive = binary_target(self.df, self.target)
        self.classes = (
            sorted(self.df[self.target].dropna().unique().tolist()) if self.y is not None else []
        )

    @property
    def rate_label(self) -> str:
        return f"% with {self.target} = {class_label(self.positive)}"


def _grid(count: int, ncols: int = 3, width: float = 3.1, height: float = 2.5):
    ncols = max(1, min(ncols, count))
    nrows = math.ceil(count / ncols)
    fig = Figure(figsize=(width * ncols, height * nrows), layout="constrained")
    axes = fig.subplots(nrows, ncols, squeeze=False).ravel()
    for ax in axes[count:]:
        ax.set_visible(False)
    return fig, axes[:count]


def _tidy_ticks(axis, upper: float) -> None:
    """Few ticks, with thousands separators for big numbers, so labels do not run into each other."""
    axis.set_major_locator(MaxNLocator(nbins=4))
    if upper >= 1000:
        axis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))


def _is_whole(values) -> bool:
    array = np.asarray(values, dtype=float)
    array = array[~np.isnan(array)]
    return bool(len(array)) and bool(np.allclose(array, np.round(array)))


def _histogram_bins(x: pd.Series):
    """30 bins, or one bar per whole number when the values are whole numbers in a short range."""
    if len(x) and _is_whole(x) and x.max() - x.min() <= MAX_WHOLE_BINS:
        return np.arange(x.min() - 0.5, x.max() + 1.5)
    return 30


def _target_balance(d: _Data):
    if d.y is None:
        return None
    counts = d.df[d.target].value_counts().sort_index()
    total = counts.sum()
    fig = Figure(figsize=(5.2, 3.6), layout="constrained")
    ax = fig.subplots()
    labels = [f"{d.target} = {class_label(value)}" for value in counts.index]
    bars = ax.bar(labels, counts.to_numpy(), color=[BLUE, RED][: len(counts)])
    ax.bar_label(
        bars,
        labels=[f"{n:,}\n({100 * n / total:.1f}%)" for n in counts.to_numpy()],
        padding=2,
    )
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_ylabel("Rows")
    ax.set_title("Target balance")
    ax.grid(False, axis="x")
    return fig


def _numeric_distributions(d: _Data):
    if not d.numeric:
        return None
    fig, axes = _grid(len(d.numeric))
    for ax, col in zip(axes, d.numeric):
        x = d.df[col].dropna().astype(float)
        if len(x):
            x = x[x <= x.quantile(0.99)]
        ax.hist(x, bins=_histogram_bins(x), color=BLUE)
        _tidy_ticks(ax.xaxis, float(x.max()) if len(x) else 0.0)
        ax.set_title(col)
        ax.set_ylabel("Rows")
    fig.suptitle("Numeric features (values above the 99th percentile are not shown)", fontsize=10)
    return fig


def _categorical_counts(d: _Data):
    if not d.categorical:
        return None
    fig, axes = _grid(len(d.categorical))
    for ax, col in zip(axes, d.categorical):
        counts = text_labels(d.df[col]).value_counts().head(MAX_CATEGORIES).sort_values()
        ax.barh(counts.index, counts.to_numpy(), color=BLUE)
        ax.set_title(col)
        ax.set_xlabel("Rows")
        _tidy_ticks(ax.xaxis, float(counts.max()))
        ax.grid(False, axis="y")
    fig.suptitle("Categorical features: rows per category", fontsize=10)
    return fig


def _correlation_heatmap(d: _Data):
    if len(d.numeric) < 2:
        return None
    n = len(d.numeric)
    corr = d.df[d.numeric].astype(float).corr()
    size = max(4.6, 0.72 * n + 1.8)
    fig = Figure(figsize=(size + 0.8, size), layout="constrained")
    ax = fig.subplots()
    image = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(n), d.numeric, rotation=45, ha="right")
    ax.set_yticks(range(n), d.numeric)
    ax.grid(False)
    for i in range(n):
        for j in range(n):
            value = corr.iat[i, j]
            if pd.notna(value):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(value) > 0.6 else "black")
    fig.colorbar(image, ax=ax, shrink=0.8, label="Pearson r")
    ax.set_title("Correlation of the numeric features")
    return fig


def _numeric_by_target(d: _Data):
    if d.y is None or not d.numeric:
        return None
    fig, axes = _grid(len(d.numeric))
    for ax, col in zip(axes, d.numeric):
        groups = [d.df.loc[d.df[d.target] == c, col].dropna().astype(float) for c in d.classes]
        box = ax.boxplot(groups, widths=0.6, showfliers=False, patch_artist=True,
                         medianprops={"color": "black"})
        for patch, color in zip(box["boxes"], [BLUE, RED]):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        ax.set_xticks(range(1, len(d.classes) + 1), [str(class_label(c)) for c in d.classes])
        ax.set_xlabel(d.target)
        ax.set_title(col)
        ax.grid(False, axis="x")
    fig.suptitle("Numeric features by target class (outliers not shown)", fontsize=10)
    return fig


def _rate_by_category(d: _Data):
    if d.y is None or not d.categorical:
        return None
    overall = 100 * float(d.y.mean())
    fig, axes = _grid(len(d.categorical))
    for ax, col in zip(axes, d.categorical):
        labels = text_labels(d.df.loc[d.y.index, col])
        top = labels.value_counts().head(MAX_CATEGORIES).index
        rate = (100 * d.y.groupby(labels).mean()).reindex(top).sort_values()
        ax.barh(rate.index, rate.to_numpy(), color=RED)
        ax.axvline(overall, color="black", linestyle="--", linewidth=1)
        ax.set_title(col)
        ax.set_xlabel(d.rate_label)
        ax.grid(False, axis="y")
    fig.suptitle(f"Target rate by category (dashed line = overall {overall:.1f}%)", fontsize=10)
    return fig


def _rate_by_quartile(d: _Data):
    if d.y is None or not d.numeric:
        return None
    table = binning_table(d.df, d.numeric, d.y)
    if table.empty or "positive_rate_pct" not in table:
        return None
    overall = 100 * float(d.y.mean())
    features = list(dict.fromkeys(table["feature"]))
    fig, axes = _grid(len(features))
    for ax, col in zip(axes, features):
        part = table[table["feature"] == col]
        ax.bar([b.split(" ")[0] for b in part["bin"]], part["positive_rate_pct"], color=ORANGE)
        ax.axhline(overall, color="black", linestyle="--", linewidth=1)
        ax.set_title(col)
        ax.set_ylabel(d.rate_label)
        ax.grid(False, axis="x")
    fig.suptitle(
        f"Target rate by quartile of each numeric feature (dashed line = overall {overall:.1f}%)",
        fontsize=10,
    )
    return fig


def _strongest_pair(d: _Data):
    if len(d.numeric) < 2:
        return None
    corr = d.df[d.numeric].astype(float).corr()
    best, best_r = None, 0.0
    for a, b in itertools.combinations(d.numeric, 2):
        r = corr.loc[a, b]
        if pd.notna(r) and abs(r) >= abs(best_r):
            best, best_r = (a, b), float(r)
    return (best, best_r) if best else None


def _scatter_strongest_pair(d: _Data):
    found = _strongest_pair(d)
    if found is None:
        return None
    (a, b), r = found
    sample = d.df.sample(min(len(d.df), SCATTER_ROWS), random_state=42)
    rng = np.random.default_rng(42)
    spread = {col: _is_whole(sample[col]) for col in (a, b)}  # whole numbers would pile up on a grid
    x = sample[a].to_numpy(dtype=float) + (rng.uniform(-0.35, 0.35, len(sample)) if spread[a] else 0)
    y = sample[b].to_numpy(dtype=float) + (rng.uniform(-0.35, 0.35, len(sample)) if spread[b] else 0)
    fig = Figure(figsize=(5.6, 4.0), layout="constrained")
    ax = fig.subplots()
    if d.y is not None:
        for value, color in zip(d.classes, [BLUE, RED]):
            mask = (sample[d.target] == value).to_numpy()
            ax.scatter(x[mask], y[mask], s=6, alpha=0.4, color=color,
                       label=f"{d.target} = {class_label(value)}")
        ax.legend(markerscale=2, loc="best")
    else:
        ax.scatter(x, y, s=6, alpha=0.4, color=BLUE)
    note = "\n(whole numbers are spread slightly so the points do not hide each other)"
    ax.set_xlabel(a + (note if spread[a] or spread[b] else ""))
    ax.set_ylabel(b)
    ax.set_title(f"Strongest correlated pair (r = {r:.2f})")
    return fig


def _feature_importance(d: _Data):
    table = compute_feature_importance(d.df, d.numeric, d.categorical, d.target, with_mutual_info=False)
    if table is None:
        return None
    top = table.head(10).iloc[::-1]
    colors = [BLUE if kind == "numeric" else ORANGE for kind in top["type"]]
    fig = Figure(figsize=(6.0, 0.38 * len(top) + 1.6), layout="constrained")
    ax = fig.subplots()
    bars = ax.barh(top.index, top["rf_importance"].to_numpy(), color=colors)
    ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
    ax.set_xlim(0, float(top["rf_importance"].max()) * 1.15 or 1)
    ax.set_xlabel("Random forest importance (sums to 1 over all features)")
    ax.set_title(f"Feature importance for {d.target}")
    ax.grid(False, axis="y")
    ax.legend(handles=[Patch(color=BLUE, label="numeric"), Patch(color=ORANGE, label="categorical")],
              loc="lower right")
    return fig


BUILDERS = [
    ("01_target_balance", _target_balance),
    ("02_numeric_distributions", _numeric_distributions),
    ("03_categorical_counts", _categorical_counts),
    ("04_correlation_heatmap", _correlation_heatmap),
    ("05_numeric_by_target", _numeric_by_target),
    ("06_target_rate_by_category", _rate_by_category),
    ("07_target_rate_by_quartile", _rate_by_quartile),
    ("08_scatter_strongest_pair", _scatter_strongest_pair),
    ("09_feature_importance", _feature_importance),
]


def make_charts(df: pd.DataFrame, cfg: dict, out_dir: Path) -> list[str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = _Data(df, cfg)
    paths: list[str] = []
    for name, builder in BUILDERS:
        try:
            with mpl.rc_context(RC):
                fig = builder(data)
                if fig is None:
                    continue
                path = out_dir / f"{name}.png"
                fig.savefig(path, dpi=DPI)
            paths.append(str(path))
        except Exception:  # one broken chart must not stop the run
            logger.exception("Chart %s was skipped", name)
    return paths
