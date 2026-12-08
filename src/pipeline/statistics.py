"""EDA statistics: correlations, numeric and categorical associations, binning.

Contract (docs/output_spec.md): run_statistics(df, cfg) -> (tables, metrics). The flow gives
this function the unscaled frame, so every number is in real units. Each table is saved as
tables/<name>.csv; the metrics feed make_insights.
"""
from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from src.pipeline.eda_common import binary_target, class_label, clean_float, eda_columns

BIN_COUNT = 4


def _short_p(value) -> float | None:
    """Keep three significant digits of a p-value (they are often tiny, so do not round to decimals)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return float(f"{number:.3g}")


def _correlation_matrices(df: pd.DataFrame, numeric: list[str]):
    data = df[numeric].astype(float)
    pearson = data.corr(method="pearson")
    spearman = data.corr(method="spearman")
    pearson.index.name = "feature"
    spearman.index.name = "feature"
    return pearson.round(4), spearman.round(4)


def _correlation_pairs(numeric: list[str], pearson: pd.DataFrame, spearman: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {
            "feature_a": a,
            "feature_b": b,
            "pearson": pearson.loc[a, b],
            "spearman": spearman.loc[a, b],
        }
        for a, b in itertools.combinations(numeric, 2)
    ]
    table = pd.DataFrame(rows)
    table["abs_pearson"] = table["pearson"].abs()
    return table.sort_values("abs_pearson", ascending=False, kind="stable", ignore_index=True)


def _target_correlations(df: pd.DataFrame, numeric: list[str], y: pd.Series) -> pd.DataFrame:
    rows = []
    for col in numeric:
        x = df[col].astype(float).reindex(y.index)
        ok = x.notna()
        r = rho = p_value = float("nan")
        if ok.sum() >= 3 and x[ok].nunique() > 1 and y[ok].nunique() > 1:
            r, p_value = stats.pearsonr(x[ok], y[ok])
            rho = stats.spearmanr(x[ok], y[ok])[0]
        rows.append({"feature": col, "pearson_r": r, "spearman_rho": rho, "p_value": p_value})
    table = pd.DataFrame(rows)
    table["abs_pearson_r"] = table["pearson_r"].abs()
    table = table.sort_values("abs_pearson_r", ascending=False, kind="stable", ignore_index=True)
    table["p_value"] = table["p_value"].map(_short_p)
    return table.round({"pearson_r": 4, "spearman_rho": 4, "abs_pearson_r": 4})


def _numeric_vs_categorical(df: pd.DataFrame, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    """One-way ANOVA of each numeric feature across the groups of each categorical feature."""
    rows = []
    for num in numeric:
        for cat in categorical:
            sub = df[[num, cat]].dropna()
            groups = [
                g.to_numpy(dtype=float)
                for _, g in sub.groupby(cat, observed=True)[num]
                if len(g) >= 2
            ]
            if len(groups) < 2:
                continue
            f_stat, p_value = stats.f_oneway(*groups)
            values = np.concatenate(groups)
            grand = values.mean()
            ss_total = float(((values - grand) ** 2).sum())
            ss_between = float(sum(len(g) * (g.mean() - grand) ** 2 for g in groups))
            rows.append(
                {
                    "numeric_feature": num,
                    "categorical_feature": cat,
                    "groups": len(groups),
                    "f_statistic": f_stat,
                    "p_value": p_value,
                    "eta_squared": ss_between / ss_total if ss_total > 0 else float("nan"),
                }
            )
    table = pd.DataFrame(
        rows,
        columns=["numeric_feature", "categorical_feature", "groups", "f_statistic", "p_value", "eta_squared"],
    )
    table = table.sort_values("eta_squared", ascending=False, kind="stable", ignore_index=True)
    table["p_value"] = table["p_value"].map(_short_p)
    return table.round({"f_statistic": 2, "eta_squared": 4})


def _categorical_association(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Chi-square test and Cramer's V for every pair of categorical columns."""
    rows = []
    for a, b in itertools.combinations(columns, 2):
        counts = pd.crosstab(df[a], df[b])
        if min(counts.shape) < 2:
            continue
        chi2, p_value, dof, _ = stats.chi2_contingency(counts, correction=False)
        total = counts.to_numpy().sum()
        v = math.sqrt(chi2 / (total * (min(counts.shape) - 1))) if total else float("nan")
        rows.append(
            {"feature_a": a, "feature_b": b, "chi2": chi2, "dof": int(dof), "p_value": p_value, "cramers_v": v}
        )
    table = pd.DataFrame(
        rows, columns=["feature_a", "feature_b", "chi2", "dof", "p_value", "cramers_v"]
    )
    table = table.sort_values("cramers_v", ascending=False, kind="stable", ignore_index=True)
    table["p_value"] = table["p_value"].map(_short_p)
    return table.round({"chi2": 2, "cramers_v": 4})


def _fmt(value: float) -> str:
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:.2f}".rstrip("0").rstrip(".")


def binning_table(df: pd.DataFrame, numeric: list[str], y: pd.Series | None) -> pd.DataFrame:
    """Quartile bins of every numeric feature with the share of the positive class per bin."""
    rows = []
    for col in numeric:
        x = df[col].astype(float)
        if not x.notna().any():
            continue
        edges = np.unique(np.nanquantile(x.to_numpy(), np.linspace(0, 1, BIN_COUNT + 1)))
        if len(edges) < 2:
            continue
        codes = pd.cut(x, bins=edges, labels=False, include_lowest=True)
        n_bins = len(edges) - 1
        total = int(x.notna().sum())
        rate = y.reindex(x.index) if y is not None else None
        for i in range(n_bins):
            in_bin = codes == i
            label = f"Q{i + 1}"
            if i == 0:
                label += " (lowest)"
            if i == n_bins - 1 and n_bins > 1:
                label += " (highest)"
            row = {
                "feature": col,
                "bin": label,
                "range": f"{_fmt(edges[i])} to {_fmt(edges[i + 1])}",
                "count": int(in_bin.sum()),
                "share_pct": round(100 * in_bin.sum() / total, 2),
            }
            if rate is not None:
                row["positive_rate_pct"] = round(100 * float(rate[in_bin].mean()), 2)
            rows.append(row)
    return pd.DataFrame(rows)


def _target_distribution(df: pd.DataFrame, target: str) -> pd.DataFrame:
    counts = df[target].value_counts(dropna=True).sort_index()
    table = pd.DataFrame({"count": counts, "share_pct": (100 * counts / counts.sum()).round(2)})
    table.index.name = target
    return table


def _first(table: pd.DataFrame, **picks):
    """Return the first row of a sorted table as a plain dict of the requested columns."""
    if table is None or table.empty:
        return None
    row = table.iloc[0]
    return {name: (row[col] if isinstance(row[col], str) else clean_float(row[col])) for name, col in picks.items()}


def run_statistics(df: pd.DataFrame, cfg: dict) -> tuple[dict, dict]:
    df = df.reset_index(drop=True)
    numeric, categorical, target = eda_columns(df, cfg)
    y, positive = binary_target(df, target)
    tables: dict[str, pd.DataFrame] = {}
    metrics: dict = {
        "rows_analysed": len(df),
        "numeric_features": numeric,
        "categorical_features": categorical,
        "target_column": target,
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # constant columns make scipy and pandas warn, not fail

        if len(numeric) >= 2:
            pearson, spearman = _correlation_matrices(df, numeric)
            pairs = _correlation_pairs(numeric, pearson, spearman)
            tables["correlation_pearson"] = pearson
            tables["correlation_spearman"] = spearman
            tables["correlation_pairs"] = pairs.round(4)
            best = _first(pairs.dropna(subset=["pearson"]), a="feature_a", b="feature_b", r="pearson")
            if best:
                metrics["strongest_pair"] = [best["a"], best["b"]]
                metrics["strongest_corr"] = round(best["r"], 3)

        if y is not None:
            metrics["target_positive_label"] = class_label(positive)
            metrics["target_positive_rate"] = clean_float(y.mean())
            tables["target_distribution"] = _target_distribution(df, target)
            if numeric:
                by_target = _target_correlations(df, numeric, y)
                tables["correlation_with_target"] = by_target
                top = _first(by_target.dropna(subset=["pearson_r"]), feature="feature", pearson_r="pearson_r")
                if top:
                    metrics["strongest_target_correlation"] = top

        if numeric and categorical:
            anova = _numeric_vs_categorical(df, numeric, categorical)
            tables["numeric_vs_categorical"] = anova
            top = _first(
                anova.dropna(subset=["eta_squared"]),
                numeric="numeric_feature", categorical="categorical_feature", eta_squared="eta_squared",
            )
            if top:
                metrics["strongest_numeric_categorical"] = top

        assoc_columns = list(categorical) + ([target] if y is not None else [])
        if len(assoc_columns) >= 2:
            assoc = _categorical_association(df, assoc_columns)
            tables["categorical_association"] = assoc
            with_target = assoc[(assoc["feature_a"] == target) | (assoc["feature_b"] == target)] if y is not None else assoc.iloc[0:0]
            among_features = assoc.drop(with_target.index)
            top = _first(among_features.dropna(subset=["cramers_v"]), a="feature_a", b="feature_b", cramers_v="cramers_v")
            if top:
                metrics["strongest_categorical_association"] = {"features": [top["a"], top["b"]], "cramers_v": top["cramers_v"]}
            top = _first(with_target.dropna(subset=["cramers_v"]), a="feature_a", b="feature_b", cramers_v="cramers_v")
            if top:
                other = top["b"] if top["a"] == target else top["a"]
                metrics["strongest_target_association"] = {"feature": other, "cramers_v": top["cramers_v"]}

        if numeric:
            tables["binning_table"] = binning_table(df, numeric, y)

    return tables, metrics
