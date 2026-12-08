"""Feature analysis: categorical encoding and feature importance.

Contract (docs/output_spec.md): run_feature_analysis(df, cfg) -> (tables, metrics). The flow
gives this function the scaled processed frame. Random-forest importance does not change
when a feature is scaled, so the same function also runs on the unscaled frame for the
importance chart (charts.py) and gives the same ranking.
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif

from src.pipeline.eda_common import binary_target, clean_float, eda_columns, text_labels

logger = logging.getLogger(__name__)

RANDOM_STATE = 42
MAX_ROWS = 50_000
TOP_N = 5
SAMPLE_ROWS = 10


def _one_hot(df: pd.DataFrame, categorical: list[str]) -> pd.DataFrame:
    """One 0/1 column per category, named '<feature>=<category>'."""
    if not categorical:
        return pd.DataFrame(index=df.index)
    labels = pd.DataFrame({col: text_labels(df[col]) for col in categorical})
    return pd.get_dummies(labels, prefix_sep="=", dtype=int)


def _encoding_mapping(df: pd.DataFrame, categorical: list[str]) -> pd.DataFrame:
    rows = []
    for col in categorical:
        counts = text_labels(df[col]).value_counts().sort_index()
        for code, (category, count) in enumerate(counts.items()):
            rows.append(
                {
                    "feature": col,
                    "category": category,
                    "ordinal_code": code,
                    "one_hot_column": f"{col}={category}",
                    "count": int(count),
                }
            )
    return pd.DataFrame(rows, columns=["feature", "category", "ordinal_code", "one_hot_column", "count"])


def compute_feature_importance(
    df: pd.DataFrame,
    numeric: list[str],
    categorical: list[str],
    target: str | None,
    with_mutual_info: bool = True,
) -> pd.DataFrame | None:
    """Importance of every feature for the two-class target, best first.

    Random forest (100 trees, depth 8) on the numeric columns plus one-hot columns; the
    importance of the one-hot columns is added up per original feature. Mutual information
    is a second opinion that handles non-linear links. Returns None when there is no
    usable target.
    """
    df = df.reset_index(drop=True)
    y, _ = binary_target(df, target)
    columns = list(numeric) + list(categorical)
    if y is None or not columns:
        return None

    data = df.loc[y.index, columns]
    if len(data) > MAX_ROWS:
        keep = data.sample(MAX_ROWS, random_state=RANDOM_STATE).index
        data, y = data.loc[keep], y.loc[keep]
    data = data.reset_index(drop=True)
    y = y.reset_index(drop=True)

    numbers = data[list(numeric)].apply(pd.to_numeric, errors="coerce")
    numbers = numbers.fillna(numbers.median()).fillna(0.0)
    dummies = _one_hot(data, list(categorical))
    encoded = pd.concat([numbers, dummies], axis=1)

    owner = {col: col for col in numeric}
    for col in categorical:
        for name in dummies.columns:
            if name.startswith(f"{col}="):
                owner[name] = col

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        forest = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=RANDOM_STATE, n_jobs=1)
        forest.fit(encoded, y)
    per_column = pd.Series(forest.feature_importances_, index=encoded.columns)
    forest_importance = per_column.groupby(owner).sum().reindex(columns).fillna(0.0)
    if forest_importance.sum() > 0:
        forest_importance = forest_importance / forest_importance.sum()

    table = pd.DataFrame(
        {"type": ["numeric" if col in numeric else "categorical" for col in columns]},
        index=pd.Index(columns, name="feature"),
    )
    table["rf_importance"] = forest_importance.to_numpy()
    table["rf_rank"] = table["rf_importance"].rank(ascending=False, method="first").astype(int)

    if with_mutual_info:
        codes = numbers.copy()
        for col in categorical:
            codes[col] = text_labels(data[col]).astype("category").cat.codes
        discrete = np.array([False] * len(numeric) + [True] * len(categorical))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = mutual_info_classif(
                codes[columns].to_numpy(dtype=float),
                y.to_numpy(),
                discrete_features=discrete,
                random_state=RANDOM_STATE,
            )
        table["mutual_information"] = scores
        table["mi_rank"] = table["mutual_information"].rank(ascending=False, method="first").astype(int)

    table = table.sort_values("rf_rank", kind="stable")
    return table.round({"rf_importance": 4, "mutual_information": 4})


def _variance_fallback(df: pd.DataFrame, numeric: list[str]) -> pd.DataFrame | None:
    """Without a two-class target, rank the numeric features by their share of the variance."""
    if not numeric:
        return None
    variance = df[numeric].apply(pd.to_numeric, errors="coerce").var(ddof=0).fillna(0.0)
    total = variance.sum()
    share = variance / total if total > 0 else variance
    table = pd.DataFrame({"type": "numeric", "variance_share": share.round(4)})
    table.index.name = "feature"
    table = table.sort_values("variance_share", ascending=False, kind="stable")
    table["rank"] = range(1, len(table) + 1)
    return table


def run_feature_analysis(df: pd.DataFrame, cfg: dict) -> tuple[dict, dict]:
    df = df.reset_index(drop=True)
    numeric, categorical, target = eda_columns(df, cfg)
    y, _ = binary_target(df, target)
    tables: dict[str, pd.DataFrame] = {}
    metrics: dict = {
        "target_column": target,
        "feature_count": len(numeric) + len(categorical),
        "top_features": [],
    }

    dummies = _one_hot(df, categorical)
    if categorical:
        tables["encoding_mapping"] = _encoding_mapping(df, categorical)
    sample_parts = [df[numeric].head(SAMPLE_ROWS).round(4), dummies.head(SAMPLE_ROWS)]
    if target is not None:
        sample_parts.append(df[[target]].head(SAMPLE_ROWS))
    sample = pd.concat(sample_parts, axis=1)
    if not sample.empty and len(sample.columns):
        tables["encoded_sample"] = sample
    metrics["encoded_feature_count"] = len(numeric) + int(dummies.shape[1])

    importance = compute_feature_importance(df, numeric, categorical, target)
    if importance is not None:
        metrics["importance_method"] = "random forest (100 trees) and mutual information"
        metrics["rows_used"] = min(len(y), MAX_ROWS)
        score_column = "rf_importance"
    else:
        importance = _variance_fallback(df, numeric)
        metrics["importance_method"] = "variance share (no two-class target found)"
        metrics["rows_used"] = len(df)
        score_column = "variance_share"

    if importance is not None:
        tables["feature_importance"] = importance
        top = importance.head(TOP_N)
        metrics["top_features"] = [str(name) for name in top.index]
        metrics["top_importances"] = [clean_float(v) for v in top[score_column]]
    else:
        logger.info("No features to rank")
    return tables, metrics
