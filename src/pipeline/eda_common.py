"""Shared helpers for the EDA modules (statistics, features, charts, insights).

The four contract functions read the same dataset settings, so the column lookup and the
two-class target handling live here once.
"""
from __future__ import annotations

import math

import pandas as pd

from src.pipeline.config import normalize_config


def eda_columns(df: pd.DataFrame, cfg: dict | None) -> tuple[list[str], list[str], str | None]:
    """Return (numeric columns, categorical columns, target column) that exist in ``df``.

    The names come from ``dataset`` in config/settings.yaml. When none are declared the
    numeric and non-numeric columns are detected from the data.
    """
    settings = normalize_config(cfg or {})
    target = settings.get("target_column")
    target = target if target in df.columns else None
    numeric = [c for c in settings["numeric_columns"] if c in df.columns and c != target]
    if not numeric:
        numeric = [c for c in df.select_dtypes("number").columns if c != target]
    categorical = [c for c in settings["categorical_columns"] if c in df.columns and c != target]
    if not categorical:
        categorical = [
            c for c in df.columns
            if c not in numeric and c != target and not pd.api.types.is_numeric_dtype(df[c])
        ]
    return numeric, categorical, target


def binary_target(df: pd.DataFrame, target: str | None):
    """Return (y, positive_label): the target as 0/1 with NaN rows dropped.

    The larger of the two class values is the positive class (loan_status = 1). Returns
    (None, None) when there is no target or it does not have exactly two classes.
    """
    if target is None or target not in df.columns:
        return None, None
    values = df[target]
    classes = sorted(values.dropna().unique().tolist())
    if len(classes) != 2:
        return None, None
    positive = classes[1]
    valid = values.notna()
    y = (values[valid] == positive).astype(int)
    return y, positive


def clean_float(value, digits: int = 4):
    """Round a number for JSON and CSV output; NaN and inf become None."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return round(number, digits)


def text_labels(series: pd.Series) -> pd.Series:
    """Category labels as text; a missing value becomes the label 'missing'."""
    return series.astype(object).where(series.notna(), "missing").astype(str)


def class_label(value):
    """A class value as a plain int or str for display and JSON (1, not 1.0)."""
    if isinstance(value, str):
        return value
    number = float(value)
    return int(number) if number.is_integer() else number
