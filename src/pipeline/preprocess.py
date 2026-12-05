"""Data preprocessing and validation stage for the DataOps pipeline (Member 2).

Performs type inspection and coercion, pre-cleaning missing-value validation,
duplicate and out-of-range row removal, conditional median imputation, Min-Max
scaling (preserving an unscaled copy for EDA), and Parquet/CSV artifact export.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.pipeline.config import normalize_config

logger = logging.getLogger(__name__)


def _select_feature_columns(
    df: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[list[str], list[str]]:
    """Determine numeric feature columns and categorical columns present in ``df``."""
    target = cfg.get("target_column")
    declared_num = [c for c in (cfg.get("numeric_columns") or []) if c in df.columns]
    declared_cat = [c for c in (cfg.get("categorical_columns") or []) if c in df.columns]

    if declared_num:
        numeric_cols = declared_num
    else:
        numeric_cols = [
            c for c in df.select_dtypes(include="number").columns if c != target
        ]

    if declared_cat:
        categorical_cols = declared_cat
    else:
        categorical_cols = [
            c for c in df.columns if c not in numeric_cols and c != target
        ]
    return numeric_cols, categorical_cols


def _coerce_numeric_columns(
    df: pd.DataFrame, numeric_cols: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Coerce stringified numeric columns and produce the ``data_types`` table."""
    dtype_before = df.dtypes.astype(str)
    coerced_flags: dict[str, bool] = {}

    for col in numeric_cols:
        if pd.api.types.is_numeric_dtype(df[col]):
            coerced_flags[col] = False
            continue
        cleaned = (
            df[col]
            .astype("string")
            .str.strip()
            .str.replace(",", "", regex=False)
        )
        df[col] = pd.to_numeric(cleaned, errors="coerce")
        coerced_flags[col] = True
        logger.info(
            "stage=preprocess msg=coerced_numeric_column column=%s from_dtype=%s to_dtype=%s",
            col,
            dtype_before[col],
            df[col].dtype,
        )

    dtype_after = df.dtypes.astype(str)
    records = []
    for col in df.columns:
        role = "numeric" if col in numeric_cols else "categorical_or_target"
        records.append(
            {
                "column": col,
                "role": role,
                "dtype_before": dtype_before[col],
                "dtype_after": dtype_after[col],
                "coerced": coerced_flags.get(col, False),
            }
        )
    data_types_table = pd.DataFrame(records).set_index("column")
    return df, data_types_table


def _compute_missing_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return missing counts and percentages for every column in ``df``."""
    total_rows = max(len(df), 1)
    counts = df.isna().sum().astype(int)
    pcts = (counts / total_rows * 100.0).round(2)
    return pd.DataFrame({"count": counts, "pct": pcts})


def _build_categorical_frequencies(
    df: pd.DataFrame, categorical_cols: list[str]
) -> pd.DataFrame:
    """Compute value counts and percentages across categorical columns."""
    rows: list[dict[str, Any]] = []
    total = max(len(df), 1)
    for col in categorical_cols:
        vc = df[col].fillna("<MISSING>").astype(str).value_counts()
        for val, count in vc.items():
            rows.append(
                {
                    "column": col,
                    "value": val,
                    "count": int(count),
                    "percentage": round(int(count) / total * 100.0, 2),
                }
            )
    if not rows:
        return pd.DataFrame(columns=["column", "value", "count", "percentage"])
    return pd.DataFrame(rows)


def _filter_invalid_rows(
    df: pd.DataFrame, thresholds: dict[str, Any]
) -> tuple[pd.DataFrame, int]:
    """Remove rows violating domain validity rules while keeping NaNs for imputation."""
    mask = pd.Series(True, index=df.index)

    age_col = "person_age" if "person_age" in df.columns else ("age" if "age" in df.columns else None)
    if age_col is not None:
        min_age = thresholds.get("min_age")
        max_age = thresholds.get("max_age")
        if min_age is not None:
            mask &= df[age_col].isna() | (df[age_col] >= float(min_age))
        if max_age is not None:
            mask &= df[age_col].isna() | (df[age_col] <= float(max_age))

    if "person_income" in df.columns and thresholds.get("min_income") is not None:
        min_income = float(thresholds["min_income"])
        mask &= df["person_income"].isna() | (df["person_income"] >= min_income)

    if "person_emp_length" in df.columns and thresholds.get("max_emp_length") is not None:
        max_emp = float(thresholds["max_emp_length"])
        mask &= df["person_emp_length"].isna() | (
            (df["person_emp_length"] >= 0.0) & (df["person_emp_length"] <= max_emp)
        )

    invalid_removed = int((~mask).sum())
    return df.loc[mask].copy(), invalid_removed


def _impute_numeric_columns(
    df: pd.DataFrame, numeric_cols: list[str]
) -> tuple[pd.DataFrame, dict[str, int], str]:
    """Conditionally impute missing numeric values using each column's median."""
    if not numeric_cols:
        return df, {}, "Not required"

    null_counts = df[numeric_cols].isna().sum()
    total_missing = int(null_counts.sum())
    if total_missing == 0:
        logger.info("stage=preprocess msg=imputation_not_required null_count=0")
        return df, {}, "Not required"

    imputed_by_column: dict[str, int] = {}
    for col in numeric_cols:
        missing_in_col = int(null_counts[col])
        if missing_in_col <= 0:
            continue
        median_val = df[col].median()
        if pd.isna(median_val):
            raise ValueError(
                f"Cannot impute column '{col}' with median because all values are missing."
            )
        df[col] = df[col].fillna(float(median_val))
        imputed_by_column[col] = missing_in_col

    logger.info(
        "stage=preprocess msg=imputation_applied status=Imputed imputed_by_column=%s",
        imputed_by_column,
    )
    return df, imputed_by_column, "Imputed"


def _scale_numeric_features(
    df: pd.DataFrame, numeric_cols: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply Min-Max [0, 1] scaling and return scaled DataFrame plus comparison table."""
    if not numeric_cols:
        empty_norm = pd.DataFrame(
            columns=[
                "min_before",
                "max_before",
                "mean_before",
                "std_before",
                "min_after",
                "max_after",
                "mean_after",
                "std_after",
            ]
        )
        return df, empty_norm

    before_stats = {
        col: {
            "min_before": float(df[col].min()),
            "max_before": float(df[col].max()),
            "mean_before": round(float(df[col].mean()), 4),
            "std_before": round(float(df[col].std(ddof=1) if len(df) > 1 else 0.0), 4),
        }
        for col in numeric_cols
    }

    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    scaled_values = scaler.fit_transform(df[numeric_cols].astype(float))
    scaled_values = np.clip(scaled_values, 0.0, 1.0)
    df[numeric_cols] = scaled_values

    rows = []
    for col in numeric_cols:
        row = dict(before_stats[col])
        row.update(
            {
                "column": col,
                "min_after": float(df[col].min()),
                "max_after": float(df[col].max()),
                "mean_after": round(float(df[col].mean()), 4),
                "std_after": round(float(df[col].std(ddof=1) if len(df) > 1 else 0.0), 4),
            }
        )
        rows.append(row)

    norm_table = pd.DataFrame(rows).set_index("column")
    return df, norm_table


def _save_artifacts(
    processed_df: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    processed_path: Path,
    tables_dir: Path,
) -> None:
    """Persist processed Parquet dataframe and preprocessing CSV summary tables."""
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    processed_df.to_parquet(processed_path, engine="pyarrow", index=False)

    tables_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        keep_index = not isinstance(table.index, pd.RangeIndex)
        table.to_csv(tables_dir / f"{name}.csv", index=keep_index)


def preprocess_data(raw_df: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    """Clean, validate, conditionally impute, and Min-Max normalize raw input data.

    Args:
        raw_df: Raw DataFrame produced by ``ingest_data``.
        config: Pipeline configuration dictionary (nested or flat layout).

    Returns:
        Structured dictionary containing:
            - ``processed_df``: Cleaned and Min-Max scaled DataFrame.
            - ``unscaled_df``: Cleaned DataFrame prior to scaling for EDA charts.
            - ``metrics``: Scalar metrics dict (``rows_in``, ``rows_out``,
              ``duplicates_removed``, ``invalid_rows_removed``, ``null_count_before``,
              ``null_count_after``, ``imputed_by_column``, ``imputation_status``,
              ``normalization_method``, ``duration_seconds``).
            - ``tables``: Dictionary of DataFrames saved as CSV artifacts.

    Raises:
        ValueError: If ``raw_df`` is empty or all rows are filtered out.
        RuntimeError: If any missing numeric values remain after preprocessing.
    """
    if raw_df.empty:
        raise ValueError("Cannot preprocess an empty DataFrame.")

    started_at = time.perf_counter()
    cfg = normalize_config(config)
    df = raw_df.copy()
    rows_in = len(df)

    numeric_cols, categorical_cols = _select_feature_columns(df, cfg)
    df, data_types_table = _coerce_numeric_columns(df, numeric_cols)

    missing_before_df = _compute_missing_frame(df)
    null_count_before = int(
        missing_before_df.loc[numeric_cols, "count"].sum() if numeric_cols else 0
    )

    summary_stats = (
        df[numeric_cols].describe().T.round(4)
        if numeric_cols
        else pd.DataFrame()
    )
    categorical_freq = _build_categorical_frequencies(df, categorical_cols)

    df = df.drop_duplicates().copy()
    duplicates_removed = rows_in - len(df)

    df, invalid_rows_removed = _filter_invalid_rows(
        df, cfg.get("validation_thresholds") or {}
    )
    if df.empty:
        raise ValueError("All rows were removed during duplicate and validity filtering.")

    logger.info(
        "stage=preprocess msg=rows_cleaned rows_in=%d duplicates_removed=%d "
        "invalid_rows_removed=%d rows_remaining=%d",
        rows_in,
        duplicates_removed,
        invalid_rows_removed,
        len(df),
    )

    df, imputed_by_column, imputation_status = _impute_numeric_columns(df, numeric_cols)

    null_count_after = int(df[numeric_cols].isna().sum().sum()) if numeric_cols else 0
    if null_count_after != 0:
        raise RuntimeError(
            f"Numeric missing-value validation failed: {null_count_after} nulls remain."
        )

    missing_after_df = _compute_missing_frame(df)
    missing_values_table = pd.DataFrame(
        {
            "missing_before": missing_before_df["count"],
            "missing_pct_before": missing_before_df["pct"],
            "missing_after": missing_after_df["count"],
            "missing_pct_after": missing_after_df["pct"],
            "imputed_count": [imputed_by_column.get(col, 0) for col in df.columns],
        },
        index=df.columns,
    )
    missing_values_table.index.name = "column"

    unscaled_df = df.copy()
    processed_df, normalization_table = _scale_numeric_features(df.copy(), numeric_cols)

    tables: dict[str, pd.DataFrame] = {
        "summary_stats": summary_stats,
        "data_types": data_types_table,
        "missing_values_before_after": missing_values_table,
        "normalization_before_after": normalization_table,
    }
    if not categorical_freq.empty:
        tables["categorical_frequencies"] = categorical_freq

    processed_path = Path(cfg["processed_data_path"])
    tables_dir = Path(cfg.get("tables_dir") or (processed_path.parent / "tables"))
    _save_artifacts(processed_df, tables, processed_path, tables_dir)

    duration_seconds = round(time.perf_counter() - started_at, 4)
    metrics: dict[str, Any] = {
        "rows_in": rows_in,
        "rows_out": len(processed_df),
        "duplicates_removed": int(duplicates_removed),
        "invalid_rows_removed": int(invalid_rows_removed),
        "null_count_before": null_count_before,
        "null_count_after": null_count_after,
        "imputed_by_column": imputed_by_column,
        "imputation_status": imputation_status,
        "normalization_method": "min-max",
        "duration_seconds": duration_seconds,
    }
    logger.info(
        "stage=preprocess msg=preprocess_complete rows_in=%d rows_out=%d "
        "null_count_before=%d null_count_after=%d imputation_status=%s duration_seconds=%.4f",
        metrics["rows_in"],
        metrics["rows_out"],
        metrics["null_count_before"],
        metrics["null_count_after"],
        imputation_status,
        duration_seconds,
    )
    return {
        "processed_df": processed_df,
        "unscaled_df": unscaled_df,
        "metrics": metrics,
        "tables": tables,
    }
