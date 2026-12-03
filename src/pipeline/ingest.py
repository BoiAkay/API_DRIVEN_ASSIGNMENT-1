"""Data ingestion stage for the automated DataOps pipeline (Member 2).

Reads the configured CSV dataset from disk, validates its schema, measures I/O
metrics, and emits structured log records without downloading data in-loop.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.pipeline.config import normalize_config

logger = logging.getLogger(__name__)


def _expected_columns(cfg: dict[str, Any]) -> list[str]:
    """Collect ordered unique required column names from the normalized config."""
    ordered: list[str] = []
    for col in [
        *(cfg.get("numeric_columns") or []),
        *(cfg.get("categorical_columns") or []),
        *([cfg["target_column"]] if cfg.get("target_column") else []),
    ]:
        if col not in ordered:
            ordered.append(col)
    return ordered


def _validate_schema(df: pd.DataFrame, required_columns: list[str]) -> None:
    """Validate that the ingested DataFrame is non-empty and contains expected columns.

    Args:
        df: DataFrame loaded from the CSV source.
        required_columns: Column names required by configuration.

    Raises:
        ValueError: If the DataFrame has zero rows or is missing required columns.
    """
    if df.empty or len(df.columns) == 0:
        raise ValueError("Ingested dataset is empty; expected at least one data row.")

    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset schema mismatch: missing required columns {missing}. "
            f"Found columns: {list(df.columns)}"
        )


def ingest_data(config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the configured CSV dataset and return the DataFrame with ingestion metrics.

    Args:
        config: Pipeline configuration dictionary (nested or flat layout).

    Returns:
        Tuple of ``(raw_df, metrics)`` where ``metrics`` contains ``rows_in``,
        ``columns``, ``file_size_bytes``, ``load_time_seconds``, and ``schema_valid``
        (plus ``rows`` and ``load_seconds`` aliases for pipeline summary compatibility).

    Raises:
        FileNotFoundError: If ``dataset_path`` is missing or does not exist on disk.
        ValueError: If the CSV fails schema or non-empty validation.
    """
    cfg = normalize_config(config)
    dataset_path_str = cfg.get("dataset_path")
    if not dataset_path_str:
        raise FileNotFoundError("No dataset_path configured for ingestion.")

    dataset_path = Path(dataset_path_str)
    if not dataset_path.is_file():
        logger.error("stage=ingest msg=dataset_file_missing path=%s", dataset_path)
        raise FileNotFoundError(
            f"Dataset file not found at '{dataset_path}'. "
            "Place dataset.csv manually (see data/raw/README.md) or point config to sample data."
        )

    started_at = time.perf_counter()
    file_size_bytes = dataset_path.stat().st_size
    df = pd.read_csv(dataset_path)
    load_time_seconds = round(time.perf_counter() - started_at, 4)

    required_columns = _expected_columns(cfg)
    try:
        _validate_schema(df, required_columns)
    except ValueError as exc:
        logger.error(
            "stage=ingest msg=schema_validation_failed path=%s error=%s",
            dataset_path,
            exc,
        )
        raise

    rows_in = len(df)
    columns = df.shape[1]
    metrics: dict[str, Any] = {
        "rows_in": rows_in,
        "rows": rows_in,
        "columns": columns,
        "file_size_bytes": int(file_size_bytes),
        "load_time_seconds": load_time_seconds,
        "load_seconds": load_time_seconds,
        "schema_valid": True,
    }
    logger.info(
        "stage=ingest msg=ingest_complete path=%s rows_in=%d columns=%d "
        "file_size_bytes=%d load_time_seconds=%.4f schema_valid=%s",
        dataset_path,
        rows_in,
        columns,
        file_size_bytes,
        load_time_seconds,
        True,
    )
    return df, metrics
