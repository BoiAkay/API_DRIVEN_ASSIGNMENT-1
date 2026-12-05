"""Unit tests for Member 2 data ingestion module."""

from __future__ import annotations

import pandas as pd
import pytest

from src.pipeline.config import load_config
from src.pipeline.ingest import ingest_data


def test_ingest_valid_sample_dataset() -> None:
    cfg = load_config()
    cfg["dataset_path"] = cfg["sample_data_path"]

    df, metrics = ingest_data(cfg)

    assert not df.empty
    assert metrics["rows_in"] == len(df)
    assert metrics["rows"] == len(df)
    assert metrics["columns"] == df.shape[1]
    assert metrics["file_size_bytes"] > 0
    assert isinstance(metrics["load_time_seconds"], float)
    assert metrics["load_time_seconds"] >= 0.0
    assert metrics["schema_valid"] is True


def test_ingest_missing_file_raises(tmp_path) -> None:
    cfg = load_config()
    cfg["dataset_path"] = str(tmp_path / "does_not_exist.csv")

    with pytest.raises(FileNotFoundError):
        ingest_data(cfg)


def test_ingest_schema_mismatch_raises(tmp_path) -> None:
    bad_csv = tmp_path / "bad_schema.csv"
    pd.DataFrame({"person_age": [25, 30], "person_income": [40000, 50000]}).to_csv(
        bad_csv, index=False
    )

    cfg = load_config()
    cfg["dataset_path"] = str(bad_csv)

    with pytest.raises(ValueError, match="missing required columns"):
        ingest_data(cfg)


def test_ingest_empty_csv_raises(tmp_path) -> None:
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text(
        "person_age,person_income,loan_status\n", encoding="utf-8"
    )

    cfg = {
        "dataset_path": str(empty_csv),
        "numeric_columns": ["person_age", "person_income"],
        "categorical_columns": [],
        "target_column": "loan_status",
    }

    with pytest.raises(ValueError, match="empty"):
        ingest_data(cfg)
