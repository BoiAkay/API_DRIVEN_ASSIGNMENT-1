"""Unit tests for Member 2 preprocessing, validation, imputation, and scaling."""

from __future__ import annotations

import pandas as pd

from src.pipeline.config import load_config
from src.pipeline.ingest import ingest_data
from src.pipeline.preprocess import preprocess_data


def _isolated_cfg(tmp_path) -> dict:
    cfg = load_config()
    cfg["dataset_path"] = cfg["sample_data_path"]
    cfg["processed_data_path"] = str(tmp_path / "processed" / "processed.parquet")
    cfg["tables_dir"] = str(tmp_path / "tables")
    cfg["output_dir"] = str(tmp_path / "outputs")
    return cfg


def test_preprocess_with_nulls_duplicates_and_invalid_age(tmp_path) -> None:
    cfg = _isolated_cfg(tmp_path)
    raw_df, _ = ingest_data(cfg)
    raw_snapshot = raw_df.copy()

    result = preprocess_data(raw_df, cfg)
    processed_df = result["processed_df"]
    unscaled_df = result["unscaled_df"]
    metrics = result["metrics"]
    tables = result["tables"]

    # Input DataFrame must not be mutated in place.
    pd.testing.assert_frame_equal(raw_df, raw_snapshot)

    for key in (
        "rows_in",
        "rows_out",
        "duplicates_removed",
        "invalid_rows_removed",
        "null_count_before",
        "null_count_after",
        "imputation_status",
        "duration_seconds",
    ):
        assert key in metrics

    assert metrics["duplicates_removed"] == 2
    assert metrics["invalid_rows_removed"] == 1  # person_age == 144 > max_age (100)
    assert metrics["rows_out"] == metrics["rows_in"] - 3
    assert metrics["null_count_before"] > 0
    assert metrics["null_count_after"] == 0
    assert metrics["imputation_status"] == "Imputed"

    numeric_cols = cfg["numeric_columns"]
    assert int(processed_df[numeric_cols].isna().sum().sum()) == 0
    assert int(unscaled_df[numeric_cols].isna().sum().sum()) == 0

    # Processed features are Min-Max scaled to [0, 1], while unscaled copy keeps original scale.
    for col in numeric_cols:
        assert processed_df[col].min() >= 0.0
        assert processed_df[col].max() <= 1.0
    assert unscaled_df["person_income"].max() > 1000.0
    assert unscaled_df["person_age"].max() <= 100.0

    # Artifacts written cleanly to disk (Parquet + CSV tables).
    parquet_path = tmp_path / "processed" / "processed.parquet"
    assert parquet_path.is_file()
    reloaded = pd.read_parquet(parquet_path, engine="pyarrow")
    assert len(reloaded) == len(processed_df)

    for expected_table in (
        "summary_stats",
        "data_types",
        "missing_values_before_after",
        "normalization_before_after",
    ):
        assert expected_table in tables
        assert (tmp_path / "tables" / f"{expected_table}.csv").is_file()


def test_preprocess_skips_imputation_when_no_nulls(tmp_path) -> None:
    cfg = _isolated_cfg(tmp_path)
    clean_df = pd.DataFrame(
        {
            "person_age": ["24", "31", "45"],  # stringified numbers to test coercion too
            "person_income": ["45,000", "72,000", "98,000"],
            "person_emp_length": [2.0, 6.0, 14.0],
            "loan_amnt": [6000, 12000, 20000],
            "loan_int_rate": [10.5, 11.2, 8.9],
            "loan_percent_income": [0.13, 0.17, 0.20],
            "cb_person_cred_hist_length": [3, 7, 12],
            "person_home_ownership": ["RENT", "MORTGAGE", "OWN"],
            "loan_intent": ["EDUCATION", "PERSONAL", "VENTURE"],
            "loan_grade": ["B", "B", "A"],
            "cb_person_default_on_file": ["N", "N", "N"],
            "loan_status": [0, 0, 0],
        }
    )

    result = preprocess_data(clean_df, cfg)
    metrics = result["metrics"]

    assert metrics["null_count_before"] == 0
    assert metrics["null_count_after"] == 0
    assert metrics["imputation_status"] == "Not required"
    assert metrics["imputed_by_column"] == {}
    assert pd.api.types.is_numeric_dtype(result["unscaled_df"]["person_age"])
    assert pd.api.types.is_numeric_dtype(result["unscaled_df"]["person_income"])
    assert result["processed_df"]["person_income"].min() == 0.0
    assert result["processed_df"]["person_income"].max() == 1.0
