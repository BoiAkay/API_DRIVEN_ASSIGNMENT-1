"""Runs every stage with the real modules (no stubs) and checks the outputs."""
import json
import logging
from pathlib import Path

import pytest

from src.config import load_config
from src.flows import stages
from src.flows.run_context import RunContext

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "credit_risk_dataset.csv"

EDA_TABLES = {
    "correlation_pearson", "correlation_spearman", "correlation_pairs", "correlation_with_target",
    "numeric_vs_categorical", "categorical_association", "binning_table", "target_distribution",
    "encoding_mapping", "encoded_sample", "feature_importance",
}


def _cfg(tmp_path, raw):
    cfg = load_config()
    cfg["paths"]["outputs_dir"] = str(tmp_path / "outputs")
    cfg["paths"]["raw_data"] = str(raw)
    cfg["paths"]["processed_data"] = str(tmp_path / "processed" / "processed.parquet")
    return cfg


def _run_all(ctx):
    df = stages.stage_ingest(ctx)
    df = stages.stage_preprocess(ctx, df)
    stages.stage_statistics(ctx, df)
    stages.stage_features(ctx, df)
    stages.stage_charts(ctx, df)
    stages.stage_insights(ctx)
    return ctx.finish("Completed")


def _check_outputs(tmp_path, summary):
    latest = tmp_path / "outputs" / "latest"
    data = json.loads((latest / "run_summary.json").read_text())

    assert data["state"] == "Completed"
    assert data["stub_modules"] == []  # every module is the real one
    assert 3 <= len(data["insights"]) <= 5
    assert len(data["charts"]) == 9 and all((latest / c).exists() for c in data["charts"])
    assert EDA_TABLES <= {p.stem for p in (latest / "tables").glob("*.csv")}
    assert data["top_features"] and data["module_metrics"]["statistics"]["strongest_pair"]
    assert summary["duration_seconds"] < 60
    return data


def test_sample_file_runs_through_the_real_modules(tmp_path):
    cfg = _cfg(tmp_path, ROOT / "data" / "sample" / "sample_dataset.csv")
    summary = _run_all(RunContext.create(cfg, logging.getLogger("test"), "eda-sample"))
    _check_outputs(tmp_path, summary)


@pytest.mark.skipif(not RAW.exists(), reason="the full dataset is not downloaded here")
def test_full_dataset_runs_inside_the_schedule_interval(tmp_path):
    cfg = _cfg(tmp_path, RAW)
    summary = _run_all(RunContext.create(cfg, logging.getLogger("test"), "eda-full"))
    data = _check_outputs(tmp_path, summary)

    assert data["rows_out"] > 30000
    assert data["top_features"][0] == "loan_percent_income"
    assert data["stage_durations"]["features"] < 30
    assert summary["duration_seconds"] < cfg["schedule"]["interval_seconds"]
