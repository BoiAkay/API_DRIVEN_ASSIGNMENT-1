"""Runs every stage with the stubs, without Prefect, and checks the outputs."""
import json
import logging

import pytest

from src.config import load_config
from src.flows import stages
from src.flows.run_context import RunContext
from src.pipeline import stubs


@pytest.fixture()
def cfg(tmp_path):
    cfg = load_config()
    cfg["paths"]["outputs_dir"] = str(tmp_path / "outputs")
    cfg["paths"]["raw_data"] = str(tmp_path / "missing.csv")  # forces the synthetic data
    cfg["pipeline"]["force_stubs"] = True
    return cfg


def _run_all(ctx):
    df = stages.stage_ingest(ctx)
    df = stages.stage_preprocess(ctx, df)
    stages.stage_statistics(ctx, df)
    stages.stage_features(ctx, df)
    stages.stage_charts(ctx, df)
    stages.stage_insights(ctx)
    return ctx.finish("Completed")


def test_full_run_writes_everything_the_dashboard_needs(cfg, tmp_path):
    ctx = RunContext.create(cfg, logging.getLogger("test"), "happy-run")
    summary = _run_all(ctx)

    latest = tmp_path / "outputs" / "latest"
    data = json.loads((latest / "run_summary.json").read_text())
    for key in ("run_id", "state", "started_at", "ended_at", "duration_seconds", "rows_in",
                "rows_out", "null_count_before", "null_count_after", "imputation_status",
                "top_features", "insights", "charts", "stub_modules", "stage_durations"):
        assert key in data, key
    assert data["state"] == "Completed"
    assert data["imputation_status"] == "Imputed"
    assert data["null_count_after"] == 0
    assert data["charts"] and all((latest / c).exists() for c in data["charts"])
    assert data["insights"]
    assert set(data["stub_modules"]) == set(stubs_called())
    assert any(latest.joinpath("tables").glob("*.csv"))
    assert (latest / "pipeline.log").read_text().count("stage=") > 5

    history = (tmp_path / "outputs" / "run_history.jsonl").read_text().splitlines()
    assert len(history) == 1 and json.loads(history[0])["state"] == "Completed"
    assert summary["duration_seconds"] < 30


def stubs_called():
    return ["ingest_data", "preprocess_data", "run_statistics",
            "run_feature_analysis", "make_charts", "make_insights"]


def test_failed_run_is_recorded_and_latest_is_untouched(cfg, tmp_path, monkeypatch):
    first = RunContext.create(cfg, logging.getLogger("test"), "good-run")
    _run_all(first)
    before = (tmp_path / "outputs" / "latest").resolve()

    def boom(_cfg):
        raise ValueError("dataset not found")

    monkeypatch.setattr(stubs, "ingest_data", boom)
    ctx = RunContext.create(cfg, logging.getLogger("test"), "bad-run")
    with pytest.raises(ValueError):
        stages.stage_ingest(ctx)
    ctx.fail(ValueError("dataset not found"))

    rows = [json.loads(x) for x in (tmp_path / "outputs" / "run_history.jsonl").read_text().splitlines()]
    assert [r["state"] for r in rows] == ["Completed", "Failed"]
    assert "dataset not found" in rows[1]["error"]
    assert set(rows[1]) == set(rows[0])  # a failed line has every history key
    assert rows[1]["rows_in"] is None and rows[1]["imputation_status"] is None
    assert (tmp_path / "outputs" / "latest").resolve() == before
    assert not list((tmp_path / "outputs" / "runs").glob(".*.tmp"))
