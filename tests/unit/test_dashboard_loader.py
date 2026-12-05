"""Unit tests for the resilient Streamlit dashboard data loader."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from src.dashboard.loader import (
    compute_pipeline_status,
    load_pipeline_log,
    load_run_history,
    load_run_summary,
    load_table,
)


def test_loader_handles_missing_files_gracefully(tmp_path) -> None:
    summary, warning = load_run_summary(tmp_path)
    history, skipped = load_run_history(tmp_path)
    log_lines = load_pipeline_log(tmp_path)
    table = load_table(tmp_path, "missing_values_before_after.csv")
    status = compute_pipeline_status(summary, history)

    assert summary is None
    assert warning is not None
    assert history == []
    assert skipped == 0
    assert log_lines == []
    assert table is None
    assert status["latest_state"] == "Waiting for first run"
    assert status["success_rate_pct"] is None


def test_loader_handles_malformed_json_and_partial_history(tmp_path) -> None:
    latest = tmp_path / "latest"
    latest.mkdir(parents=True)
    (latest / "run_summary.json").write_text("{corrupt json", encoding="utf-8")
    (tmp_path / "run_history.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"run_id": "r1", "state": "Completed", "started_at": "2026-12-01T10:00:00+00:00"}),
                "not-valid-json",
                json.dumps([1, 2, 3]),  # valid JSON, wrong type
                json.dumps({"run_id": "r2", "state": "Failed", "started_at": "2026-12-01T10:02:00+00:00"}),
            ]
        ),
        encoding="utf-8",
    )

    summary, warning = load_run_summary(tmp_path)
    history, skipped = load_run_history(tmp_path, limit=50)
    status = compute_pipeline_status(summary, history)

    assert summary is None
    assert "Could not parse" in (warning or "")
    assert len(history) == 2
    assert skipped == 2
    assert status["latest_state"] == "Failed"
    assert status["success_rate_pct"] == 50.0


def test_loader_parses_valid_outputs_and_computes_next_due(tmp_path) -> None:
    latest = tmp_path / "latest"
    tables = latest / "tables"
    tables.mkdir(parents=True)

    summary_payload = {
        "run_id": "clean-fox",
        "state": "Completed",
        "started_at": "2026-12-01T12:00:00+00:00",
        "schedule_interval_seconds": 120,
    }
    (latest / "run_summary.json").write_text(json.dumps(summary_payload), encoding="utf-8")
    (latest / "pipeline.log").write_text(
        "\n".join(f"line-{i}" for i in range(70)), encoding="utf-8"
    )
    (tables / "data_types.csv").write_text(
        "column,dtype_before,dtype_after\nperson_age,int64,int64\n", encoding="utf-8"
    )

    history_rows = [
        {"run_id": f"r-{i}", "state": "Failed" if i == 0 else "Completed"}
        for i in range(4)
    ]
    (tmp_path / "run_history.jsonl").write_text(
        "\n".join(json.dumps(r) for r in history_rows), encoding="utf-8"
    )

    summary, warning = load_run_summary(tmp_path)
    history, skipped = load_run_history(tmp_path, limit=50)
    log_tail = load_pipeline_log(tmp_path, tail_lines=50)
    dtypes_df = load_table(tmp_path, "data_types.csv")
    status = compute_pipeline_status(summary, history)

    assert warning is None
    assert summary is not None and summary["run_id"] == "clean-fox"
    assert skipped == 0
    assert len(log_tail) == 50
    assert log_tail[0] == "line-20"
    assert dtypes_df is not None and len(dtypes_df) == 1
    assert status["latest_state"] == "Completed"
    assert status["next_run_due"] == datetime(2026, 12, 1, 12, 2, 0, tzinfo=UTC)
    assert status["success_rate_pct"] == 75.0
