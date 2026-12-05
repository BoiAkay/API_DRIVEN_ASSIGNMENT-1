"""Populate ``data/sample/sample_outputs/`` with valid mock pipeline artifacts.

Run this script after modifying sample data or schemas to regenerate realistic
``run_summary.json``, ``tables/*.csv``, ``pipeline.log``, and ``run_history.jsonl``
so the Streamlit dashboard can be launched and verified locally right away.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from src.pipeline.config import load_config
from src.pipeline.ingest import ingest_data
from src.pipeline.preprocess import preprocess_data


def populate_sample_outputs(target_dir: Path | None = None) -> Path:
    """Generate sample dashboard outputs by executing Member 2's ingest and preprocess stages."""
    cfg = load_config()
    sample_outputs = target_dir or (Path(cfg["sample_data_path"]).parent / "sample_outputs")
    latest_dir = sample_outputs / "latest"
    tables_dir = latest_dir / "tables"
    charts_dir = latest_dir / "charts"
    tables_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    run_cfg = dict(cfg)
    run_cfg["dataset_path"] = cfg["sample_data_path"]
    run_cfg["processed_data_path"] = str(sample_outputs / "processed_sample.parquet")
    run_cfg["tables_dir"] = str(tables_dir)

    raw_df, ingest_metrics = ingest_data(run_cfg)
    result = preprocess_data(raw_df, run_cfg)
    pre_metrics = result["metrics"]

    now = datetime.now(UTC).replace(microsecond=0)
    history_entries = []
    for idx in range(5):
        run_start = now - timedelta(seconds=120 * (4 - idx))
        run_end = run_start + timedelta(seconds=2)
        state = "Failed" if idx == 2 else "Completed"
        history_entries.append(
            {
                "run_id": f"sample-run-{idx + 1}",
                "flow_run_id": f"00000000-0000-0000-0000-00000000000{idx + 1}",
                "folder": f"{run_start:%Y%m%dT%H%M%SZ}_sample-run-{idx + 1}",
                "state": state,
                "started_at": run_start.isoformat(),
                "ended_at": run_end.isoformat(),
                "duration_seconds": 1.85 if state == "Completed" else 0.42,
                "rows_in": pre_metrics["rows_in"] if state == "Completed" else None,
                "rows_out": pre_metrics["rows_out"] if state == "Completed" else None,
                "null_count_before": pre_metrics["null_count_before"] if state == "Completed" else None,
                "null_count_after": pre_metrics["null_count_after"] if state == "Completed" else None,
                "imputation_status": pre_metrics["imputation_status"] if state == "Completed" else None,
                "top_features": [],
                "stub_modules": ["run_statistics", "run_feature_analysis", "make_charts", "make_insights"],
                "error": "Simulated transient failure for dashboard verification" if state == "Failed" else None,
            }
        )

    latest_entry = history_entries[-1]
    summary = {
        "run_id": latest_entry["run_id"],
        "flow_run_id": latest_entry["flow_run_id"],
        "folder": latest_entry["folder"],
        "state": "Completed",
        "started_at": latest_entry["started_at"],
        "ended_at": latest_entry["ended_at"],
        "duration_seconds": latest_entry["duration_seconds"],
        "schedule_interval_seconds": cfg["schedule_interval_seconds"],
        "stage_durations": {
            "ingest": ingest_metrics["load_time_seconds"],
            "preprocess": pre_metrics["duration_seconds"],
        },
        "rows_in": pre_metrics["rows_in"],
        "rows_out": pre_metrics["rows_out"],
        "columns": ingest_metrics["columns"],
        "duplicates_removed": pre_metrics["duplicates_removed"],
        "invalid_rows_removed": pre_metrics["invalid_rows_removed"],
        "null_count_before": pre_metrics["null_count_before"],
        "null_count_after": pre_metrics["null_count_after"],
        "imputed_by_column": pre_metrics["imputed_by_column"],
        "imputation_status": pre_metrics["imputation_status"],
        "normalization_method": pre_metrics["normalization_method"],
        "top_features": [],
        "insights": [],
        "charts": [],
        "tables": sorted(f"{name}.csv" for name in result["tables"]),
        "stub_modules": latest_entry["stub_modules"],
        "module_metrics": {"ingest": ingest_metrics, "preprocess": pre_metrics},
        "error": None,
    }
    (latest_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (sample_outputs / "run_history.jsonl").write_text(
        "\n".join(json.dumps(item, separators=(",", ":")) for item in history_entries) + "\n",
        encoding="utf-8",
    )

    log_lines = [
        f"{latest_entry['started_at']} INFO run_id={latest_entry['run_id']} stage=ingest msg=ingest_complete rows_in={ingest_metrics['rows_in']} columns={ingest_metrics['columns']} schema_valid=True",
        f"{latest_entry['started_at']} INFO run_id={latest_entry['run_id']} stage=preprocess msg=rows_cleaned duplicates_removed={pre_metrics['duplicates_removed']} invalid_rows_removed={pre_metrics['invalid_rows_removed']}",
        f"{latest_entry['started_at']} INFO run_id={latest_entry['run_id']} stage=preprocess msg=imputation_applied imputation_status={pre_metrics['imputation_status']} null_count_before={pre_metrics['null_count_before']} null_count_after={pre_metrics['null_count_after']}",
        f"{latest_entry['ended_at']} INFO run_id={latest_entry['run_id']} stage=run msg=finished state=Completed rows_out={pre_metrics['rows_out']}",
    ]
    (latest_dir / "pipeline.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return sample_outputs


if __name__ == "__main__":
    out = populate_sample_outputs()
    print(f"Populated sample outputs at: {out}")
