import json
import math
import os

import pandas as pd

from src.pipeline import outputs


def _run(outputs_dir, folder, summary_extra=None):
    paths = outputs.begin_run(outputs_dir, folder)
    (paths.tmp_dir / "charts" / "c.png").write_bytes(b"png")
    summary = {"run_id": "r", "folder": folder, "state": "Completed", "x": float("nan")}
    summary.update(summary_extra or {})
    tables = {"missing values": pd.DataFrame({"before": [1, 0], "after": [0, 0]}, index=["a", "b"])}
    return outputs.write_run_outputs(paths, summary, tables, ["line one", "line two"], keep_runs=3)


def test_write_run_outputs_creates_expected_files(tmp_path):
    final = _run(tmp_path, "20261201T100000Z_alpha")
    assert (final / "run_summary.json").exists()
    assert (final / "pipeline.log").read_text().startswith("line one")
    assert (final / "tables" / "missing_values.csv").exists()
    assert (final / "charts" / "c.png").exists()
    assert not list((tmp_path / "runs").glob(".*.tmp"))


def test_latest_points_at_newest_run_and_summary_is_valid_json(tmp_path):
    _run(tmp_path, "20261201T100000Z_alpha")
    newest = _run(tmp_path, "20261201T100200Z_beta")
    latest = tmp_path / "latest"
    assert latest.resolve() == newest.resolve()
    summary = json.loads((latest / "run_summary.json").read_text())
    assert summary["x"] is None  # NaN becomes null, so the file is valid JSON
    assert summary["tables"] == ["missing_values.csv"]


def test_history_gets_one_line_per_run(tmp_path):
    _run(tmp_path, "20261201T100000Z_alpha")
    _run(tmp_path, "20261201T100200Z_beta")
    lines = (tmp_path / "run_history.jsonl").read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["folder"] == "20261201T100200Z_beta"


def test_cleanup_keeps_only_newest_runs(tmp_path):
    for i in range(6):
        _run(tmp_path, f"20261201T10000{i}Z_run{i}")
    kept = sorted(p.name for p in (tmp_path / "runs").iterdir() if not p.name.startswith("."))
    assert kept == ["20261201T100003Z_run3", "20261201T100004Z_run4", "20261201T100005Z_run5"]
    assert os.path.realpath(tmp_path / "latest").endswith("20261201T100005Z_run5")


def test_history_is_trimmed(tmp_path):
    for i in range(10):
        outputs.append_history(tmp_path, {"run_id": str(i)}, max_lines=4)
    ids = [json.loads(x)["run_id"] for x in (tmp_path / "run_history.jsonl").read_text().splitlines()]
    assert ids == ["6", "7", "8", "9"]


def test_sanitize_handles_nan_numpy_and_paths():
    import numpy as np
    from pathlib import Path

    out = outputs._sanitize({"a": float("inf"), "b": np.int64(3), "c": Path("x"), "d": np.array([1, 2])})
    assert out == {"a": None, "b": 3, "c": "x", "d": [1, 2]}
    assert not math.isnan(out["b"])
