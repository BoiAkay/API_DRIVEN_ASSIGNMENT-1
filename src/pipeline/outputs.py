"""Run output writer (Member 1, task T10).

Layout under the outputs folder:

    outputs/
      runs/<UTC timestamp>_<run name>/   one folder per finished run
        run_summary.json
        pipeline.log
        tables/*.csv
        charts/*.png
      latest -> runs/<newest folder>     symlink, switched atomically
      run_history.jsonl                  one JSON line per run (Completed or Failed)

A run is built in a hidden temporary folder, renamed into place in one step, and then
`latest` is repointed with an atomic symlink swap. The dashboard therefore never sees a
half-written run.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

RUNS = "runs"
LATEST = "latest"
HISTORY = "run_history.jsonl"


@dataclass
class RunPaths:
    outputs_dir: Path
    folder: str
    tmp_dir: Path
    final_dir: Path


def _sanitize(obj: Any) -> Any:
    """Make an object JSON safe: numpy types to Python, NaN/inf to None, Paths to str."""
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "tolist") and not isinstance(obj, (str, bytes)):
        return _sanitize(obj.tolist())
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def begin_run(outputs_dir: Path, folder: str) -> RunPaths:
    """Create the hidden temporary folder a run writes into."""
    runs = outputs_dir / RUNS
    runs.mkdir(parents=True, exist_ok=True)
    tmp = runs / f".{folder}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "charts").mkdir(parents=True)
    (tmp / "tables").mkdir()
    return RunPaths(outputs_dir, folder, tmp, runs / folder)


def abort_run(paths: RunPaths) -> None:
    shutil.rmtree(paths.tmp_dir, ignore_errors=True)


def _write_tables(tables: dict[str, pd.DataFrame], target: Path) -> list[str]:
    names = []
    for name, df in tables.items():
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(name))
        keep_index = not isinstance(df.index, pd.RangeIndex)
        df.to_csv(target / f"{safe}.csv", index=keep_index)
        names.append(f"{safe}.csv")
    return sorted(names)


def point_latest(outputs_dir: Path, final_dir: Path) -> None:
    """Repoint outputs/latest at final_dir without a moment where it is missing."""
    latest = outputs_dir / LATEST
    link_tmp = outputs_dir / ".latest.tmp"
    target = os.path.relpath(final_dir, outputs_dir)

    if latest.exists() and not latest.is_symlink():
        shutil.rmtree(latest)  # a real folder from manual work; replaced by the symlink

    try:
        if link_tmp.is_symlink() or link_tmp.exists():
            link_tmp.unlink() if link_tmp.is_symlink() else shutil.rmtree(link_tmp)
        os.symlink(target, link_tmp, target_is_directory=True)
        os.replace(link_tmp, latest)
    except (OSError, NotImplementedError):
        # Symlinks unavailable (for example Windows without privileges): copy instead.
        copy_tmp = outputs_dir / ".latest_copy.tmp"
        if copy_tmp.exists():
            shutil.rmtree(copy_tmp)
        shutil.copytree(final_dir, copy_tmp)
        if latest.is_symlink():
            latest.unlink()
        elif latest.exists():
            shutil.rmtree(latest)
        os.replace(copy_tmp, latest)


def _trim_history(path: Path, max_lines: int) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) <= max_lines:
        return
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("\n".join(lines[-max_lines:]) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def append_history(outputs_dir: Path, entry: dict, max_lines: int = 5000) -> None:
    outputs_dir.mkdir(parents=True, exist_ok=True)
    path = outputs_dir / HISTORY
    line = json.dumps(_sanitize(entry), separators=(",", ":"))
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    _trim_history(path, max_lines)


def history_entry(summary: dict) -> dict:
    keys = (
        "run_id", "flow_run_id", "folder", "state", "started_at", "ended_at",
        "duration_seconds", "rows_in", "rows_out", "null_count_before",
        "null_count_after", "imputation_status", "top_features", "stub_modules",
    )
    entry = {k: summary.get(k) for k in keys}
    entry["error"] = summary.get("error")
    return entry


def cleanup_old_runs(outputs_dir: Path, keep: int) -> list[str]:
    """Delete all but the newest `keep` run folders. Folder names start with a UTC
    timestamp, so reverse name order is newest first."""
    runs = outputs_dir / RUNS
    if not runs.is_dir():
        return []
    finished = sorted(
        (p for p in runs.iterdir() if p.is_dir() and not p.name.startswith(".")),
        key=lambda p: p.name,
        reverse=True,
    )
    removed = []
    for p in finished[max(keep, 1):]:
        shutil.rmtree(p, ignore_errors=True)
        removed.append(p.name)
    stale_before = time.time() - 3600
    for p in runs.iterdir():  # leftovers from a crashed run
        if p.name.startswith(".") and p.name.endswith(".tmp") and p.stat().st_mtime < stale_before:
            shutil.rmtree(p, ignore_errors=True)
    return removed


def write_run_outputs(
    paths: RunPaths,
    summary: dict,
    tables: dict[str, pd.DataFrame],
    log_lines: list[str],
    keep_runs: int = 20,
    history_max_lines: int = 5000,
) -> Path:
    """Finish a run: write tables, summary and log, publish the folder, update `latest`
    and the history file, then clean up old runs. Returns the final run folder."""
    summary["tables"] = _write_tables(tables, paths.tmp_dir / "tables")

    (paths.tmp_dir / "run_summary.json").write_text(
        json.dumps(_sanitize(summary), indent=2), encoding="utf-8"
    )
    (paths.tmp_dir / "pipeline.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    if paths.final_dir.exists():
        shutil.rmtree(paths.final_dir)
    os.replace(paths.tmp_dir, paths.final_dir)  # atomic: same filesystem, target absent

    point_latest(paths.outputs_dir, paths.final_dir)
    append_history(paths.outputs_dir, history_entry(summary), history_max_lines)
    cleanup_old_runs(paths.outputs_dir, keep_runs)
    return paths.final_dir


def record_failed_run(outputs_dir: Path, entry: dict, history_max_lines: int = 5000) -> None:
    append_history(outputs_dir, entry, history_max_lines)
