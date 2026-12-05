"""Resilient file-loading and status-calculation utilities for the Streamlit dashboard.

All functions read from ``outputs/`` in read-only mode, expose no secrets, and
degrade gracefully when files are missing, empty, or partially written.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.pipeline.config import load_config

logger = logging.getLogger(__name__)


def resolve_outputs_dir(outputs_dir: str | Path | None = None) -> Path:
    """Resolve the outputs directory from argument, ``OUTPUTS_DIR`` env, or config."""
    if outputs_dir is not None and str(outputs_dir).strip():
        return Path(outputs_dir)
    env_dir = os.getenv("OUTPUTS_DIR")
    if env_dir and env_dir.strip():
        return Path(env_dir)
    try:
        cfg = load_config()
        return Path(cfg["output_dir"])
    except (OSError, yaml.YAMLError, KeyError, TypeError) as exc:
        logger.warning("Falling back to default outputs dir: %s", exc)
        return Path("outputs")


def parse_utc_timestamp(value: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp string into a UTC-aware ``datetime``."""
    if not value or not isinstance(value, str):
        return None
    try:
        normalized = value.replace("Z", "+00:00")
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)
    except ValueError:
        return None


def load_run_summary(
    outputs_dir: str | Path,
) -> tuple[dict[str, Any] | None, str | None]:
    """Safely load ``outputs/latest/run_summary.json``.

    Returns:
        ``(summary_dict, warning_message)``. If the file is missing or corrupt,
        ``summary_dict`` is ``None`` and ``warning_message`` explains why.
    """
    summary_path = Path(outputs_dir) / "latest" / "run_summary.json"
    if not summary_path.is_file():
        return None, f"Waiting for first completed run ({summary_path} not found)."

    try:
        raw_text = summary_path.read_text(encoding="utf-8")
        if not raw_text.strip():
            return None, "Latest run summary file is currently empty."
        parsed = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"Could not parse latest run summary: {exc}"

    if not isinstance(parsed, dict):
        return None, "Latest run summary is not a JSON object."

    return parsed, None


def load_run_history(
    outputs_dir: str | Path, limit: int = 50
) -> tuple[list[dict[str, Any]], int]:
    """Safely read up to the most recent ``limit`` valid entries from ``run_history.jsonl``.

    Returns:
        Tuple of ``(entries, skipped_malformed_lines)``.
    """
    history_path = Path(outputs_dir) / "run_history.jsonl"
    if not history_path.is_file():
        return [], 0

    entries: list[dict[str, Any]] = []
    skipped = 0
    try:
        lines = history_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return [], 0

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                entries.append(obj)
            else:
                skipped += 1
        except json.JSONDecodeError:
            skipped += 1

    if limit > 0:
        entries = entries[-limit:]
    return entries, skipped


def load_pipeline_log(outputs_dir: str | Path, tail_lines: int = 50) -> list[str]:
    """Safely read the last ``tail_lines`` non-empty lines from ``latest/pipeline.log``."""
    log_path = Path(outputs_dir) / "latest" / "pipeline.log"
    if not log_path.is_file():
        return []
    try:
        lines = log_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return []
    if tail_lines <= 0:
        return lines
    return lines[-tail_lines:]


def load_table(outputs_dir: str | Path, *candidate_names: str) -> pd.DataFrame | None:
    """Safely load the first existing CSV table under ``latest/tables/``."""
    tables_dir = Path(outputs_dir) / "latest" / "tables"
    for name in candidate_names:
        candidate = tables_dir / name
        if not candidate.is_file():
            continue
        try:
            df = pd.read_csv(candidate)
            return df
        except (OSError, ValueError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            logger.warning("Skipping unreadable table %s: %s", candidate, exc)
            continue
    return None


def list_chart_paths(
    outputs_dir: str | Path, summary: dict[str, Any] | None
) -> list[Path]:
    """Resolve existing chart image paths from ``run_summary.json`` or ``latest/charts/``."""
    latest_dir = Path(outputs_dir) / "latest"
    resolved: list[Path] = []

    if summary and isinstance(summary.get("charts"), list):
        for rel in summary["charts"]:
            candidate = latest_dir / Path(str(rel).replace("\\", "/"))
            if candidate.is_file():
                resolved.append(candidate)
        if resolved:
            return resolved

    charts_dir = latest_dir / "charts"
    if charts_dir.is_dir():
        return sorted(charts_dir.glob("*.png"))
    return []


def compute_pipeline_status(
    summary: dict[str, Any] | None,
    history: list[dict[str, Any]],
    default_interval_seconds: int = 120,
) -> dict[str, Any]:
    """Derive pipeline status metrics, cadence timing, and recent success rate."""
    interval = default_interval_seconds
    if summary and summary.get("schedule_interval_seconds"):
        try:
            interval = int(summary["schedule_interval_seconds"])
        except (TypeError, ValueError):
            interval = default_interval_seconds

    latest_state = "Waiting for first run"
    last_run_at: datetime | None = None
    if summary:
        latest_state = str(summary.get("state") or "Unknown")
        last_run_at = parse_utc_timestamp(summary.get("started_at"))
    elif history:
        latest_entry = history[-1]
        latest_state = str(latest_entry.get("state") or "Unknown")
        last_run_at = parse_utc_timestamp(latest_entry.get("started_at"))

    next_run_due = (
        last_run_at + timedelta(seconds=interval) if last_run_at is not None else None
    )

    recent = history[-50:]
    total = len(recent)
    successful = sum(1 for item in recent if item.get("state") == "Completed")
    success_rate_pct = round((successful / total) * 100.0, 1) if total > 0 else None

    return {
        "latest_state": latest_state,
        "last_run_at": last_run_at,
        "next_run_due": next_run_due,
        "schedule_interval_seconds": interval,
        "success_rate_pct": success_rate_pct,
        "total_runs_considered": total,
        "successful_runs": successful,
    }
