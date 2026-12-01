"""Structured run logging (Member 1).

Every line is `run_id=... stage=... msg=... key=value ...` so it is easy to read in the
Prefect Cloud log view and easy to show on the dashboard. The same lines are kept in
memory and written to outputs/latest/pipeline.log at the end of a run.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def _fmt(value) -> str:
    if isinstance(value, (list, tuple)):
        value = ",".join(str(v) for v in value)
    elif isinstance(value, dict):
        value = json.dumps(value, default=str, separators=(",", ":"))
    text = str(value)
    return json.dumps(text) if (text == "" or " " in text) else text


class RunLog:
    """Writes to a logger (normally the Prefect run logger) and keeps the lines."""

    def __init__(self, logger, run_id: str):
        self.logger = logger
        self.run_id = run_id
        self.lines: list[str] = []

    def _emit(self, level: str, stage: str, message: str, fields: dict) -> None:
        parts = [f"run_id={_fmt(self.run_id)}", f"stage={stage}"]
        if message:
            parts.append(f"msg={_fmt(message)}")
        parts += [f"{k}={_fmt(v)}" for k, v in fields.items()]
        text = " ".join(parts)
        getattr(self.logger, level)(text)
        self.lines.append(f"{iso(utc_now())} {level.upper()} {text}")

    def event(self, stage: str, message: str = "", **fields) -> None:
        self._emit("info", stage, message, fields)

    def warn(self, stage: str, message: str = "", **fields) -> None:
        self._emit("warning", stage, message, fields)

    def error(self, stage: str, message: str = "", **fields) -> None:
        self._emit("error", stage, message, fields)
