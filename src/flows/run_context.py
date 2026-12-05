"""State shared by the stages of one pipeline run (Member 1)."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from src.flows.contract import resolve
from src.pipeline import outputs
from src.pipeline.logging_utils import RunLog, iso, utc_now


@dataclass
class RunContext:
    cfg: dict
    run_id: str
    flow_run_id: str | None
    started_at: datetime
    run_log: RunLog
    paths: outputs.RunPaths
    stage_durations: dict = field(default_factory=dict)
    stubs_used: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    tables: dict = field(default_factory=dict)
    charts: list = field(default_factory=list)
    insights: list = field(default_factory=list)
    unscaled_df: Any = None  # cleaned rows before min-max scaling, set by stage_preprocess

    # ------------------------------------------------------------------ creation
    @classmethod
    def create(cls, cfg: dict, logger, run_id: str, flow_run_id: str | None = None):
        started = utc_now()
        safe = re.sub(r"[^A-Za-z0-9_.-]", "-", run_id)
        folder = f"{started:%Y%m%dT%H%M%SZ}_{safe}"
        paths = outputs.begin_run(Path(cfg["paths"]["outputs_dir"]), folder)
        return cls(cfg, run_id, flow_run_id, started, RunLog(logger, run_id), paths)

    @classmethod
    def start(cls, cfg: dict, logger):
        """Create the context inside a Prefect flow run."""
        from prefect.runtime import flow_run  # imported here so tests need no Prefect run

        run_id = flow_run.name or f"local-{utc_now():%H%M%S}"
        ctx = cls.create(cfg, logger, run_id, flow_run.id)
        ctx.run_log.event("run", "started", started_at=iso(ctx.started_at))
        return ctx

    # ------------------------------------------------------------------ stages
    def call(self, stage: str, func_name: str, *args, **kwargs):
        """Resolve the contract function, time it, log start and end."""
        func, is_stub = resolve(func_name, self.cfg)
        if is_stub and func_name not in self.stubs_used:
            self.stubs_used.append(func_name)
            self.run_log.warn(stage, "stub in use", function=func_name)
        self.run_log.event(stage, "start")
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        took = round(time.perf_counter() - t0, 3)
        self.stage_durations[stage] = round(self.stage_durations.get(stage, 0) + took, 3)
        self.run_log.event(stage, "done", duration_seconds=took)
        return result

    # ------------------------------------------------------------------ finish
    def _chart_paths(self) -> list[str]:
        result = []
        for item in self.charts:
            p = Path(item)
            try:
                rel = p.relative_to(self.paths.tmp_dir)
            except ValueError:
                rel = p
            if not (self.paths.tmp_dir / rel).exists():
                alt = Path("charts") / p.name
                rel = alt if (self.paths.tmp_dir / alt).exists() else rel
            result.append(str(rel))
        return result

    def finish(self, state: str = "Completed") -> dict:
        ended = utc_now()
        duration = round((ended - self.started_at).total_seconds(), 2)
        ing = self.metrics.get("ingest", {})
        pre = self.metrics.get("preprocess", {})
        feat = self.metrics.get("features", {})
        interval = self.cfg.get("schedule", {}).get("interval_seconds")

        summary = {
            "run_id": self.run_id,
            "flow_run_id": self.flow_run_id,
            "folder": self.paths.folder,
            "state": state,
            "started_at": iso(self.started_at),
            "ended_at": iso(ended),
            "duration_seconds": duration,
            "schedule_interval_seconds": interval,
            "stage_durations": self.stage_durations,
            "rows_in": pre.get("rows_in", ing.get("rows")),
            "rows_out": pre.get("rows_out"),
            "columns": ing.get("columns"),
            "duplicates_removed": pre.get("duplicates_removed"),
            "null_count_before": pre.get("null_count_before"),
            "null_count_after": pre.get("null_count_after"),
            "imputed_by_column": pre.get("imputed_by_column", {}),
            "imputation_status": pre.get("imputation_status"),
            "normalization_method": pre.get("normalization_method"),
            "top_features": feat.get("top_features", []),
            "insights": self.insights,
            "charts": self._chart_paths(),
            "stub_modules": self.stubs_used,
            "module_metrics": self.metrics,
            "error": None,
        }

        limit = self.cfg.get("pipeline", {}).get("max_run_seconds")
        if limit and duration > limit:
            self.run_log.warn("run", "slower than the schedule interval", duration_seconds=duration)
        self.run_log.event(
            "run", "finished", state=state, duration_seconds=duration,
            rows_in=summary["rows_in"], rows_out=summary["rows_out"],
            null_count_before=summary["null_count_before"],
            null_count_after=summary["null_count_after"],
            imputation_status=summary["imputation_status"],
            top_features=summary["top_features"],
        )

        pipe = self.cfg.get("pipeline", {})
        outputs.write_run_outputs(
            self.paths, summary, self.tables, self.run_log.lines,
            keep_runs=pipe.get("keep_runs", 20),
            history_max_lines=pipe.get("history_max_lines", 5000),
        )
        return summary

    def fail(self, exc: BaseException) -> None:
        """Record a failed run in the history and discard its partial folder."""
        ended = utc_now()
        error = f"{type(exc).__name__}: {exc}"[:500]
        self.run_log.error("run", "failed", error=error)
        # history_entry gives every history key; the ones a failed run never reached are null
        entry = outputs.history_entry({
            "run_id": self.run_id,
            "flow_run_id": self.flow_run_id,
            "folder": self.paths.folder,
            "state": "Failed",
            "started_at": iso(self.started_at),
            "ended_at": iso(ended),
            "duration_seconds": round((ended - self.started_at).total_seconds(), 2),
            "stub_modules": self.stubs_used,
            "error": error,
        })
        outputs.record_failed_run(
            self.paths.outputs_dir, entry,
            self.cfg.get("pipeline", {}).get("history_max_lines", 5000),
        )
        outputs.abort_run(self.paths)
