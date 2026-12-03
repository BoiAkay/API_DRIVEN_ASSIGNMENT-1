"""Pipeline status and execution timeline sections for the dashboard (Member 2)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st

from src.dashboard.loader import compute_pipeline_status, parse_utc_timestamp


def _fmt_utc(dt: datetime | None) -> str:
    """Format a UTC datetime concisely for metric cards."""
    if dt is None:
        return "N/A"
    return dt.strftime("%Y-%m-%d %H:%M:%S UTC")


def render_status_section(
    summary: dict[str, Any] | None,
    history: list[dict[str, Any]],
    prefect_run_url: str | None = None,
) -> None:
    """Render latest run status, schedule cadence timing, and 50-run success rate."""
    st.subheader("Pipeline Status")
    status = compute_pipeline_status(summary, history)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Latest State", status["latest_state"])
    col2.metric("Last Run (UTC)", _fmt_utc(status["last_run_at"]))
    col3.metric(
        f"Next Run Due (+{status['schedule_interval_seconds']}s)",
        _fmt_utc(status["next_run_due"]),
    )
    if status["success_rate_pct"] is not None:
        rate_label = f"{status['success_rate_pct']:.1f}%"
        rate_delta = f"{status['successful_runs']}/{status['total_runs_considered']} runs"
    else:
        rate_label = "N/A"
        rate_delta = "0 runs recorded"
    col4.metric("Success Rate (Last 50)", rate_label, delta=rate_delta)

    flow_run_id = summary.get("flow_run_id") if summary else None
    if prefect_run_url:
        target = (
            f"{prefect_run_url.rstrip('/')}/{flow_run_id}"
            if flow_run_id
            else prefect_run_url
        )
        st.markdown(f"**Prefect Run Page:** [{target}]({target})")
    else:
        run_ref = flow_run_id or "local-run"
        st.caption(
            f"Prefect Run Reference: `{run_ref}` "
            "(Set `PREFECT_UI_URL` to enable a direct link; API keys are never read by the dashboard.)"
        )


def render_execution_timeline(history: list[dict[str, Any]]) -> None:
    """Render the execution history table and ~2-minute cadence chart."""
    st.subheader("Execution Timeline (Last 50 Runs)")
    if not history:
        st.info("No execution history recorded yet (`outputs/run_history.jsonl` is empty).")
        return

    rows: list[dict[str, Any]] = []
    for entry in history:
        started_dt = parse_utc_timestamp(entry.get("started_at"))
        rows.append(
            {
                "run_id": entry.get("run_id", ""),
                "state": entry.get("state", "Unknown"),
                "started_at": entry.get("started_at", ""),
                "ended_at": entry.get("ended_at", ""),
                "duration_seconds": entry.get("duration_seconds"),
                "rows_in": entry.get("rows_in"),
                "rows_out": entry.get("rows_out"),
                "imputation_status": entry.get("imputation_status", ""),
                "_start_dt": started_dt,
            }
        )

    df = pd.DataFrame(rows)
    chart_df = df.dropna(subset=["_start_dt", "duration_seconds"]).sort_values("_start_dt")
    if not chart_df.empty:
        cadence_series = chart_df.set_index("_start_dt")[["duration_seconds"]]
        st.caption("Run Duration (seconds) Across Scheduled Start Times (~2-min cadence)")
        st.bar_chart(cadence_series, height=220)

    display_cols = [
        "run_id",
        "state",
        "started_at",
        "ended_at",
        "duration_seconds",
        "rows_in",
        "rows_out",
        "imputation_status",
    ]
    st.dataframe(
        df[display_cols].iloc[::-1].reset_index(drop=True),
        width="stretch",
        hide_index=True,
    )
