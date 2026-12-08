"""Main Streamlit dashboard entrypoint for Group 116 DataOps Pipeline (Member 2).

Reads only from the configured outputs folder (mounted read-only in Docker),
never loads Prefect API secrets, and provides clean placeholders for Member 3's
EDA visualizations and generated insights panels.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import streamlit as st

from src.dashboard.eda_section import render_eda_tables_section
from src.dashboard.loader import (
    list_chart_paths,
    load_run_history,
    load_run_summary,
    resolve_outputs_dir,
)
from src.dashboard.statistics_section import render_statistics_section
from src.dashboard.status_section import (
    render_execution_timeline,
    render_status_section,
)


# ---------------------------------------------------------------------------
# Integration hooks for Member 3 (EDA Visualizations & Generated Insights)
# ---------------------------------------------------------------------------
def render_eda_visualizations_placeholder(
    outputs_dir: Path, summary: dict[str, Any] | None
) -> None:
    """Placeholder panel where Member 3 plugs in EDA charts from ``latest/charts/``."""
    st.subheader("EDA Visualizations")
    charts = list_chart_paths(outputs_dir, summary)
    if charts:
        cols = st.columns(min(len(charts), 2))
        for idx, chart_path in enumerate(charts):
            cols[idx % len(cols)].image(str(chart_path), caption=chart_path.name)
    else:
        st.info(
            "Member 3 EDA charts (`outputs/latest/charts/*.png`) will render here "
            "once `src/pipeline/charts.py` and EDA dashboard panels are integrated."
        )


def render_generated_insights_placeholder(summary: dict[str, Any] | None) -> None:
    """Placeholder panel where Member 3 plugs in automated narrative insights."""
    st.subheader("Generated Insights")
    insights = (summary or {}).get("insights") or []
    if insights:
        for sentence in insights:
            st.markdown(f"- {sentence}")
    else:
        st.info(
            "Member 3 automated narrative insights (`run_summary.json -> insights`) "
            "will render here once `src/pipeline/insights.py` is integrated."
        )


def _render_dashboard_body(outputs_dir: Path, prefect_ui_url: str | None) -> None:
    """Render all dashboard panels cleanly from the resolved outputs directory."""
    last_updated = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    st.caption(f"Last Updated: **{last_updated}** | Outputs Source: `{outputs_dir}`")

    summary, summary_warning = load_run_summary(outputs_dir)
    history, skipped_lines = load_run_history(outputs_dir, limit=50)

    if summary_warning:
        st.warning(summary_warning)
    if skipped_lines > 0:
        st.caption(f"Skipped {skipped_lines} malformed line(s) in `run_history.jsonl`.")

    render_status_section(summary, history, prefect_run_url=prefect_ui_url)
    st.divider()
    render_execution_timeline(history)
    st.divider()
    render_statistics_section(outputs_dir, summary)
    st.divider()
    render_eda_visualizations_placeholder(outputs_dir, summary)
    st.divider()
    render_generated_insights_placeholder(summary)
    st.divider()
    render_eda_tables_section(outputs_dir)


def main() -> None:
    """Configure the Streamlit page and run the auto-refreshing dashboard."""
    st.set_page_config(
        page_title="Group 116 DataOps Pipeline Dashboard",
        layout="wide",
    )
    st.title("Group 116 — Automated DataOps Pipeline Dashboard")

    default_dir = resolve_outputs_dir()
    with st.sidebar:
        st.header("Dashboard Controls")
        auto_refresh = st.checkbox("Auto-refresh", value=True)
        refresh_seconds = st.slider(
            "Refresh interval (seconds)", min_value=10, max_value=120, value=30, step=10
        )
        outputs_input = st.text_input("Outputs directory", value=str(default_dir))
        if st.button("Refresh now"):
            st.rerun()

    # Optional non-secret UI link only; PREFECT_API_KEY is never accessed.
    prefect_ui_url = os.getenv("PREFECT_UI_URL")
    outputs_dir = Path(outputs_input)

    if auto_refresh:
        @st.fragment(run_every=refresh_seconds)
        def _auto_refresh_panel() -> None:
            _render_dashboard_body(outputs_dir, prefect_ui_url)

        _auto_refresh_panel()
    else:
        _render_dashboard_body(outputs_dir, prefect_ui_url)


if __name__ == "__main__":
    main()
