"""Processing statistics, validation tables, and activity log section (Member 2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from src.dashboard.loader import load_pipeline_log, load_table


def render_statistics_section(
    outputs_dir: Path, summary: dict[str, Any] | None
) -> None:
    """Render preprocessing metrics, tables, imputation status, and activity logs."""
    st.subheader("Processing Statistics & Validation")

    if summary is None:
        st.info("Processing metrics will appear once the first run completes.")
    else:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Rows In", summary.get("rows_in", "N/A"))
        c2.metric("Rows Out", summary.get("rows_out", "N/A"))
        c3.metric("Duplicates Removed", summary.get("duplicates_removed", "N/A"))
        c4.metric("Nulls Before", summary.get("null_count_before", "N/A"))
        c5.metric("Nulls After", summary.get("null_count_after", "N/A"))

        raw_status = str(summary.get("imputation_status") or "Unknown")
        normalized_status = raw_status.strip().lower().replace("_", " ")
        if normalized_status == "not required":
            st.success("Imputation Status: **Imputation not required** (0 missing numeric values).")
        elif normalized_status == "imputed":
            imputed_map = summary.get("imputed_by_column") or {}
            details = (
                ", ".join(f"{col}: {cnt}" for col, cnt in imputed_map.items())
                if imputed_map
                else "median imputation applied"
            )
            st.info(f"Imputation Status: **Imputed** ({details}).")
        else:
            st.warning(f"Imputation Status: **{raw_status}**")

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("**Data Types (`data_types.csv`)**")
        dtypes_df = load_table(outputs_dir, "data_types.csv")
        if dtypes_df is not None:
            st.dataframe(dtypes_df, width="stretch", hide_index=True)
        else:
            st.caption("`data_types.csv` not available yet.")

    with col_right:
        st.markdown("**Missing Values Before / After**")
        missing_df = load_table(
            outputs_dir, "missing_values_before_after.csv", "missing_values.csv"
        )
        if missing_df is not None:
            st.dataframe(missing_df, width="stretch", hide_index=True)
        else:
            st.caption("`missing_values_before_after.csv` not available yet.")

    st.markdown("**Summary Statistics (`summary_stats.csv`)**")
    stats_df = load_table(outputs_dir, "summary_stats.csv", "summary_statistics.csv")
    if stats_df is not None:
        st.dataframe(stats_df, width="stretch", hide_index=True)
    else:
        st.caption("`summary_stats.csv` not available yet.")

    st.markdown("**Normalization Before / After (`normalization_before_after.csv`)**")
    norm_df = load_table(outputs_dir, "normalization_before_after.csv")
    if norm_df is not None:
        st.dataframe(norm_df, width="stretch", hide_index=True)
    else:
        st.caption("`normalization_before_after.csv` not available yet.")

    st.subheader("Activity Log (Last 50 Lines)")
    log_lines = load_pipeline_log(outputs_dir, tail_lines=50)
    if log_lines:
        st.code("\n".join(log_lines), language="text")
    else:
        st.caption("`outputs/latest/pipeline.log` not available yet.")
