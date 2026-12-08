"""EDA tables section: correlations, associations, binning, encoding, feature importance."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.dashboard.loader import load_table


def _show_table(outputs_dir: Path, title: str, file_name: str, hint: str | None = None) -> None:
    st.markdown(f"**{title}** (`{file_name}`)")
    if hint:
        st.caption(hint)
    table = load_table(outputs_dir, file_name)
    if table is None:
        st.caption(f"`{file_name}` not available yet.")
        return
    # p-values are often far below 0.0001: show them as 1.23e-45, not as a long row of zeros
    config = {
        col: st.column_config.NumberColumn(col, format="%.2e")
        for col in table.columns
        if col == "p_value"
    }
    st.dataframe(table, width="stretch", hide_index=True, column_config=config)


def render_eda_tables_section(outputs_dir: Path) -> None:
    """Render the EDA tables written by src/pipeline/statistics.py and features.py."""
    st.subheader("EDA Tables")
    tab_corr, tab_assoc, tab_bins, tab_encode, tab_importance = st.tabs(
        ["Correlation", "Associations", "Binning", "Encoding", "Feature importance"]
    )

    with tab_corr:
        _show_table(
            outputs_dir,
            "Correlation of each numeric feature with the target",
            "correlation_with_target.csv",
            "pearson_r measures a straight-line link, spearman_rho a rank link. "
            "A small p_value means the link is unlikely to be chance.",
        )
        _show_table(
            outputs_dir,
            "Pairs of numeric features, strongest first",
            "correlation_pairs.csv",
            "Two features with a high abs_pearson carry almost the same information.",
        )
        _show_table(outputs_dir, "Pearson correlation matrix", "correlation_pearson.csv")
        _show_table(outputs_dir, "Spearman correlation matrix", "correlation_spearman.csv")

    with tab_assoc:
        _show_table(
            outputs_dir,
            "Numeric feature across the groups of a categorical feature",
            "numeric_vs_categorical.csv",
            "ANOVA test. eta_squared is the share of the numeric feature's spread "
            "explained by the groups (0 = none, 1 = all).",
        )
        _show_table(
            outputs_dir,
            "Association between categorical features",
            "categorical_association.csv",
            "Chi-square test. cramers_v goes from 0 (no link) to 1 (perfect link). "
            "Rows with the target show which categories relate to the outcome.",
        )
        _show_table(outputs_dir, "Target balance", "target_distribution.csv")

    with tab_bins:
        _show_table(
            outputs_dir,
            "Quartile bins of each numeric feature",
            "binning_table.csv",
            "Each feature is cut into four equal-size groups. positive_rate_pct is the share "
            "of rows in the bin that belong to the positive class of the target.",
        )

    with tab_encode:
        _show_table(
            outputs_dir,
            "Encoding of the categorical features",
            "encoding_mapping.csv",
            "ordinal_code is the number given to each category, one_hot_column is its 0/1 column.",
        )
        _show_table(
            outputs_dir,
            "First rows after encoding (numeric columns are scaled)",
            "encoded_sample.csv",
        )

    with tab_importance:
        _show_table(
            outputs_dir,
            "Feature importance, most important first",
            "feature_importance.csv",
            "rf_importance comes from a random forest (the values add up to 1). "
            "mutual_information is a second opinion that also catches non-linear links.",
        )
