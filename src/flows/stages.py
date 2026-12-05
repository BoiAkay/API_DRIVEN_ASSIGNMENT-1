"""The pipeline stages as plain functions (Member 1).

pipeline_flow.py wraps each one as a Prefect task. Keeping them plain lets the tests run
the same logic without a Prefect run.
"""
from __future__ import annotations

from pathlib import Path


def _eda_frame(ctx, df):
    """Statistics and charts need real units, so they get the unscaled frame when there is one."""
    unscaled = getattr(ctx, "unscaled_df", None)
    return df if unscaled is None else unscaled


def stage_ingest(ctx):
    df, metrics = ctx.call("ingest", "ingest_data", ctx.cfg)
    ctx.metrics["ingest"] = metrics
    ctx.run_log.event("ingest", "summary", rows_in=len(df), columns=df.shape[1])
    return df


def stage_preprocess(ctx, df):
    result = ctx.call("preprocess", "preprocess_data", df, ctx.cfg)
    if isinstance(result, dict):
        df = result["processed_df"]
        ctx.unscaled_df = result.get("unscaled_df")
        metrics = result["metrics"]
        tables = result["tables"]
    else:
        df, metrics, tables = result
    ctx.metrics["preprocess"] = metrics
    ctx.tables.update(tables)
    ctx.run_log.event(
        "preprocess", "summary",
        rows_in=metrics.get("rows_in"), rows_out=metrics.get("rows_out"),
        duplicates_removed=metrics.get("duplicates_removed"),
        null_count_before=metrics.get("null_count_before"),
        null_count_after=metrics.get("null_count_after"),
        imputation_status=metrics.get("imputation_status"),
        normalization_method=metrics.get("normalization_method"),
    )
    return df


def stage_statistics(ctx, df):
    tables, metrics = ctx.call("statistics", "run_statistics", _eda_frame(ctx, df), ctx.cfg)
    ctx.metrics["statistics"] = metrics
    ctx.tables.update(tables)


def stage_features(ctx, df):
    tables, metrics = ctx.call("features", "run_feature_analysis", df, ctx.cfg)
    ctx.metrics["features"] = metrics
    ctx.tables.update(tables)
    ctx.run_log.event("features", "summary", top_features=metrics.get("top_features", []))


def stage_charts(ctx, df):
    charts_dir = Path(ctx.paths.tmp_dir) / "charts"
    ctx.charts = list(ctx.call("charts", "make_charts", _eda_frame(ctx, df), ctx.cfg, charts_dir) or [])
    ctx.run_log.event("charts", "summary", charts=len(ctx.charts))


def stage_insights(ctx):
    ctx.insights = list(ctx.call("insights", "make_insights", ctx.metrics) or [])
    ctx.run_log.event("insights", "summary", insights=len(ctx.insights))
