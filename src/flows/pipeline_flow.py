"""The scheduled Prefect flow (Member 1, tasks T12 and T13).

Stage order: ingest, preprocess, statistics, features, charts, insights, then write the
run outputs. A failed run is recorded in run_history.jsonl and re-raised so Prefect shows
it as Failed.
"""
from __future__ import annotations

from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE

from src.config import load_config
from src.flows.run_context import RunContext
from src.flows.stages import (
    stage_charts,
    stage_features,
    stage_ingest,
    stage_insights,
    stage_preprocess,
    stage_statistics,
)

# NO_CACHE: DataFrames and the run context are passed between tasks, so skip input hashing.
ingest_task = task(name="ingest", retries=2, retry_delay_seconds=5, cache_policy=NO_CACHE)(stage_ingest)
preprocess_task = task(name="preprocess", cache_policy=NO_CACHE)(stage_preprocess)
statistics_task = task(name="statistics", cache_policy=NO_CACHE)(stage_statistics)
features_task = task(name="features", cache_policy=NO_CACHE)(stage_features)
charts_task = task(name="charts", cache_policy=NO_CACHE)(stage_charts)
insights_task = task(name="insights", cache_policy=NO_CACHE)(stage_insights)


@flow(name="data-pipeline")
def pipeline() -> str:
    cfg = load_config()
    ctx = RunContext.start(cfg, get_run_logger())
    try:
        df = ingest_task(ctx)
        df = preprocess_task(ctx, df)
        statistics_task(ctx, df)
        features_task(ctx, df)
        charts_task(ctx, df)
        insights_task(ctx)
        ctx.finish("Completed")
    except Exception as exc:
        ctx.fail(exc)
        raise
    return ctx.run_id
