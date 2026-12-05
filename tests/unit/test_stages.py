"""Which data frame each stage receives. No Prefect and no files."""
from types import SimpleNamespace

import pandas as pd

from src.flows import stages


class _Log:
    def event(self, *args, **kwargs):
        pass


def _ctx(preprocess_result):
    seen = {}

    def call(stage, func_name, *args, **kwargs):
        seen[stage] = args[0]
        if stage == "preprocess":
            return preprocess_result
        if stage == "charts":
            return []
        return {}, {}

    ctx = SimpleNamespace(
        cfg={}, metrics={}, tables={}, charts=[], unscaled_df=None, run_log=_Log(),
        paths=SimpleNamespace(tmp_dir="unused"), call=call,
    )
    return ctx, seen


def _frames():
    scaled = pd.DataFrame({"age": [0.0, 1.0]})
    unscaled = pd.DataFrame({"age": [20.0, 60.0]})
    return scaled, unscaled


def _run_all(ctx, raw):
    df = stages.stage_preprocess(ctx, raw)
    stages.stage_statistics(ctx, df)
    stages.stage_features(ctx, df)
    stages.stage_charts(ctx, df)
    return df


def test_statistics_and_charts_get_the_unscaled_frame_features_the_scaled_one():
    scaled, unscaled = _frames()
    result = {"processed_df": scaled, "unscaled_df": unscaled, "metrics": {}, "tables": {}}
    ctx, seen = _ctx(result)

    df = _run_all(ctx, pd.DataFrame())

    assert df is scaled
    assert ctx.unscaled_df is unscaled
    assert seen["statistics"] is unscaled
    assert seen["charts"] is unscaled
    assert seen["features"] is scaled


def test_three_tuple_result_still_works_and_every_stage_gets_the_processed_frame():
    scaled, _ = _frames()
    ctx, seen = _ctx((scaled, {}, {}))

    df = _run_all(ctx, pd.DataFrame())

    assert df is scaled
    assert ctx.unscaled_df is None
    assert seen["statistics"] is scaled
    assert seen["features"] is scaled
    assert seen["charts"] is scaled
