"""Real ingest and preprocess on the sample file: check which frame each stage receives."""
import logging
from pathlib import Path

import pytest

from src.config import load_config
from src.flows import stages
from src.flows.run_context import RunContext

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture()
def cfg(tmp_path):
    cfg = load_config()
    cfg["paths"]["outputs_dir"] = str(tmp_path / "outputs")
    cfg["paths"]["raw_data"] = str(ROOT / "data" / "sample" / "sample_dataset.csv")
    cfg["paths"]["processed_data"] = str(tmp_path / "processed" / "processed.parquet")
    return cfg


def test_statistics_and_charts_see_real_units_features_see_scaled_values(cfg):
    ctx = RunContext.create(cfg, logging.getLogger("test"), "unscaled-run")
    seen = {}
    real_call = ctx.call

    def spy(stage, func_name, *args, **kwargs):
        if stage in ("statistics", "features", "charts"):
            seen[stage] = args[0]
        return real_call(stage, func_name, *args, **kwargs)

    ctx.call = spy
    df = stages.stage_ingest(ctx)
    df = stages.stage_preprocess(ctx, df)
    stages.stage_statistics(ctx, df)
    stages.stage_features(ctx, df)
    stages.stage_charts(ctx, df)

    assert df["person_age"].max() <= 1.0  # min-max scaled
    assert ctx.unscaled_df is not None
    assert seen["statistics"] is ctx.unscaled_df
    assert seen["charts"] is ctx.unscaled_df
    assert seen["charts"]["person_age"].max() > 1.0  # years
    assert seen["features"] is df
