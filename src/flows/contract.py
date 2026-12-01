"""Finds the real module function for each contract entry, or a stub (Member 1).

The flow calls modules only through `resolve`, so Members 2 and 3 can drop their files
in (src/pipeline/ingest.py and so on) and the flow picks them up with no flow change.
A stub is used only when the module file or the function does not exist yet. An import
error inside an existing module is NOT hidden: it is raised.
"""
from __future__ import annotations

import importlib

from src.pipeline import stubs

CONTRACT = {
    "ingest_data": "src.pipeline.ingest",            # Member 2
    "preprocess_data": "src.pipeline.preprocess",    # Member 2
    "run_statistics": "src.pipeline.statistics",     # Member 3
    "run_feature_analysis": "src.pipeline.features", # Member 3
    "make_charts": "src.pipeline.charts",            # Member 3
    "make_insights": "src.pipeline.insights",        # Member 3
}


def _parents(module_path: str) -> set[str]:
    parts = module_path.split(".")
    return {".".join(parts[: i + 1]) for i in range(len(parts))}


def resolve(func_name: str, cfg: dict | None = None):
    """Return (callable, is_stub)."""
    pipe_cfg = (cfg or {}).get("pipeline", {})
    if pipe_cfg.get("force_stubs", False):
        return getattr(stubs, func_name), True

    module_path = CONTRACT[func_name]
    module = None
    try:
        module = importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        if exc.name not in _parents(module_path):
            raise  # the module exists but one of its own imports is broken

    func = getattr(module, func_name, None) if module else None
    if func is not None:
        return func, False

    if not pipe_cfg.get("allow_stubs", True):
        raise RuntimeError(
            f"{module_path}.{func_name} is missing and pipeline.allow_stubs is false"
        )
    return getattr(stubs, func_name), True
