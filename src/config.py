"""Configuration loader (Member 1).

Loads config/settings.yaml and applies environment overrides. Modules receive the
resulting plain dict as an argument (dependency injection), so they can be tested
without the cloud.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"


def _resolve(path_value: str | None) -> str | None:
    if not path_value:
        return path_value
    p = Path(path_value)
    return str(p if p.is_absolute() else PROJECT_ROOT / p)


def load_config(path: str | os.PathLike | None = None) -> dict:
    cfg_path = Path(path or os.getenv("CONFIG_PATH") or DEFAULT_CONFIG_PATH)
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    paths = cfg.setdefault("paths", {})
    env_outputs = os.getenv("OUTPUTS_DIR")
    if env_outputs:
        paths["outputs_dir"] = env_outputs
    paths.setdefault("outputs_dir", "outputs")
    for key in ("outputs_dir", "raw_data", "processed_data"):
        paths[key] = _resolve(paths.get(key))

    cfg.setdefault("project", {})
    cfg.setdefault("schedule", {})
    cfg.setdefault("pipeline", {})
    cfg.setdefault("dataset", {})
    return cfg
