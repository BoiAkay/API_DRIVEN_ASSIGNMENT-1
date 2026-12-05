"""Configuration loader and contract helpers for Member 2 pipeline modules.

Supports both Member 1's nested YAML layout (``paths``, ``schedule``, ``dataset``)
and Member 2's flat convenience keys (``dataset_path``, ``sample_data_path``,
``output_dir``, ``schedule_interval_seconds``, ``validation_thresholds``) via a
single dependency-injected dictionary.
"""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"

OUTPUT_CONTRACT_PATHS: tuple[str, ...] = (
    "latest/run_summary.json",
    "latest/tables/*.csv",
    "latest/charts/*.png",
    "latest/pipeline.log",
    "run_history.jsonl",
)


def _resolve_path(value: str | Path | None, root: Path = PROJECT_ROOT) -> str | None:
    """Resolve a relative path against ``root`` while preserving absolute paths."""
    if value is None or value == "":
        return None
    path = Path(value)
    return str(path if path.is_absolute() else root / path)


def normalize_config(raw_cfg: dict[str, Any] | None, root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Return a normalized config dictionary containing both nested and flat keys.

    Args:
        raw_cfg: Raw configuration mapping, either nested (``settings.yaml`` style)
            or flat (unit-test override style).
        root: Base directory used to resolve relative filesystem paths.

    Returns:
        Deep-copied dictionary with consistent nested and flat accessors.
    """
    cfg: dict[str, Any] = deepcopy(raw_cfg) if raw_cfg else {}

    paths = cfg.setdefault("paths", {})
    schedule = cfg.setdefault("schedule", {})
    dataset = cfg.setdefault("dataset", {})
    cfg.setdefault("project", {"group_id": 116})
    cfg.setdefault("pipeline", {})

    # Reconcile flat overrides into nested layout when callers supply flat keys.
    if cfg.get("dataset_path"):
        paths["raw_data"] = cfg["dataset_path"]
    if cfg.get("sample_data_path"):
        paths["sample_data"] = cfg["sample_data_path"]
    if cfg.get("processed_data_path"):
        paths["processed_data"] = cfg["processed_data_path"]
    if cfg.get("output_dir"):
        paths["outputs_dir"] = cfg["output_dir"]
    if "schedule_interval_seconds" in cfg:
        schedule["interval_seconds"] = cfg["schedule_interval_seconds"]

    env_outputs = os.getenv("OUTPUTS_DIR")
    if env_outputs:
        paths["outputs_dir"] = env_outputs

    paths.setdefault("outputs_dir", "outputs")
    paths.setdefault("raw_data", "data/raw/dataset.csv")
    paths.setdefault("sample_data", "data/sample/sample_dataset.csv")
    paths.setdefault("processed_data", "data/processed/processed.parquet")

    for key in ("outputs_dir", "raw_data", "sample_data", "processed_data"):
        paths[key] = _resolve_path(paths.get(key), root=root)

    schedule.setdefault("interval_seconds", 120)

    if "target_column" in cfg and dataset.get("target_column") is None:
        dataset["target_column"] = cfg["target_column"]
    if "numeric_columns" in cfg and not dataset.get("numeric_columns"):
        dataset["numeric_columns"] = list(cfg["numeric_columns"])
    if "categorical_columns" in cfg and not dataset.get("categorical_columns"):
        dataset["categorical_columns"] = list(cfg["categorical_columns"])

    dataset.setdefault("target_column", None)
    dataset.setdefault("numeric_columns", [])
    dataset.setdefault("categorical_columns", [])
    dataset.setdefault("id_columns", [])

    thresholds = dict(dataset.get("validation") or {})
    if isinstance(cfg.get("validation_thresholds"), dict):
        thresholds.update(cfg["validation_thresholds"])
    for flat_key in ("min_age", "max_age", "min_income", "max_emp_length"):
        if flat_key in cfg:
            thresholds[flat_key] = cfg[flat_key]
    thresholds.setdefault("min_age", 18)
    thresholds.setdefault("max_age", 100)
    dataset["validation"] = thresholds

    # Expose flat aliases so Member 2 functions and tests can read either style.
    cfg["dataset_path"] = paths["raw_data"]
    cfg["sample_data_path"] = paths["sample_data"]
    cfg["processed_data_path"] = paths["processed_data"]
    cfg["output_dir"] = paths["outputs_dir"]
    cfg["schedule_interval_seconds"] = int(schedule["interval_seconds"])
    cfg["target_column"] = dataset["target_column"]
    cfg["numeric_columns"] = list(dataset["numeric_columns"])
    cfg["categorical_columns"] = list(dataset["categorical_columns"])
    cfg["validation_thresholds"] = dict(thresholds)
    cfg["max_age"] = thresholds["max_age"]
    return cfg


def load_config(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Load the YAML configuration file and apply environment overrides.

    Args:
        path: Optional explicit path to a YAML settings file. Falls back to the
            ``CONFIG_PATH`` environment variable and then ``config/settings.yaml``.

    Returns:
        Normalized configuration dictionary ready for dependency injection.
    """
    cfg_path = Path(path or os.getenv("CONFIG_PATH") or DEFAULT_CONFIG_PATH)
    with open(cfg_path, "r", encoding="utf-8") as handle:
        raw_cfg = yaml.safe_load(handle) or {}
    return normalize_config(raw_cfg, root=PROJECT_ROOT)
