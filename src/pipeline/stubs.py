"""Contract-compatible stand-ins (Member 1).

These let the flow, the schedule, the dashboard and the soak test run before Members 2
and 3 deliver their modules. They follow the data contract in docs/output_spec.md.
The flow uses a stub only when the real module or function does not exist yet, and
says so in the log and in run_summary.json (`stub_modules`).

The synthetic dataset below is for pipeline testing only. It is not the project dataset.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _synthetic(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "age": rng.integers(20, 70, n).astype(float),
            "income": rng.normal(55000, 15000, n).round(0),
            "loan_amount": rng.normal(12000, 5000, n).clip(500).round(0),
            "interest_rate": rng.normal(11, 3, n).round(2),
            "home_ownership": rng.choice(["RENT", "OWN", "MORTGAGE"], n),
            "loan_grade": rng.choice(list("ABCDE"), n),
            "default": rng.integers(0, 2, n),
        }
    )
    df.loc[rng.choice(n, 120, replace=False), "interest_rate"] = np.nan
    return df


def _numeric_cols(df: pd.DataFrame, cfg: dict) -> list[str]:
    declared = (cfg.get("dataset") or {}).get("numeric_columns") or []
    cols = [c for c in declared if c in df.columns]
    return cols or list(df.select_dtypes("number").columns)


# ---------------------------------------------------------------- Member 2 contract
def ingest_data(cfg: dict) -> tuple[pd.DataFrame, dict]:
    started = time.perf_counter()
    raw = (cfg.get("paths") or {}).get("raw_data")
    if raw and Path(raw).exists():
        df, source, size = pd.read_csv(raw), "file", os.path.getsize(raw)
    else:
        df, source, size = _synthetic(), "synthetic", 0
    metrics = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "source": source,
        "file_size_bytes": int(size),
        "load_seconds": round(time.perf_counter() - started, 3),
    }
    return df, metrics


def preprocess_data(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict, dict]:
    rows_in = len(df)
    nums = _numeric_cols(df, cfg)
    df = df.drop_duplicates().copy()
    duplicates_removed = rows_in - len(df)

    missing_before = df[nums].isna().sum()
    imputed_by_column = {c: int(n) for c, n in missing_before.items() if n > 0}
    for col in imputed_by_column:
        df[col] = df[col].fillna(df[col].median())
    missing_after = df[nums].isna().sum()

    summary_stats = df[nums].describe().T
    for col in nums:
        lo, hi = df[col].min(), df[col].max()
        df[col] = 0.0 if hi == lo else (df[col] - lo) / (hi - lo)

    tables = {
        "summary_statistics": summary_stats,
        "data_types": df.dtypes.astype(str).rename("dtype").to_frame(),
        "missing_values": pd.DataFrame(
            {"before": missing_before, "after": missing_after}
        ),
    }
    metrics = {
        "rows_in": int(rows_in),
        "rows_out": int(len(df)),
        "duplicates_removed": int(duplicates_removed),
        "null_count_before": int(missing_before.sum()),
        "null_count_after": int(missing_after.sum()),
        "imputed_by_column": imputed_by_column,
        "imputation_status": "Imputed" if imputed_by_column else "Not required",
        "normalization_method": "min-max",
    }
    return df, metrics, tables


# ---------------------------------------------------------------- Member 3 contract
def run_statistics(df: pd.DataFrame, cfg: dict) -> tuple[dict, dict]:
    nums = _numeric_cols(df, cfg)
    corr = df[nums].corr()
    pair, best = None, 0.0
    for i, a in enumerate(nums):
        for b in nums[i + 1:]:
            value = corr.loc[a, b]
            if pd.notna(value) and abs(value) >= abs(best):
                pair, best = (a, b), float(value)
    metrics = {"strongest_pair": list(pair) if pair else [], "strongest_corr": round(best, 3)}
    return {"correlation_pearson": corr}, metrics


def run_feature_analysis(df: pd.DataFrame, cfg: dict) -> tuple[dict, dict]:
    target = (cfg.get("dataset") or {}).get("target_column")
    nums = [c for c in _numeric_cols(df, cfg) if c != target]
    if target in df.columns and pd.api.types.is_numeric_dtype(df[target]):
        scores = df[nums].corrwith(df[target]).abs().fillna(0)
    else:
        scores = df[nums].std().fillna(0)
    scores = scores.sort_values(ascending=False)
    table = scores.rename("importance").to_frame()
    return {"feature_importance": table}, {"top_features": list(scores.index[:3])}


def make_charts(df: pd.DataFrame, cfg: dict, out_dir: Path) -> list[str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nums = _numeric_cols(df, cfg)
    paths = []

    fig, ax = plt.subplots(figsize=(5, 4))
    corr = df[nums].corr()
    ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(nums)), nums, rotation=90)
    ax.set_yticks(range(len(nums)), nums)
    ax.set_title("Correlation heatmap (stub)")
    fig.tight_layout()
    path = out_dir / "correlation_heatmap.png"
    fig.savefig(path, dpi=80)
    plt.close(fig)
    paths.append(str(path))

    if nums:
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.hist(df[nums[0]].dropna(), bins=30)
        ax.set_title(f"Distribution of {nums[0]} (stub)")
        fig.tight_layout()
        path = out_dir / f"hist_{nums[0]}.png"
        fig.savefig(path, dpi=80)
        plt.close(fig)
        paths.append(str(path))
    return paths


def make_insights(metrics: dict) -> list[str]:
    pre = metrics.get("preprocess", {})
    stat = metrics.get("statistics", {})
    feat = metrics.get("features", {})
    out = [f"{pre.get('rows_out', 'n/a')} rows were processed in this run."]
    status = str(pre.get("imputation_status") or "").strip().lower().replace("_", " ")
    if status == "not required":
        out.append("No numeric values were missing, so imputation was not required.")
    else:
        out.append(
            f"{pre.get('null_count_before', 0)} missing numeric values were imputed "
            f"({pre.get('null_count_after', 0)} remain)."
        )
    if stat.get("strongest_pair"):
        a, b = stat["strongest_pair"]
        out.append(f"The strongest correlation is between {a} and {b} (r = {stat['strongest_corr']}).")
    if feat.get("top_features"):
        out.append("Top features: " + ", ".join(feat["top_features"]) + ".")
    return out
