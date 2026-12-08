"""EDA modules: statistics, features, charts, insights (Member 3 modules)."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.pipeline import charts, features, insights, statistics

NUMERIC = [
    "person_age", "person_income", "person_emp_length", "loan_amnt",
    "loan_int_rate", "loan_percent_income", "cb_person_cred_hist_length",
]
CATEGORICAL = ["person_home_ownership", "loan_intent", "loan_grade", "cb_person_default_on_file"]
TARGET = "loan_status"
CFG = {"dataset": {"target_column": TARGET, "numeric_columns": NUMERIC, "categorical_columns": CATEGORICAL}}


def make_frame(n: int = 800, seed: int = 7) -> pd.DataFrame:
    """Credit-risk-like data. Default risk follows loan_percent_income and loan_grade."""
    rng = np.random.default_rng(seed)
    age = rng.integers(20, 60, n).astype(float)
    history = np.clip(age - 18 + rng.integers(-2, 3, n), 2, 30)  # tied to age on purpose
    income = rng.lognormal(10.8, 0.5, n).round(0)
    amount = rng.integers(500, 30000, n).astype(float)
    percent = (amount / income).round(2)
    grade = rng.choice(list("ABCDE"), n, p=[0.3, 0.3, 0.2, 0.15, 0.05])
    logit = -3.0 + 9.0 * percent + 0.9 * np.array([ord(g) - ord("A") for g in grade])
    status = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame(
        {
            "person_age": age,
            "person_income": income,
            "person_emp_length": rng.integers(0, 20, n).astype(float),
            "loan_amnt": amount,
            "loan_int_rate": rng.normal(11, 3, n).round(2),
            "loan_percent_income": percent,
            "cb_person_cred_hist_length": history,
            "person_home_ownership": rng.choice(["RENT", "OWN", "MORTGAGE"], n),
            "loan_intent": rng.choice(["EDUCATION", "MEDICAL", "VENTURE"], n),
            "loan_grade": grade,
            "cb_person_default_on_file": rng.choice(["Y", "N"], n, p=[0.2, 0.8]),
            TARGET: status,
        }
    )


def min_max(df: pd.DataFrame) -> pd.DataFrame:
    scaled = df.copy()
    for col in NUMERIC:
        lo, hi = scaled[col].min(), scaled[col].max()
        scaled[col] = (scaled[col] - lo) / (hi - lo)
    return scaled


@pytest.fixture(scope="module")
def frame():
    return make_frame()


# ---------------------------------------------------------------- statistics
def test_statistics_returns_the_tables_and_metrics_the_contract_needs(frame):
    tables, metrics = statistics.run_statistics(frame, CFG)

    for name in ("correlation_pearson", "correlation_spearman", "correlation_pairs",
                 "correlation_with_target", "numeric_vs_categorical", "categorical_association",
                 "binning_table", "target_distribution"):
        assert name in tables, name
    pearson = tables["correlation_pearson"]
    assert pearson.index.name == "feature"
    assert list(pearson.columns) == NUMERIC
    assert np.allclose(np.diag(pearson.to_numpy()), 1.0)
    assert np.allclose(pearson.to_numpy(), pearson.to_numpy().T)

    assert sorted(metrics["strongest_pair"]) == ["cb_person_cred_hist_length", "person_age"]
    assert 0.9 < metrics["strongest_corr"] <= 1.0
    assert metrics["strongest_target_correlation"]["feature"] == "loan_percent_income"
    assert metrics["strongest_target_association"]["feature"] == "loan_grade"
    assert metrics["target_positive_rate"] == pytest.approx(frame[TARGET].mean(), abs=1e-4)
    assert metrics["rows_analysed"] == len(frame)
    json.dumps(metrics)  # plain Python values only


def test_correlation_pairs_are_sorted_by_strength(frame):
    pairs = statistics.run_statistics(frame, CFG)[0]["correlation_pairs"]
    assert len(pairs) == len(NUMERIC) * (len(NUMERIC) - 1) // 2
    assert pairs["abs_pearson"].is_monotonic_decreasing
    assert {pairs.iloc[0]["feature_a"], pairs.iloc[0]["feature_b"]} == {"person_age", "cb_person_cred_hist_length"}


def test_binning_uses_real_units_and_covers_every_row(frame):
    table = statistics.run_statistics(frame, CFG)[0]["binning_table"]
    income = table[table["feature"] == "person_income"]
    assert len(income) == 4
    assert income["count"].sum() == len(frame)
    assert income["share_pct"].sum() == pytest.approx(100, abs=0.1)
    assert income["positive_rate_pct"].between(0, 100).all()
    first_low = float(income.iloc[0]["range"].split(" to ")[0].replace(",", ""))
    assert first_low == pytest.approx(frame["person_income"].min(), abs=1)  # rupees or dollars, not 0..1


def test_statistics_keeps_working_without_a_target_or_with_a_constant_column(frame):
    tables, metrics = statistics.run_statistics(frame.drop(columns=[TARGET]), CFG)
    assert "correlation_with_target" not in tables and "target_distribution" not in tables
    assert "strongest_pair" in metrics and "target_positive_rate" not in metrics

    flat = frame.copy()
    flat["person_emp_length"] = 5.0
    flat.loc[:20, "loan_int_rate"] = np.nan
    tables, metrics = statistics.run_statistics(flat, CFG)
    assert "correlation_pairs" in tables
    assert "person_emp_length" not in metrics["strongest_pair"]
    json.dumps(metrics)


# ---------------------------------------------------------------- features
def test_feature_importance_finds_the_planted_driver_and_is_deterministic(frame):
    tables, metrics = features.run_feature_analysis(frame, CFG)
    table = tables["feature_importance"]

    assert metrics["top_features"][0] == "loan_percent_income"
    assert len(metrics["top_features"]) == 5
    assert list(table.index[:5]) == metrics["top_features"]
    assert table["rf_importance"].sum() == pytest.approx(1.0, abs=0.01)
    assert list(table["rf_rank"]) == list(range(1, len(table) + 1))
    assert set(table.index) == set(NUMERIC + CATEGORICAL)
    assert set(table["type"]) == {"numeric", "categorical"}

    again = features.run_feature_analysis(frame, CFG)[0]["feature_importance"]
    pd.testing.assert_frame_equal(table, again)


def test_feature_importance_does_not_change_when_features_are_scaled(frame):
    raw = features.run_feature_analysis(frame, CFG)[0]["feature_importance"]
    scaled = features.run_feature_analysis(min_max(frame), CFG)[0]["feature_importance"]
    assert scaled.index[0] == raw.index[0] == "loan_percent_income"
    assert np.allclose(raw["rf_importance"], scaled.reindex(raw.index)["rf_importance"], atol=1e-3)


def test_encoding_tables_describe_every_category(frame):
    tables, metrics = features.run_feature_analysis(frame, CFG)
    mapping, sample = tables["encoding_mapping"], tables["encoded_sample"]

    assert len(mapping) == sum(frame[c].nunique() for c in CATEGORICAL)
    grade = mapping[mapping["feature"] == "loan_grade"]
    assert list(grade["category"]) == list("ABCDE")
    assert list(grade["ordinal_code"]) == [0, 1, 2, 3, 4]
    assert grade["count"].sum() == len(frame)
    assert len(sample) == 10
    assert set(mapping["one_hot_column"]) <= set(sample.columns)
    assert TARGET in sample.columns
    assert metrics["encoded_feature_count"] == len(NUMERIC) + len(mapping)


def test_feature_analysis_without_a_target_falls_back_to_variance(frame):
    tables, metrics = features.run_feature_analysis(frame.drop(columns=[TARGET]), CFG)
    assert metrics["top_features"]
    assert "variance" in metrics["importance_method"]
    assert "variance_share" in tables["feature_importance"].columns


# ---------------------------------------------------------------- charts
def test_make_charts_writes_every_png(frame, tmp_path):
    paths = charts.make_charts(frame, CFG, tmp_path / "charts")

    assert len(paths) == len(charts.BUILDERS) == 9
    assert [Path(p).name[:2] for p in paths] == [f"{i:02d}" for i in range(1, 10)]
    for path in paths:
        with open(path, "rb") as handle:
            assert handle.read(8) == b"\x89PNG\r\n\x1a\n"


def test_histogram_bins_stay_small_for_large_whole_numbers():
    """Incomes are whole numbers too: one bar per value would mean tens of thousands of bars."""
    assert charts._histogram_bins(pd.Series([9_600, 40_000, 95_000, 120_000])) == 30
    years = charts._histogram_bins(pd.Series([1.0, 2.0, 5.0, 9.0]))
    assert list(years) == [0.5 + i for i in range(10)]  # nine bars, one per whole number 1..9
    assert charts._histogram_bins(pd.Series([0.1, 0.25, 0.4])) == 30


def test_make_charts_on_a_tiny_sample_is_quick(frame, tmp_path):
    started = time.perf_counter()
    paths = charts.make_charts(frame.head(28), CFG, tmp_path)
    assert len(paths) == 9
    assert time.perf_counter() - started < 30


def test_make_charts_without_a_target_still_draws_the_feature_charts(frame, tmp_path):
    paths = charts.make_charts(frame.drop(columns=[TARGET]), CFG, tmp_path)
    names = [Path(p).name for p in paths]
    assert "02_numeric_distributions.png" in names
    assert "04_correlation_heatmap.png" in names
    assert "01_target_balance.png" not in names


def test_one_broken_chart_does_not_stop_the_others(frame, tmp_path, monkeypatch):
    def boom(_data):
        raise RuntimeError("chart failed")

    monkeypatch.setattr(charts, "BUILDERS", [("01_bad", boom), *charts.BUILDERS[1:3]])
    paths = charts.make_charts(frame, CFG, tmp_path)
    assert [Path(p).name for p in paths] == [name + ".png" for name, _ in charts.BUILDERS[1:3]]


# ---------------------------------------------------------------- insights
def _metrics(frame):
    _, stat = statistics.run_statistics(frame, CFG)
    _, feat = features.run_feature_analysis(frame, CFG)
    pre = {"rows_in": 1000, "rows_out": 800, "null_count_before": 40, "null_count_after": 0,
           "imputed_by_column": {"person_emp_length": 25, "loan_int_rate": 15}}
    return {"preprocess": pre, "statistics": stat, "features": feat}


def test_insights_are_three_to_five_readable_sentences(frame):
    result = insights.make_insights(_metrics(frame))

    assert 3 <= len(result) <= 5
    assert all(isinstance(s, str) and s.endswith(".") for s in result)
    text = " ".join(result)
    assert "800 rows" in text and "200 duplicate or invalid rows" in text
    assert "`loan_percent_income`" in text and "`loan_grade`" in text
    assert "balanced" in text


def test_insights_never_fail_on_missing_metrics():
    for metrics in ({}, {"preprocess": {}}, {"statistics": {"numeric_features": ["a"]}}, None):
        result = insights.make_insights(metrics)
        assert 3 <= len(result) <= 5, metrics


def test_insights_wording_follows_the_class_balance():
    stat = {"target_column": "loan_status", "target_positive_label": 1}
    skewed = " ".join(insights.make_insights({"statistics": {**stat, "target_positive_rate": 0.2187}}))
    even = " ".join(insights.make_insights({"statistics": {**stat, "target_positive_rate": 0.5}}))
    assert "imbalanced" in skewed and "3.6 to 1" in skewed
    assert "reasonably balanced" in even
