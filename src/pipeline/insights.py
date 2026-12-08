"""Plain-language insights for the dashboard, built from the module metrics.

Contract (docs/output_spec.md): make_insights(metrics) -> list of 3 to 5 sentences.
metrics = {"ingest", "preprocess", "statistics", "features"} dictionaries. Every key is
optional, so a missing value only drops that sentence.
"""
from __future__ import annotations

MIN_SENTENCES = 3
MAX_SENTENCES = 5


def _name(value) -> str:
    return f"`{value}`"


def _join(names) -> str:
    names = [_name(n) for n in names]
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def _strength(r: float) -> str:
    size = abs(r)
    word = "strong" if size >= 0.7 else "moderate" if size >= 0.4 else "weak"
    return f"{word} {'positive' if r >= 0 else 'negative'}"


def _number(value) -> int | None:
    return int(value) if isinstance(value, (int, float)) else None


def _data_sentence(pre: dict, stat: dict) -> str | None:
    rows_out = _number(pre.get("rows_out", stat.get("rows_analysed")))
    if rows_out is None:
        return None
    rows_in = _number(pre.get("rows_in"))
    text = f"The run analysed {rows_out:,} rows"
    if rows_in is not None and rows_in > rows_out:
        text += f" after removing {rows_in - rows_out:,} duplicate or invalid rows"
    missing = _number(pre.get("null_count_before"))
    if missing:
        columns = len(pre.get("imputed_by_column") or {})
        where = f" in {columns} column{'s' if columns != 1 else ''}" if columns else ""
        left = _number(pre.get("null_count_after")) or 0
        text += f"; {missing:,} missing values{where} were imputed and {left:,} remain"
    elif missing == 0:
        text += "; no values were missing, so imputation was not required"
    return text + "."


def _balance_sentence(stat: dict) -> str | None:
    rate = stat.get("target_positive_rate")
    target = stat.get("target_column")
    if rate is None or not target:
        return None
    label = stat.get("target_positive_label", 1)
    text = f"Class {label} makes up {rate:.1%} of the rows in {_name(target)}"
    if min(rate, 1 - rate) < 0.35:
        ratio = max(rate, 1 - rate) / max(min(rate, 1 - rate), 1e-9)
        text += f", so the classes are imbalanced (about {ratio:.1f} to 1) and accuracy alone would be misleading"
    else:
        text += ", so the classes are reasonably balanced"
    return text + "."


def _correlation_sentence(stat: dict) -> str | None:
    parts = []
    pair, corr = stat.get("strongest_pair"), stat.get("strongest_corr")
    if pair and len(pair) == 2 and corr is not None:
        parts.append(
            f"the strongest correlation between numeric features is the {_strength(corr)} one "
            f"between {_name(pair[0])} and {_name(pair[1])} (r = {corr:.2f})"
        )
    top = stat.get("strongest_target_correlation")
    if top and top.get("pearson_r") is not None and stat.get("target_column"):
        parts.append(
            f"{_name(top['feature'])} is the numeric feature most correlated with "
            f"{_name(stat['target_column'])} (r = {top['pearson_r']:.2f})"
        )
    if not parts:
        return None
    sentence = ", and ".join(parts) + "."
    return sentence[0].upper() + sentence[1:]


def _categorical_sentence(stat: dict) -> str | None:
    top = stat.get("strongest_target_association")
    if top and stat.get("target_column"):
        return (
            f"Among the categorical features, {_name(top['feature'])} is the most associated with "
            f"{_name(stat['target_column'])} (Cramer's V = {top['cramers_v']:.2f})."
        )
    top = stat.get("strongest_numeric_categorical")
    if top:
        return (
            f"{_name(top['numeric'])} differs the most between the groups of "
            f"{_name(top['categorical'])} (eta squared = {top['eta_squared']:.2f})."
        )
    return None


def _importance_sentence(feat: dict, stat: dict) -> str | None:
    top = [name for name in (feat.get("top_features") or [])[:3]]
    if not top:
        return None
    method = str(feat.get("importance_method") or "")
    target = feat.get("target_column") or stat.get("target_column")
    if "random forest" in method and target:
        return f"The random forest ranks {_join(top)} as the most important features for {_name(target)}."
    return f"The features with the largest share of the variance are {_join(top)}."


def _fallback_sentences(pre: dict, stat: dict, feat: dict) -> list[str]:
    extra = []
    numeric, categorical = stat.get("numeric_features"), stat.get("categorical_features")
    if numeric is not None or categorical is not None:
        extra.append(
            f"{len(numeric or [])} numeric and {len(categorical or [])} categorical features were analysed."
        )
    if stat.get("target_positive_rate") is None:
        extra.append("No two-class target column was found, so the target-based statistics were skipped.")
    extra.append("The tables and charts of this run were written to the outputs folder.")
    extra.append("Open the tables on this page for the full numbers behind these statements.")
    return extra


def make_insights(metrics: dict) -> list[str]:
    metrics = metrics or {}
    pre = metrics.get("preprocess") or {}
    stat = metrics.get("statistics") or {}
    feat = metrics.get("features") or {}
    sentences = [
        s
        for s in (
            _data_sentence(pre, stat),
            _balance_sentence(stat),
            _correlation_sentence(stat),
            _categorical_sentence(stat),
            _importance_sentence(feat, stat),
        )
        if s
    ]
    for extra in _fallback_sentences(pre, stat, feat):
        if len(sentences) >= MIN_SENTENCES:
            break
        sentences.append(extra)
    return sentences[:MAX_SENTENCES]
