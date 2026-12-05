# Output spec and module contract (Member 1)

Share this with Members 2 and 3. Change it only by pull request.

## 1. Module functions the flow calls

The flow calls these through `src/flows/contract.py`. Put each function in the file shown.
Until a file exists, the flow uses a stub from `src/pipeline/stubs.py` and logs a warning.

| File | Function | Returns |
| --- | --- | --- |
| `src/pipeline/ingest.py` (M2) | `ingest_data(cfg)` | `(df, metrics)` |
| `src/pipeline/preprocess.py` (M2) | `preprocess_data(df, cfg)` | `{"processed_df", "unscaled_df", "metrics", "tables"}` |
| `src/pipeline/statistics.py` (M3) | `run_statistics(df, cfg)` | `(tables, metrics)` |
| `src/pipeline/features.py` (M3) | `run_feature_analysis(df, cfg)` | `(tables, metrics)` |
| `src/pipeline/charts.py` (M3) | `make_charts(df, cfg, out_dir)` | list of full paths of saved image files |
| `src/pipeline/insights.py` (M3) | `make_insights(metrics)` | list of 3 to 5 sentences |

- `cfg` is the dict loaded from `config/settings.yaml`. Read column names from `cfg["dataset"]` and paths from `cfg["paths"]`.
- `processed_df` is min-max scaled. `unscaled_df` holds the same cleaned rows in real units. The flow gives `unscaled_df` to `run_statistics` and `make_charts` (so charts and tables show real units) and `processed_df` to `run_feature_analysis`. The older 3-tuple `(df_processed, metrics, tables)` is still accepted; then every stage gets `df_processed`.
- `tables` is a dict `{name: pandas DataFrame}`. Each is saved as `tables/<name>.csv`. Use unique names. If the index carries meaning (for example column names), keep it as a named non-default index.
- `make_charts` saves PNG files into `out_dir` (already created). Use `matplotlib.use("Agg")`. Keep images small (dpi 80 to 100) to protect the 70 second budget.
- `make_insights(metrics)` receives `{"ingest": {...}, "preprocess": {...}, "statistics": {...}, "features": {...}}`, the metrics dicts returned by the stages.
- Do not read the Prefect API or write outside `out_dir`. Return plain Python values (numbers, strings, lists, dicts).

## 2. Metrics keys the dashboard and logs rely on

| Stage | Keys (use these exact names) |
| --- | --- |
| ingest | `rows`, `columns`, `file_size_bytes`, `load_seconds` |
| preprocess | `rows_in`, `rows_out`, `duplicates_removed`, `null_count_before`, `null_count_after`, `imputed_by_column` (dict), `imputation_status` (`"Imputed"` or `"Not required"`), `normalization_method` |
| statistics | free to add. Suggested: `strongest_pair` (list of two names), `strongest_corr` |
| features | `top_features` (list of names, best first) |

Missing keys become `null` in the summary. Nothing crashes.

## 3. Files written for each run

```
outputs/
  runs/<UTC timestamp>_<run name>/
    run_summary.json
    pipeline.log
    tables/*.csv
    charts/*.png
  latest -> runs/<newest>          (symlink, switched atomically)
  run_history.jsonl                (one JSON line per run, Completed or Failed)
```

The dashboard reads `outputs/latest/...` and `outputs/run_history.jsonl`. It must handle
a missing `latest` (before the first run) and an empty history file.

### run_summary.json

```json
{
  "run_id": "crafty-peacock",
  "flow_run_id": "uuid from Prefect",
  "folder": "20261201T024954Z_crafty-peacock",
  "state": "Completed",
  "started_at": "2026-12-01T02:49:54+00:00",
  "ended_at": "2026-12-01T02:49:55+00:00",
  "duration_seconds": 0.46,
  "schedule_interval_seconds": 120,
  "stage_durations": {"ingest": 0.002, "preprocess": 0.024},
  "rows_in": 2000,
  "rows_out": 2000,
  "columns": 7,
  "duplicates_removed": 0,
  "null_count_before": 120,
  "null_count_after": 0,
  "imputed_by_column": {"interest_rate": 120},
  "imputation_status": "Imputed",
  "normalization_method": "min-max",
  "top_features": ["default", "age", "loan_amount"],
  "insights": ["2000 rows were processed in this run."],
  "charts": ["charts/correlation_heatmap.png"],
  "tables": ["correlation_pearson.csv", "missing_values.csv"],
  "stub_modules": ["ingest_data"],
  "module_metrics": {"ingest": {}, "preprocess": {}},
  "error": null
}
```

All times are UTC ISO 8601. `charts` paths are relative to the run folder, so the
dashboard opens `outputs/latest/<path>`. `next run due` = `started_at` + `schedule_interval_seconds`.

### run_history.jsonl

One JSON object per line with: `run_id`, `flow_run_id`, `folder`, `state`, `started_at`,
`ended_at`, `duration_seconds`, `rows_in`, `rows_out`, `null_count_before`,
`null_count_after`, `imputation_status`, `top_features`, `stub_modules`, `error`.
Failed runs have `state: "Failed"` and an `error` text. Every line has all the keys above;
the ones a failed run never reached (for example `rows_in`, `rows_out`, `top_features`) are `null`.
The file keeps the last 5000 lines.

### pipeline.log

Lines of the latest run: `<UTC time> <LEVEL> run_id=... stage=... msg=... key=value ...`.
The same lines appear in Prefect Cloud.

## 4. Open points for Members 2 and 3

1. Decided: `preprocess_data` returns `unscaled_df` next to `processed_df`. The flow gives
   `unscaled_df` to `run_statistics` and `make_charts` (real units) and `processed_df` to
   `run_feature_analysis`.
2. Agree the table names so the dashboard can find them (suggested: `summary_statistics`,
   `data_types`, `missing_values`, `correlation_pearson`, `feature_importance`).
