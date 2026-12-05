# Member 2 Report Draft — Data Engineering & Dashboard

## 1.1 Business Understanding

Consumer lending institutions face recurring credit-default exposure when underwriting personal and educational loans. Estimating borrower default risk reliably requires up-to-date, validated applicant profiles—covering age, annual income, employment tenure, loan grade, interest rate, and historical credit records—before risk-scoring or portfolio-monitoring teams consume downstream analytics.

The primary stakeholders for this pipeline are **credit risk analysts and operations leads** who monitor incoming loan-application batches. The prediction target is the binary indicator `loan_status` (`0` = non-default, `1` = default). Operational success is measured along two dimensions: (1) **data quality reliability**, defined as zero unvalidated missing numeric values, zero duplicate records, and strict adherence to domain range constraints (`person_age` within `[18, 100]`) on every processed batch; and (2) **execution cadence reliability**, defined as sustained, non-overlapping scheduled runs completing well within the 120-second SLA.

Running the workflow on an automated **2-minute cadence** ensures that newly landed application extracts are validated, cleaned, summarized, and surfaced to stakeholders with minimal latency while immediately exposing schema drift, malformed types, or anomalous inputs through automated logging and dashboard alerts.

## 1.2 Dataset & Ingestion

To support reproducible credit-risk preprocessing and exploratory analysis, the pipeline targets a tabular consumer credit-risk dataset (placeholder: `[INSERT PUBLIC DATASET URL AND LICENCE HERE, e.g., Kaggle Credit Risk Dataset]`) stored manually under `data/raw/dataset.csv`. Fetching data from the local filesystem rather than downloading inside the scheduled loop guarantees deterministic runtime behavior, avoids external network rate limits during 2-minute execution cycles, and preserves strict separation between data acquisition and orchestration.

The dataset's breadth—combining seven continuous/discrete numeric indicators (`person_age`, `person_income`, `person_emp_length`, `loan_amnt`, `loan_int_rate`, `loan_percent_income`, `cb_person_cred_hist_length`) with four categorical borrower and loan attributes (`person_home_ownership`, `loan_intent`, `loan_grade`, `cb_person_default_on_file`) alongside `loan_status`—is large and heterogeneous enough to exercise real-world ingestion schema checks, type coercion, missingness auditing, outlier filtering, and multivariate correlation analysis. For offline unit testing and container verification without the full dataset, a deterministic 28-row synthetic fixture (`data/sample/sample_dataset.csv`) mirrors the exact schema and intentionally injects duplicates, missing numeric cells, and an out-of-range age (`144`).

During ingestion (`src/pipeline/ingest.py`), the pipeline enforces structural checks—verifying file existence, non-empty row counts, and presence of all configured schema columns—before emitting structured ingestion metrics (`rows_in`, `columns`, `file_size_bytes`, `load_time_seconds`, `schema_valid`).

## 1.3 Preprocessing

The preprocessing stage (`src/pipeline/preprocess.py`) implements a deterministic, audit-logged cleaning pipeline driven by `config/settings.yaml`:

1. **Type Inspection & Coercion**: Numeric columns stored as strings (e.g., comma-formatted incomes) are coerced to numeric types, and before/after types are recorded in `data_types.csv`.
2. **Pre-Cleaning Missing-Value Validation**: Missing counts and percentages are computed across all columns prior to row filtering so analysts can inspect raw completeness.
3. **Deduplication & Domain Filtering**: Exact duplicate records and out-of-range observations (such as `person_age > 100` or negative income) are removed while preserving `NaN` values for the subsequent imputation step.
4. **Conditional Median Imputation**: Missingness in numeric columns is evaluated on every run. When numeric nulls are present, each affected column is imputed using its sample median—chosen over the mean to remain robust against right-skewed income and loan-amount distributions—and `imputation_status` is recorded as `"Imputed"`. When zero numeric nulls exist, imputation is skipped explicitly (`imputation_status = "Not required"`). A post-imputation assertion verifies `null_count_after == 0`.
5. **Min-Max Normalization & Unscaled Preservation**: Numeric features are scaled to `[0, 1]` via `MinMaxScaler` and persisted to Parquet (`data/processed/processed.parquet`) alongside `normalization_before_after.csv`. Scaling to `[0, 1]` places heterogeneous magnitudes (such as `person_income` in tens of thousands and `loan_percent_income` in `[0, 1]`) onto a comparable range for downstream modeling while preserving relative distances and distribution shapes. Crucially, a clean **unscaled copy** (`unscaled_df`) is returned separately so Member 3's EDA charts display interpretable original units (dollars, years, percentages).

## 1.5 Dashboard (Member 2 Sections)

The monitoring interface (`src/dashboard/app.py`, `status_section.py`, `statistics_section.py`, `loader.py`) is designed as a stateless Streamlit service reading `outputs/` as a read-only Docker volume, with zero access to Prefect API secrets:

- **Pipeline Status & Cadence Timeline**: Surfaces the latest run state (`Completed` / `Failed`), last execution timestamp (UTC), computed next run due (`+120s`), rolling success rate across the last 50 runs, and a duration-over-time cadence chart derived from `outputs/run_history.jsonl`.
- **Processing Statistics & Validation Tables**: Displays `rows_in`, `rows_out`, `duplicates_removed`, pre/post null counts, a clear imputation status indicator (*Imputation not required* vs. per-column imputed counts), and interactive tables for `data_types.csv`, `summary_stats.csv`, `missing_values_before_after.csv`, and `normalization_before_after.csv`.
- **Activity Log & Extensibility**: Streams the last 50 lines of `outputs/latest/pipeline.log`, displays a live UTC refresh timestamp with configurable auto-refresh, degrades safely when output files are missing or partially written, and exposes dedicated placeholder hooks for Member 3's EDA charts and automated insights.
