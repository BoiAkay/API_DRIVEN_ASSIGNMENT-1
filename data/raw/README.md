# Raw Dataset Instructions

Place the full public dataset manually at:

```text
data/raw/credit_risk_dataset.csv
```

> **Important:** Never download the dataset automatically inside the scheduled pipeline loop (`ingest_data` reads only from the local filesystem).

## Recommended Dataset

- **Dataset:** Credit Risk Dataset (e.g., Kaggle `laotse/credit-risk-dataset`)
- **Target Column:** `loan_status` (`0` = non-default, `1` = default)
- **Expected Columns:**
  - **Numeric:** `person_age`, `person_income`, `person_emp_length`, `loan_amnt`, `loan_int_rate`, `loan_percent_income`, `cb_person_cred_hist_length`
  - **Categorical:** `person_home_ownership`, `loan_intent`, `loan_grade`, `cb_person_default_on_file`

## Local Smoke Testing Without the Full Dataset

A synthetic 28-row fixture is provided at `data/sample/sample_dataset.csv` containing numeric and categorical features, missing numeric cells, exact duplicates, and an out-of-range age (`person_age > 100`) for unit tests and local verification.
