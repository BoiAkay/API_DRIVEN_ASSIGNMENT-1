# API_DRIVEN_ASSIGNMENT-1

Group 116, AIMLCZG549 API-driven Cloud Native Solutions, Assignment I.

A cloud-based data pipeline for the public Credit Risk Dataset (Kaggle). A Prefect flow runs every 120 seconds in Prefect Cloud, cleans and analyses the data, writes the results to an output folder and logs every step. A Streamlit dashboard shows the status and the results. The application details are read through the Prefect Cloud REST API and tested with Postman.

## Team and contributions

Roles and main deliverables as agreed in the assignment roadmap. The project report lists the evidence for each member.

| Member | Name | Role | Main deliverables |
| --- | --- | --- | --- |
| 1 | Ayush Kumar Gupta | Cloud and DataOps lead (critical path owner) | Prefect Cloud workspace, VM, flow, schedule, logs, run summary and history writer, docker-compose deployment, soak test |
| 2 | Rishitosh Gour | Data engineering and dashboard lead | Business problem, dataset, ingestion, preprocessing with validation, data contract, dashboard shell, status and statistics sections |
| 3 | Sankaragomathy E | EDA lead | Correlations, associations, binning, encoding, feature importance, charts, insight sentences, dashboard EDA and insights sections |
| 4 | Meenakshi Vashistha | API, quality and documentation lead | Repository and CI, Postman collection, display script, API tests, report, video, submission |
