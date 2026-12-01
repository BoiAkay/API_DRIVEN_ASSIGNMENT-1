"""Creates the Prefect deployment with a 120-second schedule and runs it (Member 1).

Run with:  python -m src.flows.serve
This process must stay alive: it registers the deployment in Prefect Cloud and executes
every scheduled run. In production it runs inside the `pipeline` docker-compose service.
"""
from __future__ import annotations

from prefect import serve

from src.config import load_config
from src.flows.pipeline_flow import pipeline


def main() -> None:
    cfg = load_config()
    schedule = cfg["schedule"]
    deployment = pipeline.to_deployment(
        name=schedule.get("deployment_name", "pipeline-every-2-min"),
        interval=schedule.get("interval_seconds", 120),
        concurrency_limit=schedule.get("concurrency_limit", 1),
        tags=["group116", "dataops"],
    )
    print(
        f"Serving '{deployment.name}' every {schedule.get('interval_seconds', 120)} seconds. "
        "Press Ctrl+C to stop."
    )
    serve(deployment)


if __name__ == "__main__":
    main()
