"""Print six application details of the pipeline from the Prefect REST API (assignment activity 3.2).

Reads PREFECT_API_URL and PREFECT_API_KEY from the environment, or from the .env file in the repository
root (the two values Prefect itself uses). Only read requests are sent and the key is never printed.

  python scripts/api_display.py
  python scripts/api_display.py --flow data-pipeline --deployment pipeline-every-2-min

Exit code 0 when all six details were read, 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIMEOUT_SECONDS = 30
NOT_STARTED = ["SCHEDULED", "PENDING"]  # START_TIME_DESC sorts future scheduled runs first, so leave them out


class ApiError(Exception):
    pass


def read_env_file(path: Path) -> dict:
    values = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                values[key.strip()] = value.strip().strip("\"'")
    return values


def load_settings(env_file: Path) -> tuple[str, str]:
    file_values = read_env_file(env_file)
    url = os.environ.get("PREFECT_API_URL") or file_values.get("PREFECT_API_URL", "")
    key = os.environ.get("PREFECT_API_KEY") or file_values.get("PREFECT_API_KEY", "")
    if not url:
        raise ApiError(f"PREFECT_API_URL is not set (environment or {env_file})")
    return url.rstrip("/"), key


def post(base: str, key: str, path: str, body: dict):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return json.load(response)
    except urllib.error.HTTPError as err:
        text = err.read().decode("utf-8", "replace")
        try:
            detail = json.loads(text).get("detail") or text
        except ValueError:
            detail = text
        raise ApiError(f"POST {path} answered HTTP {err.code}: {str(detail)[:120]}") from None
    except (urllib.error.URLError, OSError) as err:
        raise ApiError(f"POST {path} failed: {err}") from None


def utc_text(value) -> str:
    try:
        moment = datetime.fromisoformat(str(value))
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=UTC)
        return moment.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    except ValueError:
        return str(value)


def schedule_text(deployment: dict) -> str:
    parts = []
    for item in deployment.get("schedules") or []:
        schedule = item.get("schedule") or {}
        if "interval" in schedule:
            text = f"every {float(schedule['interval']):g} seconds"
        elif "cron" in schedule:
            text = f"cron {schedule['cron']}"
        else:
            text = "other schedule"
        parts.append(f"{text} (schedule {'on' if item.get('active', True) else 'off'})")
    return "; ".join(parts) or "no schedule"


def first(items: list, what: str) -> dict:
    if not items:
        raise ApiError(f"{what} not found in the workspace")
    return items[0]


def collect(base: str, key: str, flow_name: str, deployment_name: str) -> list[tuple[str, str]]:
    flow_filter = {"flows": {"name": {"any_": [flow_name]}}}
    flow = first(post(base, key, "/flows/filter", {**flow_filter, "limit": 1}), f"flow {flow_name}")
    deployment = first(
        post(base, key, "/deployments/filter", {"deployments": {"name": {"any_": [deployment_name]}}, "limit": 1}),
        f"deployment {deployment_name}",
    )
    latest = first(
        post(base, key, "/flow_runs/filter", {
            **flow_filter, "flow_runs": {"state": {"type": {"not_any_": NOT_STARTED}}},
            "sort": "START_TIME_DESC", "limit": 1,
        }),
        "finished run",
    )
    completed = post(base, key, "/flow_runs/count", {**flow_filter, "flow_runs": {"state": {"type": {"any_": ["COMPLETED"]}}}})
    run_time = latest.get("total_run_time")
    return [
        ("Flow name and ID", f"{flow['name']} ({flow['id']})"),
        ("Deployment and schedule", f"{deployment['name']}, {schedule_text(deployment)}"),
        ("Deployment paused or active", "paused" if deployment.get("paused") else "active"),
        ("State of the latest run", f"{latest.get('state_name')} (run {latest.get('name')})"),
        ("Latest run: start and run time",
         f"{utc_text(latest.get('start_time'))}, {run_time:.1f} seconds" if isinstance(run_time, (int, float)) else utc_text(latest.get("start_time"))),
        ("Number of Completed runs", str(completed)),
    ]


def print_table(base: str, rows: list[tuple[str, str]]) -> None:
    masked = re.sub(r"/accounts/[^/]+/workspaces/[^/]+", "/accounts/ACCOUNT_ID/workspaces/WORKSPACE_ID", base)
    print("Application details read through the Prefect REST API")
    print(f"API : {masked}")
    print(f"Read: {datetime.now(UTC):%Y-%m-%d %H:%M:%S UTC}\n")
    width = max(len(label) for label, _ in rows)
    print(f"{'No':<3} {'Detail':<{width}}  Value")
    print(f"{'--':<3} {'-' * width}  {'-' * 40}")
    for number, (label, value) in enumerate(rows, 1):
        print(f"{number:<3} {label:<{width}}  {value}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--flow", default="data-pipeline")
    parser.add_argument("--deployment", default="pipeline-every-2-min")
    args = parser.parse_args()
    try:
        base, key = load_settings(args.env_file)
        rows = collect(base, key, args.flow, args.deployment)
    except ApiError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print_table(base, rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
