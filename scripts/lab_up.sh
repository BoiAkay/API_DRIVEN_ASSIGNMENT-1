#!/usr/bin/env bash
# Lab helper for Prayogshala (no Docker). Run it from anywhere: bash scripts/lab_up.sh <command>
#
#   update     git pull, then install requirements into .venv
#   data       check data/raw/credit_risk_dataset.csv (exists, has every configured column)
#   smoke      one pipeline run now, then print its state and stub modules
#   serve      (re)start the 2-minute schedule: stops the old process, starts a new one
#   dashboard  (re)start the Streamlit dashboard on http://localhost:8501
#   status     what is running, latest run, last log lines
#   stop       stop serve and dashboard
#   soak       soak_check on the last 30 runs, saved to logs/soak_check_30.txt
set -u
cd "$(dirname "$0")/.." || exit 1
export PATH="$HOME/.local/bin:$PATH"
mkdir -p logs

if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then
  # shellcheck disable=SC1091
  . .venv/bin/activate
fi
PY=${PY:-python}
OUT=${OUTPUTS_DIR:-outputs}
DASH_PORT=${DASH_PORT:-8501}
SERVE_CMD=${SERVE_CMD:-"$PY -u -m src.flows.serve"}
DASH_CMD=${DASH_CMD:-"streamlit run src/dashboard/app.py --server.port $DASH_PORT --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false"}

usage() {
  sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
}

alive() {  # pidfile
  [ -f "$1" ] && kill -0 "$(<"$1")" 2>/dev/null
}

stop_one() {  # name pidfile
  if alive "$2"; then
    kill "$(<"$2")"
    for _ in $(seq 1 20); do alive "$2" || break; sleep 1; done
    if alive "$2"; then
      echo "$1 did not stop within 20 s (pid $(<"$2"))"
      return 1
    fi
    echo "$1 stopped"
  fi
  rm -f "$2"
}

start_one() {  # name pidfile logfile ready_text command...
  local name=$1 pidfile=$2 log=$3 ready=$4
  shift 4
  stop_one "$name" "$pidfile" || return 1
  touch "$log"
  local before
  before=$(wc -l < "$log")
  nohup "$@" >> "$log" 2>&1 &
  echo $! > "$pidfile"
  for _ in $(seq 1 30); do
    sleep 1
    if ! alive "$pidfile"; then
      echo "$name exited right after the start, last log lines:"
      tail -n 15 "$log"
      rm -f "$pidfile"
      return 1
    fi
    if tail -n +"$((before + 1))" "$log" | grep -q -- "$ready"; then
      echo "$name started, pid $(<"$pidfile"), log $log"
      return 0
    fi
  done
  echo "$name is running (pid $(<"$pidfile")) but '$ready' is not in $log yet"
}

need_cloud_env() {
  [ -n "${PREFECT_API_URL:-}" ] && return 0
  if [ -f .env ] \
     && [ "$(grep -c '^PREFECT_API_URL=https://api.prefect.cloud/api/accounts/.*/workspaces/' .env)" = 1 ] \
     && [ "$(grep -c '^PREFECT_API_KEY=.\+' .env)" = 1 ]; then
    return 0
  fi
  echo ".env must hold PREFECT_API_URL (https://api.prefect.cloud/api/accounts/<id>/workspaces/<id>) and PREFECT_API_KEY."
  echo "Edit it with nano and never print it. Without it serve would use a throw-away local server, not Prefect Cloud."
  return 1
}

latest_info() {
  if [ ! -f "$OUT/latest/run_summary.json" ]; then
    echo "latest run   : none yet"
    return
  fi
  OUT_DIR="$OUT" "$PY" - <<'PYEOF'
import json
import os

s = json.load(open(os.path.join(os.environ["OUT_DIR"], "latest", "run_summary.json")))
print("latest run   : %s %s, started %s, %s s, rows %s -> %s" % (
    s.get("run_id"), s.get("state"), s.get("started_at"), s.get("duration_seconds"),
    s.get("rows_in"), s.get("rows_out")))
print("stub modules :", ", ".join(s.get("stub_modules") or []) or "none")
PYEOF
}

cmd_update() {
  git pull --ff-only || return 1
  if command -v uv > /dev/null 2>&1; then
    uv pip install -r requirements-dev.txt
  else
    "$PY" -m pip install -r requirements-dev.txt
  fi
}

cmd_data() {
  "$PY" - <<'PYEOF'
import sys

import pandas as pd

from src.pipeline.config import load_config

cfg = load_config()
path = cfg["dataset_path"]
need = list(dict.fromkeys(
    cfg["numeric_columns"] + cfg["categorical_columns"]
    + ([cfg["target_column"]] if cfg["target_column"] else [])
))
try:
    df = pd.read_csv(path)
except FileNotFoundError:
    print("MISSING:", path)
    print("Download credit_risk_dataset.csv from kaggle.com/datasets/laotse/credit-risk-dataset")
    print("(CC0, 1.8 MB, needs a Kaggle login) and put it there. Never commit it.")
    sys.exit(1)
print("file    :", path)
print("rows    :", len(df), "| columns:", df.shape[1])
missing = [c for c in need if c not in df.columns]
if missing:
    print("MISSING COLUMNS:", missing)
    print("header  :", list(df.columns))
    sys.exit(1)
print("OK: every configured column is in the header")
PYEOF
}

cmd_smoke() {
  "$PY" -m src.flows.run_once || { echo "run failed, see the lines above"; return 1; }
  latest_info
}

cmd_serve() {
  need_cloud_env || return 1
  # shellcheck disable=SC2086
  start_one serve logs/serve.pid logs/serve.log "being served" $SERVE_CMD || return 1
  tail -n 4 logs/serve.log
}

cmd_dashboard() {
  # streamlit puts only the script folder on sys.path, so "from src...." needs the repo root
  export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
  if [ -z "${PREFECT_UI_URL:-}" ] && [ -f .env ]; then
    api=$(grep -m1 '^PREFECT_API_URL=' .env | cut -d= -f2- | tr -d '\r')
    case "$api" in
      https://api.prefect.cloud/api/accounts/*/workspaces/*)
        rest=${api#*/accounts/}
        acct=${rest%%/*}
        ws=${rest##*/workspaces/}
        ws=${ws%%/*}
        export PREFECT_UI_URL="https://app.prefect.cloud/account/$acct/workspace/$ws/runs/flow-run"
        ;;
    esac
  fi
  # shellcheck disable=SC2086
  start_one dashboard logs/dashboard.pid logs/dashboard.log "view your Streamlit app" $DASH_CMD || return 1
  echo "Open http://localhost:$DASH_PORT in the browser of this machine."
}

cmd_status() {
  for item in "serve:logs/serve.pid" "dashboard:logs/dashboard.pid"; do
    name=${item%%:*}
    pidfile=${item#*:}
    if alive "$pidfile"; then
      echo "$name : running"
      ps -p "$(<"$pidfile")" -o pid,etime,cmd | cut -c1-120
    else
      echo "$name : not running"
    fi
  done
  latest_info
  echo "--- last serve log lines"
  tail -n 3 logs/serve.log 2> /dev/null | cut -c1-200
}

cmd_stop() {
  stop_one serve logs/serve.pid
  stop_one dashboard logs/dashboard.pid
}

cmd_soak() {
  "$PY" scripts/soak_check.py --history "$OUT/run_history.jsonl" --last "${LAST:-30}" | tee logs/soak_check_30.txt
  return "${PIPESTATUS[0]}"
}

case "${1:-}" in
  update) cmd_update ;;
  data) cmd_data ;;
  smoke) cmd_smoke ;;
  serve) cmd_serve ;;
  dashboard) cmd_dashboard ;;
  status) cmd_status ;;
  stop) cmd_stop ;;
  soak) cmd_soak ;;
  *) usage; exit 2 ;;
esac
