# Member 1 runbook: run, deploy, soak test

Everything below runs from the repository root.

## 0. One-time repository setup

Add these lines to `.gitignore` if they are not there yet (do this before the first commit that contains a `.env`):

```
.env
.venv/
__pycache__/
outputs/
data/raw/
data/processed/
```

Copy `.env.example` to `.env` and fill in the Prefect API key and workspace URL.
Never commit `.env`.

## 1. Run on your own machine

```
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest                      # unit and stub-flow tests, no cloud needed
python -m src.flows.run_once          # one run now, no schedule
```

Check `outputs/latest/run_summary.json` and `outputs/run_history.jsonl` appeared.

## 2. Connect to Prefect Cloud and start the schedule locally

```
prefect cloud login -k YOUR_API_KEY   # or export PREFECT_API_KEY and PREFECT_API_URL
python -m src.flows.serve
```

Open the Prefect Cloud workspace. The deployment `pipeline-every-2-min` should appear and
a run should start every 2 minutes. Stop with Ctrl+C. **Stop this local process before you
start the one on the VM**, otherwise two runners compete for the same runs.

## 3. Prepare the VM (Ubuntu)

```
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER         # log out and in again
git clone <your private repo URL> g116 && cd g116
cp .env.example .env && nano .env     # paste the API key and workspace URL
mkdir -p outputs data/raw
```

Use a read-only deploy key or a token for the private repo clone. If you build images
on an Apple Silicon Mac instead of the VM, build for the VM's architecture
(`--platform linux/amd64`), or simply build on the VM as above.

## 3b. Prayogshala lab (no Docker)

The lab VM has no Docker and is deleted between sessions, so repeat the setup of `steps.txt`
each time (uv, `.venv`, requirements, `.env`). Then, from the repository root:

```
bash scripts/lab_up.sh update      # git pull and install requirements
bash scripts/lab_up.sh data        # dataset present and every configured column in the header
bash scripts/lab_up.sh smoke       # one run now, prints its state and the stub modules
bash scripts/lab_up.sh serve       # (re)start the 2-minute schedule in Prefect Cloud
bash scripts/lab_up.sh dashboard   # Streamlit on http://localhost:8501, open it in the lab browser
bash scripts/lab_up.sh status
bash scripts/lab_up.sh soak        # after 30 runs (about 1 hour), saved to logs/soak_check_30.txt
bash scripts/lab_up.sh stop
```

- The dataset is not in git. Download `credit_risk_dataset.csv` from Kaggle (`laotse/credit-risk-dataset`,
  CC0, Kaggle login needed) in the lab browser and move it to `data/raw/`.
- `serve` refuses to start without a Prefect URL and key in `.env`; without them it would run
  against a throw-away local server instead of Prefect Cloud.
- Stopping `serve` pauses the deployment in Prefect Cloud and starting it again resumes it.
  Take the schedule screenshots while `serve` is running.
- The soak count starts after the last restart. Before the final soak, set `pipeline.allow_stubs: false`
  in `config/settings.yaml`, run `smoke` and check that it prints `stub modules : none`.

## 4. Deploy

```
docker compose up -d --build                      # pipeline only
docker compose --profile dashboard up -d --build  # pipeline and dashboard (after src/dashboard/app.py exists)
docker compose logs -f pipeline
```

In Prefect Cloud, confirm the deployment is active (not paused) and runs arrive every 2 minutes.
The containers restart by themselves after a reboot (`restart: unless-stopped`).

Open port 8501 in the VM firewall only when the dashboard is running. Do not open any other port.

## 5. Update after a code change

```
git pull
docker compose up -d --build
```

## 6. After the VM or container was down

Scheduled runs pile up as Late and may run back to back when the runner returns.
Open the deployment in Prefect Cloud, cancel old Late or Scheduled runs, and wait for
regular 2-minute spacing before you count a soak test.

## 7. Soak test (task T14)

Pass criteria from the roadmap: 30 consecutive runs about 2 minutes apart with no failures,
then 24 hours.

```
python scripts/soak_check.py --last 30
python scripts/soak_check.py --since-hours 24
```

During the soak also check memory and disk (`docker stats`, `df -h`) and that the
concurrency limit behaves as expected when a run is slow. Before the final soak, set
`pipeline.allow_stubs: false` in `config/settings.yaml` so a missing module fails loudly
instead of falling back to a stub. The checker prints which stub modules were still in use.

## 8. Troubleshooting

| Symptom | Check |
| --- | --- |
| No deployment in Cloud | `PREFECT_API_URL` and key in `.env`, `docker compose logs pipeline` |
| Runs stay Late | The serve process is not running, or it is paused in Cloud |
| `exec format error` in the container | Image built for the wrong CPU architecture |
| Runs overlap or take over 120 s | `stage_durations` in `run_summary.json`, reduce chart size or sample the data |
| `outputs/latest` missing | No run has finished yet, or the first run failed (see history) |
| Disk filling | `pipeline.keep_runs` in `config/settings.yaml`, Docker log size |
