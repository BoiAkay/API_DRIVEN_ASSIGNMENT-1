#!/usr/bin/env python
"""Soak test checker (Member 1, task T14).

Reads outputs/run_history.jsonl and checks the last N runs (or the last H hours):
  - enough runs
  - every run Completed
  - consecutive start times about one interval apart
  - every run shorter than the interval

Examples:
  python scripts/soak_check.py --last 30
  python scripts/soak_check.py --since-hours 24
Exit code 0 means PASS, 1 means FAIL.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path


def load_runs(path: Path) -> list[dict]:
    runs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            row["_start"] = datetime.fromisoformat(row["started_at"])
            runs.append(row)
        except (ValueError, KeyError):
            continue
    return sorted(runs, key=lambda r: r["_start"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--history", default="outputs/run_history.jsonl")
    ap.add_argument("--last", type=int, default=30, help="check the last N runs")
    ap.add_argument("--since-hours", type=float, default=None, help="check runs from the last H hours instead")
    ap.add_argument("--interval", type=float, default=120, help="expected seconds between starts")
    ap.add_argument("--tolerance", type=float, default=20, help="allowed gap error in seconds")
    ap.add_argument("--min-runs", type=int, default=None, help="minimum runs required (default: --last)")
    args = ap.parse_args()

    path = Path(args.history)
    if not path.exists():
        print(f"No history file at {path}")
        return 1
    runs = load_runs(path)
    if args.since_hours:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=args.since_hours)
        runs = [r for r in runs if r["_start"] >= cutoff]
        min_runs = args.min_runs or int(args.since_hours * 3600 / args.interval * 0.95)
    else:
        runs = runs[-args.last:]
        min_runs = args.min_runs or args.last

    n = len(runs)
    failed = [r for r in runs if r.get("state") != "Completed"]
    gaps = [(b["_start"] - a["_start"]).total_seconds() for a, b in zip(runs, runs[1:])]
    bad_gaps = [g for g in gaps if abs(g - args.interval) > args.tolerance]
    durations = [r["duration_seconds"] for r in runs if r.get("duration_seconds") is not None]
    slow = [d for d in durations if d >= args.interval]

    print(f"Runs checked        : {n} (need at least {min_runs})")
    if runs:
        print(f"First start         : {runs[0]['started_at']}")
        print(f"Last start          : {runs[-1]['started_at']}")
    print(f"Failed or not done  : {len(failed)}")
    if gaps:
        print(f"Gap between starts  : min {min(gaps):.0f}s, mean {sum(gaps)/len(gaps):.0f}s, max {max(gaps):.0f}s")
        print(f"Gaps outside +/-{args.tolerance:.0f}s : {len(bad_gaps)}")
    if durations:
        print(f"Run duration        : mean {sum(durations)/len(durations):.1f}s, max {max(durations):.1f}s")
        print(f"Runs >= {args.interval:.0f}s long    : {len(slow)}")
    stubs = sorted({s for r in runs for s in (r.get("stub_modules") or [])})
    if stubs:
        print(f"Stub modules in use : {', '.join(stubs)} (replace before the final soak run)")

    checks = {
        "enough runs": n >= min_runs,
        "no failed runs": not failed,
        "start spacing": not bad_gaps,
        "run duration": not slow,
    }
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    ok_all = all(checks.values())
    print("RESULT:", "PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
