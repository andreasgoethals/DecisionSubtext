"""Experiment 0: run the local suite, plan the Sofia checks and read their receipts.

python -m decisionsubtext.experiment0 local
python -m decisionsubtext.experiment0 sofia plan
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import pandas as pd

from decisionsubtext import paths, sofia_site
from decisionsubtext.config import run_identity

EXPERIMENT0 = "experiment0"


def local_checks():
    """Run the full offline suite and retain the result of each attempt."""
    if sofia_site.is_sofia() or any(
        os.getenv(k) for k in ("VSC_DATA", "SLURM_JOB_ID", "SLURM_CLUSTER_NAME")
    ):
        raise RuntimeError("Run the local suite on the workstation. Use the Sofia checks on VSC.")
    root = paths.REPO_ROOT
    if paths.output_root() != root / "output":
        raise RuntimeError("Run the local suite against the checkout's own output tree")
    folder = paths.manifests_dir(EXPERIMENT0, "local")
    if folder.resolve() != folder:
        raise ValueError("Linked local evidence directory")
    folder.mkdir(exist_ok=True, parents=True)
    identity = run_identity(*paths.EXPERIMENTS)
    start = time.time_ns()
    record = {
        "experiment": EXPERIMENT0,
        "run": identity,
        "started_ns": start,
        "checks": ["pytest", "ruff check", "ruff format --check"],
        "status": "failed",
    }
    try:
        result = subprocess.run(
            [sys.executable, "-B", "-m", "src.utils.dev", "check"], cwd=root, check=False
        )
        record["exit_code"] = result.returncode
        if result.returncode == 0:
            record["status"] = "passed"
        return result.returncode
    finally:
        with (folder / f"{start}.json").open("x", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2)


def latest_local_check():
    """Report the last recorded attempt, including its original Git identity."""
    folder = paths.manifests_dir(EXPERIMENT0, "local")
    last = max(folder.glob("[0-9]*.json"), default=None)
    if last is None:
        return {"status": "pending"}
    result = json.loads(last.read_bytes())
    if result.get("experiment") != EXPERIMENT0 or result.get("status") not in {"passed", "failed"}:
        raise ValueError("Invalid experiment0 local test receipt")
    return result


def site_plan():
    """Every Sofia stage in order. Displays the plan and schedules nothing."""
    from decisionsubtext import sofia

    return pd.DataFrame(
        [
            {
                "stage": stage,
                "experiment": ", ".join(sorted({sofia.experiment(stage, r) for r in rows})),
                "tasks": len(rows),
                "partition": sofia.partition(stage),
                "status": "ready to render" if sofia.enabled(stage) else "blocked by experiment 0",
            }
            for stage, rows in sofia.tasks().items()
        ]
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("local", help="Run the full local tests, lint and formatting checks")
    remote = sub.add_parser("sofia", help="Inspect or run Sofia checks in a verified allocation")
    remote.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.action == "local":
        return local_checks()
    from decisionsubtext import sofia

    return sofia.main(args.arguments or ["plan"])


if __name__ == "__main__":
    raise SystemExit(main())
