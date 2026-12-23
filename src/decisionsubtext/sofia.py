"""Plan Sofia arrays offline. Research execution stays disabled."""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath

from decisionlift.core.utils.serialization import digest, file_sha256
from decisionlift.platform.slurm import SlurmExecutor

from decisionsubtext import adaptation, benchmark, paths, sofia_inputs, sofia_model
from decisionsubtext import sofia_site as site
from decisionsubtext.config import load_config, run_identity

PROBES = ("cpu-check", "h200-check", "input-check")
PREPARE = "prepare-inputs"
MODEL = "prepare-strands"
OPERATIONS = (*PROBES, PREPARE, MODEL)
INPUT_ACTIONS = (PREPARE, "input-check", MODEL)
PARTS = ("part0", "part1", "part2")


def tasks():
    """Equal array indices identify the same bundle across the three fits and CPU merge."""
    from decisionsubtext.export import STUDIES

    hidden = load_config("qualification")["hidden_pilots"]["datasets"]
    datasets = sorted(e["id"] for e in benchmark.selected_datasets())
    if not set(hidden) <= set(datasets) or adaptation.config()["crossfit"]["parts"] != len(PARTS):
        raise ValueError("Sofia plan differs from the study configuration")
    stages = {
        "cpu-check": [{}],
        PREPARE: [{}],
        "input-check": [{}],
        MODEL: [{}],
        "h200-check": [{}],
        "hidden-pilot": [{"dataset": d} for d in hidden],
        "training-pilot": [
            {"task_type": t, "cell": c} for t in adaptation.TASK_TYPES for c in adaptation.CELLS
        ],
        "wine-stress": [{}],
        "extract": [{"dataset": d} for d in datasets],
    }
    # Canonical ordering makes indices independent of catalog traversal and predictor count.
    bundles = sorted({(r["dataset_id"], r["fold"], r["cell"]) for r in adaptation.training_plan()})
    for i, stage in enumerate(PARTS):
        stages[stage] = [dict(dataset=d, fold=f, cell=c, part=i) for d, f, c in bundles]
    stages["finalize"] = [dict(dataset=d, fold=f, cell=c) for d, f, c in bundles]
    stages["export"] = [{"study": s} for s in STUDIES]
    return stages


def partition(stage):
    return site.CPU if stage in ("cpu-check", *INPUT_ACTIONS, "finalize", "export") else site.GPU


def describe(stage, index, stages):
    """Return one deterministic task description. Never execute a research command."""
    if stage not in stages or type(index) is not int or index not in range(len(stages[stage])):
        raise ValueError("Unknown Sofia stage or array index")
    row = stages[stage][index]
    data = {
        "stage": stage,
        "index": index,
        "partition": partition(stage),
        "task": row,
        "plan_sha256": digest(stages),
        "research_execution": False,
    }
    if stage in OPERATIONS:
        return data
    module = {"hidden-pilot": "hidden_states", "extract": "hidden_states", "export": "export"}.get(
        stage, "adaptation"
    )
    args = [arg for key, value in row.items() for arg in ("--" + key.replace("_", "-"), str(value))]
    if stage in ("hidden-pilot", "training-pilot"):
        args.append("--pilot")
    if stage == "wine-stress":
        args.append("--wine-stress")
    if stage == "finalize":
        args.append("--finalize-only")
    if stage != "export":
        args.append("--execute")
    data["planned_argv"] = ["-m", f"decisionsubtext.{module}", *args]
    return data


def command(
    stage,
    *,
    project,
    run,
    account,
    python,
    minutes,
    concurrency,
    dependencies=(),
    sha256=None,
):
    """Render a preparation job, preflight or a non-submittable research resource plan via DecisionLift."""
    stages = tasks()
    if stage not in stages or min(minutes, concurrency) < 1:
        raise ValueError("Choose a known stage, positive walltime and array limit")
    if stage in INPUT_ACTIONS:
        if not re.fullmatch("[a-f0-9]{64}", sha256 or ""):
            raise ValueError("Supply the approved source plan or local preparation SHA-256")
        if stage == PREPARE and sha256 != digest(sofia_inputs.source_plan()):
            raise ValueError("Source plan digest mismatch")
    elif sha256:
        raise ValueError("Unexpected input digest")
    root = site.project_path(project)
    folder = root / "runs" / site.component(run)
    interpreter = PurePosixPath(python)
    if (
        not interpreter.is_absolute()
        or ".." in interpreter.parts
        or str(interpreter) != python
        or interpreter.parts[-2:] != ("bin", "python")
        or not interpreter.parent.parent.is_relative_to(root / "envs")
        or interpreter.parent.parent == root / "envs"
    ):
        raise ValueError("Use the explicit site interpreter below the project envs directory")
    size = len(stages[stage])
    queue = partition(stage)
    resources = dict(
        account=site.component(account),
        partition=queue,
        nodes=1,
        time=str(minutes),
        cpus_per_task=site.CPUS[queue],
        job_name=f"dst-{stage}",
        output=str(folder / "logs" / "%x-%A_%a-%j.log"),
        open_mode="append",
        export="NONE",
    )
    if queue == site.GPU:
        resources.update(gpus_per_node=1, ntasks_per_gpu=1)
    else:
        resources["ntasks"] = 1
    if size > 1:
        resources["array"] = f"0-{size - 1}%{min(size, concurrency)}"
    if any(not re.fullmatch("[1-9][0-9]*", job) for job in dependencies) or len(
        set(dependencies)
    ) != len(dependencies):
        raise ValueError("Use distinct numeric Sofia job IDs")
    if stage == "finalize":
        if len(dependencies) != 3:
            raise ValueError("Finalization needs the three matching part array IDs")
        resources["dependency"] = "aftercorr:" + ":".join(dependencies)
    elif dependencies:
        resources["dependency"] = "afterok:" + ":".join(dependencies)
    script = "h200.slurm" if queue == site.GPU else "cpu.slurm"
    result = {"stage": stage, "tasks": size, "resources": resources, "plan_sha256": digest(stages)}
    if stage in OPERATIONS:
        args = [f"scripts/slurm/sofia/{script}", project, run, python, account]
        if stage in INPUT_ACTIONS:
            args.extend([stage, sha256])
        result["command"] = shlex.join(SlurmExecutor().command(args, resources=resources))
    else:
        result["blocked"] = (
            "Research requires approved H200 runtime, independently verified Sofia inputs and study gates"
        )
    return result


def cpu_probe():
    """Exercise all three held-out parts and the ensemble using known probabilities."""
    import numpy as np

    train, test = np.arange(12), np.arange(12, 15)
    assignment = adaptation.crossfit_parts(
        train, dataset_id="probe", split_id="synthetic", fold=0, seed=benchmark.SEED
    )
    fits, seen = [], []
    for k in range(3):
        fit, hold = adaptation.fit_partition(train, assignment, k)
        scores = np.full((15, 2), np.nan)
        p = (k + 1) / 4
        scores[np.r_[hold, test]] = [p, 1 - p]
        fits.append(scores)
        seen.append(fit)
    merged = adaptation.assemble_fold(
        15, train, test, assignment, fits, seen, nonempty=np.ones(15, dtype=bool)
    )
    np.testing.assert_array_equal(merged[train, 0], (assignment + 1) / 4)
    np.testing.assert_allclose(merged[test], 0.5)
    return {"synthetic_rows": len(merged), "crossfit_parts": len(fits)}


def pointer_step(device):
    """Exercise the publisher's readout, gradients and optimizer using synthetic vectors."""
    import torch
    from strands_decider.modeling import PointerHead

    torch.manual_seed(benchmark.SEED)
    head = PointerHead(2048, 256).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-4)
    before = head.q.weight.detach().clone()
    x = torch.randn(8, 2048, device=device)
    keys = torch.randn(8, 30, 2048, device=device)
    logits = head(x, keys)
    loss = torch.nn.functional.cross_entropy(logits, torch.arange(8, device=device))
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    if (
        not torch.isfinite(loss)
        or not torch.isfinite(head.q.weight).all()
        or torch.equal(before, head.q.weight)
        or norm <= 0
    ):
        raise RuntimeError("Synthetic pointer-head update failed")
    return {
        "examples": len(x),
        "options": keys.shape[1],
        "loss": float(loss.detach()),
        "gradient_norm": float(norm),
    }


def gpu_probe():
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible H200")
    name = torch.cuda.get_device_name(0)
    if "H200" not in name or torch.cuda.get_device_capability(0) != (9, 0):
        raise RuntimeError("Wrong accelerator for the Sofia worker")
    torch.cuda.reset_peak_memory_stats()
    measured = pointer_step("cuda")
    torch.cuda.synchronize()
    return {
        **measured,
        "gpu": name,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
    }


def _checkout():
    remote = subprocess.check_output(["git", "remote", "get-url", "origin"], text=True).strip()
    if remote.removesuffix(".git") != "https://github.com/andreasgoethals/DecisionSubtext":
        raise RuntimeError("Use the approved DecisionSubtext Git remote")
    lines = subprocess.check_output(
        ["git", "submodule", "status", "--recursive"], text=True
    ).splitlines()
    if any(not re.match(r"^ [0-9a-f]{40} ", line) for line in lines):
        raise RuntimeError("Submodule checkout differs from the pinned revision")
    pins = {line.split()[1]: line.split()[0] for line in lines}
    if not {"vsc-library", "dm-library"} <= pins.keys():
        raise RuntimeError("Missing pinned submodules")
    return pins


def preflight(stage):
    """Keep each attempt's receipt in the run, including failed source checks."""
    if stage not in OPERATIONS:
        raise ValueError("Only preflight checks and independent preparation are enabled")
    context = site.require_worker(partition(stage))
    folder = site.output_root().parent
    with site.writer_lock(folder):
        # A seal might have completed after the first check.
        site.require_worker(partition(stage))
        receipts = folder / "execution"
        if receipts.resolve() != receipts:
            raise ValueError("Linked execution receipt directory")
        receipts.mkdir(exist_ok=True)
        attempt = site.component(os.getenv("SLURM_RESTART_COUNT") or "0")
        target = receipts / f"{stage}-{context['job_id']}-{attempt}.json"
        info = {
            "schema": "decisionsubtext.sofia.probe.v2",
            "stage": stage,
            **context,
            "run_id": os.environ[site.RUN_ENV],
            "attempt": attempt,
        }
        started = time.perf_counter()
        with target.open("x", encoding="utf-8") as stream:
            try:
                _run(stage, info)
                info["status"] = "passed"
            except BaseException as error:
                info.update(status="failed", error_type=type(error).__name__)
                raise
            finally:
                info["elapsed_seconds"] = time.perf_counter() - started
                json.dump(info, stream, indent=2, allow_nan=False)
        return info


def _run(stage, info):
    if os.getenv("DECISIONLIFT_PLATFORM") != "slurm" or sys.version_info[:2] != (3, 12):
        raise RuntimeError("Expected the locked Python 3.12 Sofia environment")
    root = paths.REPO_ROOT
    if Path.cwd().resolve() != root:
        raise RuntimeError("Installed study does not match the submission checkout")
    environment = Path(sys.prefix)
    if (
        not environment.is_relative_to(Path(os.environ[site.PROJECT_ENV]) / "envs")
        or environment.resolve() != environment
    ):
        raise RuntimeError("Use the native environment selected for this project")
    run = run_identity(*paths.EXPERIMENTS)
    if not run["commit"] or run["dirty"] is not False:
        raise RuntimeError("Use a clean frozen checkout")
    if root != Path(os.environ[site.PROJECT_ENV]) / "code" / run["commit"]:
        raise RuntimeError("Sofia checkout must match the selected study commit")
    pins = _checkout()
    info.update(
        {
            "run": run,
            "lock_sha256": file_sha256(root / "uv.lock"),
            "library": pins["vsc-library"],
            "submodules": pins,
            **benchmark.sofia_dependencies(),
            "python": sys.version.split()[0],
            "interpreter": sys.executable,
            "modules": os.getenv("LOADEDMODULES", "").split(":")
            if os.getenv("LOADEDMODULES")
            else [],
            "plan_sha256": digest(tasks()),
            "synthetic": stage in ("cpu-check", "h200-check"),
        }
    )
    if stage in INPUT_ACTIONS:
        operation = {
            PREPARE: sofia_inputs.prepare,
            MODEL: sofia_model.prepare,
            "input-check": sofia_inputs.check_inputs,
        }[stage]
        result = operation(info, os.environ["DECISIONSUBTEXT_INPUT_SHA256"])
    else:
        result = cpu_probe() if stage == "cpu-check" else gpu_probe()
    info.update(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("plan")
    sub.add_parser("sources")
    sub.add_parser("reference").add_argument("folder", type=Path)
    preview = sub.add_parser("task")
    preview.add_argument("stage")
    preview.add_argument("index", type=int)
    probe = sub.add_parser("probe")
    probe.add_argument("stage", choices=OPERATIONS)
    render = sub.add_parser("render")
    render.add_argument("stage")
    for option in ("project", "run", "account", "python"):
        render.add_argument("--" + option, required=True)
    render.add_argument("--minutes", required=True, type=int)
    render.add_argument("--concurrency", type=int, default=1)
    render.add_argument("--sha256")
    render.add_argument("--after", dest="dependencies", nargs="+", default=[])
    args = vars(parser.parse_args())
    action = args.pop("action")
    if action == "plan":
        stages = tasks()
        result = {
            "plan_sha256": digest(stages),
            "research_execution": False,
            "stages": {
                s: dict(
                    tasks=len(rows),
                    partition=partition(s),
                    cpus_per_task=site.CPUS[partition(s)],
                    executable=s in OPERATIONS,
                    requires_source_approval=s in (PREPARE, MODEL),
                )
                for s, rows in stages.items()
            },
        }
    elif action == "sources":
        plan = sofia_inputs.source_plan()
        result = {"source_plan_sha256": digest(plan), "access_verified": False, **plan}
    elif action == "reference":
        result = sofia_inputs.references(args["folder"], sofia_inputs.source_plan())
    elif action == "task":
        result = describe(**args, stages=tasks())
    elif action == "render":
        result = command(**args)
    else:
        result = preflight(**args)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
