"""Plan, render and run the study's Sofia jobs. Nothing here submits a job.

    cpu-check, h200-check                       synthetic site checks
    prepare-inputs -> input-check               the 18 databases, built from original sources
    prepare-models                              17 pinned snapshots
    plan-rows                                   sampled rows, tokenized under every layout
    gate                                        experiment 0 on real weights, one H200 per model
    controlled, trace                           experiment 1
    adapt, windows                              experiment 2
    export                                      one verified ZIP of tables per experiment

`controlled`, `trace`, `adapt` and `windows` stay blocked until `config/experiment0.yaml` enables them
in a committed revision, and even then refuse to start before every gate has passed in the same run.
`windows` also waits for every trace of the shared backbone and for `study.window_rule`.
"""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath

from decisionlift.core.utils.files import atomic_output
from decisionlift.core.utils.serialization import digest, file_sha256
from decisionlift.platform.slurm import SlurmExecutor

from decisionsubtext import benchmark, paths, sofia_inputs, study
from decisionsubtext import sofia_site as site
from decisionsubtext.config import load_config, run_identity

PREPARE, MODELS, ROWS = "prepare-inputs", "prepare-models", "plan-rows"
SYNTHETIC = ("cpu-check", "h200-check")
#: Steps bound to an approved plan or to an earlier receipt by its SHA-256.
APPROVED = (PREPARE, "input-check", MODELS, ROWS)
RESEARCH = ("controlled", "trace", "adapt", "windows")
EXPORTS = ("experiment0", "experiment1", "experiment2")
#: Everything experiment 0 owns.
TEST_STAGES = (*SYNTHETIC, *APPROVED, "gate")


def tasks() -> dict[str, list[dict]]:
    """Every stage with its tasks. An array index always means the same task."""
    single = {s: [{}] for s in (*SYNTHETIC, *APPROVED)}
    return {**single, **study.tasks(), "export": [{"experiment": e} for e in EXPORTS]}


def enabled(stage) -> bool:
    return (
        stage not in RESEARCH
        or load_config("experiment0").get("scientific_execution_enabled") is True
    )


def experiment(stage, row) -> str:
    if stage == "export":
        return row["experiment"]
    if stage in TEST_STAGES:
        return "experiment0"
    return study.OWNER[stage]


def partition(stage):
    if stage not in tasks():
        raise ValueError("Unknown Sofia stage")
    return site.GPU if stage in ("h200-check", *study.STAGES) else site.CPU


def _known(stage, index):
    stages = tasks()
    if stage not in stages or type(index) is not int or index not in range(len(stages[stage])):
        raise ValueError("Unknown Sofia stage or array index")
    return stages[stage][index]


def describe(stage, index):
    """One task in words: what array index `index` of `stage` computes and where."""
    row = _known(stage, index)
    return {
        "stage": stage,
        "experiment": experiment(stage, row),
        "index": index,
        "partition": partition(stage),
        "task": row,
        "plan_sha256": digest(tasks()),
        "enabled": enabled(stage),
    }


def approval(stage):
    """The digest an operator approves before the step that uses the network."""
    from decisionsubtext import prepared

    return digest(sofia_inputs.source_plan() if stage == PREPARE else prepared.model_plan())


def command(
    stage,
    *,
    project,
    run,
    account,
    python,
    minutes,
    concurrency=1,
    dependencies=(),
    sha256=None,
    only=None,
):
    """Render one sbatch line through DecisionLift. Blocked research renders no command."""
    stages = tasks()
    if stage not in stages or min(minutes, concurrency) < 1:
        raise ValueError("Choose a known stage, positive walltime and array limit")
    if stage in APPROVED:
        if not re.fullmatch("[a-f0-9]{64}", sha256 or ""):
            raise ValueError("Supply the approved plan or preparation SHA-256")
        if stage in (PREPARE, MODELS) and sha256 != approval(stage):
            raise ValueError("Plan digest mismatch")
    elif sha256:
        raise ValueError("Unexpected input digest")
    root = site.project_path(project)
    folder = root / "scheduler" / site.component(run)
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
    size, queue = len(stages[stage]), partition(stage)
    resources = dict(
        account=site.component(account),
        partition=queue,
        nodes=1,
        time=str(minutes),
        cpus_per_task=site.CPUS[queue],
        job_name=f"dst-{stage}",
        output=str(folder / "%x-%A_%a-%j.log"),
        open_mode="append",
        export="NONE",
    )
    if queue == site.GPU:
        resources.update(gpus_per_node=1, ntasks_per_gpu=1)
    else:
        resources["ntasks"] = 1
    if size > 1:
        # `only` reruns chosen indices. Finished bundles are verified and reused either way.
        chosen = range(size) if only is None else sorted(set(only))
        if not chosen or not set(chosen) <= set(range(size)):
            raise ValueError("Unknown array index")
        listed = f"0-{size - 1}" if only is None else ",".join(map(str, chosen))
        resources["array"] = f"{listed}%{min(len(chosen), concurrency)}"
    elif only is not None:
        raise ValueError("This stage has a single task")
    if any(not re.fullmatch("[1-9][0-9]*", job) for job in dependencies) or len(
        set(dependencies)
    ) != len(dependencies):
        raise ValueError("Use distinct numeric Sofia job IDs")
    if dependencies:
        resources["dependency"] = "afterok:" + ":".join(dependencies)
    result = {
        "stage": stage,
        "experiments": sorted({experiment(stage, row) for row in stages[stage]}),
        "tasks": size,
        "resources": resources,
        "plan_sha256": digest(stages),
    }
    if not enabled(stage):
        result["blocked"] = (
            "Accept the experiment0 gate receipts, then set scientific_execution_enabled in a "
            "committed revision of config/experiment0.yaml"
        )
        return result
    script = "h200.slurm" if queue == site.GPU else "cpu.slurm"
    args = [f"scripts/slurm/sofia/{script}", stage, project, run, python, account]
    args += [sha256] if stage in APPROVED else []
    result["command"] = shlex.join(SlurmExecutor().command(args, resources=resources))
    return result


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
    committed = subprocess.check_output(
        ["git", "ls-tree", "HEAD", "--", "dm-library", "vsc-library"], text=True
    ).splitlines()
    declared = {
        parts[3]: parts[2]
        for line in committed
        if (parts := line.split())[:2] == ["160000", "commit"]
    }
    if declared != {name: pins[name] for name in ("dm-library", "vsc-library")}:
        raise RuntimeError("Submodule checkout differs from the committed pins")
    return declared, pins


def _index(stage):
    """The array index of this job, or None for a single task."""
    value = os.getenv("SLURM_ARRAY_TASK_ID")
    if (len(tasks()[stage]) > 1) != (value is not None):
        raise ValueError("Array stages need an index and single stages refuse one")
    if value is None:
        return None
    if not re.fullmatch("0|[1-9][0-9]*", value):
        raise ValueError("Invalid array index")
    _known(stage, int(value))
    return int(value)


def execute(stage):
    """Run this job's task and keep a receipt of every attempt, failed ones included."""
    if stage not in tasks():
        raise ValueError("Unknown Sofia stage")
    if not enabled(stage):
        raise RuntimeError("Research stages are disabled in config/experiment0.yaml")
    index = _index(stage)
    context = site.require_worker(partition(stage))
    folder = site.output_root().parent
    label = stage if index is None else f"{stage}-{index}"
    wait = 0 if index is None else 300
    with site.task_lock(folder, label, wait=wait):
        # A seal might have completed after the first check.
        site.require_worker(partition(stage))
        receipts = folder / "execution"
        if receipts.resolve() != receipts:
            raise ValueError("Linked execution receipt directory")
        receipts.mkdir(exist_ok=True)
        attempt = site.component(os.getenv("SLURM_RESTART_COUNT") or "0")
        info = {
            "schema": "decisionsubtext.sofia.execution.v3",
            "stage": stage,
            "index": index,
            "experiment": experiment(stage, tasks()[stage][index or 0]),
            "task": tasks()[stage][index or 0],
            "plan_sha256": digest(tasks()),
            **context,
            "run_id": os.environ[site.RUN_ENV],
            "attempt": attempt,
            "status": "running",
        }
        started = time.perf_counter()
        receipt = receipts / f"{label}-{context['job_id']}-{attempt}.json"
        if receipt.exists() or receipt.is_symlink():
            raise FileExistsError(receipt)

        def save():
            # The task lock excludes another writer. Never truncate a readable receipt.
            with atomic_output(receipt) as stage_file:
                stage_file.write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8")

        save()
        try:
            _run(stage, index, info)
            info["status"] = "passed"
        except BaseException as error:
            info.update(status="failed", error_type=type(error).__name__)
            raise
        finally:
            info["elapsed_seconds"] = time.perf_counter() - started
            save()
        return info


def _run(stage, index, info):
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
    declared, pins = _checkout()
    info.update(
        {
            "run": run,
            "lock_sha256": file_sha256(root / "uv.lock"),
            "library": declared["vsc-library"],
            "committed_submodules": declared,
            "submodules": pins,
            **benchmark.sofia_dependencies(),
            "python": sys.version.split()[0],
            "interpreter": sys.executable,
            "modules": [m for m in os.getenv("LOADEDMODULES", "").split(":") if m],
            "synthetic": stage in SYNTHETIC,
        }
    )
    info.update(_operation(stage, index, info))


def _operation(stage, index, info) -> dict:
    from decisionsubtext import evidence, gates, prepared

    if stage == "cpu-check":
        name = f"storage-{info['job_id']}-{info['attempt']}"
        return gates.site_storage(site.output_root() / "experiment0/results/storage" / name)
    if stage == "h200-check":
        return gpu_probe()
    if stage in APPROVED:
        step = {
            PREPARE: sofia_inputs.prepare,
            "input-check": sofia_inputs.check_inputs,
            MODELS: prepared.prepare_models,
            ROWS: prepared.plan_rows,
        }[stage]
        return step(info, os.environ["DECISIONSUBTEXT_INPUT_SHA256"])
    if stage == "export":
        name = EXPORTS[index]
        extra = {"coverage": prepared.coverage(site.run_root())} if index == 0 else None
        where = prepared.open_site()
        prepared.check_qualification(where)
        target = evidence.export(where, name, extra, reuse=True)
        return {"export": target.name, "export_sha256": file_sha256(target)}
    info["gpu"] = require_h200()
    return prepared.run(stage, index)


def require_h200():
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible H200")
    name = torch.cuda.get_device_name(0)
    if "H200" not in name or torch.cuda.get_device_capability(0) != (9, 0):
        raise RuntimeError("Wrong accelerator for the Sofia worker")
    return name


def gpu_probe():
    """The accelerator, the installed kernels and one training step of a random network."""
    import torch

    from decisionsubtext import gates

    name = require_h200()
    torch.cuda.reset_peak_memory_stats()
    measured = gates.synthetic_gpu("cuda")
    torch.cuda.synchronize()
    return {
        **measured,
        "gpu": name,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
    }


def matches_plan(body, run, plan, expected):
    """Match the exact work assigned to the index, including single-job stages."""
    if not isinstance(body, dict) or not isinstance(body.get("stage"), str):
        return False
    rows = plan.get(body["stage"], [])
    index = body.get("index")
    return bool(rows) and (
        body.get("schema") == "decisionsubtext.sofia.execution.v3"
        and body.get("cluster") == "sofia"
        and body.get("run_id") == run
        and body.get("plan_sha256") == expected
        and body.get("status") in ("running", "failed", "passed")
        and "index" in body
        and (index is None if len(rows) == 1 else type(index) is int and 0 <= index < len(rows))
        and body.get("task") == rows[index or 0]
    )


def progress():
    """Which planned tasks have a passed attempt in this run. Reads receipts only."""
    folder = site.run_root() / "execution"
    done = {}
    plan = tasks()
    expected = digest(plan)
    for path in folder.glob("*.json") if folder.is_dir() else []:
        try:
            body = json.loads(path.read_bytes())
        except ValueError:
            continue  # being written at this moment
        if not matches_plan(body, folder.parent.name, plan, expected):
            continue
        key = (body["stage"], body["index"] or 0)
        done[key] = done.get(key, False) or body["status"] == "passed"
    out = {}
    for stage, rows in tasks().items():
        state = [done.get((stage, i)) for i in range(len(rows))]
        out[stage] = {
            "tasks": len(rows),
            "passed": sum(s is True for s in state),
            "unfinished": [i for i, s in enumerate(state) if s is not True],
            "not_started": [i for i, s in enumerate(state) if s is None],
        }
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("plan", help="Stages, task counts and partitions")
    sub.add_parser("sources", help="Original datasets and their digest, for approval")
    sub.add_parser("models", help="Model snapshots and their digest, for approval")
    sub.add_parser("progress", help="Finished and unfinished tasks of the current run")
    sub.add_parser("reference").add_argument("folder", type=Path)
    preview = sub.add_parser("task")
    preview.add_argument("stage")
    preview.add_argument("index", type=int)
    sub.add_parser("run").add_argument("stage", choices=tasks())
    render = sub.add_parser("render")
    render.add_argument("stage")
    for option in ("project", "run", "account", "python"):
        render.add_argument("--" + option, required=True)
    render.add_argument("--minutes", required=True, type=int)
    render.add_argument("--concurrency", type=int, default=1)
    render.add_argument("--sha256")
    render.add_argument("--only", type=int, nargs="+")
    render.add_argument("--after", dest="dependencies", nargs="+", default=[])
    args = vars(parser.parse_args(argv))
    action = args.pop("action")
    if action == "plan":
        stages = tasks()
        result = {
            "plan_sha256": digest(stages),
            "stages": {
                s: dict(
                    experiments=sorted({experiment(s, row) for row in rows}),
                    tasks=len(rows),
                    partition=partition(s),
                    cpus_per_task=site.CPUS[partition(s)],
                    enabled=enabled(s),
                    requires_approval=s in (PREPARE, MODELS),
                )
                for s, rows in stages.items()
            },
        }
    elif action == "sources":
        plan = sofia_inputs.source_plan()
        result = {"source_plan_sha256": digest(plan), "access_verified": False, **plan}
    elif action == "models":
        from decisionsubtext import prepared

        result = {"model_plan_sha256": approval(MODELS), "models": prepared.model_plan()}
    elif action == "reference":
        result = sofia_inputs.references(args["folder"], sofia_inputs.source_plan())
    elif action == "task":
        result = describe(**args)
    elif action == "render":
        result = command(**args)
    elif action == "progress":
        result = progress()
    else:
        result = execute(**args)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
