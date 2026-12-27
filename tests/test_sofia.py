"""Exercise Sofia contracts offline. No scheduler, network, GPU or real study files."""

import hashlib
import io
import json
import os
import shlex
import shutil
import sqlite3
import subprocess
import zipfile
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pandas as pd
import pytest
from decisionlift.core.utils.serialization import digest
from decisionlift.datasets import multabench

from decisionsubtext import benchmark, paths, sofia, transfer
from decisionsubtext import sofia_inputs as inputs
from decisionsubtext import sofia_site as site
from decisionsubtext.strands import adaptation, export, hidden_states

PROJECT = "/sofia/projects/Example-Grant/DecisionSubtext"
ARGS = dict(
    project=PROJECT,
    run="run-1",
    account="site_account",
    python=f"{PROJECT}/envs/probe/bin/python",
    minutes=10,
    concurrency=2,
)


def attempt(run, stage, index):
    plan = sofia.tasks()
    return dict(
        schema="decisionsubtext.sofia.execution.v3",
        cluster="sofia",
        run_id=run,
        stage=stage,
        index=index,
        plan_sha256=digest(plan),
        task=plan[stage][index or 0],
    )


def environment(partition):
    gpu = partition == site.GPU
    return dict(
        SLURM_CLUSTER_NAME="sofia",
        SLURM_JOB_PARTITION=partition,
        SLURM_JOB_ACCOUNT=ARGS["account"],
        DECISIONSUBTEXT_SOFIA_ACCOUNT=ARGS["account"],
        SLURM_JOB_ID="457",
        SLURM_JOB_NUM_NODES="1",
        SLURM_CPUS_PER_TASK="24" if gpu else "16",
        SLURM_GPUS_ON_NODE="1" if gpu else "0",
    )


def test_sofia_plan_and_blocked_research(monkeypatch):
    plan = sofia.tasks()
    assert {k: len(v) for k, v in plan.items() if len(v) > 1} == {
        "gate": 10,
        "controlled": 15,
        "trace": 450,
        "adapt": 360,
        "windows": 90,
        "export": 3,
    }
    assert sofia.describe("adapt", 0)["task"] == plan["adapt"][0]
    for index in (-1, 360, "0"):
        with pytest.raises(ValueError):
            sofia.describe("adapt", index)
    for stage in sofia.RESEARCH:
        blocked = sofia.command(stage, **ARGS)
        assert "command" not in blocked and blocked["resources"]["partition"] == site.GPU
        with pytest.raises(RuntimeError, match="disabled"):
            sofia.execute(stage)
    monkeypatch.setattr(sofia, "enabled", lambda stage: True)
    ready = sofia.command("trace", **ARGS, only=[7, 3, 3], dependencies=["12"])
    assert ready["resources"]["array"] == "3,7%2"
    assert ready["resources"]["dependency"] == "afterok:12"
    assert sofia.command("trace", **ARGS)["resources"]["array"] == "0-449%2"
    for bad in (dict(only=[450]), dict(dependencies=["1", "1"]), dict(dependencies=["1;x"])):
        with pytest.raises(ValueError):
            sofia.command("trace", **ARGS, **bad)


@pytest.mark.parametrize("stage", [s for s in sofia.tasks()])
def test_sofia_command_and_bash_preview(stage, monkeypatch):
    monkeypatch.setattr(sofia, "enabled", lambda stage: True)
    partition = sofia.partition(stage)
    gpu, array = partition == site.GPU, len(sofia.tasks()[stage]) > 1
    sha = "a" * 64
    if stage in (sofia.PREPARE, sofia.MODELS):
        sha = sofia.approval(stage)
    extra = {"sha256": sha} if stage in sofia.APPROVED else {}
    line = sofia.command(stage, **ARGS, **extra)["command"]
    assert "--partition=" + partition in line and "--account=site_account" in line
    assert "--open-mode=append" in line and "--export=NONE" in line
    assert "scheduler/run-1/" in line and "--clusters" not in line and "--mem" not in line
    assert ("--gpus-per-node=1" in line) == gpu and ("--ntasks-per-gpu=1" in line) == gpu
    assert ("--array=" in line) == array and f"--cpus-per-task={site.CPUS[partition]}" in line
    folder = paths.REPO_ROOT / "scripts/slurm/sofia"
    bash = shutil.which("bash")
    if os.name == "nt":
        # Git's own bash, whichever of its folders put `git` on the path. Never the WSL launcher.
        roots = Path(shutil.which("git")).parents
        bash = str(next(r / "bin/bash.exe" for r in roots if (r / "bin/bash.exe").is_file()))
    for path in folder.glob("*"):
        assert b"\r" not in path.read_bytes()
        assert all(
            flag not in path.read_text()
            for flag in ["--clusters", "--mem", "--export=ALL", "VSC_DATA"]
        )
        subprocess.run([bash, "-n", str(path)], check=True)
    env = dict(
        os.environ, **environment(partition), SLURM_SUBMIT_DIR=".", DECISIONSUBTEXT_PREVIEW="1"
    )
    env.pop("SLURM_ARRAY_TASK_ID", None)
    if array:
        env["SLURM_ARRAY_TASK_ID"] = "0"
    # The script receives exactly what the rendered line passes.
    words = shlex.split(line)
    script = next(i for i, w in enumerate(words) if w.endswith(".slurm"))

    def invoke(**change):
        return subprocess.run(
            [bash, *words[script:]],
            cwd=paths.REPO_ROOT,
            env={k: v for k, v in {**env, **change}.items() if v is not None},
            capture_output=True,
            text=True,
            timeout=15,
        )

    result = invoke()
    assert result.returncode == 0, result.stderr
    assert "decisionsubtext.experiment0 sofia run " + stage in result.stdout
    assert invoke(SLURM_ARRAY_TASK_ID=None if array else "0").returncode == 2
    assert invoke(SLURM_JOB_ACCOUNT="other").returncode == 2
    assert invoke(SLURM_CLUSTER_NAME="mindwell").returncode == 2


def test_sofia_rejects_mismatched_paths_allocations_and_old_timings(monkeypatch):
    assert str(site.project_path(PROJECT)) == PROJECT
    for bad in (
        "",
        PROJECT + "/../other",
        "/gpfs1/project/fixture/DecisionSubtext",
        PROJECT.replace("Example-Grant", ".."),
    ):
        with pytest.raises(ValueError):
            site.project_path(bad)
    for field in ("account", "run", "python"):
        with pytest.raises(ValueError):
            sofia.command("h200-check", **(ARGS | {field: "../example"}))
    env = environment(site.GPU)
    assert site.allocation(site.GPU, env)["cpus"] == 24
    for key in (*env, "SLURM_NTASKS"):
        with pytest.raises(RuntimeError):
            site.allocation(site.GPU, env | {key: "invalid"})
    with pytest.raises(ValueError, match="Unknown"):
        sofia.execute("part0")
    monkeypatch.setenv("SLURM_CLUSTER_NAME", "sofia")
    monkeypatch.setenv(paths.OUTPUT_ROOT_ENV, "/gpfs1/project/fixture/DecisionSubtext/output")
    monkeypatch.delenv(site.PROJECT_ENV, raising=False)
    with pytest.raises(ValueError):
        paths.output_root()
    with pytest.raises(ValueError, match="Sofia"):
        adaptation.size_jobs(
            dict(
                status="passed",
                parts=3,
                cell="head_only",
                task_type="regression",
                examples_per_second=10,
            )
        )


def test_synthetic_checks_without_an_accelerator(tmp_path):
    from decisionsubtext import gates

    assert gates.site_storage(tmp_path / "check")["bundle_files"] == 2
    result = gates.synthetic_gpu("cpu")
    assert result["tensors_with_gradient"] > 50 and result["padding_gap"] < 0.05


def test_switch_requires_a_boolean_and_progress_includes_unstarted_tasks(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sofia, "load_config", lambda name: {"scientific_execution_enabled": "false"}
    )
    assert not sofia.enabled("adapt")
    monkeypatch.setattr(site, "run_root", lambda: tmp_path)
    (tmp_path / "execution").mkdir()
    for i, status in enumerate(["passed", "failed"]):
        (tmp_path / f"execution/{i}.json").write_text(
            json.dumps({**attempt(tmp_path.name, "gate", i), "status": status})
        )
    for key, value in (
        ("plan_sha256", "0" * 64),
        ("task", {}),
        ("run_id", "other"),
        ("cluster", "other"),
    ):
        (tmp_path / f"execution/{key}.json").write_text(
            json.dumps({**attempt(tmp_path.name, "gate", 2), "status": "passed", key: value})
        )
    state = sofia.progress()["gate"]
    assert state["passed"] == 1 and state["unfinished"] == list(range(1, 10))
    assert state["not_started"] == list(range(2, 10))


def test_cpu_preflight_receipt_and_frozen_source(monkeypatch, tmp_path):
    env = environment(site.CPU)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv(site.PROJECT_ENV, str(tmp_path))
    monkeypatch.setenv(site.RUN_ENV, "probe")
    monkeypatch.setenv("DECISIONLIFT_PLATFORM", "slurm")
    monkeypatch.delenv("SLURM_RESTART_COUNT", raising=False)
    checkout = tmp_path / "code" / ("b" * 40)
    checkout.mkdir(parents=True)
    (checkout / "uv.lock").write_text("fixture")
    monkeypatch.chdir(checkout)
    monkeypatch.setattr(paths, "REPO_ROOT", checkout)
    monkeypatch.setattr(sofia.sys, "prefix", str(tmp_path / "envs" / "cpu"))
    monkeypatch.setattr(site, "output_root", lambda: tmp_path / "output")
    monkeypatch.setattr(sofia, "run_identity", lambda *args: {"dirty": False, "commit": "b" * 40})
    monkeypatch.setattr(
        benchmark, "sofia_dependencies", lambda: {"decisionlift": benchmark.dependency_revision()}
    )
    original = subprocess.check_output

    def checked(cmd, **kwargs):
        if cmd[:2] == ["git", "submodule"]:
            return " " + "a" * 40 + " vsc-library\n " + "b" * 40 + " dm-library\n"
        if cmd[:2] == ["git", "ls-tree"]:
            return (
                "160000 commit "
                + "a" * 40
                + "\tvsc-library\n160000 commit "
                + "b" * 40
                + "\tdm-library\n"
            )
        if cmd[:2] == ["git", "remote"]:
            return "https://github.com/andreasgoethals/DecisionSubtext.git"
        return original(cmd, **kwargs)

    monkeypatch.setattr(sofia.subprocess, "check_output", checked)
    result = sofia.execute("cpu-check")
    assert result["experiment"] == "experiment0"
    assert result["index"] is None and result["bundle_files"] == 2
    assert result["synthetic"] and result["library"] == "a" * 40
    assert result["committed_submodules"] == result["submodules"]
    assert result["decisionlift"] == benchmark.REVISION and result["run_id"] == "probe"
    assert result["partition"] == site.CPU and not result["gpus"]
    assert result["status"] == "passed"
    receipt = tmp_path / "execution/cpu-check-457-0.json"
    assert json.loads(receipt.read_bytes()) == result
    with pytest.raises(FileExistsError):
        sofia.execute("cpu-check")
    monkeypatch.setenv("SLURM_JOB_ID", "458")
    monkeypatch.setenv("DECISIONSUBTEXT_INPUT_SHA256", "a" * 64)
    monkeypatch.setattr(site, "run_root", lambda: tmp_path)
    monkeypatch.setenv("DECISIONLIFT_STAGING_ROOT", str(tmp_path / "inputs"))
    with pytest.raises(FileNotFoundError):
        sofia.execute("input-check")
    failure = json.loads((tmp_path / "execution/input-check-458-0.json").read_bytes())
    assert failure["status"] == "failed" and failure["error_type"] == "FileNotFoundError"
    monkeypatch.setenv("SLURM_JOB_ID", "459")
    monkeypatch.setattr(sofia, "run_identity", lambda *args: {"dirty": False, "commit": "c" * 40})
    with pytest.raises(RuntimeError, match="selected study commit"):
        sofia.execute("cpu-check")
    monkeypatch.setenv("SLURM_JOB_ID", "460")
    monkeypatch.setattr(sofia, "run_identity", lambda *args: {"dirty": True, "commit": "b" * 40})
    with pytest.raises(RuntimeError, match="clean frozen"):
        sofia.execute("cpu-check")


def test_sofia_scientific_work_cannot_bypass_input_gates(tmp_path, monkeypatch):
    for key, value in environment(site.CPU).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(site, "output_root", lambda: tmp_path / "output")
    monkeypatch.setattr(export, "collect_folds", lambda *a: pytest.fail("read before gate"))
    with pytest.raises(RuntimeError, match="verified local inputs"):
        export.build("experiment1")
    with pytest.raises(RuntimeError, match="verified local inputs"):
        adaptation._execution_runtime(True)
    with pytest.raises(RuntimeError, match="disabled"):
        adaptation.wine_stress(execute=True)
    with pytest.raises(RuntimeError, match="disabled"):
        hidden_states.extract("BIN_TEXT_FAKE_JOB_POSTING", pilot=True, execute=True)


def test_seal_excludes_writers_and_prevents_reopening(tmp_path, monkeypatch):
    for key, value in environment(site.CPU).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(site, "output_root", lambda: tmp_path / "output")
    monkeypatch.setattr(transfer, "_root", lambda *a, **kw: tmp_path)
    (tmp_path / "failed.log").write_text("missing input")
    with site.writer_lock(tmp_path):
        with pytest.raises(TimeoutError):
            transfer.seal("G", "L", "R", "interrupted", closed=True)
        with pytest.raises(TimeoutError):
            sofia.execute("cpu-check")
    assert not (tmp_path / transfer.MANIFEST).exists()
    transfer.seal("G", "L", "R", "interrupted", closed=True)
    with pytest.raises(ValueError, match="already sealed"):
        sofia.execute("cpu-check")
    assert not (tmp_path / "execution").exists()


def test_return_roundtrip_and_closed_tree(tmp_path, monkeypatch):
    source = tmp_path / "sofia"
    destination = tmp_path / "leuven"
    source.mkdir()

    def root(grant, group, run, *, sofia):
        return source if sofia else destination

    monkeypatch.setattr(transfer, "_root", root)
    args = ("Grant-A", "Group-B", "trial")
    command = transfer.preview(*args)
    assert command == (
        "globus transfer d9e37ac8-6279-45a6-8622-0e7811aa8ace:/sofia/projects/Grant-A/DecisionSubtext/runs/trial/ "
        "49da2af5-d757-4998-8dc1-b5cecb91893d:/Group-B/DecisionSubtext/runs/trial/ --recursive --sync-level checksum --verify-checksum --dry-run"
    )
    for bad in ("/gpfs1/project/Group", "..", "../../other", "name:source"):
        with pytest.raises(ValueError):
            transfer.preview(bad, "group", "run")
    for name in (
        "logs/receipt",
        "output/model",
        "output/optimizer",
        "output/adapters",
        "output/hidden",
        "predictions",
        "evaluation",
        "telemetry",
        ".manifest",
        ".download.lock",
    ):
        path = source / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"frozen")
    with pytest.raises(ValueError, match="writers"):
        transfer.seal(*args, "complete", closed=False)
    info = transfer.seal(*args, "complete", closed=True)
    assert info["bytes"] == 60 and info["count"] == 10
    with pytest.raises(FileExistsError):
        transfer.seal(*args, "complete", closed=True)
    shutil.copytree(source, destination)
    status = (info["manifest_sha256"], str(uuid4()), "SUCCEEDED")
    checked = transfer.verify(*args, *status)
    assert checked["files_verified"] and not checked["recovery_verified"]
    with pytest.raises(ValueError, match="successful"):
        transfer.verify(*args, *status[:2], "ACTIVE")
    with pytest.raises(ValueError, match="Unrecognized"):
        transfer.verify(*args, "0" * 64, *status[1:])
    with pytest.raises(ValueError, match="differ"):
        transfer.verify("other", *args[1:], *status)
    data = destination / "output/optimizer"
    data.write_bytes(b"edited")
    with pytest.raises(ValueError, match="differ"):
        transfer.verify(*args, *status)
    assert (source / "output/optimizer").read_bytes() == b"frozen"


def test_interrupted_return_retains_quiescent_partial_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(transfer, "_root", lambda *a, **kw: tmp_path)
    (tmp_path / "db.sqlite3-wal").touch()
    (tmp_path / "evidence.partial.npy").touch()
    with pytest.raises(ValueError, match="live"):
        transfer.seal("G", "L", "R", "complete", closed=True)
    report = transfer.seal("G", "L", "R", "interrupted", closed=True)
    assert report["count"] == 2


def test_missing_upstream_source_blocks_preparation_and_preserves_receipt(tmp_path, monkeypatch):
    for key, value in environment(site.CPU).items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv(site.RUN_ENV, "R")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    run = tmp_path / "R"
    run.mkdir()
    monkeypatch.setattr(site, "run_root", lambda: run)
    monkeypatch.setattr(site, "output_root", lambda: run / "output")
    monkeypatch.setenv("DECISIONLIFT_STAGING_ROOT", str(run / "inputs"))
    monkeypatch.setenv("DECISIONLIFT_PLATFORM", "slurm")
    for key in (
        "DECISIONLIFT_SHARED_IMMUTABLES",
        "DECISIONLIFT_DURABLE_ROOT",
        "DECISIONLIFT_PROJECT_ROOT",
    ):
        monkeypatch.delenv(key, raising=False)

    def offline(*args, **kwargs):
        raise ConnectionError("upstream unavailable")

    monkeypatch.setattr(multabench.urllib.request, "urlopen", offline)
    monkeypatch.setattr(
        sofia, "_run", lambda stage, index, info: inputs.prepare(info, digest(inputs.source_plan()))
    )
    with pytest.raises(ConnectionError, match="unavailable"):
        sofia.execute(sofia.PREPARE)
    assert not (run / "inputs/preparation.json").exists()
    assert not (run / "inputs/DecisionLift/data/decision_inputs").exists()
    monkeypatch.setattr(transfer, "_root", lambda *a, **kw: run)
    with pytest.raises(ValueError, match="interrupted"):
        transfer.seal("G", "L", "R", "complete", closed=True)
    transfer.seal("G", "L", "R", "interrupted", closed=True)
    files = json.loads((run / transfer.MANIFEST).read_bytes())["files"]
    assert any(row["path"].startswith("execution/prepare-inputs-") for row in files)


def test_sofia_requires_exact_git_installations(monkeypatch):
    def package(repo, revision):
        direct = {
            "url": repo + ".git",
            "vcs_info": {"vcs": "git", "commit_id": revision, "requested_revision": revision},
        }
        return SimpleNamespace(version="0.1.3", read_text=lambda name: json.dumps(direct))

    pins = {
        "decisionlift": package(benchmark.LIFT_REPO, benchmark.REVISION),
        "strands-decider": package(
            benchmark.STRANDS_REPO, benchmark.strands_identity()["runtime_revision"]
        ),
    }
    monkeypatch.setattr(benchmark, "distribution", pins.__getitem__)
    assert benchmark.sofia_dependencies() == {"decisionlift": benchmark.REVISION}
    pins["strands-decider"] = package(benchmark.STRANDS_REPO, "f" * 40)
    with pytest.raises(RuntimeError, match="Strands"):
        benchmark.sofia_dependencies(strands=True)
    pins["decisionlift"] = package("file:///gpfs1/project", benchmark.REVISION)
    with pytest.raises(RuntimeError, match="DecisionLift"):
        benchmark.sofia_dependencies()


def test_source_plan_no_download(monkeypatch):
    monkeypatch.setattr(
        multabench.urllib.request, "urlopen", lambda *a, **kw: pytest.fail("unexpected download")
    )
    plan = inputs.source_plan()
    assert len(plan["entries"]) == len(plan["b1"]) == 18
    assert set(plan["b1"]).isdisjoint(benchmark.EXCLUDED)
    assert plan["folds"] == 5 and "strands" not in plan
    with pytest.raises(ValueError, match="digest"):
        sofia.command(sofia.PREPARE, **ARGS, sha256="0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        sofia.command("input-check", **ARGS)


def test_original_model_sources_and_hash_failures(tmp_path, monkeypatch):
    import huggingface_hub
    from decisionlift.features import weights
    from decisionlift.features.extraction import checkpoints

    from decisionsubtext.strands import sofia_model

    plan = sofia_model.source_plan()
    pins = plan["strands"]
    root = tmp_path / "DecisionLift"
    monkeypatch.setenv("DECISIONLIFT_STAGING_ROOT", str(root))
    monkeypatch.delenv("DECISIONLIFT_SHARED_IMMUTABLES", raising=False)
    sample = tmp_path / "sample"
    sample.write_bytes(b"fixture")
    sha = hashlib.sha256(sample.read_bytes()).hexdigest()
    manifest = {
        "provider": "strands",
        "model": pins["model"],
        "revision": pins["revision"],
        "files": dict.fromkeys(
            ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"), sha
        ),
        "base": {"revision": pins["base_model_revision"], "files": {"weights": sha}},
    }
    plan["checkpoint_sha256"] = digest(manifest)
    monkeypatch.setattr(weights, "weight_inventory", lambda provider, **kw: {"manifest": manifest})
    monkeypatch.setattr(checkpoints, "reference_manifest", lambda *a: manifest)
    calls = []

    def fetch(**kw):
        calls.append((kw["repo_id"], kw["revision"]))
        assert kw["endpoint"] == "https://huggingface.co" and kw["token"] is False
        return str(sample)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    urls = {name: pins["revision"] for name in manifest["files"]}
    urls["infer.py"] = pins["runtime_revision"]
    sofia_model._weights(plan, urls)
    assert set(calls) == {
        (pins["model"], pins["revision"]),
        (pins["base_model"], pins["base_model_revision"]),
    }
    assert (root / "checkpoints/tokenizers/strands/infer.py").is_file()
    monkeypatch.setenv("DECISIONLIFT_STAGING_ROOT", str(tmp_path / "second"))
    sample.write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="Publisher file"):
        sofia_model._weights(plan, urls)


def test_token_audit_requires_pinned_study_config():
    from decisionlift.core.utils import paths as lift_paths

    from decisionsubtext.strands import sofia_model

    with pytest.raises(lift_paths.StudyConfigurationMissing):
        sofia_model._layout(sofia_model.source_plan())


def test_array_tasks_run_together_and_exclude_the_seal(tmp_path, monkeypatch):
    root = tmp_path / "run"
    root.mkdir()
    monkeypatch.setattr(transfer, "_root", lambda *a, **kw: root)
    (root / "log").touch()
    with site.task_lock(root, "trace-0"), site.task_lock(root, "trace-1"):
        with pytest.raises(TimeoutError), site.task_lock(root, "trace-1"):
            pass
        with pytest.raises(TimeoutError):
            transfer.seal("G", "L", "R", "complete", closed=True)
    # A preempted attempt does not block a complete return once the task has passed.
    (root / "execution").mkdir()
    base = attempt("R", "trace", 0)

    def receipt(name, status):
        (root / "execution" / name).write_text(json.dumps({**base, "status": status}))

    receipt("trace-0-1-0.json", "running")
    with pytest.raises(ValueError, match="interrupted"):
        transfer.seal("G", "L", "R", "complete", closed=True)
    correct = base["plan_sha256"]
    base["plan_sha256"] = "0" * 64
    receipt("trace-0-2-0.json", "passed")
    with pytest.raises(ValueError, match="Mismatched execution"):
        transfer.seal("G", "L", "R", "complete", closed=True)
    base["plan_sha256"] = correct
    original = base["task"]
    base["task"] = {}
    receipt("trace-0-2-0.json", "passed")
    with pytest.raises(ValueError, match="Mismatched execution"):
        transfer.seal("G", "L", "R", "complete", closed=True)
    base["task"] = original
    receipt("trace-0-2-0.json", "passed")
    assert transfer.seal("G", "L", "R", "complete", closed=True)["count"] == 3


def test_checkpoint_is_an_independent_verified_generation(tmp_path, monkeypatch):
    root = tmp_path / "run"
    (root / "execution").mkdir(parents=True)
    body = {**attempt("run", "gate", 0), "status": "passed"}
    (root / "execution/gate.json").write_text(json.dumps(body))
    (root / ".log").write_text("before")
    monkeypatch.setattr(transfer, "_root", lambda grant, group, run, **kw: tmp_path / run)
    args = ("G", "L", "run", "step1")
    with site.task_lock(root, "gate-0"), pytest.raises(TimeoutError):
        transfer.checkpoint(*args, closed=True)
    with pytest.raises(ValueError):
        transfer.checkpoint(*args, closed=False)
    receipt = transfer.checkpoint(*args, closed=True)
    assert not (root / transfer.MANIFEST).exists()
    (root / ".log").write_text("after")
    assert (tmp_path / "step1/.log").read_text() == "before"
    info = transfer.verify("G", "L", "step1", receipt["manifest_sha256"], str(uuid4()), "SUCCEEDED")
    assert info["origin"] == "run" and info["count"] == 2 and not info["recovery_verified"]
    with pytest.raises(FileExistsError):
        transfer.checkpoint(*args, closed=True)


def test_transfer_rejects_missing_and_extra_files(tmp_path, monkeypatch):
    args = ("grant", "group", "run")
    monkeypatch.setattr(transfer, "_root", lambda *a, **kw: tmp_path)
    (tmp_path / "log").touch()
    (tmp_path / "checkpoint").touch()
    receipt = transfer.seal(*args, "checkpoint", closed=True)
    (tmp_path / "checkpoint").rename(tmp_path / "other")
    with pytest.raises(ValueError, match="differ"):
        transfer.verify(*args, receipt["manifest_sha256"], str(uuid4()), "SUCCEEDED")


def test_all_selected_schemas_and_documented_questions(tmp_path, monkeypatch):
    """Rebuild the complete bank with synthetic rows and the exact registered vocabularies."""
    plan = inputs.source_plan()
    semantics = benchmark.registry.semantics_catalog()["datasets"]
    monkeypatch.setenv("DECISIONLIFT_STAGING_ROOT", str(tmp_path))
    monkeypatch.setenv("DECISIONLIFT_PLATFORM", "slurm")
    monkeypatch.delenv("DECISIONLIFT_SHARED_IMMUTABLES", raising=False)
    sample = []
    fixtures = []
    for selected in plan["entries"]:
        entry = selected.copy()
        meta = semantics[entry["id"]]
        classes = [c["value"] for c in meta["classes"]]
        target = meta["raw_target"]
        frame = pd.DataFrame({target: (classes or [1, 2]) * 5})
        for col in entry["text_columns"]:
            frame[col] = ["sample", ""] * (len(frame) // 2) + ["sample"] * (len(frame) % 2)
        official = dict(
            num_rows=len(frame),
            num_features=len(entry["text_columns"]),
            target=target,
            task_type="cls" if classes else "reg",
        )
        entry["paper_summary"] = {**entry["paper_summary"], "rows": len(frame)}
        entry["sha256"] = {"data.csv": digest(entry["id"]), "metadata.json": digest(official)}
        fixtures.append(entry)
        dataset = multabench.assemble_dataset(
            entry,
            frame,
            official,
            {"sha256": entry["sha256"]},
            data_identity=digest(entry["sha256"]),
        )
        assert len(benchmark.shared_splits(dataset)["folds"]) == 5
        sample.append(dataset)
    bank = inputs.build_question_bank([d.metadata for d in sample], plan["design"])
    folder = inputs.save_question_bank(bank)
    for dataset in sample:
        report = inputs.prepare_dataset_inputs(dataset, bank, variant=plan["variant"])
        inputs.activate_input_set(report["path"], report["input_set_id"])
    result = inputs.references(folder, {"entries": fixtures})
    assert set(result["datasets"]) == set(plan["b1"])
    assert result["bank_id"] == bank["bank_id"]
    assert all(r["joint_inputs"] == 1 for r in result["datasets"].values())


def test_build_and_verify_independent_inputs(tmp_path, monkeypatch):
    """Use DecisionLift's actual downloaded-archive reader, bank, SQLite and split code."""
    run = tmp_path / "run"
    run.mkdir()
    root = run / "inputs"
    monkeypatch.setenv("DECISIONLIFT_STAGING_ROOT", str(root))
    monkeypatch.setenv("DECISIONLIFT_PLATFORM", "slurm")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    for key in (
        "DECISIONLIFT_SHARED_IMMUTABLES",
        "DECISIONLIFT_DURABLE_ROOT",
        "DECISIONLIFT_PROJECT_ROOT",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(site, "run_root", lambda: run)
    monkeypatch.setattr(site, "require_worker", lambda partition: environment(partition))
    plan = inputs.source_plan()
    entry = next(e.copy() for e in plan["entries"] if e["id"] == "BIN_TEXT_FAKE_JOB_POSTING")
    name = entry["id"]
    frame = pd.DataFrame(
        {
            "title": ["Job"] * 10,
            "salary_range": [None] * 10,
            "description": ["One", "Two"] * 5,
            "fraudulent": [0, 1] * 5,
        }
    )
    official = dict(num_rows=10, num_features=3, target="fraudulent", task_type="cls")
    files = {
        "data.csv": frame.to_csv(index=False).encode(),
        "metadata.json": json.dumps(official).encode(),
    }
    entry["sha256"] = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    entry["paper_summary"] = dict(rows=10, text_columns=3, non_text_columns=0)
    data = multabench.assemble_dataset(
        entry, frame, official, {}, data_identity=digest(entry["sha256"])
    )
    plan.update(
        entries=[entry],
        b1={name: dict(rows=10, split_id=benchmark.shared_splits(data)["split_id"])},
    )
    monkeypatch.setattr(inputs, "source_plan", lambda: plan)
    requests = []

    def download(url, **kwargs):
        requests.append(url)
        body = io.BytesIO()
        with zipfile.ZipFile(body, "w") as archive:
            for k, v in files.items():
                archive.writestr(k, v)
        body.seek(0)
        return body

    monkeypatch.setattr(multabench.urllib.request, "urlopen", download)
    info = {"job_id": "123", "run_id": "run", "run": {"commit": "b" * 40}, "lock_sha256": "a" * 64}
    with pytest.raises(ValueError, match="approved"):
        inputs.prepare(info, "0" * 64)
    assert not root.exists()
    built = inputs.prepare(info, digest(plan))
    sha = built["preparation_sha256"]
    assert requests == [
        "https://www.kaggle.com/api/v1/datasets/download/chico89/multabench-fake-job-posting?datasetVersionNumber=1"
    ]
    with pytest.raises(FileExistsError):
        inputs.prepare(info, digest(plan))
    with pytest.raises(ValueError, match="receipt"):
        inputs.check_inputs(info | {"run_id": "other"}, sha)
    with pytest.raises(ValueError, match="digest"):
        inputs.check_inputs(info, "0" * 64)
    report = inputs.check_inputs(info, sha)
    assert report["datasets"] == 1 and report["logical_sha256"] == built["logical_sha256"]
    assert report["joint_inputs"] == 2
    assert len(requests) == 1
    with pytest.raises(ValueError, match="public B1"):
        monkeypatch.setitem(plan["b1"][name], "split_id", "f" * 64)
        inputs.check_inputs(info, sha)
    plan["b1"][name]["split_id"] = benchmark.shared_splits(data)["split_id"]
    monkeypatch.setenv("DECISIONLIFT_STAGING_ROOT", str(tmp_path / "foreign"))
    with pytest.raises(ValueError, match="only to this Sofia"):
        inputs.check_inputs(info, sha)
    monkeypatch.setenv("DECISIONLIFT_STAGING_ROOT", str(root))
    folder = root / "DecisionLift/data/decision_inputs"
    path = folder / (name + ".sqlite3")
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DELETE FROM row_map WHERE row_position=8")
    with pytest.raises(ValueError, match="row map"):
        inputs.check_inputs(info, sha)
    (folder / "foreign.sqlite3").touch()
    with pytest.raises(ValueError, match="exactly"):
        inputs.references(folder, plan)


def test_slurm_requeue_cannot_change_sealed_logs(tmp_path, monkeypatch):
    root = tmp_path / "runs/run"
    root.mkdir(parents=True)
    logs = tmp_path / "scheduler/run"
    logs.mkdir(parents=True)
    output = logs / "job.log"
    output.write_bytes(b"first")
    monkeypatch.setattr(transfer, "_root", lambda grant, group, run, **kw: root.parent / run)
    transfer.checkpoint("G", "L", "run", "phase1", closed=True)
    output.write_bytes(b"retry")
    info = transfer.seal("G", "L", "run", "complete", closed=True)
    output.write_bytes(b"late")
    assert [p.read_bytes() for p in (root.parent / "phase1").rglob("job.log")] == [b"first"]
    assert sorted(p.read_bytes() for p in root.rglob("job.log")) == [b"first", b"retry"]
    assert transfer.verify("G", "L", "run", info["manifest_sha256"], str(uuid4()), "SUCCEEDED")[
        "files_verified"
    ]


def test_staged_gitlink_cannot_replace_the_committed_pin(monkeypatch):
    def checked(cmd, **kwargs):
        if cmd[1] == "remote":
            return "https://github.com/andreasgoethals/DecisionSubtext"
        if cmd[1] == "submodule":
            return " " + "a" * 40 + " vsc-library\n " + "b" * 40 + " dm-library"
        assert cmd[1:3] == ["ls-tree", "HEAD"]
        return (
            "160000 commit " + "c" * 40 + " vsc-library\n160000 commit " + "b" * 40 + " dm-library"
        )

    monkeypatch.setattr(sofia.subprocess, "check_output", checked)
    with pytest.raises(RuntimeError, match="committed pins"):
        sofia._checkout()


def test_sofia_cache_routing_around_module_load(tmp_path):
    """Use only the cache functions with a simulated site module and no scheduler."""
    bash = shutil.which("bash")
    if os.name == "nt":
        roots = Path(shutil.which("git")).parents
        bash = str(next(r / "bin/bash.exe" for r in roots if (r / "bin/bash.exe").is_file()))
    script = (paths.REPO_ROOT / "scripts/slurm/sofia/run.sh").read_text()
    setup = script[script.index("job_scratch()") : script.index("if [[ $queue == h200 ]]")]
    probe = (
        """
set -euo pipefail
umask 077
fail() { exit 2; }
export SLURM_JOB_ID=42 HOME="$PWD/home" project="$PWD/study"
mkdir -p "$HOME" "$project/envs/check/bin" "$PWD/local"
python="$project/envs/check/bin/python"
echo fixture > "$project/envs/check/sofia.modules"
export VSC_SCRATCH_NODE="$HOME" VSC_SCRATCH="$PWD/local" TMPDIR="$project"
module() {
    [[ $CUDA_CACHE_PATH == "$scratch/cuda" && -d $TORCH_EXTENSIONS_DIR ]]
    export CUDA_CACHE_PATH="$HOME" PIP_CACHE_DIR="$HOME" HF_HOME="$HOME"
    called=yes
}
"""
        + setup
        + """
[[ $called == yes && $scratch == "$PWD/local/"* && $CUDA_CACHE_PATH == "$scratch/cuda" ]]
[[ $PIP_CACHE_DIR == "$scratch/pip" && $HF_HOME == "$scratch/hf" ]]
[[ -d $TORCHINDUCTOR_CACHE_DIR && -d $TRITON_CACHE_DIR ]]
"""
    )
    subprocess.run([bash, "-c", probe], cwd=tmp_path, check=True, timeout=15)
    assert not list((tmp_path / "local").iterdir())
