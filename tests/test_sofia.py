"""Exercise Sofia contracts offline. No scheduler, network, GPU or real study files."""

import hashlib
import io
import json
import os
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

from decisionsubtext import adaptation, benchmark, export, hidden_states, paths, sofia, transfer
from decisionsubtext import sofia_inputs as inputs
from decisionsubtext import sofia_site as site

PROJECT = "/sofia/projects/Example-Grant/DecisionSubtext"
ARGS = dict(
    project=PROJECT,
    run="run-1",
    account="site_account",
    python=f"{PROJECT}/envs/probe/bin/python",
    minutes=10,
    concurrency=2,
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
        SLURM_CPUS_PER_TASK="24" if gpu else "4",
        SLURM_GPUS_ON_NODE="1" if gpu else "0",
    )


def test_sofia_arrays_match_every_fold_and_cell():
    plan = sofia.tasks()
    assert len(plan["hidden-pilot"]) == 3 and len(plan["training-pilot"]) == 9
    assert len(plan["extract"]) == 18 and len(plan["finalize"]) == 270
    assert len({tuple(row.values()) for row in plan["finalize"]}) == 270
    for part, stage in enumerate(sofia.PARTS):
        assert plan[stage] == [dict(row, part=part) for row in plan["finalize"]]
        assert sofia.describe(stage, 0, plan)["planned_argv"][-3:] == [
            "--part",
            str(part),
            "--execute",
        ]
    assert sofia.describe("finalize", 269, plan)["planned_argv"][-2:] == [
        "--finalize-only",
        "--execute",
    ]
    assert sofia.describe("export", 1, plan)["planned_argv"][-2:] == ["--study", "experiment2"]
    for index in (-1, 270):
        with pytest.raises(ValueError):
            sofia.describe("part1", index, plan)
    fit = sofia.command("part0", **ARGS)
    assert "command" not in fit and fit["resources"]["array"] == "0-269%2"
    final = sofia.command("finalize", **ARGS, dependencies=["1", "2", "3"])
    assert final["resources"]["dependency"] == "aftercorr:1:2:3"
    assert final["resources"]["partition"] == site.CPU and "gpus_per_node" not in final["resources"]
    for bad in ([], ["1", "2"], ["1", "2", "1"], ["1", "2", "3;mindwell"]):
        with pytest.raises(ValueError):
            sofia.command("finalize", **ARGS, dependencies=bad)
    assert {r["device"] for r in adaptation.training_plan()} == {"h200"}
    assert not any(r["execution_enabled"] for r in adaptation.training_plan())


@pytest.mark.parametrize("stage", sofia.OPERATIONS)
def test_sofia_command_and_bash_preview(stage):
    gpu = stage == "h200-check"
    partition = site.GPU if gpu else site.CPU
    sha = digest(inputs.source_plan()) if stage == sofia.PREPARE else "a" * 64
    extra = {"sha256": sha} if stage in sofia.INPUT_ACTIONS else {}
    line = sofia.command(stage, **ARGS, **extra)["command"]
    assert "--partition=" + partition in line and "--account=site_account" in line
    assert "--open-mode=append" in line and "--export=NONE" in line
    assert "runs/run-1/logs/" in line and "--clusters" not in line and "--mem" not in line
    assert ("--gpus-per-node=1" in line) == gpu and ("--ntasks-per-gpu=1" in line) == gpu
    assert f"--cpus-per-task={site.CPUS[partition]}" in line
    folder = paths.REPO_ROOT / "scripts/slurm/sofia"
    bash = shutil.which("bash")
    if os.name == "nt":
        bash = str(Path(shutil.which("git")).parents[1] / "bin/bash.exe")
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
    script = folder / ("h200.slurm" if gpu else "cpu.slurm")

    def invoke():
        return subprocess.run(
            [
                bash,
                str(script),
                PROJECT,
                ARGS["run"],
                ARGS["python"],
                ARGS["account"],
                *([stage, sha] if extra else []),
            ],
            cwd=paths.REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )

    result = invoke()
    assert result.returncode == 0 and "decisionsubtext.sofia probe " + stage in result.stdout, (
        result.stderr
    )
    env["SLURM_JOB_ACCOUNT"] = "other"
    assert invoke().returncode == 2
    env.update(environment(partition), SLURM_CLUSTER_NAME="mindwell")
    assert invoke().returncode == 2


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
    with pytest.raises(ValueError, match="Only preflight checks"):
        sofia.preflight("part0")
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


def test_sofia_probes_without_an_accelerator():
    assert sofia.cpu_probe() == {"synthetic_rows": 15, "crossfit_parts": 3}
    result = sofia.pointer_step("cpu")
    assert result["gradient_norm"] > 0 and result["options"] == 30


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
        if cmd[:2] == ["git", "remote"]:
            return "https://github.com/andreasgoethals/DecisionSubtext.git"
        return original(cmd, **kwargs)

    monkeypatch.setattr(sofia.subprocess, "check_output", checked)
    result = sofia.preflight("cpu-check")
    assert result["synthetic"] and result["library"] == "a" * 40
    assert result["decisionlift"] == benchmark.REVISION and result["run_id"] == "probe"
    assert result["partition"] == site.CPU and not result["gpus"]
    assert result["status"] == "passed"
    receipt = tmp_path / "execution/cpu-check-457-0.json"
    assert json.loads(receipt.read_bytes()) == result
    with pytest.raises(FileExistsError):
        sofia.preflight("cpu-check")
    monkeypatch.setenv("SLURM_JOB_ID", "458")
    monkeypatch.setenv("DECISIONSUBTEXT_INPUT_SHA256", "a" * 64)
    monkeypatch.setattr(site, "run_root", lambda: tmp_path)
    monkeypatch.setenv("DECISIONLIFT_STAGING_ROOT", str(tmp_path / "inputs"))
    monkeypatch.setattr(
        sofia.sofia_model, "_configuration", lambda *a: pytest.fail("missing inputs")
    )
    with pytest.raises(FileNotFoundError):
        sofia.preflight("prepare-strands")
    failure = json.loads((tmp_path / "execution/prepare-strands-458-0.json").read_bytes())
    assert failure["status"] == "failed" and failure["error_type"] == "FileNotFoundError"
    assert not (tmp_path / "model").exists()
    monkeypatch.setenv("SLURM_JOB_ID", "459")
    monkeypatch.setattr(sofia, "run_identity", lambda *args: {"dirty": False, "commit": "c" * 40})
    with pytest.raises(RuntimeError, match="selected study commit"):
        sofia.preflight("cpu-check")
    monkeypatch.setenv("SLURM_JOB_ID", "460")
    monkeypatch.setattr(sofia, "run_identity", lambda *args: {"dirty": True, "commit": "b" * 40})
    with pytest.raises(RuntimeError, match="clean frozen"):
        sofia.preflight("cpu-check")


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
            sofia.preflight("cpu-check")
    assert not (tmp_path / transfer.MANIFEST).exists()
    transfer.seal("G", "L", "R", "interrupted", closed=True)
    with pytest.raises(ValueError, match="already sealed"):
        sofia.preflight("cpu-check")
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
        sofia, "_run", lambda stage, info: inputs.prepare(info, digest(inputs.source_plan()))
    )
    with pytest.raises(ConnectionError, match="unavailable"):
        sofia.preflight(sofia.PREPARE)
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
    assert benchmark.sofia_dependencies()["decisionlift"] == benchmark.REVISION
    pins["strands-decider"] = package(benchmark.STRANDS_REPO, "f" * 40)
    with pytest.raises(RuntimeError, match="Strands"):
        benchmark.sofia_dependencies()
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
    assert (
        plan["folds"] == 5
        and plan["strands"]["runtime_revision"] == benchmark.strands_identity()["runtime_revision"]
    )
    with pytest.raises(ValueError, match="digest"):
        sofia.command(sofia.PREPARE, **ARGS, sha256="0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        sofia.command("input-check", **ARGS)


def test_original_model_sources_and_hash_failures(tmp_path, monkeypatch):
    import huggingface_hub
    from decisionlift.features import weights
    from decisionlift.features.extraction import checkpoints

    from decisionsubtext import sofia_model

    plan = inputs.source_plan()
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

    from decisionsubtext import sofia_model

    with pytest.raises(lift_paths.StudyConfigurationMissing):
        sofia_model._layout(inputs.source_plan())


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
    assert report["vector_payload_gb"] == (5 * len(hidden_states.BLOCK) + 2 * 2) * 2048 * 2 / 1e9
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
