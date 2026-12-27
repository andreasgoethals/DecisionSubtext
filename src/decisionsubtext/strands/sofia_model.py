"""Prepare Strands snapshots and exact prompt lengths on an approved connected Sofia CPU."""

import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from decisionlift.core.utils import paths as lift_paths
from decisionlift.core.utils.serialization import digest, file_sha256, write_json

from decisionsubtext import benchmark, sofia_inputs
from decisionsubtext import sofia_site as site


def source_plan():
    """The study's datasets with the archived pilot's model pins."""
    from decisionlift.features.weights import weight_inventory

    weights = weight_inventory("strands")
    return {
        **sofia_inputs.source_plan(),
        "strands": weights["pins"],
        "checkpoint_sha256": weights["checkpoint_sha256"],
    }


def _configuration(repo, work):
    """Export only the pinned Git configuration. Never run in a DecisionLift worktree."""
    if repo.resolve() != repo:
        raise ValueError("Expected an independent Sofia Git clone")
    command = ["git", "-C", str(repo)]
    remote = subprocess.check_output([*command, "remote", "get-url", "origin"], text=True).strip()
    if remote.removesuffix(".git") != benchmark.LIFT_REPO:
        raise ValueError("Unexpected configuration remote")
    archive = work.parent / "configuration.tar"
    subprocess.run(
        [*command, "archive", "--format=tar", "-o", str(archive), benchmark.REVISION, "config"],
        check=True,
    )
    with tarfile.open(archive) as source:
        for member in source:
            if not (member.isfile() or member.isdir()) or Path(member.name).parts[0] != "config":
                raise ValueError("Unexpected Git config entry")
            source.extract(member, work, filter="data")


def _layout(plan):
    from decisionlift.core.utils.config import load_yaml
    from decisionlift.features.catalog import asset_urls

    entries = benchmark.registry.selected_entries(
        benchmark.registry.load_catalog(), load_yaml("feature_creation")
    )
    if sorted(entries, key=lambda e: e["id"]) != plan["entries"]:
        raise ValueError("Token audit and study populations differ")
    if any(
        not p.is_relative_to(Path.cwd())
        for p in (
            lift_paths.manifests_dir("0"),
            lift_paths.logs_dir("0"),
            lift_paths.token_audit_dir(),
            lift_paths.checkpoints_dir(),
        )
    ):
        raise ValueError("DecisionLift must write only in the isolated preparation directory")
    return asset_urls("strands")


def _weights(plan, urls):
    """Fetch only pinned upstream weights. Runtime Python comes from the Git install."""
    from importlib.metadata import distribution

    from decisionlift.features.extraction import checkpoints
    from decisionlift.features.weights import verify_weights, weight_inventory
    from huggingface_hub import hf_hub_download

    pins = plan["strands"]
    manifest = weight_inventory("strands")["manifest"]
    folder = checkpoints.checkpoint_path("strands")
    base = checkpoints.checkpoint_path("strands_base")
    for dest, part, model, revision in (
        (folder, manifest, pins["model"], pins["revision"]),
        (base, manifest["base"], pins["base_model"], pins["base_model_revision"]),
    ):
        dest.mkdir(parents=True)
        for name, expected in part["files"].items():
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("Unexpected snapshot member")
            source = Path(
                hf_hub_download(
                    repo_id=model,
                    revision=revision,
                    filename=name,
                    endpoint="https://huggingface.co",
                    token=False,
                )
            )
            if file_sha256(source) != expected:
                raise ValueError("Publisher file differs from the DecisionLift weight inventory")
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    verify_weights("strands", folder, base=base)
    tokenizer = lift_paths.tokenizer_dir("strands")
    tokenizer.mkdir(parents=True)
    records = {}
    for name, url in urls.items():
        if Path(name).name != name:
            raise ValueError("Unexpected tokenizer filename")
        if name in ("prompting.py", "infer.py"):
            if pins["runtime_revision"] not in url:
                raise ValueError("Unpinned publisher source")
            source = distribution("strands-decider").locate_file("strands_decider/" + name)
        else:
            if name not in manifest["files"] or pins["revision"] not in url:
                raise ValueError("Unpinned tokenizer asset")
            source = folder / name
        target = tokenizer / name
        shutil.copyfile(source, target)
        records[name] = {"url": url, "sha256": file_sha256(target), "bytes": target.stat().st_size}
    write_json(
        tokenizer / "manifest.json",
        {"provider": "strands", "revision": pins["revision"], "files": records},
    )
    write_json(folder / "_JEVPFN_CHECKPOINT.json", manifest)
    if checkpoints.verify_checkpoint("strands")[1] != plan["checkpoint_sha256"]:
        raise ValueError("Wrong pinned Strands checkpoint")


def _worker(expected):
    """Start a fresh interpreter so DecisionLift discovers the isolated config at import."""
    from decisionlift.features.extraction import token_audit

    site.require_worker(site.CPU)
    benchmark.sofia_dependencies(strands=True)
    if Path.cwd() != lift_paths.staging_root() or Path.cwd().name != "DecisionLift":
        raise ValueError("Expected private node-local DecisionLift workspace")
    plan = source_plan()
    urls = _layout(plan)
    root = site.run_root() / "inputs"
    receipt = root / "preparation.json"
    if file_sha256(receipt) != expected:
        raise ValueError("Changed preparation receipt")
    records = json.loads(receipt.read_bytes())
    inputs = []
    for e in plan["entries"]:
        name = e["id"]
        db = root / "DecisionLift/data/decision_inputs" / (name + ".sqlite3")
        sha = file_sha256(db)
        if sha != records["files"][name]["database"]:
            raise ValueError("Changed database before token audit")
        active = records["datasets"][name]
        inputs.append(
            {
                "dataset_id": name,
                "path": str(db),
                "input_set_id": active["input_set_id"],
                "input_file_sha256": sha,
                "source_rows": plan["b1"][name]["rows"],
                "unique_inputs": active["unique_inputs"],
            }
        )
    _weights(plan, urls)
    token_audit.check_tokenizers(["strands"])
    report = token_audit.audit_provider("strands", inputs=inputs)
    counts = Path(report["counts_database"])
    report["counts_database"] = str(
        site.run_root() / "model/DecisionLift" / counts.relative_to(Path.cwd())
    )
    token_audit.save_reports([report])
    if report["overflow_unique_inputs"] or report["status"] != "counted_all_inputs":
        raise ValueError("Incomplete or over-window Strands prompts. Preserve the audit and stop.")
    write_json(
        Path("prepared-model.json"),
        {
            "checkpoint_sha256": plan["checkpoint_sha256"],
            "audit_id": report["audit_id"],
            "counts_sha256": file_sha256(counts),
            "inputs_sha256": expected,
            "source_plan_sha256": digest(plan),
            "research_execution": False,
        },
    )


def prepare(info, expected):
    sofia_inputs.check_inputs(info, expected)
    target = site.run_root() / "model"
    target.mkdir()
    scratch = Path(os.environ["TMPDIR"])
    if (
        not scratch.is_absolute()
        or scratch.resolve() != scratch
        or scratch.is_relative_to(site.run_root())
    ):
        raise ValueError("Expected separate node-local scratch")
    work = Path(tempfile.mkdtemp(prefix="model-", dir=scratch)) / "DecisionLift"
    work.mkdir()
    _configuration(Path(os.environ[site.PROJECT_ENV]) / "sources/DecisionLift", work)
    env = dict(
        os.environ,
        DECISIONLIFT_STAGING_ROOT=str(work),
        HF_HUB_OFFLINE="0",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HOME=str(work.parent / "hf"),
        HF_HUB_CACHE=str(work.parent / "hf/hub"),
        HF_XET_CACHE=str(work.parent / "hf/xet"),
        HF_ASSETS_CACHE=str(work.parent / "hf/assets"),
    )
    try:
        subprocess.run(
            [
                sys.executable,
                "-IB",
                "-c",
                "from decisionsubtext.strands.sofia_model import _worker; import sys; _worker(sys.argv[1])",
                expected,
            ],
            cwd=work,
            env=env,
            check=True,
        )
    finally:
        # Keep closed failure evidence. Neither HF caches nor repository metadata live here.
        for file in work.rglob("*"):
            if file.is_symlink():
                raise ValueError("Linked model or audit artifact")
        shutil.copytree(work, target / "DecisionLift")
        for file in work.rglob("*"):
            if file.is_file() and file_sha256(file) != file_sha256(
                target / "DecisionLift" / file.relative_to(work)
            ):
                raise ValueError("Model or token audit publication mismatch")
    return json.loads((target / "DecisionLift/prepared-model.json").read_bytes())
