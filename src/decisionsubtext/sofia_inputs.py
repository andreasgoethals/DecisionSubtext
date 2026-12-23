"""Independent Sofia preparation with the pinned DecisionLift producer. No import mode."""

import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path

from decisionlift.core import registry
from decisionlift.core.utils import paths as lift_paths
from decisionlift.core.utils.serialization import canonical_json, digest, file_sha256
from decisionlift.features.questions.question_bank import (
    build_question_bank,
    load_question_bank,
    save_question_bank,
)
from decisionlift.features.stores.inputs import (
    _read_set,
    activate_input_set,
    iter_prepared_inputs,
    prepare_dataset_inputs,
)

from decisionsubtext import benchmark, hidden_states, paths
from decisionsubtext import sofia_site as site

POLICY = paths.REPO_ROOT / "config/sofia.json"
SCHEMA = "decisionsubtext.sofia.preparation.v1"


def source_plan():
    """Inspect authenticated code and pinned metadata only. Never fetch any input here."""
    from decisionlift.features.weights import weight_inventory

    policy = json.loads(POLICY.read_bytes())
    entries = sorted(benchmark.selected_datasets(), key=lambda e: e["id"])
    if (
        registry.include_paths()
        or benchmark.dependency_revision() != policy["decisionlift"]
        or digest(entries) != policy["catalog_sha256"]
        or set(policy["b1"]) != {e["id"] for e in entries}
        or policy["variant"] != "documented"
    ):
        raise ValueError("Sofia source policy differs from pinned DecisionLift")
    for e in entries:
        ref = policy["b1"][e["id"]]
        if (
            e["version"] != 1
            or set(e["sha256"]) != {"data.csv", "metadata.json"}
            or not all(
                re.fullmatch("[a-f0-9]{64}", s) for s in (*e["sha256"].values(), ref["split_id"])
            )
            or ref["rows"] != e["paper_summary"]["rows"]
        ):
            raise ValueError("Unpinned source or incompatible B1 identity")
        site.component(e["directory"])
        site.component(e["slug"])
        site.component(e["id"])
    weights = weight_inventory("strands")
    return {
        **policy,
        "entries": entries,
        "source": "kaggle/chico89",
        "seed": benchmark.SEED,
        "folds": benchmark.FOLDS,
        "strands": weights["pins"],
        "checkpoint_sha256": weights["checkpoint_sha256"],
    }


def _location(root):
    data = root / "DecisionLift/data"
    if (
        root.resolve() != root
        or lift_paths.staging_root() != root
        or lift_paths.raw_dir() != data / "raw"
        or lift_paths.decision_inputs_dir() != data / "decision_inputs"
        or any(
            os.getenv(k)
            for k in (
                "DECISIONLIFT_SHARED_IMMUTABLES",
                "DECISIONLIFT_DURABLE_ROOT",
                "DECISIONLIFT_PROJECT_ROOT",
            )
        )
    ):
        raise ValueError("DecisionLift must resolve only to this Sofia run")
    return data


def _load(entry, ref, *, download):
    dataset = registry.load_dataset(entry, allow_download=download)
    src = dataset.source
    if (
        src["kaggle_ref"] != "chico89/" + entry["slug"]
        or src["version"] != entry["version"]
        or src["sha256"] != entry["sha256"]
        or src["data_identity"] != digest(entry["sha256"])
        or len(dataset.frame) != ref["rows"]
        or dataset.metadata.dataset_id != entry["id"]
    ):
        raise ValueError("Original source differs from pinned dataset")
    return dataset


@contextmanager
def _local_databases(root, scratch):
    """Use one node-local SQLite writer and preserve its closed files even on failure."""
    key = "DECISIONLIFT_STAGING_ROOT"
    work = Path(tempfile.mkdtemp(prefix="questions-", dir=scratch))
    destination = _location(root) / "decision_inputs"
    destination.mkdir()
    os.environ[key] = str(work)
    try:
        yield _location(work) / "decision_inputs"
    finally:
        os.environ[key] = str(root)
        for file in sorted((work / "DecisionLift/data/decision_inputs").glob("*")):
            if file.is_symlink() or not file.is_file():
                raise ValueError("Unexpected node-local database entry")
            with file.open("rb") as src, (destination / file.name).open("xb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
            if file_sha256(file) != file_sha256(destination / file.name):
                raise ValueError("Node-local publication checksum mismatch")


def _logical(path, entry, bank):
    """Fingerprint active content in deterministic order, independent of SQLite timestamps."""
    name = entry["id"]
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        identity, recipe, summary, question = _read_set(db, None)
        rows = entry["paper_summary"]["rows"]
        columns = entry["text_columns"]
        slots = [
            {"slot": i, "representation": "per_column", "text_columns": [col]}
            for i, col in enumerate(columns)
        ]
        slots.append({"slot": len(columns), "representation": "joint", "text_columns": columns})
        if (
            recipe["dataset_id"] != name
            or recipe["row_count"] != rows
            or recipe["source_sha256"] != entry["sha256"]
            or recipe["data_identity"] != digest(entry["sha256"])
            or recipe["task_schema_sha256"] != question["task_schema_sha256"]
            or recipe["bank_id"] != bank["bank_id"]
            or recipe["question_variant"] != "documented"
            or recipe["slots"] != slots
            or recipe["text_policy"] != "verbatim_no_truncation"
            or recipe["missing_text_policy"] != "skip_empty_store_nan"
        ):
            raise ValueError("Wrong prepared dataset, question or row contract")
        logical = hashlib.sha256(identity.encode())
        count = 0
        for record in iter_prepared_inputs(path, input_set_id=identity):
            logical.update(bytes.fromhex(record["payload_sha256"]))
            count += 1
        if not count or count != summary["unique_inputs"]:
            raise ValueError("Incomplete Sofia input database")
        mappings = db.execute(
            "SELECT row_position,slot,input_no FROM row_map WHERE input_set_id=? ORDER BY row_position,slot",
            (identity,),
        )
        mapped = 0
        for row, slot, no in mappings:
            if (row, slot) != divmod(mapped, len(slots)) or (
                no is not None and (type(no) is not int or not 0 <= no < count)
            ):
                raise ValueError("Invalid Sofia row map")
            logical.update((no if no is not None else -1).to_bytes(8, "big", signed=True))
            mapped += 1
        if mapped != rows * len(slots):
            raise ValueError("Incomplete Sofia row map")
        joint = db.execute(
            "SELECT COUNT(DISTINCT input_no) FROM row_map WHERE input_set_id=? AND slot=?",
            (identity, len(columns)),
        ).fetchone()[0]
    return {
        "input_set_id": identity,
        "logical_sha256": logical.hexdigest(),
        "unique_inputs": count,
        "joint_inputs": joint,
    }


def references(folder, plan):
    """Read closed original or rebuilt databases in place. Never modify or export them."""
    names = {e["id"] + ".sqlite3" for e in plan["entries"]}
    if (
        not folder.is_absolute()
        or folder.resolve() != folder
        or {p.name for p in folder.iterdir()} != names
    ):
        raise ValueError("Expected exactly the closed selected SQLite files")
    if any(p.is_symlink() or not p.is_file() for p in folder.iterdir()):
        raise ValueError("Linked or invalid database")
    bank = load_question_bank(folder)
    records = {e["id"]: _logical(folder / (e["id"] + ".sqlite3"), e, bank) for e in plan["entries"]}
    return {"bank_id": bank["bank_id"], "datasets": records, "logical_sha256": digest(records)}


def _receipt(root, plan, info):
    data = _location(root)
    folder = data / "decision_inputs"
    if any(p.resolve() != p for p in (data, folder, data / "raw")):
        raise ValueError("Linked input path")
    active = references(folder, plan)
    hashes = {}
    for e in plan["entries"]:
        name = e["id"]
        raw = data / "raw" / e["directory"]
        if raw.resolve() != raw or any(p.is_symlink() for p in raw.iterdir()):
            raise ValueError("Linked raw source")
        # Reload offline through DecisionLift, which rehashes both raw members.
        dataset = _load(e, plan["b1"][name], download=False)
        split = benchmark.shared_splits(dataset, seed=plan["seed"], folds=plan["folds"])
        if split["split_id"] != plan["b1"][name]["split_id"]:
            raise ValueError(f"{name} differs from the public B1 split")
        hashes[name] = {
            "database": file_sha256(folder / (name + ".sqlite3")),
            "source": file_sha256(raw / "download.json"),
            "split_id": split["split_id"],
        }
        del dataset, split
    return {
        "schema": SCHEMA,
        "site": "sofia",
        "run_id": info["run_id"],
        "study": info["run"],
        "lock_sha256": info["lock_sha256"],
        "plan_sha256": digest(plan),
        "files": hashes,
        **active,
    }


def prepare(info, expected):
    """Explicit network step. Reject inherited stores and never resume an unidentified build."""
    site.require_worker(site.CPU)
    plan = source_plan()
    if digest(plan) != expected:
        raise ValueError("Source plan was not approved for this build")
    root = site.run_root() / "inputs"
    _location(root)
    scratch = Path(os.environ["TMPDIR"])
    if (
        not scratch.is_absolute()
        or scratch.resolve() != scratch
        or scratch.is_relative_to(site.run_root())
    ):
        raise ValueError("Expected separate node-local scratch")
    root.mkdir()
    metadata = []
    for e in plan["entries"]:
        metadata.append(_load(e, plan["b1"][e["id"]], download=True).metadata)
    bank = build_question_bank(metadata, plan["design"])
    if any(plan["variant"] not in q["variants"] for q in bank["datasets"].values()):
        raise ValueError("Missing documented question")
    with _local_databases(root, scratch) as folder:
        save_question_bank(bank)
        for e in plan["entries"]:
            # Raw sources remain on Sofia project scratch. Switch roots only for reads.
            local = os.environ["DECISIONLIFT_STAGING_ROOT"]
            try:
                os.environ["DECISIONLIFT_STAGING_ROOT"] = str(root)
                dataset = _load(e, plan["b1"][e["id"]], download=False)
            finally:
                os.environ["DECISIONLIFT_STAGING_ROOT"] = local
            result = prepare_dataset_inputs(dataset, bank, variant=plan["variant"])
            dest = folder / (e["id"] + ".sqlite3")
            if result["reused"] or Path(result["path"]) != dest:
                raise ValueError("Expected a newly generated database")
            activate_input_set(dest, result["input_set_id"])
            del dataset
    receipt = _receipt(root, plan, info)
    target = root / "preparation.json"
    with target.open("xb") as stream:
        stream.write(canonical_json({**receipt, "job_id": info["job_id"]}).encode())
    return {
        "preparation_sha256": file_sha256(target),
        "logical_sha256": receipt["logical_sha256"],
        "datasets": len(receipt["datasets"]),
    }


def check_inputs(info, expected):
    site.require_worker(site.CPU)
    root = site.run_root() / "inputs"
    _location(root)
    path = root / "preparation.json"
    if path.resolve() != path or file_sha256(path) != expected:
        raise ValueError("Unrecognized local preparation digest")
    receipt = json.loads(path.read_bytes())
    if (
        receipt.get("schema") != SCHEMA
        or receipt.get("site") != "sofia"
        or receipt.get("run_id") != info["run_id"]
        or not re.fullmatch("[1-9][0-9]*", receipt.pop("job_id", ""))
    ):
        raise ValueError("Expected this run's Sofia preparation receipt")
    if _receipt(root, source_plan(), info) != receipt:
        raise ValueError("Rebuilt inputs or provenance differ")
    records = receipt["datasets"]
    vectors = sum(
        d["unique_inputs"] * len(hidden_states.BLOCK)
        + d["joint_inputs"] * hidden_states.option_count(name)
        for name, d in records.items()
    )
    return {
        "preparation_sha256": expected,
        "datasets": len(records),
        "logical_sha256": receipt["logical_sha256"],
        "vector_payload_gb": vectors * 2048 * 2 / 1e9,
        "research_execution": False,
    }
