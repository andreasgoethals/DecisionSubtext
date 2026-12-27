"""Pinned model snapshots and the row plan of one run, made once on a Sofia CPU.

    runs/RUN/models/<name>/          the publisher's files at a pinned commit
    runs/RUN/models.json             their checksums
    runs/RUN/inputs/study/*.parquet  the sampled rows of each dataset, one file per dataset
    runs/RUN/inputs/study.json       their checksums and coverage

GPU tasks read these files only. They never open a raw dataset or the network.
"""

from __future__ import annotations

import functools
import json
import os
import re
import shutil
import subprocess
from importlib import metadata
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from decisionlift.core.utils.serialization import canonical_json, digest, file_sha256, scalar

from decisionsubtext import benchmark, cohort, decoder, paths, rows, sofia_inputs, study
from decisionsubtext import sofia_site as site
from decisionsubtext.config import git_state, study_versions
from decisionsubtext.publication import publish_once

MODELS_SCHEMA = "decisionsubtext.models.v2"
ROWS_SCHEMA = "decisionsubtext.rows.v2"
FILES = (
    "*.safetensors",
    "*.json",
    "*.jsonl",
    "*.py",
    "*.jinja",
    "*.txt",
    "head.pt",
    "LICENSE*",
    "NOTICE",
)
CODE = ("src", "config", "scripts", "pyproject.toml", "uv.lock", "dm-library", "vsc-library")
IGNORED = ("assets/*", "evaluation/*", "test_*", "tokenizer/*", "result.json", "training_*")


# --------------------------------------------------------------------------- models
def model_plan() -> dict:
    """{folder: {repo, revision}} for the ten models and their seven parents."""
    out = {n: {k: m[k] for k in ("repo", "revision")} for n, m in cohort.models().items()}
    parents = cohort.config()["parents"]
    return out | {
        f"parent-{n}": {k: p[k] for k in ("repo", "revision")} for n, p in parents.items()
    }


def _write_once(path, body):
    publish_once(path, canonical_json(body).encode(), reuse=True)
    return file_sha256(path)


def prepare_models(info, expected, *, fetch=None) -> dict:
    """Download the approved snapshots and record a checksum for every file."""
    plan = model_plan()
    if digest(plan) != expected:
        raise ValueError("Model plan was not approved for this run")
    if fetch is None:
        from huggingface_hub import snapshot_download as fetch
    root = site.run_root()
    folder = root / "models"
    folder.mkdir(exist_ok=True)
    if folder.resolve() != folder:
        raise ValueError("Linked snapshot directory")
    origin = {"study": info["run"], "run_id": root.name}
    files = {}
    for name, pin in plan.items():
        # One receipt per snapshot, so a job that stops halfway continues with the next one.
        done = folder / f"{name}.json"
        if done.is_symlink() or (folder / name).resolve() != folder / name:
            raise ValueError(f"Linked snapshot for {name}")
        resumed = done.is_file()
        if not resumed:
            files[name] = _fetch(fetch, pin, folder / name)
            _write_once(done, {**origin, "pin": pin, "files": files[name]})
        body = json.loads(done.read_bytes())
        if body["pin"] != pin or any(body.get(k) != v for k, v in origin.items()):
            raise ValueError(f"{name} was fetched at another revision")
        files[name] = body["files"]
        if resumed:
            _check_snapshot(folder / name, files[name])
    body = {"schema": MODELS_SCHEMA, "plan": plan, "files": files, **origin}
    return {"models_sha256": _write_once(root / "models.json", body), "models": len(files)}


def _snapshot_entries(folder):
    if folder.resolve() != folder:
        raise ValueError("Linked snapshot directory")
    for path in folder.rglob("*"):
        if path.is_symlink() or path.is_junction():
            raise ValueError(f"Linked snapshot file in {folder.name}")
        if path.is_file():
            yield path
        elif not path.is_dir():
            raise ValueError("Unexpected snapshot entry")


def _fetch(fetch, pin, target) -> dict:
    """Preserve interrupted evidence, but never let it seed a fresh snapshot."""
    if target.exists():
        list(_snapshot_entries(target))
        target.rename(target.with_name(f"interrupted-{target.name}-{uuid4().hex}"))
    fetch(
        repo_id=pin["repo"],
        revision=pin["revision"],
        local_dir=target,
        allow_patterns=list(FILES),
        ignore_patterns=list(IGNORED),
        endpoint="https://huggingface.co",
        token=False,
    )
    files = {
        p.relative_to(target).as_posix(): file_sha256(p)
        for p in sorted(_snapshot_entries(target))
        if p.relative_to(target).parts[0] != ".cache"
    }
    if not any(f.endswith((".safetensors", ".pt")) for f in files):
        raise ValueError(f"{target.name} has no weights")
    # The downloader's own bookkeeping: lock files, which would keep the run from being sealed, and
    # one small file per download. It is only useful until the snapshot is complete.
    shutil.rmtree(target / ".cache", ignore_errors=True)
    return files


def _check_snapshot(folder, files, *, tokenizer_only=False):
    """Reject extra loader inputs and links before interpreting any manifest path."""
    found = {p.relative_to(folder).as_posix() for p in _snapshot_entries(folder)}
    if set(files) != found or not any(f.endswith((".safetensors", ".pt")) for f in found):
        raise ValueError(f"Changed snapshot inventory for {folder.name}")
    for file, sha in files.items():
        if tokenizer_only and file.endswith((".safetensors", ".pt")):
            continue
        if file_sha256(folder / file) != sha:
            raise ValueError(f"Changed snapshot file {folder.name}/{file}")


def verify_models(root, names, light=()) -> str:
    """Check every byte of the named snapshots. Returns the digest of all pinned weights.

    Of the snapshots in `light` a task loads the tokenizer only, so their weights are not read.
    """
    body = json.loads((root / "models.json").read_bytes())
    if (
        body["schema"] != MODELS_SCHEMA
        or body["plan"] != model_plan()
        or body["run_id"] != root.name
        or set(body["files"]) != set(body["plan"])
    ):
        raise ValueError("Snapshots differ from the pinned cohort")
    for name in names:
        _check_snapshot(root / "models" / name, body["files"][name], tokenizer_only=name in light)
    return digest(body["files"])


# --------------------------------------------------------------------------- rows
def _tokenizers(folder):
    from transformers import AutoTokenizer

    out = {}
    for name in cohort.models():
        source = cohort.tokenizer_folder(name, folder)
        out[name] = AutoTokenizer.from_pretrained(source, local_files_only=True)
    return out


def _joint_payloads(path, wanted_slot):
    """(row -> input number or None, reader) for the joint text of every row."""
    import sqlite3
    from contextlib import closing

    from decisionlift.features.stores.inputs import _read_set

    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        identity, *_ = _read_set(db, None)
        numbers = [
            n
            for (n,) in db.execute(
                "SELECT input_no FROM row_map WHERE input_set_id=? AND slot=? ORDER BY row_position",
                (identity, wanted_slot),
            )
        ]
    return identity, numbers


def nearest(texts, train, test) -> np.ndarray:
    """Largest TF-IDF cosine similarity of each test text to any training text. Sees no label."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    # Character pieces also match texts that differ in a number, a name or a spelling.
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    known = vectorizer.fit_transform([texts[r] or " none " for r in train])
    asked = vectorizer.transform([texts[r] or " none " for r in test])
    return np.asarray((asked @ known.T).max(axis=1).todense()).ravel()


def _words(payload) -> str:
    return " ".join(str(v) for v in payload["state"]["text"].values())


def plan_dataset(dataset, split, database, tokenizers) -> tuple[pd.DataFrame, dict]:
    """Choose the rows of one dataset. Labels are attached only after the choice is made."""
    from decisionlift.features.stores.inputs import iter_prepared_inputs

    meta, limit = dataset.metadata, cohort.config()["rows"]["max_tokens"]
    identity, numbers = _joint_payloads(database, len(meta.text_columns))
    payloads = {}
    wanted = {n for n in numbers if n is not None}
    for record in iter_prepared_inputs(database, input_set_id=identity):
        if record["input_no"] in wanted:
            payloads[record["input_no"]] = record["payload"]
    empty = rows.text_key({})
    keys = [empty if n is None else rows.text_key(payloads[n]["state"]["text"]) for n in numbers]
    reasons, lengths = {}, {}

    @functools.cache
    def request(number):
        return cohort.request_from_payload(payloads[number])

    @functools.cache
    def eligible(row):
        number = numbers[row]
        if number is None:
            reasons[row] = "no text"
            return False
        if not cohort.admissible(request(number)):
            reasons[row] = "control token in text"
            return False
        size = {}
        for model, tokenizer in tokenizers.items():
            try:
                size[model] = cohort.encode(model, request(number), tokenizer).tokens
            except ValueError as exc:
                count = len(request(number).options)
                raise ValueError(f"{meta.dataset_id}, {model}, {count} options: {exc}") from exc
        if max(size.values()) > limit:
            reasons[row] = "too long"
            return False
        lengths[row] = size
        return True

    replicates = cohort.config()["rows"]["replicates"]
    samples = {
        r: rows.sample(meta.dataset_id, r, split["folds"][r], keys, eligible, seed=benchmark.SEED)
        for r in replicates
    }
    used = sorted({x for s in samples.values() for part in rows.PARTS for x in s[part]})
    y = dataset.frame[meta.target]
    kind = request(numbers[used[0]]).kind
    frame = pd.DataFrame(
        {
            "row": used,
            "payload": [canonical_json(payloads[numbers[x]]) for x in used],
            "target": [canonical_json(scalar(y.iloc[x])) for x in used],
            **{f"tokens_{m}": [lengths[x][m] for x in used] for m in tokenizers},
        }
    )
    for r, sample in samples.items():
        place = {x: (p, i) for p in rows.PARTS for i, x in enumerate(sample[p])}
        frame[f"part_{r}"] = [place.get(x, ("", -1))[0] for x in used]
        frame[f"place_{r}"] = [place.get(x, ("", -1))[1] for x in used]
        texts = {x: _words(payloads[numbers[x]]) for x in place}
        train = [x for p in ("fit", "select", "probe") for x in sample[p]]
        near = dict(zip(sample["test"], nearest(texts, train, sample["test"])))
        frame[f"nearest_{r}"] = [near.get(x, np.nan) for x in used]
    classes = list(meta.classes) if kind != "score" else None
    facts = {
        "kind": kind,
        "classes": classes,
        "rows": len(numbers),
        "used": len(used),
        "sizes": {str(r): {p: len(s[p]) for p in rows.PARTS} for r, s in samples.items()},
        "inspected": len(reasons) + len(lengths),
        "excluded": pd.Series(reasons, dtype=object).value_counts().to_dict(),
        "max_tokens": {m: int(frame[f"tokens_{m}"].max()) for m in tokenizers},
        "median_tokens": {m: float(frame[f"tokens_{m}"].median()) for m in tokenizers},
    }
    return frame, facts


def plan_rows(info, expected) -> dict:
    """Write the row plan of all 18 datasets from this run's verified inputs."""
    sofia_inputs.check_inputs(info, expected)
    root = site.run_root()
    data = sofia_inputs.location(root / "inputs")
    weights = verify_models(root, model_plan())
    if json.loads((root / "models.json").read_bytes())["study"] != info["run"]:
        raise ValueError("Snapshots belong to a different study revision")
    origin = _row_origin(root, expected, weights)
    tokenizers = _tokenizers(root / "models")
    target = root / "inputs/study"
    target.mkdir(exist_ok=True)
    source, files, facts = sofia_inputs.source_plan(), {}, {}
    for entry in source["entries"]:
        name = entry["id"]
        done = target / f"{name}.json"
        path = target / f"{name}.parquet"
        if done.resolve() != done or path.resolve() != path:
            raise ValueError("Linked row plan")
        if done.is_file():
            # An earlier attempt finished this dataset. Its checksum is verified again.
            body = json.loads(done.read_bytes())
            if body.get("origin") != origin or body.get("dataset") != name:
                raise ValueError(f"Stale row plan for {name}")
            if file_sha256(target / f"{name}.parquet") != body["sha256"]:
                raise ValueError(f"Changed rows of {name}")
            files[name], facts[name] = body["sha256"], body["facts"]
            continue
        dataset = sofia_inputs.load(entry, source["b1"][name], download=False)
        split = benchmark.shared_splits(dataset, seed=source["seed"], folds=source["folds"])
        frame, facts[name] = plan_dataset(
            dataset, split, data / "decision_inputs" / f"{name}.sqlite3", tokenizers
        )
        publish_once(path, frame.to_parquet(index=False), reuse=True)
        files[name] = file_sha256(path)
        _write_once(
            done, {"origin": origin, "dataset": name, "sha256": files[name], "facts": facts[name]}
        )
    body = {**origin, "files": files, "facts": facts}
    return {"rows_sha256": _write_once(root / "inputs/study.json", body), "datasets": len(files)}


def _row_origin(root, expected, weights):
    try:
        commit = json.loads((root / "inputs/preparation.json").read_bytes())["study"]["commit"]
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError("Invalid preparation identity") from error
    if not re.fullmatch("[0-9a-f]{40}", commit or ""):
        raise ValueError("Missing preparation commit")
    return {
        "schema": ROWS_SCHEMA,
        "preparation_commit": commit,
        "versions": study_versions("experiment0"),
        "run_id": root.name,
        "preparation_sha256": expected,
        "weights": weights,
    }


def rows_receipt(root, weights=None) -> dict:
    body = json.loads((root / "inputs/study.json").read_bytes())
    if weights is None:
        weights = verify_models(root, ())
    source = root / "inputs/preparation.json"
    origin = _row_origin(root, file_sha256(source), weights)
    if (
        any(body.get(k) != v for k, v in origin.items())
        or set(body["files"]) != set(study.datasets())
        or set(body["facts"]) != set(body["files"])
    ):
        raise ValueError("The row plan belongs to another preparation, cohort or set of weights")
    for name, sha in body["files"].items():
        done = json.loads((root / "inputs/study" / f"{name}.json").read_bytes())
        if done != {"origin": origin, "dataset": name, "sha256": sha, "facts": body["facts"][name]}:
            raise ValueError(f"Changed row receipt for {name}")
    return body


def load_rows(path, facts, name) -> study.Data:
    """One dataset with positions 0..n-1. `row` in the file links back to DecisionLift."""
    frame = pd.read_parquet(path)
    payloads = [json.loads(p) for p in frame["payload"]]
    parts = {}
    for r in facts["sizes"]:
        order = frame.sort_values(f"place_{r}", kind="stable")
        parts[int(r)] = {p: order.index[order[f"part_{r}"] == p].tolist() for p in rows.PARTS}
        if {p: len(v) for p, v in parts[int(r)].items()} != facts["sizes"][r]:
            raise ValueError(f"{name} differs from its row plan")
        keys = [rows.text_key(p["state"]["text"]) for p in payloads]
        fold = {"test": parts[int(r)]["test"], "train": []}
        rows.check(parts[int(r)], fold, keys)
    values = [json.loads(t) for t in frame["target"]]
    if facts["kind"] == "score":
        values = np.array(values, dtype=float)
    else:
        values = np.array([*values, None], dtype=object)[:-1]
    texts = [_words(p) for p in payloads]
    requests = [cohort.request_from_payload(p) for p in payloads]
    near = {r: frame[f"nearest_{r}"].to_numpy()[p["test"]] for r, p in parts.items()}
    return study.Data(name, facts["kind"], requests, texts, values, facts["classes"], parts, near)


# --------------------------------------------------------------------------- the run
def runtime() -> dict:
    """The libraries that compute every number. One run uses one environment."""
    found = {}
    for name in ("torch", "transformers", "peft", "flash-linear-attention", "causal-conv1d"):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def same_code(commits):
    """Research may differ from the gated code in the switch that enabled it, and in prose."""
    head = git_state()[0]
    if not head or not commits or not all(re.fullmatch("[0-9a-f]{40}", c or "") for c in commits):
        raise RuntimeError("Missing gate commit")
    config = "config/experiment0.yaml"
    for commit in commits - {head}:
        changed = subprocess.check_output(
            ["git", "diff", "--ignore-submodules=none", "--name-only", commit, head, "--", *CODE],
            cwd=paths.REPO_ROOT,
            text=True,
        ).split()
        if config in changed:

            def settings(revision):
                body = subprocess.check_output(
                    ["git", "show", f"{revision}:{config}"], cwd=paths.REPO_ROOT
                )
                return re.sub(rb"(?m)^scientific_execution_enabled: (true|false)$", b"", body)

            if settings(commit) != settings(head):
                raise RuntimeError("Gate settings changed after qualification")
        if set(changed) - {config}:
            raise RuntimeError(f"Code changed after the gates passed: {sorted(changed)}")


def unread(model, twin) -> list[str]:
    """Snapshots whose weights a released model or its twin never loads."""
    spec = cohort.models()[model]
    if twin:
        return [model]
    return [] if spec["weights"] == "adapter" else [f"parent-{spec['parent']}"]


def open_site(model=None, *, twin=None, device="cuda") -> study.Site:
    """The running Sofia job's view of its own run. Checks what the task will read.

    `twin` says which of the two networks the task loads. None means both, as a gate does.
    """
    root = site.run_root()
    names = [] if model is None else [model, f"parent-{cohort.models()[model]['parent']}"]
    weights = verify_models(root, names, () if twin is None else unread(model, twin))
    receipt = rows_receipt(root, weights)

    def data(name):
        path = root / "inputs/study" / f"{name}.parquet"
        if file_sha256(path) != receipt["files"][name]:
            raise ValueError(f"Changed rows of {name}")
        return load_rows(path, receipt["facts"][name], name)

    return study.Site(
        root / "output",
        lambda name, twin: decoder.load(name, root / "models", device=device, twin=twin),
        data,
        {
            "run_id": root.name,
            "preparation_commit": receipt["preparation_commit"],
            "rows": digest(receipt),
            "weights": weights,
            "runtime": runtime(),
        },
        device,
    )


def coverage(root) -> pd.DataFrame:
    """What the row plan kept and why it refused rows, for the experiment 0 export."""
    out = []
    for name, f in rows_receipt(root)["facts"].items():
        base = {"dataset": name, "kind": f["kind"], "rows": f["rows"], "inspected": f["inspected"]}
        base |= {"classes": len(f["classes"]) if f["classes"] else 9}
        for reason in ("no text", "control token in text", "too long"):
            base[reason] = int(f["excluded"].get(reason, 0))
        # Replicates may differ by a few rows, so report the smaller one.
        base |= {p: min(size[p] for size in f["sizes"].values()) for p in rows.PARTS}
        base |= {f"median_tokens_{m}": v for m, v in f["median_tokens"].items()}
        out.append(base)
    return pd.DataFrame(out)


def check_qualification(where):
    if not study.gates_passed(where):
        raise RuntimeError("All experiment0 gates must pass before research or export")
    commits = study.gate_commits(where)
    if commits != {where.inputs["preparation_commit"]}:
        raise RuntimeError("Gate code differs from preparation")
    same_code(commits)


def run(stage, index) -> dict:
    """One GPU array task on Sofia."""
    from decisionsubtext import publishers

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if (
        stage != "gate"
        and study.load_config("experiment0").get("scientific_execution_enabled") is not True
    ):
        raise RuntimeError("Research stages are disabled")
    task = study.tasks()[stage][index]
    where = open_site(task["model"], twin=task.get("twin"))
    options = {}
    if stage == "gate":
        if git_state()[0] != where.inputs["preparation_commit"]:
            raise RuntimeError("Gate code differs from preparation")
        models = Path(site.run_root()) / "models"
        options["parent"] = lambda name, ids: publishers.stock_states(name, models, ids)
        if cohort.models()[task["model"]]["layout"] in publishers.REFERENCES:
            options["references"] = lambda name, reqs: publishers.reference(name, models, reqs)
    else:
        check_qualification(where)
    return {"task": task, "result": study.run(where, stage, index, **options)}
