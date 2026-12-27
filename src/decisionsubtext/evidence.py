"""One checksummed ZIP of tables per experiment: written on Sofia, read by the notebooks.

An export needs every planned bundle, all from one identity. It holds metrics only. Row texts,
states, per-row predictions and adapters stay in the returned bundles.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from decisionsubtext import bundles, cohort, gates, paths, study
from decisionsubtext.config import run_identity, study_versions
from decisionsubtext.publication import publish_once

SCHEMA = "decisionsubtext.evidence.v1"
#: experiment -> stage -> exported table -> bundle table
TABLES = {
    "experiment0": {"gate": {"checks": "checks", "solved": "solved", "speed": "speed"}},
    "experiment1": {
        "controlled": {
            "facts": "facts",
            "patched": "patched",
            "binding": "binding",
            "check_facts": "check_facts",
            "check_recovery": "check_recovery",
        },
        "trace": {"ladder": "ladder", "curves": "curves", "bridge": "bridge"},
    },
    "experiment2": {
        "adapt": {
            "arms": "arms",
            "history": "history",
            "adapted_curves": "curves",
            "adapted_facts": "facts",
            "adapted_recovery": "recovery",
            "adapted_bridge": "bridge",
            "accessible": "accessible",
            "elsewhere": "elsewhere",
        },
        "windows": {"arms": "arms", "history": "history"},
    },
}
#: Tables that come from the row plan instead of a bundle.
EXTRA = {"experiment0": ("coverage",)}
KEYS = {"ladder": ["model", "twin", "dataset", "replicate", "budget", "method"]}
KEYS |= {"curves": ["model", "twin", "dataset", "replicate", "depth"]}
KEYS |= {"arms": ["model", "twin", "dataset", "replicate", "budget", "arm"]}
KEYS |= {"checks": ["model", "check"]}


def path(experiment) -> Path:
    return paths.results_dir(experiment, f"{experiment}_export.zip")


def expected(site, stage):
    """(path, identity) of every bundle the plan asks for."""
    for task in study.tasks()[stage]:
        if stage not in ("adapt", "windows"):
            yield study.folder(site, stage, task), study.identity(site, stage, task)
            continue
        for budget, arm in study.arms(task, stage):
            where = study.folder(site, stage, task, budget, arm)
            yield where, study.identity(site, stage, task, budget=budget, arm=arm)


def collect(site, experiment, windows=True) -> tuple[dict, dict]:
    """Verified, complete tables of one experiment and the ids of the bundles behind them."""
    parts, ids = {}, {}
    for stage, names in TABLES[experiment].items():
        if stage == "windows" and not windows:
            continue
        for name in names:
            parts.setdefault(name, [])
        for folder, identity in expected(site, stage):
            body = bundles.finished(folder, identity)
            if body is None:
                raise ValueError(f"Missing bundle {folder.stem}")
            ids[folder.stem] = body["bundle_id"]
            for name, source in names.items():
                if f"{source}.parquet" in body["files"]:
                    parts[name].append(bundles.table(folder, source))

    def combine(tables):
        # A constant answer yields an empty bridge table. Keep its columns if
        # every cell is empty, without coercing populated tables to object dtype.
        nonempty = [t for t in tables if not t.empty]
        return pd.concat(nonempty, ignore_index=True) if nonempty else tables[0]

    return {n: combine(p) for n, p in parts.items() if p}, ids


def pack(frames, receipt) -> bytes:
    members = {}
    for name, frame in sorted(frames.items()):
        stream = io.BytesIO()
        frame.to_parquet(stream, index=False)
        members[f"{name}.parquet"] = stream.getvalue()
    sums = {n: hashlib.sha256(b).hexdigest() for n, b in members.items()}
    receipt = {"schema": SCHEMA, **receipt, "files": sums}
    members["receipt.json"] = json.dumps(receipt, indent=1, allow_nan=False).encode()
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, body in sorted(members.items()):
            archive.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), body)
    return out.getvalue()


def export(site, experiment, extra=None, *, reuse=False) -> Path:
    """Write the ZIP once. It never replaces an earlier export."""
    rule = study.window_rule(site) if experiment == "experiment2" else None
    frames, ids = collect(site, experiment, windows=rule is None or rule["testable"])
    frames |= extra or {}
    validate(frames, experiment, windows=rule is None or rule["testable"])
    run = run_identity(*paths.EXPERIMENTS)
    receipt = {
        "experiment": experiment,
        "versions": study_versions(experiment),
        "run": run,
        "inputs": site.inputs,
        "bundles": ids,
        **({} if rule is None else {"window_rule": rule}),
    }
    target = site.root / experiment / "results" / f"{experiment}_export.zip"
    if target.exists() and not reuse:
        raise FileExistsError("Preserve the previous export")
    target.parent.mkdir(parents=True, exist_ok=True)
    publish_once(target, pack(frames, receipt), reuse=reuse)
    return target


def unpack(body: bytes, experiment) -> tuple[dict, dict]:
    """Verify an export completely and return (frames, receipt)."""
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        if len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("Duplicate export members")
        members = {n: archive.read(n) for n in archive.namelist()}
    receipt = json.loads(members.pop("receipt.json"))
    if receipt["schema"] != SCHEMA or receipt["experiment"] != experiment:
        raise ValueError(f"Not an export of {experiment}")
    if receipt["versions"] != study_versions(experiment):
        raise ValueError(f"The {experiment} export belongs to another version of the study")
    if {n: hashlib.sha256(b).hexdigest() for n, b in members.items()} != receipt["files"]:
        raise ValueError("Changed export content")
    frames = {
        n.removesuffix(".parquet"): pd.read_parquet(io.BytesIO(b)) for n, b in members.items()
    }
    validate(frames, experiment, receipt.get("window_rule", {}).get("testable", True))
    return frames, receipt


def validate(frames, experiment, windows=True):
    """Every planned cell exactly once, and finite headline scores. `windows`: were they released?"""
    needed = {n for names in TABLES[experiment].values() for n in names}
    needed |= set(EXTRA.get(experiment, ()))
    if set(frames) != needed:
        raise ValueError(f"Expected tables {sorted(needed)}")
    for name, frame in frames.items():
        if name in KEYS and frame.duplicated(KEYS[name]).any():
            raise ValueError(f"Duplicate rows in {name}")
    if experiment == "experiment0":
        checks, speed, coverage = frames["checks"], frames["speed"], frames["coverage"]
        expected_checks = {(m, c) for m in cohort.models() for c in gates.MODEL_CHECKS}
        if (
            set(checks[KEYS["checks"]].itertuples(index=False, name=None)) != expected_checks
            or not checks["passed"].eq(True).fillna(False).all()
        ):
            raise ValueError("Incomplete or failed checks")
        rates = speed[["read_tokens_per_second", "train_tokens_per_second"]].to_numpy(dtype=float)
        if (
            sorted(speed["model"]) != sorted(cohort.models())
            or not np.isfinite(rates).all()
            or (rates <= 0).any()
            or sorted(coverage["dataset"]) != sorted(study.datasets())
        ):
            raise ValueError("Incomplete coverage or invalid throughput")
    if experiment == "experiment1":
        # A cell can be present while its winning readout or one depth is missing.
        ladder, curves = set(), set()
        for task in study.tasks()["trace"]:
            model, twin = task["model"], task["twin"]
            pointer = cohort.uses_option_states(cohort.models()[model]["readout"])
            methods = {"prior", "readout", "depth", "evidence", "pooled", "mlp", "frozen"}
            if not (twin and pointer):
                methods.update(("native", "calibrated"))
            if not twin:
                methods.update(("text", "mixed"))
                if pointer:
                    methods.add("head")
            for budget in cohort.config()["rows"]["budgets"]:
                ladder.update((*task.values(), budget, m) for m in methods)
            curves.update((*task.values(), d) for d in cohort.depths(cohort.layers(model)))
        for name, planned in (("ladder", ladder), ("curves", curves)):
            if set(frames[name][KEYS[name]].itertuples(index=False, name=None)) != planned:
                raise ValueError(f"Incomplete {name}")
    if experiment == "experiment2":
        planned = {
            (*t.values(), budget, arm)
            for stage in ("adapt", "windows")[: 1 + windows]
            for t in study.tasks()[stage]
            for budget, arm in study.arms(t, stage)
        }
        found = frames["arms"][KEYS["arms"]].itertuples(index=False, name=None)
        if set(found) != planned:
            raise ValueError("Incomplete arms")
    for name in ("ladder", "arms"):
        if name in frames and not np.isfinite(frames[name]["skill"].to_numpy(dtype=float)).all():
            raise ValueError("Missing or non-finite scores")


def read(experiment) -> tuple[dict, dict] | None:
    """The local export, or None when results have not been returned yet."""
    source = path(experiment)
    return unpack(source.read_bytes(), experiment) if source.is_file() else None
