"""qualification (formerly C0): the bounded Sofia H200 pilots that qualify experiment1
extraction and experiment2 training before any production run.

The pilots themselves run in `decisionsubtext.hidden_states` (``--pilot``) and
`decisionsubtext.adaptation` (``--pilot``, ``--wine-stress``) and write receipts under
``<output root>/qualification/manifests/``. This module only reads those receipts for the
qualification notebook: the planned pilots with their local status, whether each receipt was made
by the current declared code version, and the measured histories of the sealed pilot bundles.
Nothing here runs inference or changes a store; production checks the signed review on VSC.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from decisionlift.core.utils.serialization import digest

from decisionsubtext import paths, sofia_site
from decisionsubtext.config import load_config

QUALIFICATION = "qualification"


def hidden_plan() -> pd.DataFrame:
    """Planned hidden-state pilots with their local receipt status and code version."""
    from decisionsubtext import hidden_states

    spec = load_config(QUALIFICATION)["hidden_pilots"]
    current = hidden_states.code_version()
    folder = paths.manifests_dir(QUALIFICATION, "hidden_pilot")
    rows = []
    for dataset in spec["datasets"]:
        item = {
            "dataset": dataset,
            "local receipt": "pending",
            "checked requests": None,
            "max probability gap": None,
            "current code": None,
            "current site": None,
        }
        path = folder / f"{dataset}.json"
        if path.is_file():
            report = json.loads(path.read_text(encoding="utf-8"))
            if report.get("dataset_id") != dataset:
                raise ValueError(
                    f"Qualification receipt identifies a different hidden-state pilot: {path}"
                )
            item.update(
                {
                    "local receipt": report["status"],
                    "checked requests": report.get("stored"),
                    "max probability gap": report.get("max_engine_difference"),
                    "current code": report.get("code_version") == current,
                    "current site": report.get("training_site") == sofia_site.PILOT_SITE,
                }
            )
        rows.append(item)
    return pd.DataFrame(rows)


def training_plan() -> pd.DataFrame:
    """Planned training pilots (task type x trained cell) with local measurements."""
    from decisionsubtext import adaptation

    folder = paths.manifests_dir(QUALIFICATION, "adaptation_pilot")
    current = adaptation.training_code_id()
    rows = []
    for task in adaptation.TASK_TYPES:
        dataset = adaptation.smallest_dataset(task)
        for cell in adaptation.CELLS:
            row = {
                "task": task,
                "dataset": dataset,
                "training configuration": cell,
                "local receipt": "pending",
                "current code": None,
                "current site": None,
                "training examples/s": None,
                "peak GPU GiB": None,
            }
            path = folder / f"{dataset}_{cell}.json"
            if path.is_file():
                report = json.loads(path.read_text(encoding="utf-8"))
                if (report["task_type"], report["dataset_id"], report["cell"]) != (
                    task,
                    dataset,
                    cell,
                ):
                    raise ValueError(f"Qualification receipt identifies a different pilot: {path}")
                row["local receipt"] = report["status"]
                row["current code"] = report.get("code_version") == current
                row["current site"] = report.get("training_site") == sofia_site.PILOT_SITE
                row["training examples/s"] = report.get("examples_per_second")
                if report.get("peak_gpu_bytes") is not None:
                    row["peak GPU GiB"] = report["peak_gpu_bytes"] / 2**30
            rows.append(row)
    return pd.DataFrame(rows)


def summary(*, training=None, hidden=None) -> tuple[str, str]:
    """Local receipt coverage only. Acceptance still requires the underlying evidence.

    Receipts made before the declared-version identity (they carry ``code_sha256``) count as
    prior passes, never as current evidence.
    """
    from decisionsubtext import adaptation

    training = training_plan() if training is None else training
    hidden = hidden_plan() if hidden is None else hidden
    stress_path = paths.manifests_dir(QUALIFICATION, "adaptation_pilot", "wine_stress.json")
    stress, earlier = "pending", 0
    if stress_path.is_file():
        report = json.loads(stress_path.read_text(encoding="utf-8"))
        spec = adaptation.wine_stress()
        if any(report.get(k) != v for k, v in spec.items() if k != "execution"):
            raise ValueError("Qualification receipt identifies a different Wine stress test")
        stress = report["status"]
        earlier = int(
            stress == "passed"
            and (
                report.get("code_version") != adaptation.training_code_id()
                or report.get("training_site") != sofia_site.PILOT_SITE
            )
        )
    for frame in (training, hidden):
        current_site = frame.get("current site", pd.Series(False, index=frame.index))
        earlier += int(
            (
                frame["local receipt"].eq("passed")
                & (frame["current code"].ne(True) | current_site.ne(True))
            ).sum()
        )
    train_status, hidden_status = training["local receipt"], hidden["local receipt"]
    passed, captured = int(train_status.eq("passed").sum()), int(hidden_status.eq("passed").sum())
    status = (
        "receipts_reported"
        if passed == len(training)
        and captured == len(hidden)
        and stress == "passed"
        and not earlier
        else "partial"
        if train_status.ne("pending").any()
        or hidden_status.ne("pending").any()
        or stress != "pending"
        else "waiting"
    )
    evidence = f"Training {passed}/{len(training)}, hidden {captured}/{len(hidden)}, Wine {stress}"
    return status, evidence + (f" · {earlier} prior passes" if earlier else "")


def pilot_evidence(manifests=None, results=None):
    """Training pilots from their receipts and the sealed pilot bundles they name.

    Returns ``(receipts, histories)``: one row per receipt (task, cell, throughput, peak GPU
    memory, longest training prompt) and one row per pilot x cross-fit part x epoch with its
    validation loss. A bundle is read only when its manifest carries the receipt's
    ``artifact_id``. Both are empty while no receipt exists on this machine.
    """
    manifests = Path(manifests or paths.manifests_dir(QUALIFICATION, "adaptation_pilot"))
    results = Path(results or paths.results_dir(QUALIFICATION, "adaptation_pilots"))
    receipts, histories = [], []
    for path in sorted(manifests.glob("*.json")) if manifests.is_dir() else []:
        body = json.loads(path.read_text(encoding="utf-8"))
        if "cell" not in body or "task_type" not in body:
            continue  # e.g. the Wine micro-batch stress receipt
        tokens = body.get("max_joint_tokens") or {}
        receipts.append(
            {
                "dataset_id": body["dataset_id"],
                "task_type": body["task_type"],
                "cell": body["cell"],
                "status": body.get("status"),
                "parts": body.get("parts"),
                "epochs_per_part": body.get("epochs_per_part"),
                "train_rows": body.get("train_rows"),
                "test_rows": body.get("test_rows"),
                "max_train_tokens": tokens.get("train"),
                "max_test_tokens": tokens.get("test"),
                "examples_per_second": body.get("examples_per_second"),
                "training_seconds": body.get("training_seconds"),
                "fit_seconds": body.get("fit_seconds"),
                "peak_gpu_gib": body["peak_gpu_bytes"] / 2**30
                if body.get("peak_gpu_bytes")
                else np.nan,
                "job_id": body.get("job_id"),
                "artifact_id": body.get("artifact_id"),
                "bundle_read": False,
            }
        )
        folder = results / body["dataset_id"] / body["cell"]
        for manifest in sorted(folder.rglob("manifest.json")) if folder.is_dir() else []:
            bundle = json.loads(manifest.read_text(encoding="utf-8"))
            if not body.get("artifact_id") or bundle.get("artifact_id") != body["artifact_id"]:
                continue
            if (
                digest({k: v for k, v in bundle.items() if k != "artifact_id"})
                != body["artifact_id"]
            ):
                raise ValueError("Pilot bundle manifest checksum differs")
            receipts[-1]["bundle_read"] = True
            for fit in bundle.get("fits", []):
                history = fit["history"]
                if not history or not all(np.isfinite(h["validation_loss"]) for h in history):
                    raise ValueError("Invalid pilot validation history")
                selected = min(history, key=lambda h: h["validation_loss"])
                if selected["validation_loss"] != fit["best_validation_loss"]:
                    raise ValueError("Pilot selection differs from the validation history")
                for epoch in history:
                    histories.append(
                        {
                            "dataset_id": body["dataset_id"],
                            "task_type": body["task_type"],
                            "cell": body["cell"],
                            "part": fit["part"],
                            "epoch": epoch["epoch"],
                            "validation_loss": epoch["validation_loss"],
                            "selected": epoch is selected,
                        }
                    )
            break
    return pd.DataFrame(receipts), pd.DataFrame(histories)


def hidden_pilot_evidence(manifests=None) -> pd.DataFrame:
    """Hidden-state pilot receipts: stored inputs and the largest engine difference per dataset."""
    folder = Path(manifests or paths.manifests_dir(QUALIFICATION, "hidden_pilot"))
    rows = []
    for path in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        body = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "dataset_id": body.get("dataset_id"),
                "status": body.get("status"),
                "stored": body.get("stored"),
                "planned": body.get("planned"),
                "max_engine_difference": body.get("max_engine_difference"),
                "probability_tolerance": body.get("probability_tolerance"),
                "peak_gpu_gib": body["peak_gpu_allocated_bytes"] / 2**30
                if body.get("peak_gpu_allocated_bytes")
                else np.nan,
                "job_id": body.get("job_id"),
            }
        )
    return pd.DataFrame(rows)
