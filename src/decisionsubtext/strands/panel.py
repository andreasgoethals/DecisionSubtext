"""Scientific completeness checks, separate from DecisionLift's ZIP integrity check."""

import re
from itertools import product

import numpy as np
import pandas as pd
from decisionlift.core.registry import semantics_catalog
from decisionlift.evaluations.common import gains as group_b
from decisionlift.evaluations.common.endpoints import HEADLINES

from decisionsubtext import benchmark
from decisionsubtext.strands import export, views
from decisionsubtext.strands.settings import load_config, versions


def validate_origin(study, receipt):
    run = receipt.get("run") or {}
    if (
        receipt.get("study") != study
        or receipt.get("headlines") != HEADLINES
        or receipt.get("decision_model_versions") != [benchmark.strands_identity()]
        or run.get("versions") != versions(*export.STUDIES[study]["versions"])
        or run.get("dirty") is not False
        or not re.fullmatch("[a-f0-9]{40}", str(run.get("commit")))
    ):
        raise ValueError("Missing or incompatible study, Strands or clean exporter identity")


def _match(actual, expected, keys, values, label):
    def canonical(frame):
        return frame[keys + values].set_index(keys, verify_integrity=True).sort_index()

    try:
        pd.testing.assert_frame_equal(
            canonical(actual),
            canonical(expected),
            check_dtype=False,
            check_categorical=False,
            check_exact=False,
            rtol=1e-12,
            atol=1e-14,
        )
    except (AssertionError, KeyError, ValueError) as error:
        raise ValueError(f"{label} disagree with the headline folds") from error


def _fits(fits, datasets):
    from decisionsubtext.strands.adaptation import training_plan

    keys = ["dataset_id", "fold", "part", "cell"]
    expected = pd.MultiIndex.from_frame(pd.DataFrame(training_plan())[keys])
    actual = pd.MultiIndex.from_frame(fits[keys])
    if not actual.is_unique or not actual.sort_values().equals(expected.sort_values()):
        raise ValueError("Missing, duplicate or unplanned training fit")
    counts = ["epochs", "selected_epoch", "repeated_cutoffs"]
    for side in ("held", "test", "validation"):
        counts.extend([f"{side}_seen", f"{side}_scored"])
        if (fits[f"{side}_seen"] > fits[f"{side}_scored"]).any():
            raise ValueError("Invalid input overlap")
    numeric = fits[
        counts + ["best_validation_loss", "initial_validation_loss", "gpu_hours", "peak_gpu_gb"]
    ]
    if (
        not np.isfinite(numeric.to_numpy(float)).all()
        or numeric.lt(0).any(axis=None)
        or (fits[counts] % 1 != 0).any(axis=None)
        or not fits.epochs.between(
            1, load_config("experiment2")["early_stopping"]["max_epochs"]
        ).all()
        or not fits.selected_epoch.between(1, fits.epochs).all()
        or (fits.validation_scored == 0).any()
    ):
        raise ValueError("Invalid training diagnostics")
    for field, frame, by in (
        ("source_checkpoint", fits, ["cell"]),
        ("input_set_id", fits, ["dataset_id"]),
        ("hidden_artifact", fits[fits.cell.eq("head_only")], ["dataset_id"]),
        ("bundle_id", fits, ["dataset_id", "fold", "cell"]),
    ):
        if (
            not frame[field].astype(str).str.fullmatch("[0-9a-f]{64}").all()
            or frame.groupby(by, observed=True)[field].nunique().ne(1).any()
        ):
            raise ValueError(f"Missing or mixed {field}")
    if fits.source_checkpoint.nunique() != 1 or fits.bundle_id.nunique() != len(
        datasets
    ) * benchmark.FOLDS * len(export.CELLS):
        raise ValueError("Mixed source checkpoints or reused bundle")


def validate(study, frames):
    """Require the planned core and complete denominators for any reported context arm."""
    entries = benchmark.selected_datasets()
    datasets = {entry["id"] for entry in entries}
    catalog = semantics_catalog()["datasets"]
    tasks = {d: catalog[d]["task_type"] for d in datasets}
    head = export.headline(frames["folds"])
    group_b.validate_fold_identities(head)
    expected = {
        export.representation(arm): study
        for arm in export.arms(entries[:1], ["plan"])
        if arm["phase"] == study
    }
    expected.update({"baseline": "B1", views.ZERO_SHOT: "B1"})
    column = "decision/per_column/strands"
    labels = set(head.representation)
    if study == "experiment1" or column in labels:
        expected[column] = "B1"
    if study == "experiment2":
        expected.update({r: "B3" for r in (*views.TAR, *views.PROBES) if r in labels})
    keys = ["dataset_id", "task_type", "model_id", "representation"]
    folds = ["dataset_id", "model_id", "representation", "outer_fold"]
    planned = pd.MultiIndex.from_tuples(
        product(datasets, benchmark.MAIN_MODELS, expected, range(benchmark.FOLDS))
    )
    actual = pd.MultiIndex.from_frame(head[folds])
    if (
        not actual.is_unique
        or len(actual) != len(planned)
        or not actual.isin(planned).all()
        or not head.task_type.eq(head.dataset_id.map(tasks)).fillna(False).all()
        or not head.phase.eq(head.representation.map(expected)).fillna(False).all()
        or not np.isfinite(head.value.to_numpy(float)).all()
        or not head.recipe_id.fillna("").astype(str).str.strip().ne("").all()
        or head.groupby(keys).recipe_id.nunique().ne(1).any()
    ):
        raise ValueError("Incomplete or inconsistent planned headline panel")
    if study == "experiment1":
        hidden = head[head.phase.eq(study)]
        components = hidden.hidden_view.map({"per_column": 32, "joint": 64})
        if (
            not (hidden.pca_scope.eq("per_column") & hidden.pca_components.eq(components))
            .fillna(False)
            .all()
        ):
            raise ValueError("Incorrect PCA scope or dimension")
        evidence = frames["extraction"]
        contract = views.head_reproduction_contract(evidence)
        if (
            len(contract) != len(datasets)
            or set(contract.dataset_id) != datasets
            or not contract.passed.all()
            or evidence.artifact_id.nunique() != len(datasets)
        ):
            raise ValueError("Incomplete hidden-state reproduction evidence")
    else:
        _fits(frames["fits"], datasets)
    gains = group_b.dataset_gains(group_b.fold_gains(head))
    specs = (
        export.experiment1_contrasts() if study == "experiment1" else export.experiment2_contrasts()
    )
    contrasts = export.contrast_gains(head, specs)
    _match(
        frames["dataset_gains"],
        gains,
        keys,
        [
            "raw_gain",
            "headroom_share",
            "baseline",
            "augmented",
            "folds",
            "split_id",
            "checkpoint_id",
        ],
        "Dataset gains",
    )
    _match(
        frames["contrasts"],
        contrasts,
        keys,
        ["raw_gain", "headroom_share", "a", "b", "folds", "contrast_a", "contrast_b"],
        "Contrasts",
    )
    _match(
        frames["coverage"],
        export.coverage(head, study),
        ["phase", "model_id"],
        ["planned_arms", "complete_arms"],
        "Coverage",
    )
