"""experiment1 and experiment2 (owner-approved 20 November 2026; Strands only): arms, features,
comparisons and the one compact export per experiment.

* experiment1, inside the decision model: 3 positions x 2 layers x {per text column, joint} =
  12 hidden-state arms (PCA 32 per column / 64 joint on outer-training rows), plus the
  ``<answer>``-last vector together with Strands' own probabilities, per column and joint
  (2 arms). Label-free.
* experiment2, learning from labels: head-only, LoRA-only and LoRA + head cross-fitted
  probabilities for the joint question (3 arms); zero-shot is DecisionLift's B1 Strands joint arm.

The design preserves the original seven Group B predictors, datasets and folds. Comparisons are
fold-paired differences of the fixed headline metric, per dataset (five-fold mean) and then
equal-dataset means with dataset-bootstrap intervals and win/tie/loss counts
(DecisionLift ``decisionlift.evaluations.common.gains``). No frozen encoder enters experiment1;
experiment2 adds TAR and the B3 label-trained classifier as context only.


Production is blocked until a compatible runner and fold store are accepted. Once available, ``python -m decisionsubtext.strands.export --study experiment1|experiment2`` (CPU)
writes ONE checksummed ZIP per experiment under
``<output root>/<experiment>/results/``; each notebook reads nothing else. The export identity
is the analysed configurations plus the declared versions (``decisionsubtext.config``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from decisionlift.core.utils.serialization import digest, file_sha256
from decisionlift.evaluations.common import gains as group_b
from decisionlift.evaluations.common import study_export

from decisionsubtext import benchmark, paths
from decisionsubtext.strands.settings import load_config, run_identity, versions

SCHEMA = "decisionsubtext.strands.export.v2"
PROVIDER = "strands"
VIEWS = ("per_column", "joint")
CELLS = ("head_only", "lora_only", "lora_head")

#: Feature sets of the two experiments.
HIDDEN = "non_text_plus_hidden"
PER_COLUMN_PLUS_HIDDEN = "non_text_plus_per_column_plus_hidden"
JOINT_PLUS_HIDDEN = "non_text_plus_joint_plus_hidden"
ADAPTED = "non_text_plus_adapted_joint"
HIDDEN_FEATURE_SETS = (HIDDEN, PER_COLUMN_PLUS_HIDDEN, JOINT_PLUS_HIDDEN)
FEATURE_SETS = (*HIDDEN_FEATURE_SETS, ADAPTED)
PLUS_HIDDEN = {"per_column": PER_COLUMN_PLUS_HIDDEN, "joint": JOINT_PLUS_HIDDEN}
#: Arm identity columns beyond DecisionLift's recipe columns.
RECIPE_COLUMNS = (
    "phase",
    "dataset_id",
    "task_type",
    "model_id",
    "feature_set",
    "provider",
    "view",
    "encoder",
    "probe_view",
    "pca_scope",
    "pca_components",
    "recipe_id",
)
ARM_COLUMNS = ("hidden_view", "hidden_position", "hidden_layer", "adaptation_cell")

STUDIES = {
    "experiment1": {
        "file": "experiment1_export.zip",
        "phases": ("B1", "experiment1"),
        "configs": ("B1", "B1/protocol"),
        "versions": ("experiment1",),
    },
    "experiment2": {
        "file": "experiment2_export.zip",
        "phases": ("B1", "B3", "experiment2"),
        "configs": ("B1", "B1/protocol", "B3"),
        "versions": ("experiment1", "experiment2"),
    },
}
TABLES = {
    "experiment1": (
        "coverage",
        "folds",
        "dataset_gains",
        "summary",
        "contrasts",
        "contrast_summary",
        "extraction",
    ),
    "experiment2": (
        "coverage",
        "folds",
        "dataset_gains",
        "summary",
        "contrasts",
        "contrast_summary",
        "fits",
    ),
}
METRICS = ("roc_auc", "roc_auc_ovr_macro", "r2", "log_loss", "rmse")
ENCODERS = ("e5_small_v2", "e5_large_v2", "qwen3_embedding_0_6b")


# ------------------------------------------------------------------------------ arms


def selected_datasets() -> list[dict]:
    """DecisionLift's selected benchmark datasets (catalog entries)."""

    return benchmark.selected_datasets()


def arms(selected, models) -> list[dict]:
    """experiment1 hidden (12), hidden + probabilities (2) and experiment2 (3) arms per dataset and predictor."""
    experiment1 = load_config("experiment1")["arms"]
    rows = []
    for entry in selected:
        for model in models:
            for view in VIEWS:
                spec = experiment1["views"][view]
                for position in experiment1["positions"]:
                    for layer in experiment1["layers"]:
                        rows.append(
                            dict(
                                dataset_id=entry["id"],
                                model=model,
                                feature_set=HIDDEN,
                                provider=None,
                                phase="experiment1",
                                hidden_view=view,
                                hidden_position=position,
                                hidden_layer=layer,
                                **spec,
                            )
                        )
            both = experiment1["with_probabilities"]
            for view in both["views"]:
                rows.append(
                    dict(
                        dataset_id=entry["id"],
                        model=model,
                        feature_set=PLUS_HIDDEN[view],
                        provider=PROVIDER,
                        phase="experiment1",
                        hidden_view=view,
                        hidden_position=both["position"],
                        hidden_layer=both["layer"],
                        **experiment1["views"][view],
                    )
                )
            for cell in CELLS:
                rows.append(
                    dict(
                        dataset_id=entry["id"],
                        model=model,
                        feature_set=ADAPTED,
                        provider=None,
                        phase="experiment2",
                        adaptation_cell=cell,
                    )
                )
    return rows


def hidden_label(view, position, layer) -> str:
    return f"hidden/{view}/{position}/L{int(layer)}"


def representation(row) -> str:
    """Arm label: the two experiments' own feature sets, else DecisionLift's label."""
    fs = row["feature_set"]
    if fs == HIDDEN:
        return hidden_label(
            row.get("hidden_view"), row.get("hidden_position"), row.get("hidden_layer")
        )
    if fs in (PER_COLUMN_PLUS_HIDDEN, JOINT_PLUS_HIDDEN):
        return (
            f"hidden+decision/{row.get('hidden_view')}/{row.get('hidden_position')}/"
            f"L{int(row.get('hidden_layer'))}/{row.get('provider')}"
        )
    if fs == ADAPTED:
        return f"adapted/joint/{row.get('adaptation_cell')}"
    return group_b.representation(row)


def headline(folds: pd.DataFrame) -> pd.DataFrame:
    """DecisionLift's headline-metric fold rows, labelled with this module's `representation`."""
    if folds.empty:
        return group_b.headline(folds)
    original = folds.feature_set.astype(object)
    own = original.isin(FEATURE_SETS)
    # DecisionLift selects the headline metric and plain dtypes; its labeler sees a placeholder
    # for the experiments' own arms, which are relabelled here.
    head = group_b.headline(
        folds.assign(feature_set=original.where(~own, "non_text"), _feature_set=original)
    )
    head["feature_set"] = head.pop("_feature_set")
    mine = head.feature_set.isin(FEATURE_SETS)
    head.loc[mine, "representation"] = [representation(r) for r in head[mine].to_dict("records")]
    return head


# ------------------------------------------------------------------ features (benchmark runner)


def add_hidden(features: pd.DataFrame, vectors: pd.DataFrame) -> pd.DataFrame:
    """Join hidden-state vectors by row ID; the shared text-presence flags stay unchanged."""
    if not features.index.equals(vectors.index) or set(features) & set(vectors):
        raise ValueError("Hidden-state rows or names do not align with the feature matrix")
    result = features.join(vectors, validate="one_to_one")
    result.attrs = dict(features.attrs)
    result.attrs["feature_artifact_ids"] = list(
        dict.fromkeys(
            features.attrs.get("feature_artifact_ids", []) + vectors.attrs["feature_artifact_ids"]
        )
    )
    result.attrs["embedding_groups"] = vectors.attrs["embedding_groups"]
    return result


def hidden_control(estimator, groups, arm, seed):
    """Per-group PCA fitted only on the rows passed to ``fit`` (outer training)."""
    from decisionlift.features.pca.embedding_control import EmbeddingControl

    return EmbeddingControl(
        estimator,
        groups,
        components=arm["pca_components"],
        seed=seed,
        scope="per_column",
        encoded_missing=True,
    )


def decision_model_for_fit(sources):
    """Check the producer recorded by the hidden store or by every fold's adaptation bundle."""
    from decisionsubtext.benchmark import strands_identity

    registered = strands_identity()
    if not sources or any(source != registered for source in sources):
        raise ValueError("DecisionSubtext features lack the registered Strands model and revision")
    return registered


def expected_artifacts(arm, dataset, specification=None) -> list[str]:
    """Producer artifact IDs: the verified hidden-state store or the five fold bundles."""
    if arm["feature_set"] == ADAPTED:
        from decisionsubtext.strands.adaptation import read_bundle

        return [
            read_bundle(dataset, specification, i, arm["adaptation_cell"])["artifact_id"]
            for i in range(5)
        ]
    from decisionsubtext.strands.hidden_states import active_artifact_id

    return [active_artifact_id(dataset.metadata.dataset_id)]


# ------------------------------------------------------------------------- comparisons


def experiment1_contrasts() -> list[dict]:
    """(name, A, B): positive values favour A. Exactly the approved experiment1 comparisons."""
    experiment1 = load_config("experiment1")["arms"]
    out = []
    for view in VIEWS:
        answer = hidden_label(view, "answer", 24)
        probabilities = f"decision/{view}/{PROVIDER}"
        out.append(
            dict(
                comparison="answer_last_vs_strands_probabilities",
                view=view,
                a=answer,
                b=probabilities,
            )
        )
        out.append(
            dict(
                comparison="answer_last_plus_probabilities_vs_probabilities",
                view=view,
                a=f"hidden+decision/{view}/answer/L24/{PROVIDER}",
                b=probabilities,
            )
        )
        for layer in experiment1["layers"]:
            path = experiment1["positions"]
            for earlier, later in zip(path, path[1:]):
                out.append(
                    dict(
                        comparison=f"{later}_vs_{earlier}",
                        view=view,
                        layer=layer,
                        a=hidden_label(view, later, layer),
                        b=hidden_label(view, earlier, layer),
                    )
                )
        for position in experiment1["positions"]:
            out.append(
                dict(
                    comparison="last_vs_middle_layer",
                    view=view,
                    position=position,
                    a=hidden_label(view, position, 24),
                    b=hidden_label(view, position, 12),
                )
            )
    return out


def experiment2_contrasts() -> list[dict]:
    zero = f"decision/joint/{PROVIDER}"
    cells = {cell: f"adapted/joint/{cell}" for cell in CELLS}
    out = [
        dict(comparison="lora_vs_zero_shot", a=cells["lora_only"], b=zero),
        dict(comparison="head_only_vs_zero_shot", a=cells["head_only"], b=zero),
        dict(comparison="lora_vs_head_only", a=cells["lora_only"], b=cells["head_only"]),
        dict(comparison="lora_head_vs_lora_only", a=cells["lora_head"], b=cells["lora_only"]),
        dict(comparison="lora_head_vs_zero_shot", a=cells["lora_head"], b=zero),
        dict(comparison="lora_head_vs_head_only", a=cells["lora_head"], b=cells["head_only"]),
    ]
    context = [f"tar/e5_small_v2_tar/{scope}" for scope in ("per_column32", "joint64")]
    context += [f"probe/{encoder}/joint" for encoder in ENCODERS]
    for name, label in {"zero_shot": zero, **cells}.items():
        for other in context:
            out.append(
                dict(comparison=f"{name}_vs_{other.split('/')[0]}", context=other, a=label, b=other)
            )
    return out


def contrast_gains(head: pd.DataFrame, contrasts) -> pd.DataFrame:
    """Per dataset x predictor x comparison: fold-paired five-fold mean of A - B (headline
    metric) and its share of B's headroom. Datasets lacking either arm are left out."""
    rows = []
    keys = group_b.PAIR_KEYS
    group_b.validate_fold_identities(head)
    arms_by_label = {
        label: arm[keys + ["value"]] for label, arm in head.groupby("representation", observed=True)
    }
    for spec in contrasts:
        a = arms_by_label.get(spec["a"])
        b = arms_by_label.get(spec["b"])
        if a is None or b is None:
            continue
        if a.duplicated(keys).any() or b.duplicated(keys).any():
            raise ValueError(f"Several fold records of one arm for contrast {spec}")
        paired = a.merge(b, on=keys, suffixes=("_a", "_b"))
        paired["difference"] = paired.value_a - paired.value_b
        paired["finite"] = np.isfinite(paired.difference.to_numpy(float))
        identity = paired.groupby(["dataset_id", "model_id"])[
            ["split_id", "checkpoint_id"]
        ].nunique()
        if identity.gt(1).any(axis=None):
            raise ValueError(f"Contrast {spec} pairs folds of several splits or checkpoints")
        grouped = paired.groupby(["dataset_id", "task_type", "model_id"], as_index=False).agg(
            a=("value_a", "mean"),
            b=("value_b", "mean"),
            raw_gain=("difference", "mean"),
            folds=("outer_fold", "nunique"),
            finite=("finite", "sum"),
        )
        # Five finite paired differences, or the dataset is left out (undefined fold).
        grouped = grouped[grouped.folds.eq(5) & grouped.finite.eq(5)].drop(columns="finite")
        name = "/".join(
            str(spec[k])
            for k in ("comparison", "view", "layer", "position", "context")
            if spec.get(k) is not None
        )
        grouped["representation"] = name
        grouped["headroom_share"] = grouped.raw_gain / (1 - grouped.b).where(grouped.b < 1)
        for k in ("comparison", "view", "layer", "position", "context", "a", "b"):
            grouped[f"contrast_{k}"] = spec.get(k)
        rows.append(grouped)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# ------------------------------------------------------------------------- export


def export_path(study) -> Path:
    return paths.results_dir(study, STUDIES[study]["file"])


def analysis_configs(study) -> dict:
    """The analysed configurations without execution switches: DecisionLift's and our own."""
    from decisionlift.evaluations.common.acceptance import EXECUTION_FIELDS

    configs = {"B1": benchmark.protocol(), "decisionlift": benchmark.dependency_revision()}
    for name in STUDIES[study]["versions"]:
        configs[name] = {k: v for k, v in load_config(name).items() if k not in EXECUTION_FIELDS}
    return configs


def analysis_identity(study) -> str:
    from decisionsubtext.benchmark import strands_identity

    return digest(
        {
            "schema": SCHEMA,
            "study": study,
            "configs": analysis_configs(study),
            "decision_model_versions": [strands_identity()],
            "analysis": versions(*STUDIES[study]["versions"]),
        }
    )


def _keep(head: pd.DataFrame, study: str) -> pd.DataFrame:
    families = {
        "experiment1": ("baseline", "hidden", "hidden+decision"),
        "experiment2": ("baseline", "adapted", "tar", "probe"),
    }[study]
    labels = head.representation
    keep = (
        labels.str.split("/").str[0].isin(families)
        | labels.eq(f"decision/per_column/{PROVIDER}")
        | labels.eq(f"decision/joint/{PROVIDER}")
    )
    if study == "experiment2":
        keep &= ~labels.str.startswith("probe/") | labels.str.endswith("/joint")
    return head[keep]


def coverage(folds: pd.DataFrame, study: str) -> pd.DataFrame:
    """Planned versus complete (five-fold) arms of one experiment per predictor."""
    from decisionsubtext.benchmark import MAIN_MODELS

    planned = pd.DataFrame(
        [a for a in arms(selected_datasets(), MAIN_MODELS) if a["phase"] == study]
    )
    planned = (
        planned.groupby(["phase", "model"])
        .size()
        .rename("planned_arms")
        .reset_index()
        .rename(columns={"model": "model_id"})
    )
    folds = headline(folds[folds.phase.astype(object).eq(study)]) if not folds.empty else folds
    if folds.empty:
        return planned.assign(complete_arms=0)
    keys = ["phase", "model_id", "dataset_id", "representation", "recipe_id"]
    counts = (
        folds.assign(finite=np.isfinite(folds.value.to_numpy(float)))
        .groupby(keys, observed=True)
        .agg(
            rows=("outer_fold", "size"),
            distinct=("outer_fold", "nunique"),
            finite=("finite", "sum"),
        )
    )
    done = (
        counts[counts.eq(benchmark.FOLDS).all(axis=1)]
        .reset_index()
        .groupby(["phase", "model_id"])
        .size()
        .rename("complete_arms")
        .reset_index()
    )
    return planned.merge(done, on=["phase", "model_id"], how="left").fillna({"complete_arms": 0})


def extraction_table() -> pd.DataFrame:
    """experiment1 store manifests on PROJECT: coverage, reproduction contract and size per dataset."""
    from decisionsubtext.strands import hidden_states

    rows = []
    for entry in selected_datasets():
        try:
            body = hidden_states.read_manifest(entry["id"])
        except (FileNotFoundError, ValueError) as error:
            rows.append({"dataset_id": entry["id"], "status": type(error).__name__})
            continue
        folder = hidden_states.store_dir(entry["id"])
        rows.append(
            {
                "dataset_id": entry["id"],
                "status": "complete",
                "artifact_id": body["artifact_id"],
                "unique_inputs": body["unique_inputs"],
                "joint_inputs": body["joint_inputs"],
                "max_probability_deviation": body["max_probability_deviation"],
                "engine_check_max_difference": body["engine_check"].get("max_abs_difference"),
                "store_gb": (folder / hidden_states.STORE).stat().st_size / 1e9,
            }
        )
    return pd.DataFrame(rows)


def fits_table() -> pd.DataFrame:
    """experiment2 fold bundles on PROJECT: epochs, validation loss, seconds and GPU memory per fit."""
    from decisionsubtext.strands import adaptation

    rows = []
    for entry in selected_datasets():
        partition = None
        for fold in range(5):
            for cell in adaptation.CELLS:
                target = adaptation.bundle_dir(entry["id"], fold, cell) / "manifest.json"
                if not target.is_file():
                    continue
                if partition is None:
                    partition = adaptation._dataset_split(entry["id"])
                body = adaptation.read_bundle(*partition, fold, cell)
                for fit in body["fits"]:
                    rows.append(
                        {
                            "dataset_id": entry["id"],
                            "fold": fold,
                            "cell": cell,
                            "part": fit["part"],
                            "epochs": len(fit["history"]),
                            "selected_epoch": 1
                            + int(np.argmin([h["validation_loss"] for h in fit["history"]])),
                            "initial_validation_loss": fit["initial_validation_loss"],
                            "repeated_cutoffs": len(fit["bin_edges"] or [])
                            - len(set(fit["bin_edges"] or [])),
                            "input_set_id": body["recipe"]["sources"]["input_set_id"],
                            "source_checkpoint": body["recipe"]["sources"]["checkpoint"],
                            "hidden_artifact": body["recipe"]["sources"].get("hidden_artifact"),
                            "bundle_id": body["artifact_id"],
                            **fit["input_overlap"],
                            "best_validation_loss": fit["best_validation_loss"],
                            "gpu_hours": fit["seconds"] / 3600,
                            "peak_gpu_gb": fit["peak_gpu_bytes"] / 1e9,
                        }
                    )
    return pd.DataFrame(rows)


def build_tables(study, folds) -> dict[str, pd.DataFrame]:
    head = _keep(headline(folds), study)
    # The framework computes gains by inner join. Reject incomplete batches before
    # a missing fold can disappear from that join or count towards completed coverage.
    group_b.validate_fold_identities(head)
    keys = ["dataset_id", "task_type", "model_id", "representation"]
    if (
        head.duplicated([*keys, "outer_fold"]).any()
        or not head.groupby(keys, dropna=False).size().eq(benchmark.FOLDS).all()
        or not np.isfinite(head.value.to_numpy(float)).all()
    ):
        raise ValueError("A published arm needs five distinct finite headline folds")
    paired = group_b.fold_gains(head)
    if len(paired) != int(head.representation.ne("baseline").sum()):
        raise ValueError("Missing paired baseline")
    gains = group_b.dataset_gains(paired)
    contrasts = contrast_gains(
        head, experiment1_contrasts() if study == "experiment1" else experiment2_contrasts()
    )
    tables = {
        "coverage": coverage(folds, study),
        "folds": folds,
        "dataset_gains": gains,
        "summary": group_b.summarize(gains) if not gains.empty else pd.DataFrame(),
        "contrasts": contrasts,
        "contrast_summary": group_b.summarize(contrasts) if not contrasts.empty else pd.DataFrame(),
    }
    tables["extraction" if study == "experiment1" else "fits"] = (
        extraction_table() if study == "experiment1" else fits_table()
    )
    return tables


def read(study, target=None):
    """Verified tables and receipt, or an explicit waiting state (absent/superseded ZIP)."""
    target = Path(target or export_path(study))
    if not target.exists():
        return {}, {"status": study_export.AWAITING, "path": str(target)}
    return study_export.read_export(
        target,
        schema=SCHEMA,
        tables=TABLES[study],
        identity=analysis_identity(study),
    )


def read_report(study, target=None):
    """Keep the low-level ZIP reader available for audits, but never plot a partial panel."""
    from decisionsubtext.strands.panel import validate, validate_origin

    frames, receipt = read(study, target)
    if receipt.get("status") == "verified_export":
        validate_origin(study, receipt)
        validate(study, frames)
        receipt = {**receipt, "panel": "complete"}
    return frames, receipt


def collect_folds(study) -> pd.DataFrame:
    """Complete five-fold records of the study's arms and of the DecisionLift arms it compares.

    The public DecisionLift distribution lacks the study runner and fold registry
    for these arms. A partial comparison cannot qualify as an export.
    """
    raise RuntimeError(
        f"{study}: DecisionLift no longer provides the predictor runner and fold store for the "
        "hidden-state/adapted arms. Connect the approved scoring interface before export."
    )


def build(study):
    from decisionlift.evaluations.common.endpoints import HEADLINES

    from decisionsubtext import sofia_site
    from decisionsubtext.benchmark import strands_identity

    if sofia_site.is_sofia():
        sofia_site.require_worker(sofia_site.CPU)
        raise RuntimeError(
            "Sofia export requires verified local inputs and paired DecisionLift scores"
        )
    folds = collect_folds(study)
    study_export.require_export_allocation(f"DecisionSubtext {study}")
    if folds.empty or not folds.phase.eq(study).any():
        raise ValueError(f"No complete five-fold arm exists for {study}")
    if export_path(study).exists():
        raise FileExistsError("Preserve the previous export before publishing a new version")
    tables = build_tables(study, folds)
    from decisionsubtext.strands.panel import validate, validate_origin

    run = run_identity(*STUDIES[study]["versions"])
    extra = {
        "study": study,
        "headlines": HEADLINES,
        "decision_model_versions": [strands_identity()],
    }
    validate_origin(study, {"run": run, **extra})
    validate(study, tables)
    target = study_export.write_export(
        export_path(study),
        {name: tables[name] for name in TABLES[study]},
        schema=SCHEMA,
        identity=analysis_identity(study),
        origin=study_export.job_origin(),
        extra=extra,
        run=run,
    )
    print(f"{target}  SHA256 {file_sha256(target)}", flush=True)


def design_counts() -> dict:
    """Arm, configuration and training-fit counts from the plan (no results)."""
    from decisionsubtext.benchmark import MAIN_MODELS
    from decisionsubtext.strands.adaptation import training_plan

    frame = pd.DataFrame(arms(selected_datasets(), MAIN_MODELS))
    fits = pd.DataFrame(training_plan())
    return {
        "experiment1_hidden_arms": 12,
        "experiment1_hidden_plus_probability_arms": 2,
        "experiment2_arms": 3,
        "configurations": {
            f"{phase}/{name}": int(n)
            for (phase, name), n in frame.groupby(["phase", "feature_set"]).size().items()
        },
        "experiment2_trained_fits": len(fits),
        "experiment2_lora_fits": int(fits.cell.ne("head_only").sum()),
        "experiment2_fold_bundles": len(fits[["dataset_id", "fold", "cell"]].drop_duplicates()),
        "experiment2_gpu_tasks_if_three_parts_run_in_parallel": len(fits),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, choices=tuple(STUDIES))
    build(parser.parse_args().study)


if __name__ == "__main__":
    main()
