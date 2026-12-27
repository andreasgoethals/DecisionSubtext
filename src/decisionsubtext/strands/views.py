"""Report views: pure functions over the verified experiment1/experiment2 export tables.

Kept apart from `decisionsubtext.strands.export` so the export code, and with it the export's
analysis identity, is unchanged. Nothing here reads a store, fits a model or alters a
computation of the export; it regroups the exported per-dataset gains for the notebooks:

* raw gains are summarised WITHIN a task family (classification ΔAUC, regression ΔR²), never
  averaged across families (DecisionLift `gains.summarize_by_family`);
* the "mean over predictors" row averages, per dataset and arm, the seven predictors' five-fold
  gains (only where every predictor of that arm is present), so its interval still resamples
  datasets;
* the experiment1 head-reproduction contract and the experiment2 fit diagnostics are exposed as tables.

References (Strands' own probabilities = B1 Strands arm, TAR, the B3 label-trained classifier)
are read from the DecisionSubtext exports themselves, which carry those B arms on identical folds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from decisionlift.evaluations.common import gains as group_b

PREDICTOR_MEAN = "predictor_mean"
ZERO_SHOT = "decision/joint/strands"
CELLS = {
    "zero_shot": ZERO_SHOT,
    "head_only": "adapted/joint/head_only",
    "lora_only": "adapted/joint/lora_only",
    "lora_head": "adapted/joint/lora_head",
}
TAR = ("tar/e5_small_v2_tar/per_column32", "tar/e5_small_v2_tar/joint64")
PROBES = ("probe/e5_small_v2/joint", "probe/e5_large_v2/joint", "probe/qwen3_embedding_0_6b/joint")
#: The Strands ladder of the synthesis notebook: label-free first, then trained, then label-trained references.
LADDER = (
    ZERO_SHOT,
    "hidden/joint/answer/L24",
    CELLS["head_only"],
    CELLS["lora_only"],
    CELLS["lora_head"],
    *TAR,
    PROBES[0],
)
#: experiment2 cells as (LoRA trained, head trained).
FACTORIAL = {
    "zero_shot": (False, False),
    "head_only": (False, True),
    "lora_only": (True, False),
    "lora_head": (True, True),
}


def predictor_average(gains: pd.DataFrame, *, predictors=None) -> pd.DataFrame:
    """Per dataset x arm: the mean over predictors of the five-fold raw gain and headroom share.

    Only dataset x arm cells holding every configured predictor enter, so a missing
    predictor never changes the average silently; the result has ``model_id = PREDICTOR_MEAN``.
    """
    if gains is None or gains.empty:
        return pd.DataFrame()
    keys = ["dataset_id", "task_type", "representation"]
    from decisionsubtext.benchmark import MAIN_MODELS

    expected = set(MAIN_MODELS if predictors is None else predictors)
    gains = gains[gains.model_id.isin(expected)]
    if gains.duplicated([*keys, "model_id"]).any():
        raise ValueError("Several gains for one predictor in one cell")
    if not np.isfinite(gains.raw_gain.to_numpy(float)).all():
        raise ValueError("Predictor mean requires finite raw gains")
    if np.isinf(gains.headroom_share.to_numpy(float)).any():
        raise ValueError("Infinite headroom share")
    out = gains.groupby(keys, as_index=False).agg(
        raw_gain=("raw_gain", "mean"),
        headroom_share=("headroom_share", "mean"),
        predictors=("model_id", "nunique"),
        defined_shares=("headroom_share", "count"),
    )
    out = out[out.predictors.eq(len(expected))].copy()
    out.loc[out.defined_shares.ne(len(expected)), "headroom_share"] = np.nan
    out = out.drop(columns="defined_shares")
    out["model_id"] = PREDICTOR_MEAN
    return out.reset_index(drop=True)


def with_average(gains: pd.DataFrame) -> pd.DataFrame:
    """Per-predictor gains plus the predictor-average rows."""
    if gains is None or gains.empty:
        return pd.DataFrame()
    return pd.concat([gains, predictor_average(gains)], ignore_index=True)


def overview(gains: pd.DataFrame) -> pd.DataFrame:
    """Equal-dataset summaries within each task family, per predictor and for the predictor mean.

    Works for the export's ``dataset_gains`` (arm minus no text) and ``contrasts`` (A minus B).
    """
    data = with_average(gains)
    return group_b.summarize_by_family(data) if not data.empty else pd.DataFrame()


def predictor_range(summary: pd.DataFrame, column: str = "mean_raw_gain") -> pd.DataFrame:
    """Per arm and task family: smallest and largest per-predictor equal-dataset value."""
    if summary is None or summary.empty:
        return pd.DataFrame()
    data = summary[summary.model_id.ne(PREDICTOR_MEAN)]
    return data.groupby(["representation", "task_family"], as_index=False).agg(
        low=(column, "min"), high=(column, "max"), predictors=("model_id", "nunique")
    )


def combined_gains(experiment1: dict, experiment2: dict) -> pd.DataFrame:
    """Union shared gains by dataset and predictor, requiring identical overlapping measurements."""
    if experiment1 and experiment2 and "folds" in experiment1 and "folds" in experiment2:
        merged_heads(experiment1["folds"], experiment2["folds"])
        if "extraction" in experiment1 and "hidden_artifact" in experiment2.get("fits", {}):
            refs = experiment1["extraction"].set_index("dataset_id").artifact_id
            head = experiment2["fits"].query("cell == 'head_only'")
            if not head.hidden_artifact.eq(head.dataset_id.map(refs)).all():
                raise ValueError("Head-only fits used a different experiment1 store")
    parts = [
        frames["dataset_gains"]
        for frames in (experiment1, experiment2)
        if frames and not frames["dataset_gains"].empty
    ]
    if not parts:
        return pd.DataFrame()
    combined = pd.concat(parts, ignore_index=True).drop_duplicates()
    keys = ["dataset_id", "task_type", "model_id", "representation"]
    if combined.duplicated(keys).any():
        raise ValueError("Overlapping experiment1/experiment2 exports disagree on a matched gain")
    return combined.reset_index(drop=True)


def recipe_interaction(gains):
    """Matched difference of differences in raw units. No common headroom denominator."""
    data = gains[gains.representation.isin(CELLS.values())]
    keys = ["dataset_id", "task_type", "model_id"]
    source = ["split_id", "checkpoint_id", "baseline"]
    if "pairing_identity" in data:
        source.append("pairing_identity")
    if (
        data.empty
        or data[source].isna().any(axis=None)
        or data.groupby(keys)[source].nunique().ne(1).any(axis=None)
        or not data.folds.eq(5).all()
    ):
        raise ValueError("Interaction requires matched sources and five folds")
    wide = data.pivot(index=keys, columns="representation", values="raw_gain").reindex(
        columns=list(CELLS.values())
    )
    if not np.isfinite(wide.to_numpy(float)).all():
        raise ValueError("Interaction requires all four finite cells")
    zero, head, lora, both = (wide[rep] for rep in CELLS.values())
    return (
        ((both - lora) - (head - zero))
        .rename("raw_gain")
        .reset_index()
        .assign(representation="recipe_interaction", headroom_share=np.nan)
    )


def sensitivity(study, frames):
    """Exploratory paired results and range of equal-dataset means after one deletion."""
    from decisionsubtext.benchmark import MAIN_MODELS

    focal = (
        "answer_last_plus_probabilities_vs_probabilities/joint"
        if study == "experiment1"
        else "lora_head_vs_zero_shot"
    )
    contrasts = frames["contrasts"]
    rows = [contrasts[contrasts.representation.eq(focal)]]
    if study == "experiment2":
        rows.append(recipe_interaction(frames["dataset_gains"]))
    data = pd.concat(rows, ignore_index=True)
    mean = predictor_average(data)
    if mean.empty or len(mean) * len(MAIN_MODELS) != len(data):
        raise ValueError("Incomplete predictor coverage in focal comparisons")
    mean["task_family"] = mean.task_type.map(group_b.task_family)
    result = group_b.summarize_by_family(mean)
    keys = ["representation", "task_family"]
    groups = mean.groupby(keys).raw_gain
    mean["leave_one_out"] = (groups.transform("sum") - mean.raw_gain) / (
        groups.transform("size") - 1
    ).replace(0, np.nan)
    limits = (
        mean.groupby(keys)
        .leave_one_out.agg(["min", "max"])
        .rename(columns={"min": "omit_one_min", "max": "omit_one_max"})
    )
    return result.join(limits, on=keys)[
        [
            *keys,
            "datasets",
            "mean_raw_gain",
            "median_raw_gain",
            "raw_ci_low",
            "raw_ci_high",
            "wins",
            "ties",
            "losses",
            "omit_one_min",
            "omit_one_max",
        ]
    ]


def adaptation_audit(fits):
    """Fit counts and row exposures. The same outer-test row is scored by three fits."""
    data = fits.assign(
        no_improvement=fits.best_validation_loss.ge(fits.initial_validation_loss),
        tied_bins=fits.repeated_cutoffs.gt(0),
    )
    totals = data.groupby(["dataset_id", "cell"]).agg(
        fits=("part", "size"),
        no_improvement=("no_improvement", "sum"),
        selected_epoch_median=("selected_epoch", "median"),
        tied_bins=("tied_bins", "sum"),
        **{
            f"{side}_{count}": (f"{side}_{count}", "sum")
            for side in ("validation", "held", "test")
            for count in ("scored", "seen")
        },
    )
    return totals.reset_index()


def dataset_names() -> dict[str, str]:
    """Catalog display names of the selected datasets (labels only)."""
    from decisionsubtext.strands.export import selected_datasets

    return {e["id"]: e.get("name") or e["id"] for e in selected_datasets()}


def coverage_summary(coverage: pd.DataFrame) -> pd.DataFrame:
    """Planned versus complete five-fold arms per phase, over all predictors."""
    if coverage is None or coverage.empty:
        return pd.DataFrame(columns=["phase", "planned_arms", "complete_arms", "share_complete"])
    out = coverage.groupby("phase", as_index=False)[["planned_arms", "complete_arms"]].sum()
    out["share_complete"] = out.complete_arms / out.planned_arms.where(out.planned_arms > 0)
    return out


# ----------------------------------------------------------------- study-audit tables


def head_reproduction_contract(
    extraction: pd.DataFrame, *, tolerance: float | None = None
) -> pd.DataFrame:
    """experiment1 per-dataset contract: does the released head on the saved float16 vectors reproduce
    Strands' float32 probabilities (and the publisher's engine on the first requests)?

    Reads the experiment1 export's ``extraction`` table; ``passed`` requires a complete store and both
    maximum deviations at or below the configured tolerance (0.005).
    """
    if tolerance is None:
        from decisionsubtext.strands.settings import load_config

        tolerance = float(load_config("experiment1")["extraction"]["probability_tolerance"])
    columns = [
        "dataset_id",
        "status",
        "unique_inputs",
        "joint_inputs",
        "max_probability_deviation",
        "engine_check_max_difference",
        "tolerance",
        "passed",
        "store_gb",
    ]
    if extraction is None or extraction.empty:
        return pd.DataFrame(columns=columns)
    data = extraction.copy()
    for column in columns:
        if column not in data:
            data[column] = np.nan
    data["tolerance"] = tolerance
    deviation = pd.to_numeric(data.max_probability_deviation, errors="coerce")
    engine = pd.to_numeric(data.engine_check_max_difference, errors="coerce")
    data["passed"] = (
        data.status.eq("complete") & deviation.between(0, tolerance) & engine.between(0, tolerance)
    )
    return data[columns].reset_index(drop=True)


def fit_diagnostics(fits: pd.DataFrame, *, by=("cell",)) -> pd.DataFrame:
    """experiment2 cross-fitted training fits: count against the plan, epochs run, best validation loss,
    GPU hours and peak GPU memory, grouped by ``by`` (cell; or dataset_id, cell; ...).

    Planned fits per group come from `adaptation.training_plan` (18 x 5 folds x 3 parts
    per cell). Reads the experiment2 export's ``fits`` table only.
    """
    from decisionsubtext.strands.adaptation import training_plan

    by = list(by)
    plan = pd.DataFrame(training_plan())
    planned = plan.groupby(by).size().rename("planned_fits") if set(by) <= set(plan) else None
    columns = [
        *by,
        "planned_fits",
        "fits",
        "epochs_median",
        "epochs_max",
        "best_validation_loss_median",
        "gpu_hours",
        "gpu_hours_per_fit",
        "peak_gpu_gb_max",
    ]
    if fits is None or fits.empty:
        out = planned.reset_index() if planned is not None else pd.DataFrame(columns=by)
        return out.reindex(columns=columns).fillna({"fits": 0})
    out = fits.groupby(by).agg(
        fits=("part", "size"),
        epochs_median=("epochs", "median"),
        epochs_max=("epochs", "max"),
        best_validation_loss_median=("best_validation_loss", "median"),
        gpu_hours=("gpu_hours", "sum"),
        gpu_hours_per_fit=("gpu_hours", "mean"),
        peak_gpu_gb_max=("peak_gpu_gb", "max"),
    )
    if planned is not None:
        out = planned.to_frame().join(out, how="outer")
    return out.reset_index().reindex(columns=columns).fillna({"fits": 0})


def training_gpu_hours(fits: pd.DataFrame) -> dict[str, float]:
    """Total measured GPU hours of the cross-fitted fits per experiment2 cell (empty when absent)."""
    if fits is None or fits.empty:
        return {}
    return {cell: float(hours) for cell, hours in fits.groupby("cell").gpu_hours.sum().items()}


def normalized_ladder(experiment1: dict, experiment2: dict, *, n_boot=group_b.N_BOOT):
    """MulTaBench-style normalised score of the Strands ladder (plus the no-text baseline).

    Configurations are (predictor, rung) over the rungs present in the experiment2 and experiment1 exports (an arm
    in both is checked for agreement). Only common, finite fold cells enter.
    """
    head = merged_heads(*((c or {}).get("folds") for c in (experiment2, experiment1)))
    if head.empty:
        return pd.DataFrame(), pd.DataFrame()
    selected = head[head.representation.isin(["baseline", *LADDER])]
    per = group_b.normalized_scores(selected)
    return per, group_b.summarize_normalized(per, n_boot=n_boot)


def merged_heads(*folds_tables) -> pd.DataFrame:
    """Union of headline cells labelled by `export.headline` (DecisionLift's
    `group_b_views.merged_heads` cannot label the experiments' own arms); overlapping exports must
    agree on score, split, checkpoint and recipe."""
    FOLD_KEYS = ["dataset_id", "task_type", "model_id", "representation", "outer_fold"]

    from decisionsubtext.strands.export import headline

    keys = [*FOLD_KEYS, "checkpoint_id", "split_id", "value"]
    parts = [headline(folds) for folds in folds_tables if folds is not None and not folds.empty]
    if not parts:
        return pd.DataFrame(columns=keys)
    merged = pd.concat(
        [p[[*keys, *(c for c in ("recipe_id", "pairing_identity") if c in p)]] for p in parts],
        ignore_index=True,
    ).drop_duplicates()
    if merged.duplicated(FOLD_KEYS).any():
        raise ValueError("Overlapping exports disagree on the identity or value of a headline fold")
    group_b.validate_fold_identities(merged)
    return merged[[*keys, *(["pairing_identity"] if "pairing_identity" in merged else [])]]


# ----------------------------------------------------------- pooled and per-dataset views


def pooled(gains: pd.DataFrame, *, n_boot=group_b.N_BOOT, mean_only=False) -> pd.DataFrame:
    """Headroom share pooled over ALL datasets (the approved headline estimand, N = 18), per
    predictor and for the predictor mean; raw gains stay per family (`overview`)."""
    data = predictor_average(gains) if mean_only else with_average(gains)
    return group_b.summarize(data, n_boot=n_boot) if not data.empty else pd.DataFrame()


TASK_ORDER = {"binary_classification": 0, "multiclass_classification": 1, "regression": 2}


def dataset_matrix(gains: pd.DataFrame, representations, *, value="headroom_share") -> pd.DataFrame:
    """Datasets x arms of the predictor-mean per-dataset value (rows in task order; NaN = absent)."""
    if gains is None or gains.empty:
        return pd.DataFrame()
    mean = predictor_average(gains)
    mean = mean[mean.representation.isin(list(representations))] if not mean.empty else mean
    if mean.empty:
        return pd.DataFrame()
    mean = mean.astype({"dataset_id": str, "task_type": str, "representation": str})
    table = mean.set_index(["dataset_id", "task_type", "representation"])[value].unstack(
        "representation"
    )
    table = table.reindex(columns=[r for r in representations if r in table.columns])
    rows = sorted(table.index, key=lambda k: (TASK_ORDER.get(k[1], 3), k[0]))
    return table.reindex(rows)


def paired_increments(gains: pd.DataFrame, pairs: dict) -> pd.DataFrame:
    """Per dataset: predictor-mean headroom-share differences A - B for named ``(A, B)`` arm pairs.

    Every arm shares the same no-text baseline, so a difference of headroom shares equals the
    fold-averaged (A - B) divided by that dataset's and predictor's headroom.
    """
    arms = list(dict.fromkeys(r for pair in pairs.values() for r in pair))
    matrix = dataset_matrix(gains, arms)
    if matrix.empty:
        return pd.DataFrame()
    out = pd.DataFrame(index=matrix.index)
    for name, (a, b) in pairs.items():
        out[name] = matrix[a] - matrix[b] if a in matrix and b in matrix else np.nan
    return out.reset_index()


def cohort_reference(b1_gains: pd.DataFrame, *, datasets=None, view="joint") -> pd.DataFrame:
    """Zero-shot decision-model cohort from the verified B1 export (context for the Strands ladder).

    Per decision model and task family (and ``all`` for the headroom share): the equal-dataset
    mean over ``datasets`` of the predictor-mean gain of its ``view`` probabilities, on B1's
    folds and no-text baseline. One row per model and family; empty without the B1 export.
    """
    if b1_gains is None or b1_gains.empty:
        return pd.DataFrame()
    labels = b1_gains.representation.astype(str)
    data = b1_gains[
        labels.str.fullmatch(rf"decision/{view}/[^/]+") & ~labels.str.endswith("/median")
    ]
    if datasets is not None:
        data = data[data.dataset_id.isin(set(datasets))]
    mean = predictor_average(data)
    if mean.empty:
        return pd.DataFrame()
    mean["provider"] = mean.representation.str.split("/").str[2]
    mean["task_family"] = mean.task_type.map(group_b.task_family)
    rows = [
        dict(
            provider=p,
            task_family=f,
            datasets=len(part),
            mean_raw_gain=part.raw_gain.mean(),
            mean_headroom_share=part.headroom_share.mean(),
        )
        for (p, f), part in mean.groupby(["provider", "task_family"])
    ]
    rows += [
        dict(
            provider=p,
            task_family="all",
            datasets=len(part),
            mean_raw_gain=np.nan,
            mean_headroom_share=part.headroom_share.mean(),
        )
        for p, part in mean.groupby("provider")
    ]
    return pd.DataFrame(rows)
