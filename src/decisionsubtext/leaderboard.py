"""Read public DecisionLift B1 records for compatibility only. Never publish or score models."""

import math
from collections import Counter

from decisionlift.core.registry import semantics_catalog
from decisionlift.evaluations.common.endpoints import headline_metric
from decisionlift.results.schema import ScoreRecord

from decisionsubtext.benchmark import FOLDS, MAIN_MODELS, selected_datasets, strands_identity

VIEWS = ("non_text_plus_joint", "non_text_plus_per_column")


def _folds(configuration, metric):
    rows = configuration.per_fold
    if configuration.status != "ok" or sorted(row["fold"] for row in rows) != list(range(FOLDS)):
        raise ValueError("Incomplete or duplicated B1 folds")
    if (
        len({row["split_id"] for row in rows}) != 1
        or len({row["predictor_checkpoint"] for row in rows}) != 1
    ):
        raise ValueError("Mixed split or predictor identities")
    for row in rows:
        if (
            row["metric"] != metric
            or not math.isfinite(row["score"])
            or row["rows"] <= 0
            or not row["split_id"]
            or not row["predictor_checkpoint"]
        ):
            raise ValueError("Invalid B1 fold evidence")
    return sorted((r["fold"], r["split_id"], r["predictor_checkpoint"], r["rows"]) for r in rows)


def audit(records):
    """Report predictor overlap only after checking split, checkpoint and fold alignment.

    Supply records from a single authenticated revision. Matching metadata alone cannot
    qualify a comparison or establish row-level equivalence of prediction artifacts.
    """
    tasks = semantics_catalog()["datasets"]
    datasets = {entry["id"] for entry in selected_datasets()}
    reference = strands_identity()
    index = {}
    for raw in records:
        record = ScoreRecord.from_dict(raw)
        key = (record.dataset.name, record.component.name)
        if key in index or key[0] not in datasets:
            raise ValueError("Duplicate or unexpected B1 record")
        if (record.suite, record.evaluation, record.evaluation_version) != (
            "decisionlift-v1",
            "B1",
            1,
        ):
            raise ValueError("Wrong suite or B1 version")
        if record.provenance.dirty is not False:
            raise ValueError("Unverified source identity")
        index[key] = record
    counts = Counter()
    consumed = set()
    for dataset in sorted(datasets):
        component = index.get((dataset, "strands"))
        if (
            component is None
            or component.component.kind != "decision"
            or component.component.revision != reference["version"]
        ):
            raise ValueError("Missing or incompatible Strands record")
        metric = headline_metric(tasks[dataset]["task_type"])
        consumed.add((dataset, "strands"))
        found = set()
        for config in component.configurations:
            if config.arm not in VIEWS:
                continue
            pair = (config.predictor, config.arm)
            if pair in found:
                raise ValueError("Duplicate Strands arm")
            found.add(pair)
            key = dataset, config.predictor
            base = index.get(key)
            if (
                base is None
                or base.component.kind != "predictor"
                or base.dataset != component.dataset
            ):
                raise ValueError("Missing baseline or different dataset revision")
            candidates = [
                c
                for c in base.configurations
                if c.arm == "non_text" and c.predictor == config.predictor
            ]
            if len(candidates) != 1 or _folds(candidates[0], metric) != _folds(config, metric):
                raise ValueError("Unpaired B1 baseline")
            consumed.add(key)
            counts[config.predictor] += 1
        if not found:
            raise ValueError("Missing Strands arms")
    if consumed != set(index) or any(n != len(VIEWS) * len(datasets) for n in counts.values()):
        raise ValueError("Incomplete predictor coverage or unexpected baseline")
    return {
        "datasets": len(datasets),
        "paired_folds": sum(counts.values()) * FOLDS,
        "public_predictors": sorted(counts),
        "shared_predictors": sorted(set(MAIN_MODELS) & counts.keys()),
        "missing_from_public": sorted(set(MAIN_MODELS) - counts.keys()),
        "outside_design": sorted(counts.keys() - set(MAIN_MODELS)),
    }
