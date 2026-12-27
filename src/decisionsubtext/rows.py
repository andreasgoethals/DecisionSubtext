"""Choose rows without looking at labels, and keep duplicate texts on one side of every split.

Outer folds come from DecisionLift. Inside a training fold, a keyed hash of the normalized text
orders the rows. The first rows form `fit`, the next `select`, then `probe`. Test rows come from
the outer test fold. Rows with the same normalized text form one group: a group in the test sample
leaves training, and each group contributes one row.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

import numpy as np

from decisionsubtext import cohort

PARTS = ("fit", "select", "probe", "test")
MINIMUM_PROBE = 512
MINIMUM_TEST = 300


def text_key(text: dict) -> str:
    """Identity of a row's text, ignoring case, punctuation and spacing."""
    words = [
        [str(k), re.sub(r"[\W_]+", " ", str(v), flags=re.UNICODE).casefold().strip()]
        for k, v in sorted(text.items())
    ]
    return hashlib.sha256(json.dumps(words, ensure_ascii=False).encode()).hexdigest()


def _order(rows, keys, *seed):
    tag = "|".join(map(str, seed))
    return sorted(rows, key=lambda r: hashlib.sha256(f"{tag}|{keys[r]}|{r}".encode()).digest())


def _take(ordered, keys, eligible, count, banned, skipped):
    """The first `count` eligible rows with new texts. Counts rows refused on the way."""
    out = []
    for row in ordered:
        if len(out) == count:
            break
        if keys[row] in banned:
            continue
        if not eligible(row):
            skipped.append(row)
            continue
        banned.add(keys[row])
        out.append(row)
    return out


def sample(dataset_id, replicate, fold, keys, eligible, *, seed, sizes=None) -> dict:
    """{part: row positions, "skipped": rows refused}. `eligible(row)` must not read labels.

    Eligibility means tokenizing a row for ten models, so it is asked only for rows in turn.
    """
    sizes = sizes or cohort.config()["rows"]
    outer_test, outer_train = ([int(r) for r in fold[k]] for k in ("test", "train"))
    if set(outer_test) & set(outer_train):
        raise ValueError("Outer folds overlap")
    tag, skipped = (seed, dataset_id, replicate), []
    test = _take(
        _order(outer_test, keys, *tag, "test"), keys, eligible, sizes["test"], set(), skipped
    )
    need = sum(sizes[p] for p in ("fit", "select", "probe"))
    pool = _take(
        _order(outer_train, keys, *tag, "train"),
        keys,
        eligible,
        need,
        {keys[r] for r in test},
        skipped,
    )
    fit, select = sizes["fit"], sizes["select"]
    enough = len(test) >= min(MINIMUM_TEST, sizes["test"])
    if len(pool) - fit - select < min(MINIMUM_PROBE, sizes["probe"]) or not enough:
        found = f"{len(pool)} training and {len(test)} test rows"
        raise ValueError(f"{dataset_id} has too few distinct eligible rows: {found}")
    parts = {
        "fit": pool[:fit],
        "select": pool[fit : fit + select],
        "probe": pool[fit + select :],
        "test": test,
    }
    check(parts, fold, keys)
    return {**parts, "skipped": skipped}


def check(parts, fold, keys):
    """Fail on any shared row or shared text between parts, or a row on the wrong outer side."""
    flat = [r for part in PARTS for r in parts[part]]
    if len(set(flat)) != len(flat) or len({keys[r] for r in flat}) != len(flat):
        raise ValueError("Parts share a row or a text")
    if not set(parts["test"]) <= set(fold["test"]):
        raise ValueError("Test rows must come from the outer test fold")
    if (set(flat) - set(parts["test"])) & set(fold["test"]):
        raise ValueError("A training row comes from the outer test fold")


@dataclass(frozen=True)
class Target:
    """Class indices for every row, with regression levels cut on training rows only."""

    labels: np.ndarray
    classes: int
    edges: tuple[float, ...] = ()


def target(values, kind, rows, classes=None) -> Target:
    """`values` holds raw targets for ALL rows. Regression edges use `rows` and nothing else."""
    if kind != "score":
        lookup = {json.dumps(c): i for i, c in enumerate(classes)}
        labels = np.array([lookup[json.dumps(v)] for v in values])
        return Target(labels, len(classes))
    values = np.asarray(values, dtype=float)
    levels = cohort.config()["rows"]["score_levels"]
    edges = np.quantile(values[np.asarray(rows)], np.linspace(0, 1, levels + 1)[1:-1])
    # Ties can merge levels. The labels then skip a level, which every method sees alike.
    return Target(np.searchsorted(edges, values, side="right"), levels, tuple(edges))


def budget_rows(parts, budget) -> tuple[list[int], list[int]]:
    """Nested label budgets: (fit rows, select rows). Every used label counts."""
    size = cohort.config()["rows"]["budgets"][budget]
    return parts["fit"][: size["fit"]], parts["select"][: size["select"]]
