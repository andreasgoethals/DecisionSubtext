"""Join this study with DecisionLift's published leaderboard tables. Read-only.

DecisionLift asks what a decision model's ANSWERS add to a tabular predictor. This study asks what
the same network holds beyond its answers. Four models have identical released weights in both, on
the same 18 datasets, so three questions can be put to the two tables together:

    anchor     Do our native answers rank rows as well as DecisionLift's answers did?
    outlook    Did an answer help less where the network held more than it said?
    board      One line per model in the form of a leaderboard: what is said, held and learnable

Both studies draw rows from the same folds and datasets, so this describes 18 shared datasets. It is not an
independent confirmation of either study.

Only released summary files are read, after checking them against their own manifest.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from decisionsubtext import analysis, cohort

FILES = ("leaderboard.csv", "paired_gains.csv", "per_dataset.csv")
#: DecisionLift's quality metric per question type -> our column. `log_p` margins rank as they do.
QUALITY = {
    "roc_auc": "auc",
    "roc_auc_ovr_macro": "auc",
    "spearman_expected_level": "spearman",
}


def shared() -> dict[str, str]:
    """Our model name -> leaderboard name, for identical released weights only."""
    return {m: spec["lift"] for m, spec in cohort.models().items() if "lift" in spec}


def folder() -> Path | None:
    configured = os.environ.get("DECISIONSUBTEXT_LIFT_SUMMARIES")
    return Path(configured).expanduser().resolve() if configured else None


def read(source=None) -> dict[str, pd.DataFrame]:
    """The published tables, or an empty dictionary when they are not on this machine."""
    source = folder() if source is None else Path(source)
    if source is None:
        return {}
    manifest = source / "MANIFEST.json"
    if not manifest.is_file():
        return {}
    listed, out = json.loads(manifest.read_text(encoding="utf-8"))["files"], {}
    for name in FILES:
        body = (source / name).read_bytes()
        if hashlib.sha256(body).hexdigest() != listed[name]["sha256"]:
            raise ValueError(f"{name} differs from DecisionLift's manifest")
        out[name.removesuffix(".csv")] = pd.read_csv(io.BytesIO(body))
    return out


def anchor(published, ladder) -> pd.DataFrame:
    """Rank quality of the native answer in both studies, per shared model and dataset.

    The prompts and the test rows differ slightly, so agreement is expected and equality is not.
    """
    names = {v: k for k, v in shared().items()}
    theirs = published["per_dataset"]
    theirs = theirs[
        (theirs["evaluation"] == "A1")
        & (theirs["arm"] == "quality")
        & (theirs["variant"] == "joint")
        & theirs["metric"].isin(QUALITY)
        & theirs["component"].isin(names)
    ]
    rows = theirs.assign(model=theirs["component"].map(names), column=theirs["metric"].map(QUALITY))
    own = ladder[~ladder["twin"] & (ladder["method"] == "native")]
    own = own[own["budget"] == own["budget"].max()]
    own = own.groupby(["model", "dataset"])[["auc", "spearman"]].mean().stack().rename("ours")
    own.index.names = ["model", "dataset", "column"]
    out = rows.join(own, on=["model", "dataset", "column"], how="inner")
    out = out.rename(columns={"value": "decisionlift"})
    return out[["model", "dataset", "metric", "decisionlift", "ours"]].reset_index(drop=True)


def outlook(published, ladder, arms, budget) -> pd.DataFrame:
    """Per shared model and dataset: DecisionLift's gain beside what this study finds."""
    names = {v: k for k, v in shared().items()}
    gains = published["paired_gains"]
    gains = gains[gains["component"].isin(names)]
    gains = gains.assign(model=gains["component"].map(names))
    gains = gains.groupby(["model", "dataset"])["gain"].mean().rename("lift")
    table = analysis.join(ladder, arms, budget)
    table = table.assign(
        said=table["calibrated"],
        held=table["frozen"] - table["calibrated"],
        learnable=table["lora"] - table["frozen"],
    )
    found = table.groupby(["model", "dataset"])[["said", "held", "learnable"]].mean()
    return found.join(gains, how="inner").reset_index()


def _ranks(table, column):
    return table.pivot(index="dataset", columns="model", values=column).rank().to_numpy()


def _rest(y, x):
    """What is left of every column of `y` after a straight line in the same column of `x`."""
    y, x = y - y.mean(0), x - x.mean(0)
    return y - x * (x * y).sum(0) / np.maximum((x * x).sum(0), 1e-12)


def _correlation(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    size = np.sqrt((a**2).sum(0) * (b**2).sum(0))
    if not np.isfinite(size).all() or (size <= 1e-9).any():
        return np.nan
    return float(np.mean((a * b).sum(0) / size))


def partial(table, *, draws=5000, seed=0) -> dict:
    """Does DecisionLift's gain go with `held` once `said` is accounted for?

    `held` is the frozen readout minus the calibrated answer, so it is tied to `said` by
    construction. Ranks of both sides are therefore cleaned of the rank of `said` within a model.
    Datasets are exchanged for all models at once and within a question type, because the four
    models agree on which datasets are easy: they carry about one series of 18 points, not four.
    """
    missing = {"correlation": np.nan, "p": np.nan, "datasets": table["dataset"].nunique()}
    if table.empty or not np.isfinite(table[["said", "held", "lift"]].to_numpy(float)).all():
        return missing
    said, held, gain = (_ranks(table, c) for c in ("said", "held", "lift"))
    if not all(np.isfinite(v).all() for v in (said, held, gain)):
        return missing
    kinds = np.array([d[:3] for d in sorted(table["dataset"].unique())])
    x, y = _rest(held, said), _rest(gain, said)
    found, rng, null = _correlation(x, y), np.random.default_rng(seed), []
    if not np.isfinite(found):
        return missing
    for _ in range(draws):
        order = np.arange(len(kinds))
        for kind in np.unique(kinds):
            at = np.flatnonzero(kinds == kind)
            order[at] = rng.permutation(at)
        null.append(_correlation(x, _rest(y[order], said)))
    if not np.isfinite(null).all():
        return missing
    p = (1 + (np.abs(null) >= abs(found) - 1e-12).sum()) / (draws + 1)
    return {"correlation": found, "p": float(p), "datasets": len(kinds)}


def associations(table) -> pd.DataFrame:
    """Rank correlations with DecisionLift's gain within a model, averaged. One of them is tested."""
    gain = _ranks(table, "lift")
    rows = [
        {"quantity": c, "correlation": _correlation(_ranks(table, c), gain), "p": np.nan}
        for c in ("said", "held", "learnable")
    ]
    return pd.DataFrame([*rows, {"quantity": "held, given said", **partial(table)}])


def board(ladder, arms, handoff, budget, published=None) -> pd.DataFrame:
    """One line per model, all ten, in the form of a leaderboard. Skills average over datasets."""
    table = analysis.join(ladder, arms, budget)
    said = {
        "published answer": table["native"],
        "calibrated": table["calibrated"],
        "held beyond the answer": table["frozen"] - table["calibrated"],
        "learnable beyond that": table["lora"] - table["frozen"],
        "adapted": table["lora"],
    }
    wide = table[["model", "dataset"]].assign(**said)
    out = wide.groupby(["model", "dataset"]).mean().groupby(level="model").mean()
    out["hand-off, share of network"] = analysis.share_of_network(
        handoff.set_index("model", drop=False)
    ).reindex(out.index)
    if published:
        gains = published["paired_gains"].groupby("component")["gain"]
        # One dataset with a large loss can decide a mean, so the median stands beside it.
        for name, value in (("mean", gains.mean()), ("median", gains.median())):
            out[f"DecisionLift gain, {name}"] = [
                value.get(shared().get(m), np.nan) for m in out.index
            ]
    out = out.sort_values("adapted", ascending=False).reset_index()
    return out.assign(model=out["model"].map(analysis.models()))
