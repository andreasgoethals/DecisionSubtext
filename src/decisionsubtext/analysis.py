"""From exported tables to estimates. Datasets are the sampling unit in every interval.

The ten models were chosen, not sampled, so they are averaged first or shown one by one. Depths are
in layers of the model itself. `share_of_network` makes them comparable between backbones.
`skill` is one minus the test log loss relative to the training label frequencies.
"""

from __future__ import annotations

import functools
import itertools
import warnings

import numpy as np
import pandas as pd

from decisionsubtext import benchmark, cohort, finetune, trace
from decisionsubtext.config import load_config

RESAMPLES = 10000
CELL = ["model", "dataset", "replicate"]


# --------------------------------------------------------------------------- inference
@functools.lru_cache(maxsize=64)
def _resampled(n, seed):
    """Bootstrap row numbers. The same for every quantity with `n` datasets."""
    return np.random.default_rng(seed).integers(0, n, (RESAMPLES, n))


def interval(values, *, seed=0, level=0.95) -> tuple[float, float]:
    """Percentile bootstrap over datasets for a mean."""
    values = np.asarray(values, dtype=float)
    draw = _resampled(len(values), seed)
    tail = (1 - level) / 2
    low, high = np.quantile(values[draw].mean(axis=1), [tail, 1 - tail])
    return float(low), float(high)


def sign_flip(values) -> float:
    """Exact two-sided sign-flip test that paired differences are symmetric around zero."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n > 20:
        raise ValueError("Exact enumeration is meant for at most 20 datasets")
    totals = np.zeros(1)
    for v in values:
        totals = np.concatenate([totals + v, totals - v])
    observed = abs(values.sum())
    # The tolerance keeps the observed assignment itself in the count.
    return float((np.abs(totals) >= observed - 1e-9 * (1 + observed)).mean())


def summarize(values, **extra) -> dict:
    values = pd.Series(values).dropna()
    low, high = interval(values) if len(values) > 1 else (np.nan, np.nan)
    return {
        **extra,
        "mean": float(values.mean()),
        "low": low,
        "high": high,
        "datasets": len(values),
    }


def share_of_network(frame, column="handoff"):
    """A depth in layers as a share of each model's own number of layers."""
    return frame[column] / frame["model"].map(cohort.layers)


def by_dataset(frame, value, by=()):
    """Average replicates, then models, so each dataset gives one value per `by` cell."""
    keys = [*by, "dataset"]
    inner = frame.groupby([*keys, "model"], sort=False)[value].mean()
    return inner.groupby(level=keys, sort=False).mean()


# --------------------------------------------------------------------------- experiment 1
def released(ladder):
    return ladder[~ladder["twin"]]


def kinds() -> dict[str, str]:
    """Question type of every dataset, from its name."""
    names = {"BIN": "yes or no", "MUL": "choice", "REG": "score"}
    return {e["id"]: names[e["id"][:3]] for e in benchmark.selected_datasets()}


def steps(ladder, budget, *, twin=False, value="skill"):
    """Per cell, the skill each frozen rung adds to the one before."""
    wide = ladder[(ladder["budget"] == budget) & (ladder["twin"] == twin)]
    wide = wide.pivot(index=CELL, columns="method", values=value).dropna(subset=["native"])
    out = pd.DataFrame(
        {
            "calibration": wide["calibrated"] - wide["native"],
            "readout": wide["readout"] - wide["calibrated"],
            "depth": wide["depth"] - wide["readout"],
            "best_frozen": wide["frozen"] - wide["calibrated"],
        }
    )
    return out.reset_index()


def curve_summary(curves, column, *, twin=False):
    """Mean over datasets and a dataset interval, per model and depth."""
    part = curves[curves["twin"] == twin].dropna(subset=[column])
    cells = part.groupby(["model", "depth", "dataset"], sort=False)[column].mean()
    rows = [
        summarize(v.to_numpy(), model=m, depth=d)
        for (m, d), v in cells.groupby(level=["model", "depth"], sort=False)
    ]
    return pd.DataFrame(rows)


def reach_depth(curves, column, share=0.9, *, of="highest"):
    """First depth where a curve reaches `share` of its highest value, per cell (interpolated).

    With `of="last"` the last layer is the reference. A curve that falls again near the end then
    has a lower goal and counts as readable too early, so that version is only a check.
    """
    rows = []
    for key, part in curves.groupby([*CELL, "twin"], sort=False):
        part = part.sort_values("depth")
        depth, value = part["depth"].to_numpy(float), part[column].to_numpy(float)
        top = value[-1] if of == "last" else value.max()
        goal, found = share * top, np.nan
        if np.isfinite(value).all() and top > 0.02:
            i = int(np.argmax(value >= goal))
            found = depth[i]
            if i and value[i] > value[i - 1]:
                gap = (goal - value[i - 1]) / (value[i] - value[i - 1])
                found = depth[i - 1] + gap * (depth[i] - depth[i - 1])
        rows.append({**dict(zip([*CELL, "twin"], key)), "reach": found})
    return pd.DataFrame(rows)


def usable_pairs(facts):
    """Aligned pairs that a model answers correctly on both sides, for tasks it can do.

    A task counts for a model when it solves enough pairs in number and in share. Tasks that fail
    are listed by `solved`, never averaged into a hand-off.
    """
    limit = load_config("experiment1")["usable"]
    key = ["model", "twin", "task"]
    good = facts["aligned"] & facts["clean_correct"] & facts["corrupt_correct"]
    count = good.groupby([facts[k] for k in key]).transform("sum")
    share = count / facts["aligned"].groupby([facts[k] for k in key]).transform("sum").clip(lower=1)
    return facts[good & (count >= limit["pairs"]) & (share >= limit["solved"])]


def solved(facts):
    """Share of aligned pairs with both answers right, per model and task."""
    part = facts[facts["aligned"]]
    right = part["clean_correct"] & part["corrupt_correct"]
    return right.groupby([part[k] for k in ("model", "twin", "task")]).mean().rename("share")


def _spread(draws):
    """Interval of bootstrapped hand-offs, and the share of samples without one."""
    known = np.isfinite(draws)
    low, high = np.nanquantile(draws, [0.025, 0.975]) if known.any() else (np.nan, np.nan)
    return {"low": low, "high": high, "undefined": float(1 - known.mean())}


def handoffs(facts, patched, *, twin=False, resamples=500, seed=0):
    """Hand-off depth per model and controlled task, with a bootstrap over pairs."""
    minimum = load_config("experiment1")["usable"]["pairs"]
    good = usable_pairs(facts)
    good = good[good["twin"] == twin]
    moved = patched[(patched["twin"] == twin) & (patched["site"] == "readout")]
    joined = moved.merge(good[["model", "task", "pair", "clean_gap", "corrupt_gap"]])
    rows = []
    for (model, task), part in joined.groupby(["model", "task"], sort=False):
        point, *draws = trace.handoff_draws(part, minimum=minimum, resamples=resamples, seed=seed)
        rows.append({"model": model, "task": task, "handoff": point, **_spread(draws)})
    return pd.DataFrame(rows, columns=["model", "task", "handoff", "low", "high", "undefined"])


def at_site(bridge, site="readout"):
    """Swaps at one site. Models that read only the decision token have one site for both names."""
    if site == "readout":
        return bridge[bridge["site"] == "readout"]
    both = bridge.groupby("model")["site"].transform("nunique") > 1
    return bridge[~both | (bridge["site"] == site)]


def bridge_curves(bridge):
    """Share of the donor's answer that the readout states carry on REAL rows, per depth."""
    keys, bridge = ["model", "twin", "dataset", "depth"], at_site(bridge)
    mean = bridge.groupby(keys, sort=False)[["gap", "clean_gap", "corrupt_gap", "flipped"]].mean()
    share = (mean["gap"] - mean["corrupt_gap"]) / (mean["clean_gap"] - mean["corrupt_gap"])
    return mean.assign(recovery=share).reset_index()


def bridge_handoffs(bridge, site="readout", *, cells=None):
    """Hand-off depth per model and dataset on real rows. Replicates are pooled."""
    minimum = load_config("experiment1")["usable"]["pairs"]
    bridge = at_site(bridge, site)
    bridge = bridge.assign(pair=bridge["replicate"].astype(str) + ":" + bridge["pair"])
    keys = ["model", "twin", "dataset"]
    found = pd.DataFrame(
        [
            {
                **dict(zip(keys, key)),
                "pairs": part["pair"].nunique(),
                "handoff": trace.handoff(part, minimum=minimum),
            }
            for key, part in bridge.groupby(keys, sort=False)
        ],
        columns=[*keys, "pairs", "handoff"],
    )
    if cells is not None:
        # Only parents with a native answer can supply a hand-off.
        grid = cells[keys].drop_duplicates()
        scorable = grid["model"].map(
            lambda m: not cohort.uses_option_states(cohort.models()[m]["readout"])
        )
        found = grid[~grid["twin"] | scorable].merge(found, how="left", on=keys, validate="1:1")
        found["pairs"] = pd.to_numeric(found["pairs"]).fillna(0).astype(int)
        found["handoff"] = pd.to_numeric(found["handoff"])
    return found


def handoff_summary(per_dataset, *, twin=False):
    """Median hand-off per model with a bootstrap over datasets."""
    rows = []
    for model, part in per_dataset[per_dataset["twin"] == twin].groupby("model", sort=False):
        values = part["handoff"].dropna().to_numpy()
        row = {"model": model, "handoff": np.nan, "low": np.nan, "high": np.nan}
        if len(values):
            draw = np.random.default_rng(0).integers(0, len(values), (RESAMPLES, len(values)))
            low, high = np.quantile(np.median(values[draw], axis=1), [0.025, 0.975])
            row |= {"handoff": float(np.median(values)), "low": low, "high": high}
        rows.append({**row, "datasets": len(values), "of": len(part)})
    return pd.DataFrame(rows, columns=["model", "handoff", "low", "high", "datasets", "of"])


def recoveries(facts, patched, *, twin=False, solved_only=True):
    """Recovery per model, task, site and depth."""
    out = []
    for model in facts.loc[facts["twin"] == twin, "model"].unique():
        f = facts[(facts["model"] == model) & (facts["twin"] == twin)]
        p = patched[(patched["model"] == model) & (patched["twin"] == twin)]
        curve = trace.recovery(
            f.drop(columns=["model", "twin"]),
            p.drop(columns=["model", "twin"]),
            solved_only=solved_only,
        )
        out.append(curve.assign(model=model))
    return pd.concat(out, ignore_index=True)


def binding_shares(binding):
    """How often a transplanted decision state brings its meaning or its slot."""
    solved = binding[binding["both_correct"] & ~binding["twin"]]
    count = solved.groupby(["model", "depth", "winner"], sort=False).size().unstack(fill_value=0)
    share = count.div(count.sum(axis=1), axis=0)
    return share.reindex(columns=["base", "meaning", "slot", "none"], fill_value=0.0).reset_index()


# --------------------------------------------------------------------------- experiment 2
def join(ladder, arms, budget, *, twin=False, value="skill"):
    """One row per cell with every frozen rung and every trained arm as a column."""
    frozen = ladder[(ladder["budget"] == budget) & (ladder["twin"] == twin)]
    trained = arms[(arms["budget"] == budget) & (arms["twin"] == twin)]
    trained = trained[~trained["arm"].str.contains("-")]
    frozen = frozen.pivot(index=CELL, columns="method", values=value)
    return frozen.join(
        trained.pivot(index=CELL, columns="arm", values=value), how="inner"
    ).reset_index()


def window_gains(ladder, arms, budget):
    """Skill gained over the calibrated model by each four-layer window. One row per cell."""
    table = join(ladder, arms, budget)
    names = [c for c in table if c.startswith("window")]
    if not names:  # the window rule kept them from running
        return pd.DataFrame(columns=CELL)
    table = table.dropna(subset=names)
    return table[CELL].join(table[names].sub(table["calibrated"], axis=0))


def _boundary_weights(depths, layers):
    """One row per model: how close its hand-off is to each window boundary (linear, sums to one)."""
    count = finetune.windows(layers)
    at = np.clip(np.asarray(depths, dtype=float) / finetune.WINDOW, 1, count - 1)
    return np.maximum(0, 1 - np.abs(at[:, None] - np.arange(1, count)[None]))


def _centred(c):
    """Remove the mean of each model and of each boundary from (..., model, boundary)."""
    return (
        c - c.mean(-1, keepdims=True) - c.mean(-2, keepdims=True) + c.mean((-1, -2), keepdims=True)
    )


def _apart(depths, layers):
    """Hand-offs must differ by at least one window, or depth and hand-off cannot be separated."""
    if len(depths) < 2 or np.ptp(depths) < finetune.WINDOW:
        return False
    return bool((_centred(_boundary_weights(depths, layers)) ** 2).sum() > 1e-9)


def testable(depths) -> bool:
    """Can H2 be tested with these hand-offs on the shared backbone?"""
    return _apart(np.asarray(depths, dtype=float), cohort.window_layers())


def _drops(gains, names, layers):
    """(dataset, model, boundary): gain of the window before a boundary minus the one after it."""
    columns = [f"window{i}" for i in range(finetune.windows(layers))]
    mean = gains.groupby(["dataset", "model"], sort=False)[columns].mean()
    kept = [
        d for d, part in mean.groupby(level="dataset", sort=False)
        if set(names) <= set(part.index.get_level_values("model"))
    ]  # fmt: skip
    g = np.array([mean.loc[d].loc[names].to_numpy() for d in kept])
    return kept, g[..., :-1] - g[..., 1:]


def _follow(drops, depths, layers):
    own = _centred(_boundary_weights(depths, layers))
    return (_centred(drops) * own).sum((-1, -2)) / (own**2).sum()


def _windowed(gains, handoff):
    """Known hand-offs of the models whose windows were trained: one shared backbone."""
    return handoff[handoff["model"].isin(gains["model"])].dropna(subset=["handoff"])


def specificity(gains, handoff, layers=32):
    """Does the drop in training gain follow each model's own hand-off?

    `c[model, boundary]` is the gain of the window before a boundary minus that of the window after
    it. Subtracting model and boundary means removes any depth profile that all models share. The
    rest is regressed on how close each boundary is to the model's hand-off, which gives the extra
    drop at the hand-off in units of skill. One value per dataset. Empty when hand-offs lie within
    one window of each other.
    """
    known = _windowed(gains, handoff)
    if not _apart(known["handoff"], layers):
        return pd.Series(dtype=float)
    kept, drops = _drops(gains, list(known["model"]), layers)
    return pd.Series(_follow(drops, known["handoff"], layers), index=kept)


def reassigned_handoffs(gains, handoff, layers=32) -> float:
    """P value: share of all assignments of hand-offs to models with a mean at least as large.

    The hand-off varies over models, so models are what can be exchanged. Datasets cannot replace
    them: a stable quirk of one model repeats on every dataset. Five models allow 120 assignments.
    """
    known = _windowed(gains, handoff)
    if not _apart(known["handoff"], layers):
        return np.nan
    drops = _drops(gains, list(known["model"]), layers)[1]
    orders = [list(o) for o in itertools.permutations(known["handoff"])]
    values = np.array([_follow(drops, o, layers).mean() for o in orders])
    return float((values >= values[0] - 1e-12).mean())


def follow_interval(gains, per_dataset, layers=32, *, resamples=2000, seed=0):
    """Dataset bootstrap in which every draw also measures the hand-offs again."""
    wide = per_dataset[~per_dataset["twin"]].pivot(
        index="dataset", columns="model", values="handoff"
    )
    wide = wide.dropna(axis=1, how="all")
    wide = wide[[m for m in wide if m in set(gains["model"])]]
    kept, drops = _drops(gains, list(wide.columns), layers)
    depths = wide.reindex(kept).to_numpy()
    rng, values = np.random.default_rng(seed), []
    for _ in range(resamples):
        i = rng.integers(0, len(kept), len(kept))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            middle = np.nanmedian(depths[i], axis=0)
        if np.isfinite(middle).all() and _apart(middle, layers):
            values.append(_follow(drops[i], middle, layers).mean())
    if len(values) < resamples / 2:
        return np.nan, np.nan
    return tuple(float(v) for v in np.quantile(values, [0.025, 0.975]))


def hypotheses(ladder, arms, handoff, per_dataset=None) -> pd.DataFrame:
    """H1 is the one confirmatory test, over all ten models. H2 is exploratory: only the five models
    on the shared backbone have windows, and five allow no more."""
    spec = load_config("experiment2")["hypotheses"]
    table = join(ladder, arms, spec["H1"]["budget"])
    first = by_dataset(table.assign(d=table["lora"] - table["frozen"]), "d")
    gains = window_gains(ladder, arms, spec["H2"]["budget"])
    second = specificity(gains, handoff, _layers())
    rows = []
    for key, values, p, test in (
        ("H1", first, sign_flip(first), "sign flips over datasets, two-sided"),
        (
            "H2",
            second,
            reassigned_handoffs(gains, handoff, _layers()),
            "hand-offs over models, one-sided",
        ),
    ):
        row = summarize(values, hypothesis=key, contrast=spec[key]["name"], role=spec[key]["role"])
        if key == "H2" and per_dataset is not None and len(values):
            row["low"], row["high"] = follow_interval(gains, per_dataset, _layers())
        rows.append({**row, "p": p, "test": test})
    return pd.DataFrame(rows)


def window_checks(ladder, arms, handoff, budget) -> pd.DataFrame:
    """Per model: is the window before the hand-off the best one, and is one window enough?"""
    table = join(ladder, arms, budget)
    names = [c for c in table if c.startswith("window")]
    if not names:
        return pd.DataFrame()
    table = table.dropna(subset=names)
    rows = []
    for r in _windowed(table, handoff).itertuples():
        part = table[table["model"] == r.model]
        gain = part[names].sub(part["calibrated"], axis=0)
        before = f"window{int(np.clip(np.ceil(r.handoff / finetune.WINDOW), 1, len(names))) - 1}"
        span = lambda name: f"{(i := int(name[6:]) * finetune.WINDOW)}-{i + finetune.WINDOW}"  # noqa: E731
        means = gain.mean()
        best = means.index[means == means.max()]
        winners = gain.eq(gain.max(axis=1), axis=0)
        tied = winners.sum(axis=1) > 1
        rows.append(
            {
                "model": r.model,
                "handoff": r.handoff,
                "low": r.low,
                "high": r.high,
                "window reaching the hand-off": span(before),
                "best window": ", ".join(span(w) for w in best),
                "share uniquely best": float((winners[before] & ~tied).mean()),
                "share tied for best": float((winners[before] & tied).mean()),
                "gain of that window": float(gain[before].mean()),
                "gain of the best window": float(gain.mean().max()),
                "gain of best frozen readout": float((part["frozen"] - part["calibrated"]).mean()),
                # Rev's windows train on fewer sampled options than its whole network does.
                "gain of whole network": np.nan
                if cohort.models()[r.model]["readout"] == "isolated"
                else float((part["lora"] - part["calibrated"]).mean()),
            }
        )
    return pd.DataFrame(rows)


def window_noise(arms) -> pd.DataFrame:
    """Standard deviation of one window run over seeds, from paired runs of the same cell."""
    first = arms[arms["arm"].str.fullmatch(r"window\d+")]
    again = arms[arms["arm"].str.fullmatch(r"window\d+-seed1")]
    again = again.assign(arm=again["arm"].str.removesuffix("-seed1"))
    keys = [*CELL, "budget", "arm"]
    pair = first[[*keys, "skill"]].merge(again[[*keys, "skill"]], on=keys, suffixes=("", "_again"))
    pair["square"] = (pair["skill"] - pair["skill_again"]) ** 2 / 2
    out = pair.groupby("model", sort=False)["square"].agg(["mean", "size"]).reset_index()
    out["mean"] = np.sqrt(out["mean"])
    return out.rename(columns={"mean": "seed SD of skill", "size": "pairs"})


def _layers():
    return cohort.window_layers()


def robustness(ladder, arms, budget) -> pd.DataFrame:
    """H1 again: by question type, by group of models, by recipe, in log loss, without look-alikes."""

    def contrast(value, keep=lambda t: t):
        table = keep(join(ladder, arms, budget, value=value))
        sign = -1 if value == "loss" else 1
        return by_dataset(table.assign(d=sign * (table["lora"] - table["frozen"])), "d")

    kind = kinds()
    main = contrast("skill")
    rows = [summarize(main, view="all datasets")]
    for name in dict.fromkeys(kind.get(d, "toy") for d in main.index):
        part = main[[kind.get(d, "toy") == name for d in main.index]]
        # A bootstrap over three to nine datasets is too narrow, so the range is shown instead.
        ends = {"low": part.min(), "high": part.max(), "bar": "range"}
        rows.append({**summarize(part, view=name), **ends})
    spec = cohort.models()
    for name, label in (("shared", "one shared backbone"), ("other", "other backbones")):
        part = contrast("skill", lambda t, n=name: t[[spec[m]["group"] == n for m in t["model"]]])
        if len(part):
            rows.append(summarize(part, view=label))
    table = join(ladder, arms, budget)
    table = table.assign(d=table["lora"] - table["frozen"])
    # Kev and Strands contribute several models. Here every recipe counts once.
    once = table.groupby(["model", "dataset"], sort=False)["d"].mean().reset_index()
    once["model"] = [spec[m]["recipe"] for m in once["model"]]
    rows.append(summarize(by_dataset(once, "d"), view="one vote per recipe"))
    recipes = table["model"].map(lambda m: spec[m]["recipe"])
    left = [by_dataset(table[recipes != r], "d").mean() for r in recipes.unique()]
    if len(left) > 1:
        ends = {"low": min(left), "high": max(left), "bar": "range"}
        rows.append({**summarize(main, view="leaving one recipe out"), **ends})
    if "mixed" in table:
        harder = by_dataset(table.assign(d=table["lora"] - table["mixed"]), "d")
        rows.append(summarize(harder, view="opponent also counts words"))
    rows.append(summarize(contrast("skill", lambda t: t[t["model"] != "rev"]), view="without Rev"))
    rows.append(summarize(contrast("skill_far"), view="without look-alike rows"))
    rows.append(summarize(contrast("loss"), view="log loss (nats)"))
    if len(main) > 2:
        left = [main.drop(d).mean() for d in main.index]
        rows.append(
            {
                "view": "leaving one dataset out",
                "mean": float(main.mean()),
                "low": min(left),
                "high": max(left),
                "datasets": len(main),
                "bar": "range",
            }
        )
    return pd.DataFrame(rows).fillna({"bar": "95% interval"})


def first_by_model(ladder, arms, budget) -> pd.DataFrame:
    """The first contrast for every model on its own. The average may hide opposite signs."""
    table = join(ladder, arms, budget)
    table = table.assign(d=table["lora"] - table["frozen"])
    return pd.DataFrame(
        [
            summarize(part.groupby("dataset")["d"].mean(), model=m)
            for m, part in table.groupby("model", sort=False)
        ]
    )


def accounting(ladder, arms, budget):
    """Skill gained over the calibrated model by a new linear readout, the network or both.

    Only cells with every arm count, so the columns can be compared.
    """
    table = join(ladder, arms, budget).dropna(subset=["lora", "lora_readout"])
    table = table.reset_index(drop=True)
    out = table[CELL].copy()
    out["readout"] = table["readout"] - table["calibrated"]
    out["frozen"] = table["frozen"] - table["calibrated"]
    out["network"] = table["lora"] - table["calibrated"]
    out["both"] = table["lora_readout"] - table["calibrated"]
    out["overlap"] = out["readout"] + out["network"] - out["both"]
    return out


def rerouting(accessible, ladder, arms, budget):
    """Did training make the label easier to read out, or only change the model's own answer?

    `accessible` compares linear readouts of the released and the adapted final states after both
    sides used the same labels. A gain means MORE LINEARLY ACCESSIBLE, not new information.
    `expressed` is the change in the model's own calibrated answer on the same test rows.
    """
    part = accessible[accessible["budget"] == budget]
    wide = part.pivot(index=CELL, columns="network", values="skill")
    table = join(ladder, arms, budget).set_index(CELL)
    return (
        pd.DataFrame(
            {
                "accessible": wide["adapted"] - wide["released"],
                "accessible_probe_rows": wide["adapted"] - wide["released_probe_rows"],
                "expressed": table["lora"] - table["calibrated"],
            }
        )
        .dropna()
        .reset_index()
    )


def decision_training(ladder, arms, budget):
    """Released model against its untuned parent, before and after the same adapter training."""
    keep = ["calibrated", "frozen", "lora"]
    ours, parent = (join(ladder, arms, budget, twin=t).set_index(CELL)[keep] for t in (False, True))
    return (ours - parent).dropna().reset_index()


def controls(arms):
    """Other seeds and permuted labels beside the main run of the same cells."""
    arms = arms[~arms["twin"]]
    marked = arms[arms["arm"].str.startswith("lora-")]
    cells = marked[[*CELL, "budget"]].drop_duplicates()
    same = cells.merge(arms[arms["arm"] == "lora"], how="left", validate="1:1")
    if same["arm"].isna().any():
        raise ValueError("Missing released LoRA control")
    return pd.concat([same, marked])[[*CELL, "budget", "arm", "skill", "best_step"]]


def models():
    """Display order and labels."""
    return {k: v["label"] for k, v in cohort.models().items()}
