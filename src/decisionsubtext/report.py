"""What the four notebooks show: read verified exports, derive the shared views, draw in order.

The notebooks contain no analysis code. A missing export gives an empty dictionary, and the
notebook then prints a waiting message instead of a figure.
"""

from __future__ import annotations

import pandas as pd

from decisionsubtext import analysis, budget, cohort, evidence, figures
from decisionsubtext.config import load_config

WAITING = "Waiting for the required verified exports."
#: Curves whose depth is compared with the hand-off.
REACH = ("aligned_agreement", "probe_skill", "state_skill")


def load_together(*experiments):
    """Combine only exports backed by the same run, row plan, snapshots and runtime."""
    results = [load(name) for name in experiments]
    inputs = [receipt.get("inputs") for frames, receipt in results if frames]
    if inputs and (not inputs[0] or any(value != inputs[0] for value in inputs)):
        raise ValueError("Cannot combine exports from different or unidentified study inputs")
    return results


def load(experiment) -> tuple[dict, dict]:
    """(tables, receipt) of a verified export, or two empty dictionaries."""
    return evidence.read(experiment) or ({}, {})


def large() -> int:
    return max(cohort.config()["rows"]["budgets"])


def measure(one, two=None, *, resamples=500) -> dict:
    """Every derived table that more than one figure or notebook uses."""
    if not one:
        return {}
    out = {"per_dataset": analysis.bridge_handoffs(one["bridge"], cells=one["curves"])}
    out["handoff"] = analysis.handoff_summary(out["per_dataset"])
    # The decision token alone means the same in every model. Some also read option tokens.
    alone = analysis.bridge_handoffs(one["bridge"], "decision", cells=one["curves"])
    out["handoff_decision"] = analysis.handoff_summary(alone)
    out["controlled_handoffs"] = analysis.handoffs(
        one["facts"], one["patched"], resamples=resamples
    )
    good = analysis.usable_pairs(one["facts"])
    keep = good[["model", "twin", "task"]].drop_duplicates()
    out["recoveries"] = analysis.recoveries(one["facts"].merge(keep), one["patched"].merge(keep))
    reach = pd.concat(
        [analysis.reach_depth(one["curves"], c).assign(curve=c) for c in REACH], ignore_index=True
    )
    out["reach"], out["parent_reach"] = reach[~reach["twin"]], reach[reach["twin"]]
    out["binding"] = analysis.binding_shares(one["binding"].merge(keep))
    if two:
        labels = large()
        out["gains"] = analysis.window_gains(one["ladder"], two["arms"], labels)
        out["hypotheses"] = analysis.hypotheses(
            one["ladder"], two["arms"], out["handoff"], out["per_dataset"]
        )
        table = analysis.join(one["ladder"], two["arms"], labels)
        table["difference"] = table["lora"] - table["frozen"]
        out["first"] = analysis.by_dataset(table, "difference")
        out["first_by_model"] = analysis.first_by_model(one["ladder"], two["arms"], labels)
        out["second"] = analysis.specificity(out["gains"], out["handoff"])
        out["second_views"] = second_views(out)
        out["windows"] = analysis.window_checks(one["ladder"], two["arms"], out["handoff"], labels)
        out["robustness"] = analysis.robustness(one["ladder"], two["arms"], labels)
        out["rerouting"] = analysis.rerouting(two["accessible"], one["ladder"], two["arms"], labels)
        out["decision_training"] = analysis.decision_training(one["ladder"], two["arms"], labels)
    return out


def second_views(views) -> pd.DataFrame:
    """The second contrast under three ways to measure the hand-off."""
    toy = views["controlled_handoffs"].groupby("model")["handoff"].median().reset_index()
    rows = []
    trained = set(views["gains"]["model"])
    for name, found in (
        ("all states the readout reads, real rows", views["handoff"]),
        ("decision token alone, real rows", views["handoff_decision"]),
        ("all states the readout reads, controlled pairs", toy),
    ):
        values = analysis.specificity(views["gains"], found)
        rows.append(
            {
                "hand-off from": name,
                "mean": values.mean() if len(values) else float("nan"),
                "p": analysis.reassigned_handoffs(views["gains"], found),
                "models": int(found.loc[found["model"].isin(trained), "handoff"].notna().sum()),
            }
        )
    return pd.DataFrame(rows)


def experiment0_figures(zero):
    limit = load_config("experiment1")["usable"]["solved"]
    yield figures.gate_matrix(zero["checks"])
    yield figures.competence(zero["solved"], limit)
    yield figures.coverage(zero["coverage"])


def experiment1_figures(one, views):
    released = one["ladder"][~one["ladder"]["twin"]]
    yield figures.depth_curves(one["curves"], one["ladder"])
    yield figures.handoff_curves(one["bridge"], views["recoveries"], views["handoff"])
    yield figures.handoff_depths(
        views["per_dataset"], views["handoff"], views["controlled_handoffs"]
    )
    yield figures.reach_and_handoff(views["reach"], views["handoff"])
    yield figures.site_maps(views["recoveries"])
    yield figures.binding(views["binding"])
    yield figures.frozen_ladder(released)


def experiment2_figures(one, two, views):
    smallest = load_config("experiment2")["smallest_effect"]
    yield figures.effects(views["first"], views["second"], views["hypotheses"], smallest)
    yield figures.first_by_model(views["first_by_model"], smallest)
    yield figures.robustness(views["robustness"])
    yield figures.network_or_readout(one["ladder"], two["arms"])
    yield figures.window_profile(views["gains"], views["handoff"])
    yield figures.accessible_or_expressed(views["rerouting"])
    yield figures.before_and_after(
        one["curves"], two["adapted_curves"], one["bridge"], two["adapted_bridge"]
    )
    yield figures.decision_training(views["decision_training"])
    yield figures.elsewhere(two["elsewhere"])


def synthesis_figures(one, two, views):
    yield figures.depth_story(views["reach"], views["handoff"], views["gains"])
    yield figures.accounts(one["ladder"], two["arms"], large())


def hours(two) -> pd.DataFrame:
    """Measured training time per arm, in GPU hours."""
    spent = two["arms"].assign(arm=two["arms"]["arm"].str.replace(r"\d+", "", regex=True))
    total = spent.groupby(["budget", "arm"])["seconds"].agg(["count", "sum"]).reset_index()
    return total.assign(hours=total.pop("sum") / 3600).rename(columns={"count": "runs"})


def forecast(zero) -> pd.DataFrame:
    """GPU hours of experiments 1 and 2 from the gates' measured speed and the planned rows.

    Scenario using median prompt lengths and the planned window cache. Longer texts, padding,
    model loading, probe fitting and retries can raise the actual cost.
    """
    cover = zero["coverage"].set_index("dataset")
    rows = cover.rename(columns={f"median_tokens_{m}": f"tokens_{m}" for m in cohort.models()})
    used = budget.usage(rows.rename(columns={"classes": "options"}))
    speed = zero["speed"].set_index("model")
    for column in ("read", "train"):
        used[column] /= used["model"].map(speed[f"{column}_tokens_per_second"]) * 3600
    used["hours"] = used["read"] + used["train"]
    table = used.pivot_table(index="model", columns="experiment", values="hours", aggfunc="sum")
    return table.loc[list(cohort.models())].reset_index()


# --------------------------------------------------------------------------- tables
def cohort_table() -> pd.DataFrame:
    parents = cohort.config()["parents"]
    return pd.DataFrame(
        [
            {
                "model": m["label"],
                "readout": m["readout"],
                "attention": m["attention"],
                "group": m["group"],
                "untuned parent": parents[m["parent"]]["repo"],
                "layers": parents[m["parent"]]["layers"],
                "repository": m["repo"],
                "revision": m["revision"][:12],
            }
            for m in cohort.models().values()
        ]
    )


def probe_limits(curves) -> pd.DataFrame:
    """How far the probes can be trusted: more labels, permuted labels and a planted signal."""
    last = curves[(curves["depth"] == curves["model"].map(cohort.layers)) & ~curves["twin"]]
    names = {
        "probe_skill": "all labels",
        "probe_half_skill": "half the labels",
        "shuffled_skill": "permuted labels",
        "planted_share": "planted signal recovered",
    }
    return last.groupby("model", sort=False)[list(names)].mean().rename(columns=names).reset_index()


def reach_check(curves, handoff) -> pd.DataFrame:
    """Where the truth is readable at the end of the text, under two references for "readable"."""
    out = pd.DataFrame({"model": handoff["model"]})
    for of in ("highest", "last"):
        found = analysis.reach_depth(curves[~curves["twin"]], "state_skill", of=of)
        found["reach"] = analysis.share_of_network(found, "reach")
        middle = found.groupby("model")["reach"].median()
        out[f"90% of the {of} value"] = out["model"].map(middle)
    return out.assign(**{"hand-off": analysis.share_of_network(handoff).to_numpy()})


def step_table(ladder, *, twin=False) -> pd.DataFrame:
    """Skill added by each frozen step, with dataset intervals."""
    rows = []
    for labels in sorted(ladder["budget"].unique()):
        table = analysis.steps(ladder, labels, twin=twin)
        for model, part in table.groupby("model", sort=False):
            for step in ("calibration", "readout", "depth", "best_frozen"):
                values = analysis.by_dataset(part, step)
                rows.append(analysis.summarize(values, model=model, budget=labels, step=step))
    return pd.DataFrame(rows)


def chosen_readouts(ladder) -> pd.DataFrame:
    part = ladder[(ladder["method"] == "frozen") & ~ladder["twin"]]
    return pd.crosstab([part["model"], part["budget"]], part["winner"]).reset_index()


def gain_table(ladder, arms) -> pd.DataFrame:
    """Gains over the calibrated model by the readout, the network and both."""
    rows = []
    for labels in sorted(arms.loc[~arms["twin"], "budget"].unique()):
        table = analysis.accounting(ladder, arms, labels)
        for column in ("readout", "frozen", "network", "both", "overlap"):
            values = analysis.by_dataset(table, column)
            rows.append(analysis.summarize(values, budget=labels, change=column))
    return pd.DataFrame(rows)


def moved_handoffs(bridge, adapted) -> pd.DataFrame:
    """Hand-off depth before and after training, paired within model and dataset."""
    keys = ["model", "dataset"]
    before, after = (
        analysis.bridge_handoffs(b[~b["twin"]]).set_index(keys)["handoff"]
        for b in (bridge, adapted)
    )
    paired = pd.concat({"before": before, "after": after}, axis=1).dropna()
    return pd.DataFrame(
        [
            analysis.summarize(
                v["after"] - v["before"],
                model=m,
                before=v["before"].median(),
                after=v["after"].median(),
            )
            for m, v in paired.groupby(level="model", sort=False)
        ]
    ).rename(columns={"mean": "mean change"})


def control_table(arms) -> pd.DataFrame:
    table = analysis.controls(arms)
    return table.pivot(
        index=["dataset", "model", "replicate", "budget"], columns="arm", values="skill"
    ).reset_index()


def training_table(arms) -> pd.DataFrame:
    """How training went: starting points kept, runs stopped early and rates chosen."""
    return (
        arms.assign(kept_start=arms["best_step"] == 0)
        .groupby(["budget", "arm"])
        .agg(
            runs=("skill", "size"),
            kept_start=("kept_start", "mean"),
            stopped=("diverged", "sum"),
            median_rate=("rate", "median"),
        )
        .reset_index()
    )


def claims(one, two, views) -> pd.DataFrame:
    """Every claim of the story with its estimate, interval and verdict."""
    smallest = load_config("experiment2")["smallest_effect"]

    def judge(row, limit, role):
        if role == "descriptive follow-up":
            return "descriptive only"
        if pd.isna(row["mean"]):
            return "not testable"
        tested = role in {"confirmatory", "exploratory"}
        if tested and (pd.isna(row.get("p")) or row["p"] >= 0.05):
            return "open"
        if row["low"] > limit:
            return "suggestive" if role == "exploratory" else "supported"
        return "contradicted" if row["high"] < -limit else "open"

    spec = cohort.models()
    #: The end of the text cannot see the question in these models, so "before" has a meaning.
    blind = [m for m, s in spec.items() if s["attention"] != "bidirectional"]
    #: Their parents have the same readout and the same attention.
    paired = [
        m for m, s in spec.items()
        if s["attention"] == "causal" and not cohort.uses_option_states(s["readout"])
    ]  # fmt: skip

    def wait(reach, twin, names):
        """Share of the network between a truth readable at the end of the text and the hand-off."""
        reach = reach[reach["model"].isin(names)]
        early = reach[reach["curve"] == "state_skill"].groupby(["model", "dataset"])["reach"].mean()
        found = views["per_dataset"]
        found = found[found["model"].isin(names)]
        late = found[found["twin"] == twin].set_index(["model", "dataset"])["handoff"]
        cells = (late - early).loc[late.index]
        cells = cells / cells.index.get_level_values("model").map(cohort.layers)
        return {
            **analysis.summarize(cells.dropna().groupby(level="dataset").mean()),
            "left out": f"{int(cells.isna().sum())} of {len(cells)} cells",
        }

    frozen = analysis.steps(one["ladder"], large())
    change = views["rerouting"]
    tests = views["hypotheses"].set_index("hypothesis").to_dict("index")
    early = (
        "The truth is readable at the end of the text before the hand-off (share of the network)"
    )
    same = ", ".join(spec[m]["label"] for m in paired)
    rows = [
        (f"{early}, all but H2O", "descriptive", wait(views["reach"], False, blind), 0.0),
        (f"{early}, {same}", "reference", wait(views["reach"], False, paired), 0.0),
        (
            f"{early}, untuned parents of these",
            "reference",
            wait(views["parent_reach"], True, paired),
            0.0,
        ),
        (
            "A better readout of the frozen network gains skill",
            "descriptive",
            analysis.summarize(analysis.by_dataset(frozen, "best_frozen")),
            smallest,
        ),
        (
            "H1: on average over these ten models, adapting the network beats the best frozen readout",
            tests["H1"]["role"],
            tests["H1"],
            smallest,
        ),
        (
            "H2: the training gain drops at each model's own hand-off",
            tests["H2"]["role"],
            tests["H2"],
            smallest,
        ),
        (
            "Adaptation makes the truth more linearly accessible",
            "descriptive follow-up",
            analysis.summarize(analysis.by_dataset(change, "accessible")),
            smallest,
        ),
    ]
    return pd.DataFrame(
        [
            {
                "claim": text,
                "role": role,
                **{k: row[k] for k in ("mean", "low", "high", "datasets")},
                "p": row.get("p"),
                "left out": row.get("left out", ""),
                "verdict": judge(row, limit, role),
            }
            for text, role, row, limit in rows
        ]
    )
