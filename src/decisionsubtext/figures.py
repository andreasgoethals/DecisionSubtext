"""Figures of the study. Each function answers one question and returns (figure, name, caption).

Colour has one meaning everywhere. Blue is the model's own answer, orange is what a label-fitted
readout or training finds, green is a second position or condition, and grey is a reference: the
untuned parent, words alone, or zero. Models are panels or rows and never colours. Captions say
what is drawn. Interpretation belongs in the paper.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from decisionlift.reporting import style
from matplotlib.colors import LinearSegmentedColormap

from decisionsubtext import analysis, cohort, finetune

OWN, FOUND, SECOND = "#257de0", "#f47230", "#00b894"
GREY, LIGHT, INK = "#7C858E", "#D5DADF", "#2B2F33"
SHARE = LinearSegmentedColormap.from_list("share", ["#FFFFFF", "#9CC5F4", OWN, "#123F72"])
# Grey, so the blue and orange marks on top keep their meaning.
EFFORT = LinearSegmentedColormap.from_list("effort", ["#FFFFFF", "#8A939C"])
SITES = {
    "fact": "changed fact",
    "state": "end of text",
    "question": "end of question",
    "options": "option tokens",
    "trailing": "after options",
    "readout": "read by readout",
    "rest": "everything else",
    "neutral": "neutral donor",
}
CHECKS = {
    "publisher_gap": "publisher's code, max",
    "publisher_mean_gap": "publisher's code, mean",
    "parent_state_gap": "parent, stock library",
    "repeat_gap": "same batch twice",
    "precision_gap": "BF16 against FP32",
    "batch_gap": "alone against padded",
    "lens_gap": "lens at last depth",
    "patch_gap": "copy every position",
    "stored_gap": "start from stored states",
    "attention_mode": "attention direction",
    "aligned_share": "aligned pairs",
    "usable_tasks": "usable tasks",
    "fast_kernels": "compiled kernels",
    "frozen_start_gap": "untrained adapter",
    "layers_with_gradient": "layers with gradient",
    "overfit_loss_share": "overfit 32 rows, loss",
    "weights_restored": "weights restored",
    "peak_memory_gib": "peak memory, GiB",
}


def render(save, item):
    """Save and show one figure in a notebook."""
    fig, name, caption = item
    save(fig, name, caption)
    plt.show()
    plt.close(fig)


COLUMNS = 5  # panels side by side


def _panels(names, rows=1, height=2.0):
    """`rows` stacked panels per model, five models side by side. Returns axes [row, model].

    Every model keeps its own layer axis. Panels of one row share their vertical axis.
    """
    blocks = -(-len(names) // COLUMNS)
    size = style.WIDTH_FULL, min(4.8, height * rows * blocks)
    columns = min(COLUMNS, len(names))
    fig, grid = plt.subplots(rows * blocks, columns, figsize=size, squeeze=False)
    axes = np.empty((rows, len(names)), dtype=object)
    for ax in grid.flat[:]:
        ax.set_visible(False)
    for j, name in enumerate(names):
        block, column = divmod(j, COLUMNS)
        for i in range(rows):
            ax = axes[i, j] = grid[block * rows + i, column]
            ax.set_visible(True)
            if j:
                ax.sharey(axes[i, 0])
            if column:
                ax.tick_params(labelleft=False)
        axes[0, j].set_title(analysis.models()[name], fontsize=8)
    return fig, axes


def _left(axes, row, text):
    """Label the first panel of every block."""
    for ax in axes[row, ::COLUMNS]:
        ax.set_ylabel(text)


def _depth_axis(ax, model, label=True):
    top = cohort.layers(model)
    ax.set_xlim(0, top)
    ax.set_xticks([0, top // 2, top])
    if label:
        ax.set_xlabel("layers passed")


def _share_axis(ax):
    """One axis for models of different depth."""
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "¼", "½", "¾", "all"])
    ax.set_xlabel("share of the network's layers passed")


def _band(ax, table, colour, label, **line):
    """Mean over datasets with its 95% interval."""
    if table.empty:
        return
    table = table.sort_values("depth")
    ax.fill_between(table["depth"], table["low"], table["high"], color=colour, alpha=0.16, lw=0)
    ax.plot(table["depth"], table["mean"], color=colour, label=label, **{"lw": 1.5, **line})


def _legend(fig, axes, ncols=4):
    found = {}
    for ax in np.ravel(axes):
        for handle, label in zip(*ax.get_legend_handles_labels()):
            found.setdefault(label, handle)
    fig.legend(found.values(), found.keys(), loc="outside lower center", ncols=ncols, fontsize=7)


def _zero(ax, axis="y"):
    draw = ax.axhline if axis == "y" else ax.axvline
    draw(0, color=GREY, lw=0.6, zorder=0)


def _names(frame):
    present = set(frame["model"])
    return [m for m in cohort.models() if m in present]


def _spread(count, width=0.3):
    """Fixed vertical offsets, so dots of equal value stay visible."""
    return np.linspace(-width / 2, width / 2, count) if count > 1 else np.zeros(count)


# --------------------------------------------------------------------------- experiment 0
def gate_matrix(checks):
    """Which measurement is trustworthy, for which model?"""
    names = _names(checks)
    table = checks.set_index(["check", "model"])
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, 4.3))
    for i, check in enumerate(CHECKS):
        for j, model in enumerate(names):
            row = table.loc[(check, model)]
            fill, edge = ("#F3F6F9", "white") if row["passed"] else (FOUND, "white")
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=fill, edgecolor=edge, lw=1.5))
            text = "ok" if row["passed"] else "fails"
            if pd.notna(row["value"]) and check != "attention_mode":
                text = f"{row['value']:.3g}" + ("" if row["passed"] else " (fails)")
            elif check == "attention_mode":
                text = row["note"].removeprefix("early text sees the end of: ")
            elif row["passed"] and check in {"publisher_gap", "publisher_mean_gap"}:
                text = "tokens only"
            elif row["passed"] and check == "stored_gap":
                text = "n/a"
            ax.text(j + 0.5, i + 0.5, text, ha="center", va="center", fontsize=6.5, color=INK)
        limit = table.loc[(check, names[0]), "limit"]
        if pd.notna(limit):
            from decisionsubtext.gates import AT_LEAST

            sign = "≥" if check in AT_LEAST else "≤"
            ax.text(len(names) + 0.08, i + 0.5, f"{sign} {limit:g}", va="center", fontsize=6.5)
    ax.set_xlim(0, len(names) + 0.6)
    ax.set_ylim(len(CHECKS), 0)
    ax.set_xticks(np.arange(len(names)) + 0.5, [analysis.models()[m] for m in names], fontsize=7)
    ax.set_yticks(np.arange(len(CHECKS)) + 0.5, CHECKS.values())
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    caption = (
        "Checks on the real weights, one column per model, with the limit at the right. Gaps are "
        "the largest difference in one option's probability. Orange cells miss their limit."
    )
    return fig, "gate_checks", caption


def competence(solved, limit):
    """On which controlled tasks is there a decision to follow?"""
    names, tasks = _names(solved), list(dict.fromkeys(solved["task"]))
    fig, axes = _panels(names, height=2.1)
    for ax, model in zip(axes[0], names):
        part = solved[solved["model"] == model].set_index("task")["share"]
        good = part >= limit
        y = np.arange(len(tasks))
        colours = [OWN if good[t] else "white" for t in tasks]
        ax.hlines(y, 0, part[tasks], color=LIGHT, lw=1.2, zorder=1)
        ax.scatter(part[tasks], y, s=26, c=colours, edgecolors=OWN, lw=1, zorder=2)
        ax.axvline(limit, color=GREY, lw=0.8, ls="--")
        ax.set(xlim=(0, 1.05), xlabel="share solved", yticks=y, yticklabels=tasks)
        ax.set_xticks([0, 0.5, 1], ["0", ".5", "1"])
        ax.set_ylim(len(tasks) - 0.5, -0.5)
    caption = (
        "Share of controlled items answered correctly. For the first four tasks both prompts of a "
        "pair must be right. Dashed line: the share below which a task is left out for a model "
        "(open markers)."
    )
    return fig, "controlled_competence", caption


def coverage(table):
    """What does the row plan keep, and how long are the prompts?"""
    table = table.sort_values(["kind", "dataset"]).reset_index(drop=True)
    y = np.arange(len(table))
    refused = table[["no text", "control token in text", "too long"]].sum(axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(style.WIDTH_FULL, 3.6), sharey=True)
    tokens = table[[c for c in table if c.startswith("median_tokens_")]]
    axes[0].hlines(y, tokens.min(axis=1), tokens.max(axis=1), color=LIGHT, lw=3)
    axes[0].scatter(tokens.median(axis=1), y, s=16, color=OWN, zorder=3)
    axes[0].set(xlabel="median prompt tokens (bar: range over models)")
    axes[0].set_xlim(left=0)
    axes[1].barh(y, 100 * refused / table["inspected"], color=GREY, height=0.6)
    axes[1].set(xlabel="rows refused, % of rows inspected")
    names = table["dataset"].str.replace("_TEXT_", " ").str.replace("_", " ").str.lower()
    axes[0].set_yticks(y, names, fontsize=6.5)
    axes[0].invert_yaxis()
    caption = (
        "Prompt length and refused rows per dataset. A row is refused when it has no text, spells "
        "a control token, or exceeds the token limit under any of the eight prompt layouts."
    )
    return fig, "row_coverage", caption


# --------------------------------------------------------------------------- experiment 1
def depth_curves(curves, ladder):
    """At which depth is the model's answer there, and at which depth is the truth?"""
    names = _names(curves)
    fig, axes = _panels(names, rows=2, height=1.18)
    budget = ladder["budget"].max()
    for j, model in enumerate(names):
        top, low = axes[0, j], axes[1, j]
        pick = lambda column, twin=False, model=model: (  # noqa: E731
            analysis.curve_summary(curves[curves["model"] == model], column, twin=twin)
        )
        _band(top, pick("raw_agreement"), OWN, "own readout, applied early", ls=":", lw=1.1)
        _band(top, pick("aligned_agreement"), OWN, "own readout after a label-free map")
        _band(top, pick("words_agreement"), GREY, "words predict the model's answer", ls="--", lw=1)
        _band(low, pick("probe_skill"), FOUND, "label-fitted probe, readout tokens")
        _band(low, pick("state_skill"), SECOND, "same probe, end of the text")
        _band(low, pick("probe_skill", twin=True), GREY, "same probe, untuned parent", ls="--")
        part = ladder[(ladder["model"] == model) & ~ladder["twin"] & (ladder["budget"] == budget)]
        level = analysis.by_dataset(part[part["method"] == "calibrated"], "skill").mean()
        low.axhline(level, color=OWN, lw=1, label="own answer, calibrated")
        for ax in (top, low):
            _zero(ax)
        _depth_axis(top, model, label=False)
        _depth_axis(low, model)
        top.set_ylim(-0.25, 1.02)
    _left(axes, 0, "agreement with\nfinal answer")
    _left(axes, 1, "skill on\nthe truth")
    _legend(fig, axes, 3)
    caption = (
        "Reading released models at 17 depths, mean over 18 datasets with 95% dataset "
        "intervals. Top: chance-corrected agreement with the model's own final answer. Bottom: "
        "skill of linear probes fitted on about 800 labels, one minus log loss relative to label "
        "frequencies. Probes at the readout tokens see the decision token, and also the option "
        "tokens for models with a pointer or candidate readout."
    )
    return fig, "depth_curves", caption


def _marker(ax, summary, model):
    row = summary[summary["model"] == model]
    if len(row) and pd.notna(row["handoff"].iloc[0]):
        row = row.iloc[0]
        ax.axvspan(row["low"], row["high"], color=LIGHT, alpha=0.6, lw=0, zorder=0)
        ax.axvline(row["handoff"], color=INK, lw=0.9, zorder=1)


def handoff_curves(bridge, recoveries, summary):
    """Where do the states that the readout reads start to carry the answer?"""
    names = _names(summary)
    fig, axes = _panels(names, height=2.4)
    real = analysis.bridge_curves(bridge[~bridge["twin"]])
    for ax, model in zip(axes[0], names):
        _marker(ax, summary, model)
        part = real[real["model"] == model]
        rows = [
            analysis.summarize(v["recovery"].to_numpy(), depth=d)
            for d, v in part.groupby("depth", sort=False)
        ]
        _band(ax, pd.DataFrame(rows), OWN, "real rows: swap the states the readout reads")
        both = bridge[(bridge["model"] == model) & ~bridge["twin"]]
        if both["site"].nunique() > 1:
            alone = both[both["site"] == "decision"].assign(site="readout")
            curve = analysis.bridge_curves(alone).groupby("depth")["recovery"].mean()
            ax.plot(curve.index, curve, color=OWN, lw=1.2, ls=":",
                    label="real rows: swap the decision token only")  # fmt: skip
        for site, colour, label in (
            ("readout", FOUND, "controlled pairs: same swap"),
            ("rest", SECOND, "controlled pairs: swap everything else"),
            ("neutral", GREY, "controlled pairs: neutral donor"),
        ):
            curve = recoveries[(recoveries["model"] == model) & (recoveries["site"] == site)]
            curve = curve.groupby("depth")["recovery"].mean()
            style_ = {"ls": "--", "lw": 1} if site == "neutral" else {"lw": 1.4}
            ax.plot(curve.index, curve, color=colour, label=label, **style_)
        ax.axhline(0.5, color=LIGHT, lw=0.7, zorder=0)
        _depth_axis(ax, model)
        ax.set_ylim(-0.15, 1.15)
    _left(axes, 0, "share of the\ndonor's answer")
    _legend(fig, axes, 2)
    caption = (
        "Share of the answer that moves when states are copied from another run at one depth. "
        "Zero keeps the original logit difference and one gives the donor's. Vertical line and "
        "band: median hand-off depth over datasets on real rows, with a 95% dataset interval. Pointer "
        "and candidate readouts also read option tokens, so for them swapping the decision token alone "
        "is shown too. In Gemma's last 18 layers, swapping everything else cannot act by design."
    )
    return fig, "handoff_curves", caption


def _shares(summary):
    """Hand-offs and their intervals as shares of each model's own depth."""
    columns = ["handoff", "low", "high"]
    return summary.assign(**{c: analysis.share_of_network(summary, c) for c in columns})


def handoff_depths(per_dataset, summary, controlled):
    """How stable is the hand-off depth over datasets and tasks?"""
    names = _names(summary)
    summary = _shares(summary)
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, 3.4))
    for i, model in enumerate(names):
        part = per_dataset[(per_dataset["model"] == model) & ~per_dataset["twin"]]
        values = analysis.share_of_network(part).dropna().sort_values().to_numpy()
        ax.scatter(
            values, i + _spread(len(values), 0.42), s=9, color=OWN, alpha=0.45, lw=0,
            label="real rows, one dataset" if i == 0 else None,
        )  # fmt: skip
        row = summary.set_index("model").loc[model]
        ax.plot([row["low"], row["high"]], [i, i], color=OWN, lw=2.4, solid_capstyle="round")
        ax.scatter(
            row["handoff"], i, s=42, color=OWN, edgecolor="white", zorder=3,
            label="median and 95% interval" if i == 0 else None,
        )  # fmt: skip
        found = analysis.share_of_network(controlled[controlled["model"] == model]).dropna()
        ax.scatter(
            found, np.full(len(found), i + 0.33), marker="D", s=16, color=FOUND,
            label="controlled task" if i == 0 else None,
        )  # fmt: skip
    ax.set_yticks(range(len(names)), [analysis.models()[m] for m in names], fontsize=8)
    ax.invert_yaxis()
    _share_axis(ax)
    ax.grid(axis="x")
    _legend(fig, [ax], 3)
    caption = (
        "Hand-off depth, the first depth at which the states read by the readout carry half of "
        "the donor's answer. Each blue dot is one dataset with both replicates pooled."
    )
    return fig, "handoff_depths", caption


def site_maps(recoveries):
    """Which tokens carry the answer at which depth?"""
    names = _names(recoveries)
    sites = [s for s in SITES if s in set(recoveries["site"])]
    fig, axes = _panels(names, height=2.3)
    for ax, model in zip(axes[0], names):
        part = recoveries[recoveries["model"] == model]
        depths = np.sort(part["depth"].unique())
        grid = part.groupby(["site", "depth"])["recovery"].mean().unstack()
        grid = grid.reindex(index=sites, columns=depths).to_numpy()
        # The depths are equal steps rounded to whole layers.
        half = depths[-1] / (len(depths) - 1) / 2
        extent = (-half, depths[-1] + half, len(sites) - 0.5, -0.5)
        image = ax.imshow(
            np.ma.masked_invalid(grid), cmap=SHARE, vmin=0, vmax=1, aspect="auto", extent=extent
        )
        ax.set_facecolor("#EEF0F2")
        ax.set_xticks([0, depths[-1] // 2, depths[-1]])
        ax.set_yticks(range(len(sites)), [SITES[s] for s in sites])
        ax.set_xlabel("layers passed")
    fig.colorbar(image, ax=axes, shrink=0.8, pad=0.01, label="share restored")
    caption = (
        "Controlled pairs: share of the answer restored by copying clean states into the changed "
        "run at one site and depth, averaged over the tasks a model can do. Grey: the site has no "
        "token in that prompt layout. The neutral donor differs in an irrelevant fact only."
    )
    return fig, "patch_sites", caption


def binding(shares):
    """Does the decision token carry a meaning or a place in the list?"""
    names = _names(shares)
    fig, axes = _panels(names, height=2.0)
    for ax, model in zip(axes[0], names):
        part = shares[shares["model"] == model].sort_values("depth")
        for column, colour, label in (
            ("base", GREY, "no effect"),
            ("meaning", OWN, "donor's meaning"),
            ("slot", FOUND, "donor's place in the list"),
        ):
            ax.plot(part["depth"], part[column], color=colour, lw=1.5, label=label)
        _depth_axis(ax, model)
        ax.set_ylim(-0.02, 1.02)
    _left(axes, 0, "share of pairs")
    _legend(fig, axes, 3)
    caption = (
        "Winning option after the decision token's state is replaced by one from a run whose "
        "options are rotated and re-keyed, so meaning and place point to different options. Only "
        "pairs that the model solves in both runs. Rev scores options one by one and has no list."
    )
    return fig, "meaning_or_place", caption


def frozen_ladder(ladder):
    """How much does a better readout of the frozen network gain, and do words alone suffice?"""
    methods = {
        "native": ("published", OWN),
        "calibrated": ("calibrated", OWN),
        "readout": ("new linear readout", FOUND),
        "frozen": ("best frozen readout", FOUND),
        "text": ("words alone", GREY),
    }
    names = _names(ladder)
    fig, axes = _panels(names, height=2.5)
    budgets = sorted(ladder["budget"].unique())
    for ax, model in zip(axes[0], names):
        part = ladder[(ladder["model"] == model) & ~ladder["twin"]]
        for i, (method, (_, colour)) in enumerate(methods.items()):
            for shift, budget in zip((0.18, -0.18), budgets):
                found = part[(part["method"] == method) & (part["budget"] == budget)]
                values = analysis.by_dataset(found, "skill")
                row = analysis.summarize(values)
                y, full = i + shift, budget == budgets[-1]
                ax.plot([row["low"], row["high"]], [y, y], color=colour, lw=1.6, alpha=0.6)
                ax.scatter(
                    row["mean"], y, s=22, zorder=3, lw=1.1, edgecolor=colour,
                    color=colour if full else "white",
                )  # fmt: skip
        _zero(ax, "x")
        ax.set_yticks(range(len(methods)), [v[0] for v in methods.values()])
        ax.set_xlabel("skill")
    axes[0, 0].invert_yaxis()
    for budget, face in zip(budgets, ("white", INK)):
        axes[0, 0].scatter([], [], s=22, color=face, edgecolor=INK, label=f"{budget} labels")
    _legend(fig, axes, 2)
    caption = (
        "Skill on held-out rows without changing the network, mean over 18 datasets with 95% "
        "dataset intervals. The best frozen readout is chosen on validation rows among a new "
        "linear readout, an earlier depth, the end of the text, a tuned publisher head and a two-layer "
        "network. The published answer uses no labels, so its two markers differ only in the "
        "reference. For H2O it is the network's own letter probabilities, without the product's "
        "later calibration."
    )
    return fig, "frozen_ladder", caption


def reach_and_handoff(reach, summary):
    """Is the answer available before the readout tokens carry it?"""
    names = _names(summary)
    summary = _shares(summary)
    reach = reach.assign(reach=analysis.share_of_network(reach, "reach"))
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, 3.2))
    for i, model in enumerate(names):
        row = summary.set_index("model").loc[model]
        for key, colour, mark, label in (
            ("state_skill", SECOND, "s", "truth readable at the end of the text"),
            ("probe_skill", FOUND, "o", "truth readable at the readout tokens"),
            ("aligned_agreement", OWN, "o", "own answer readable at the readout tokens"),
        ):
            part = reach[(reach["curve"] == key) & (reach["model"] == model)]
            values = analysis.by_dataset(part.dropna(subset=["reach"]), "reach")
            if len(values):
                ax.scatter(
                    values.median(), i, s=34, marker=mark, color=colour, edgecolor="white",
                    zorder=3, label=label if i == 0 else None,
                )  # fmt: skip
        ax.scatter(
            row["handoff"], i, s=90, marker="|", color=INK, lw=2, zorder=4,
            label="hand-off" if i == 0 else None,
        )  # fmt: skip
    ax.set_yticks(range(len(names)), [analysis.models()[m] for m in names], fontsize=8)
    ax.invert_yaxis()
    ax.grid(axis="both")
    _share_axis(ax)
    _legend(fig, [ax], 2)
    caption = (
        "Median over datasets of the first depth at which each curve reaches 90% of its "
        "highest value, beside the hand-off depth from swapped states."
    )
    return fig, "reach_and_handoff", caption


# --------------------------------------------------------------------------- experiment 2
def effects(first, second, table, smallest):
    """The confirmatory and the exploratory contrast, one dot per dataset."""
    fig, axes = plt.subplots(1, 2, figsize=(style.WIDTH_FULL, 2.6))
    titles = (
        "H1  adapted network − best frozen readout",
        "H2 (exploratory)  drop in gain at the own hand-off",
    )
    kind = analysis.kinds()
    marks = {"yes or no": "o", "choice": "s", "score": "^"}
    rows = table.set_index("hypothesis")
    for ax, values, title, key in zip(axes, (first, second), titles, ("H1", "H2")):
        ax.set_title(title, fontsize=8)
        ax.axvspan(-smallest, smallest, color="#EEF0F2", lw=0, zorder=0)
        _zero(ax, "x")
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("difference in skill")
        if not len(values):
            ax.text(0.5, 0.5, "hand-offs lie within one window:\nnot testable", ha="center",
                    va="center", transform=ax.transAxes, fontsize=8, color=INK)  # fmt: skip
            continue
        ordered = values.sort_values()
        y = np.arange(len(ordered))
        for name, mark in marks.items():
            at = np.array([kind.get(d) == name for d in ordered.index])
            ax.scatter(ordered[at], y[at], s=18, marker=mark, color=OWN, lw=0, label=name)
        row = rows.loc[key]
        ax.plot([row["low"], row["high"]], [-2, -2], color=INK, lw=2, solid_capstyle="round")
        ax.scatter(row["mean"], -2, s=36, color=INK, zorder=3, label="mean and 95% interval")
        ax.text(row["high"], -2, f"  p = {row['p']:.2g}", va="center", fontsize=7)
    _legend(fig, axes, 4)
    caption = (
        "One dot per dataset after averaging replicates and models. Grey zone: differences called "
        "negligible in advance. H2 removes the average effect of each model and of each depth, "
        "then asks how much more the gain drops at the model's own hand-off. H1: exact sign-flip "
        "two-sided test over datasets. H2: one-sided, hand-offs exchanged between the five models on the shared backbone, and an interval that "
        "also measures the hand-offs again."
    )
    return fig, "hypotheses", caption


def first_by_model(table, smallest):
    """Is the average of the first contrast shared by all models?"""
    names = _names(table)
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, 2.7))
    ax.axvspan(-smallest, smallest, color="#EEF0F2", lw=0, zorder=0)
    rows = table.set_index("model").loc[names]
    y = np.arange(len(names))
    ax.hlines(y, rows["low"], rows["high"], color=OWN, lw=2.2, alpha=0.6)
    ax.scatter(rows["mean"], y, s=30, color=OWN, edgecolor="white", zorder=3)
    _zero(ax, "x")
    ax.set_yticks(y, [analysis.models()[m] for m in names], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("adapted network − best frozen readout, in skill")
    caption = (
        "The first contrast for each model, mean over 18 datasets with 95% dataset intervals. The "
        "first five share one backbone and two replicates, the others have one. Grey zone: "
        "differences called negligible in advance. H1 tests the average of these ten models."
    )
    return fig, "first_contrast_by_model", caption


def robustness(table):
    """Does the first contrast depend on one choice?"""
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, 2.9))
    y = np.arange(len(table))
    for kind, line, label in (
        ("95% interval", {"lw": 2.2}, "95% dataset interval"),
        ("range", {"lw": 1.2, "ls": ":"}, "full range"),
    ):
        at = (table["bar"] == kind).to_numpy()
        ax.hlines(y[at], table["low"][at], table["high"][at], color=OWN, label=label, **line)
    ax.scatter(table["mean"], y, s=26, color=OWN, edgecolor="white", zorder=3)
    _zero(ax, "x")
    labels = [f"{r['view']} ({int(r['datasets'])})" for _, r in table.iterrows()]
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("adapted network − best frozen readout")
    _legend(fig, [ax], 2)
    caption = (
        "The first contrast under other choices, with the number of datasets. Dotted bars give the "
        "range over datasets, or over the means that leave one dataset out. One vote per recipe averages "
        "models of the same recipe first. The log loss row is in nats per row, all others in skill."
    )
    return fig, "first_contrast_robustness", caption


def network_or_readout(ladder, arms):
    """With few and with many labels: change the readout, the network, or both?"""
    names = _names(arms[~arms["twin"]])
    fig, axes = _panels(names, height=2.4)
    budgets = sorted(arms["budget"].unique())
    methods = {
        "calibrated": ("calibrated only", GREY, "o"),
        "frozen": ("best frozen readout", FOUND, "o"),
        "lora": ("adapted network", OWN, "o"),
        "lora_readout": ("both, new linear readout", SECOND, "s"),
    }
    for ax, model in zip(axes[0], names):
        for k, (method, (label, colour, mark)) in enumerate(methods.items()):
            means = []
            for i, budget in enumerate(budgets):
                table = analysis.join(ladder, arms, budget)
                table = table.dropna(subset=["lora", "lora_readout"])
                values = analysis.by_dataset(table[table["model"] == model], method)
                row = analysis.summarize(values)
                x = i + (k - 1.5) * 0.08
                means.append((x, row["mean"]))
                ax.plot([x, x], [row["low"], row["high"]], color=colour, lw=1.2, alpha=0.55)
            ax.plot(*zip(*means), color=colour, marker=mark, ms=4.5, lw=1.2, label=label)
        ax.set_xticks(range(len(budgets)), budgets)
        ax.set_xlim(-0.4, len(budgets) - 0.6)
        ax.set_xlabel("labels")
        _zero(ax)
    _left(axes, 0, "skill")
    _legend(fig, axes, 4)
    caption = (
        "Skill on held-out rows with 256 and 2,048 labels, mean over 18 datasets with 95% dataset "
        "intervals. Every arm uses the same labelled rows and starts at the calibrated model. "
        "First replicate only, because the combined arm has no second one."
    )
    return fig, "network_or_readout", caption


def window_profile(gains, summary):
    """Which four layers repay training, and where is the hand-off?"""
    names = _names(gains)
    if not names:
        fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, 1.0))
        ax.axis("off")
        ax.text(0.5, 0.5, "The observed hand-offs did not meet the rule for training windows.",
                ha="center", va="center", fontsize=9, color=INK)  # fmt: skip
        caption = (
            "The rule fixed in advance trains windows only when the hand-offs of the models on the "
            "shared backbone differ by at least four layers."
        )
        return fig, "window_profile", caption
    fig, axes = _panels(names, height=2.2)
    count = finetune.windows(cohort.window_layers())
    for ax, model in zip(axes[0], names):
        _marker(ax, summary, model)
        part = gains[gains["model"] == model]
        for i in range(count):
            row = analysis.summarize(part.groupby("dataset")[f"window{i}"].mean())
            left, right = i * finetune.WINDOW, (i + 1) * finetune.WINDOW
            middle = (left + right) / 2
            ax.plot([left + 0.3, right - 0.3], [row["mean"]] * 2, color=OWN, lw=3)
            ax.plot([middle] * 2, [row["low"], row["high"]], color=OWN, lw=1, alpha=0.6)
        _zero(ax)
        _depth_axis(ax, model)
    _left(axes, 0, "skill gained")
    caption = (
        "Skill gained over the calibrated model by training an adapter in one window of four "
        "layers, with 2,048 labels. Horizontal bars span the trained layers, thin lines are 95% "
        "dataset intervals. Vertical line and band: hand-off depth of the released model. Only the "
        "five models on the shared backbone have windows."
    )
    return fig, "window_profile", caption


def accessible_or_expressed(table):
    """Does training make the truth easier to read, or only make the model say it?"""
    names = _names(table)
    fig, axes = _panels(names, height=1.75)
    limit = 1.08 * np.nanmax(np.abs(table[["accessible", "expressed"]].to_numpy()))
    for ax, model in zip(axes[0], names):
        part = table[table["model"] == model]
        cells = part.groupby("dataset")[["accessible", "expressed"]].mean()
        ax.plot([-limit, limit], [-limit, limit], color=LIGHT, lw=0.8, zorder=0)
        _zero(ax)
        _zero(ax, "x")
        ax.scatter(cells["accessible"], cells["expressed"], s=13, color=OWN, alpha=0.6, lw=0)
        ax.scatter(*cells.mean(), s=46, color=FOUND, edgecolor="white", zorder=3)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit))
        ax.set_aspect("equal")
    axes[0, -1 - (len(names) - 1) % COLUMNS // 2].set_xlabel(
        "change in skill of a fresh linear readout"
    )
    _left(axes, 0, "change in the\nmodel's own skill")
    caption = (
        "Effect of adapting the network, one dot per dataset and the mean in orange. Horizontal: a "
        "fresh linear readout of the final states, where the released and the adapted side have "
        "used the same labels. Vertical: the model's own calibrated answer. Grey: equality."
    )
    return fig, "accessible_or_expressed", caption


def before_and_after(curves, adapted, bridge, adapted_bridge):
    """Does training move the depth at which the answer appears?"""
    names = _names(adapted)
    fig, axes = _panels(names, rows=2, height=1.18)
    one, two = (analysis.bridge_curves(b[~b["twin"]]) for b in (bridge, adapted_bridge))
    for j, model in enumerate(names):
        for frame, moved, colour, label in (
            (curves[~curves["twin"]], one, GREY, "released"),
            (adapted, two, OWN, "after adapting the whole network"),
        ):
            table = analysis.curve_summary(frame[frame["model"] == model], "probe_skill")
            _band(axes[0, j], table, colour, label)
            part = moved[moved["model"] == model]
            rows = [analysis.summarize(v["recovery"], depth=d) for d, v in part.groupby("depth")]
            _band(axes[1, j], pd.DataFrame(rows), colour, label)
        _zero(axes[0, j])
        axes[1, j].set_ylim(-0.15, 1.15)
        _depth_axis(axes[0, j], model, label=False)
        _depth_axis(axes[1, j], model)
    _left(axes, 0, "probe skill")
    _left(axes, 1, "share of the\ndonor's answer")
    _legend(fig, axes, 2)
    caption = (
        "Experiment 1's measurements before and after training on 2,048 labels. Top: skill of "
        "probes fitted on rows that neither network was trained on. Bottom: share of the answer "
        "moved by swapping the readout's states between real rows. Bands: 95% dataset intervals."
    )
    return fig, "before_and_after", caption


def decision_training(table):
    """Is a released decision model still ahead of its parent once both get labels?"""
    names = _names(table)
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, 2.4))
    for i, model in enumerate(names):
        part = table[table["model"] == model]
        for shift, column, colour, label in (
            (-0.2, "calibrated", GREY, "calibrated only"),
            (0.0, "frozen", FOUND, "best frozen readout"),
            (0.2, "lora", OWN, "adapted network"),
        ):
            row = analysis.summarize(part.groupby("dataset")[column].mean())
            ax.plot([row["low"], row["high"]], [i + shift] * 2, color=colour, lw=1.6, alpha=0.6)
            name = label if i == 0 else None
            ax.scatter(row["mean"], i + shift, s=28, color=colour, edgecolor="white",
                       zorder=3, label=name)  # fmt: skip
    _zero(ax, "x")
    ax.set_yticks(range(len(names)), [analysis.models()[m] for m in names], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("released decision model − untuned parent, in skill")
    _legend(fig, [ax], 3)
    caption = (
        "Advantage of a released model over its untuned parent when both read the same prompt and "
        "use the same 2,048 labels, mean and 95% dataset interval. Pointer and candidate models "
        "are absent because their parents have no readout for this prompt. H2O and Strands-E4B read in both "
        "directions and their parents do not, so those two rows mix training with attention."
    )
    return fig, "decision_training", caption


def elsewhere(table):
    """What does adapting to one dataset do to answers on others?"""
    names = _names(table)
    table = table.assign(change=table["adapted_loss"] - table["released_loss"])
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, 3.0))
    for i, model in enumerate(names):
        cells = table[table["model"] == model].groupby("dataset")["change"].mean()
        ax.scatter(cells, i + _spread(len(cells)), s=12, color=OWN, alpha=0.5, lw=0)
        row = analysis.summarize(cells)
        ax.plot([row["low"], row["high"]], [i, i], color=INK, lw=2, solid_capstyle="round")
        ax.scatter(row["mean"], i, s=30, color=INK, zorder=3)
    _zero(ax, "x")
    ax.set_yticks(range(len(names)), [analysis.models()[m] for m in names], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("change in log loss on two other datasets (nats)")
    caption = (
        "Each dot is a network adapted to one dataset and asked about two others in the published "
        "format, without new labels. Positive values are worse than the released model."
    )
    return fig, "other_datasets", caption


# --------------------------------------------------------------------------- synthesis
def depth_story(reach, summary, gains):
    """One line per model: when is the answer readable, when is it handed over, what repays training?"""
    names = _names(summary)
    count = finetune.windows(cohort.window_layers())
    summary = _shares(summary)
    reach = reach.assign(reach=analysis.share_of_network(reach, "reach"))
    width = 1 / count
    fig, ax = plt.subplots(figsize=(style.WIDTH_FULL, 3.9))
    columns = [f"window{i}" for i in range(count)]
    means = gains.reindex(columns=["model", *columns]).groupby("model")[columns].mean()
    top = max(float(means.to_numpy(float).max(initial=0)), 1e-6)
    for i, model in enumerate(names):
        for k in range(count if model in means.index else 0):
            gain = means.loc[model, f"window{k}"]
            value = max(0.0, gain) / top
            ax.add_patch(
                plt.Rectangle((k * width + 0.003, i - 0.32), width - 0.006, 0.64,
                              facecolor=EFFORT(value), edgecolor=GREY if gain < 0 else LIGHT,
                              hatch="////" if gain < 0 else None, lw=0.6)
            )  # fmt: skip
        row = summary.set_index("model").loc[model]
        if pd.notna(row["handoff"]):
            ax.plot([row["handoff"]] * 2, [i - 0.42, i + 0.42], color=INK, lw=2.2, zorder=4,
                    label="hand-off" if i == 0 else None)  # fmt: skip
        for key, colour, label in (
            ("probe_skill", FOUND, "truth readable"),
            ("aligned_agreement", OWN, "own answer readable"),
        ):
            part = reach[(reach["curve"] == key) & (reach["model"] == model)].dropna()
            if len(part):
                x = analysis.by_dataset(part, "reach").median()
                ax.scatter(x, i, s=36, color=colour, edgecolor="white", zorder=5,
                           label=label if i == 0 else None)  # fmt: skip
    ax.set_yticks(range(len(names)), [analysis.models()[m] for m in names], fontsize=8)
    ax.set_ylim(len(names) - 0.4, -0.6)
    _share_axis(ax)
    bar = plt.cm.ScalarMappable(cmap=EFFORT)
    bar.set_clim(0, top)
    fig.colorbar(
        bar, ax=ax, shrink=0.8, pad=0.01, label="skill gained by training\nthese four layers"
    )
    _legend(fig, [ax], 3)
    caption = (
        "All depth measurements on one axis. Cells: mean skill gained by adapting only these four "
        "layers, hatched where training lost skill, for the five models on the shared backbone. Dots: median depth at which a curve reaches 90% of its highest value. Line: median "
        "hand-off depth on real rows."
    )
    return fig, "depth_story", caption


def accounts(ladder, arms, budget):
    """From label frequencies to the adapted network: which step adds what, per question type?"""
    table = analysis.join(ladder, arms, budget)
    kind = analysis.kinds()
    table["kind"] = table["dataset"].map(kind).fillna("other")
    names = list(dict.fromkeys(kind[d] for d in kind if d in set(table["dataset"]))) or ["other"]
    steps = {
        "native": ("published answer", GREY),
        "calibrated": ("+ calibration", GREY),
        "frozen": ("+ best frozen readout", FOUND),
        "lora": ("adapted network", OWN),
    }
    fig, axes = plt.subplots(
        1, len(names), figsize=(style.WIDTH_FULL, 2.4), sharey=True, sharex=True, squeeze=False
    )
    for ax, name in zip(axes[0], names):
        part = table[table["kind"] == name]
        for i, (column, (_, colour)) in enumerate(steps.items()):
            values = analysis.by_dataset(part, column)
            ax.scatter(values, i + _spread(len(values)), s=10, color=colour, alpha=0.45, lw=0)
            row = analysis.summarize(values)
            ax.plot([row["low"], row["high"]], [i, i], color=colour, lw=2.2)
            ax.scatter(row["mean"], i, s=34, color=colour, edgecolor="white", zorder=3)
        ax.set_title(f"{name} ({part['dataset'].nunique()})", fontsize=8)
        ax.set_xlabel("skill")
        _zero(ax, "x")
    axes[0, 0].set_yticks(range(len(steps)), [v[0] for v in steps.values()])
    axes[0, 0].invert_yaxis()
    caption = (
        f"Skill with {budget:,} labels by question type, averaged over the ten models. Small dots "
        "are datasets, large dots means with 95% dataset intervals. For score questions the "
        "published options describe strength of evidence while labels are training quantiles, so "
        "the published answer is scored on a scale it was never told. For H2O the published answer "
        "is the network's own letter probabilities, before the product's calibration."
    )
    return fig, "accounts_by_question_type", caption


def beside_decisionlift(table, tests):
    """Do models help a tabular predictor less where they hold more than they say?"""
    columns = {
        "said": "skill of the calibrated answer",
        "held": "held beyond the answer",
        "learnable": "learnable beyond that",
    }
    marks = dict(zip(_names(table), "os^D"))
    fig, axes = plt.subplots(1, 3, figsize=(style.WIDTH_FULL, 2.7), sharey=True, squeeze=False)
    found = tests.set_index("quantity")
    tested = found.loc["held, given said"]
    for ax, (column, label) in zip(axes[0], columns.items()):
        for model, mark in marks.items():
            part = table[table["model"] == model]
            ax.scatter(part[column], part["lift"], s=16, marker=mark, color=OWN, alpha=0.55, lw=0,
                       label=analysis.models()[model])  # fmt: skip
        row = found.loc[column]
        ax.set_title(f"rank correlation {row['correlation']:.2f}", fontsize=8)
        ax.set_xlabel(label)
        _zero(ax)
        _zero(ax, "x")
    axes[0, 0].set_ylabel("DecisionLift: gain for\na tabular predictor")
    _legend(fig, axes, 4)
    result = (
        f"{tested['correlation']:.2f}, p = {tested['p']:.2g}"
        if pd.notna(tested["p"])
        else "not testable with incomplete or constant ranks"
    )
    caption = (
        "The four models with the same released weights in both studies, one mark per dataset. "
        "Vertical: DecisionLift's published gain, averaged over its four predictors. Horizontal: "
        "this study's skill of the answer, what a better frozen readout adds, and what adapting the "
        "network adds. Correlations are taken within a model and averaged. The middle quantity "
        "contains the left one with a minus sign, so only its correlation given the left one is "
        f"tested: {result}, datasets exchanged within a "
        "question type. Both studies share rows and labels. Exploratory."
    )
    return fig, "beside_decisionlift", caption
