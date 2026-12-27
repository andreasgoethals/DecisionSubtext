"""What the plan costs: prompts read and trained on, counted from the task lists.

    python -m decisionsubtext.budget          GPU hours per model under three assumed speeds

Before the gates have run, speeds are assumptions, listed here. Prompt sizes were measured.
Afterwards `report.forecast` uses the measured speeds and the lengths of the planned rows.
"""

from __future__ import annotations

import pandas as pd

from decisionsubtext import cohort, finetune, study
from decisionsubtext.config import load_config

#: Measured on 300 real rows of each dataset: median characters of the text, of a whole prompt (mean
#: over Kev, Nox, Intern and H2O) and of one of Rev's prompts, and the number of options.
ROWS = {
    "BIN_TEXT_FAKE_JOB_POSTING": (1123, 2540, 2429, 2),
    "BIN_TEXT_JIGSAW_TOXICITY": (211, 1441, 1333, 2),
    "BIN_TEXT_KICKSTARTER_FUNDING": (202, 1585, 1473, 2),
    "MUL_TEXT_DATA_SCIENTIST_SALARY": (222, 2503, 2021, 6),
    "MUL_TEXT_MICHELIN_RESTAURANTS": (953, 3174, 2695, 5),
    "MUL_TEXT_PRODUCT_SENTIMENT": (107, 1674, 1425, 4),
    "MUL_TEXT_US_ACCIDENTS": (87, 1960, 1663, 4),
    "MUL_TEXT_WINE_REVIEW": (251, 4328, 2562, 30),
    "MUL_TEXT_WOMEN_CLOTHING_REVIEW": (321, 1814, 1558, 5),
    "REG_TEXT_BABIES_PRICES": (71, 2520, 1374, 9),
    "REG_TEXT_BOOK_PRICE": (1011, 3572, 2420, 9),
    "REG_TEXT_BOOK_READABILITY": (1055, 3614, 2464, 9),
    "REG_TEXT_MERCARI_MARKETPLACE": (165, 2829, 1673, 9),
    "REG_TEXT_MONTGOMERY_SALARIES": (65, 2580, 1435, 9),
    "REG_TEXT_ROTTEN_TOMATOES": (572, 3504, 2328, 9),
    "REG_TEXT_SCIMAGOJR_IMPACT": (214, 3104, 1936, 9),
    "REG_TEXT_VANCOUVER_SALARIES": (31, 2488, 1344, 9),
    "REG_TEXT_VIDEO_GAMES_SALES": (34, 2468, 1324, 9),
}
CHARACTERS = 4.2  # per token of English text, assumed
#: Assumed for a 4B model on one H200: tokens per second, seconds that a training step takes
#: however short it is, and minutes per dataset task for loading, probe fits and writing.
SPEEDS = {
    "fast": {"read": 50e3, "train": 14e3, "step": 0.15, "task": 3},
    "expected": {"read": 25e3, "train": 7e3, "step": 0.30, "task": 7},
    "slow": {"read": 10e3, "train": 3e3, "step": 0.60, "task": 15},
}
#: Cost of one token relative to a 4B model of the shared backbone.
SIZE = {"base": 1, "instruct": 1, "base9": 2.3, "instruct9": 2.3, "base2": 0.5, "qwen3": 2.0}
SIZE |= {"gemma": 1.4}
PAIR_TOKENS = 220  # a controlled prompt


def assumed() -> pd.DataFrame:
    """Mean tokens per prompt and options per dataset. Long texts lift the mean above the median."""
    rows = {
        d: ((whole + 0.4 * text) / CHARACTERS, (rev + 0.4 * text) / CHARACTERS, k)
        for d, (text, whole, rev, k) in ROWS.items()
    }
    names = ["tokens", "tokens_rev", "options"]
    return pd.DataFrame.from_dict(rows, orient="index", columns=names)


def _parent(name):
    return cohort.config()["parents"][cohort.models()[name]["parent"]]


def _patches(pairs, name):
    """Prompts read by `trace.patch_pairs`."""
    sites = len(cohort.SITES) - (not cohort.uses_option_states(cohort.models()[name]["readout"]))
    return pairs * (5 + sites * len(cohort.depths(cohort.layers(name))))


def usage(rows) -> pd.DataFrame:
    """Tokens read, tokens trained on and training steps per task, in units of whole networks.

    `rows` is indexed by dataset with `options` and either `tokens` or one `tokens_<model>` each.
    """
    one, two = load_config("experiment1"), load_config("experiment2")
    plan, sizes = two["training"], cohort.config()["rows"]
    reads = sum(sizes[p] for p in ("fit", "select", "probe", "test"))
    trials = len(plan["rates"]) if len(plan["rates"]) > 1 else 0
    out = []

    def add(stage, task, read, train=0.0, steps=0):
        who = {"experiment": study.OWNER[stage], "stage": stage, "model": task["model"]}
        out.append({**who, "read": read, "train": train, "steps": steps})

    for task in study.tasks()["controlled"]:
        name, swaps = task["model"], len(cohort.depths(cohort.layers(task["model"]))) + 3
        pairs = 4 * one["controlled"]["pairs"]
        prompts = _patches(pairs, name) + pairs * swaps
        prompts += 0 if task["twin"] else _patches(4 * two["after_training"]["pairs"], name)
        isolated = cohort.models()[name]["readout"] == "isolated"
        add("controlled", task, prompts * PAIR_TOKENS * (4 if isolated else 1))
    for stage in ("trace", "adapt", "windows"):
        for task in study.tasks()[stage]:
            name, row = task["model"], rows.loc[task["dataset"]]
            kind, length = cohort.models()[name]["readout"], row.get(f"tokens_{name}")
            length = row["tokens"] if length is None else length
            passes = row["options"] if kind == "isolated" else 1
            depths = len(cohort.depths(cohort.layers(name)))
            swaps = one["bridge"]["pairs"] * depths * (1 + cohort.uses_option_states(kind))
            if stage == "trace":
                add(stage, task, (reads + swaps) * length * passes)
                continue
            # Twins and windows read only the rows that place the start.
            prompts = (
                sizes["fit"] + sizes["select"] if task["twin"] or stage == "windows" else reads
            )
            train, steps = 0.0, 0
            kept = sizes["fit"] + sizes["select"] + sizes["test"]
            residual_bytes = 4 if name == "rev" and not task["twin"] else 2
            stored = kept * length * passes * _parent(name)["width"] * residual_bytes / 2**30
            resumed = stage == "windows" and stored <= plan["stored_gib"]
            layers = cohort.layers(name)
            if resumed:
                # One pass through the layers under the last window, for each run over the windows.
                rounds = len(study.arms(task, stage)) / two["windows"]["count"]
                prompts += kept * rounds * (1 - finetune.WINDOW / layers)
            for budget, arm in study.arms(task, stage):
                size, bare = sizes["budgets"][budget], arm.partition("-")[0]
                epochs = [plan["trial_epochs"]] * trials + [plan["epochs"]]
                taken = [finetune.step_count(plan, size["fit"], e) for e in epochs]
                if trials and taken[0] == taken[-1]:
                    taken = taken[:-1]  # the best trial is the final run
                # The share of the network that runs. Lower layers come from stored states.
                share = 1 - finetune.arm_layers(bare, layers)[0] / layers if resumed else 1
                checks = sum(-(-n // max(1, n // plan["evaluations"])) for n in taken)
                prompts += share * (checks * size["select"] + sizes["test"])
                limit = plan["isolated_options"]["window" if "window" in arm else "network"]
                train += share * sum(taken) * plan["batch"] * length * min(limit, passes)
                steps += share * sum(taken)
            total = prompts * length * passes
            if stage == "adapt" and not task["twin"]:
                after = two["after_training"]
                total += (sizes["probe"] + sizes["test"] + swaps) * length * passes
                total += 2 * after["elsewhere"] * after["elsewhere_rows"] * length * passes
                isolated = 4 if kind == "isolated" else 1
                total += _patches(4 * after["pairs"], name) * PAIR_TOKENS * isolated
            add(stage, task, total, train, steps)
    return pd.DataFrame(out)


def hours(speed="expected", rows=None) -> pd.DataFrame:
    """GPU hours per model and stage under one of the assumed speeds."""
    table, s = usage(assumed() if rows is None else rows), SPEEDS[speed]
    parent = table["model"].map(lambda m: cohort.models()[m]["parent"])
    size, deep = parent.map(SIZE), table["model"].map(cohort.layers) / cohort.window_layers()
    seconds = size * (table["read"] / s["read"] + table["train"] / s["train"])
    seconds += table["steps"] * s["step"] * deep + 60 * s["task"]
    table["hours"] = seconds / 3600
    return table.pivot_table(
        index="model", columns="stage", values="hours", aggfunc="sum", fill_value=0
    ).loc[list(cohort.models())]


def main():
    tables = {k: hours(k) for k in SPEEDS}
    out = tables["expected"].assign(**{k: v.sum(axis=1) for k, v in tables.items()})
    out.loc["total"] = out.sum()
    print(out.round(0).astype(int).to_string())


if __name__ == "__main__":
    main()
