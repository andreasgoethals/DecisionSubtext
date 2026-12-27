"""Exports with invented numbers of the right shape. They test figures and never leave the tests."""

import itertools

import numpy as np
import pandas as pd

from decisionsubtext import analysis, cohort, config, gates, study

#: In layers of the model itself.
HANDOFF = {"kev": 18.0, "nox": 21.0, "intern": 24.0, "rev": 14.0, "h2o": 22.0}
HANDOFF |= {"kev9": 19.0, "kev8": 25.0, "nimble": 23.0, "strands": 13.0, "gemma": 26.0}
DEPTHS = {m: np.array(cohort.depths(cohort.layers(m))) for m in cohort.models()}
SCORABLE = ("intern", "rev", "h2o", "nimble", "gemma")


def _sigmoid(depth, middle, slope=1.6):
    x = 1 / (1 + np.exp(-(depth - middle) / slope))
    return x * (depth > 0)


def experiment0():
    rng = np.random.default_rng(0)
    limits = config.load_config("experiment0")["gates"]["limits"]
    checks = []
    for m, c in itertools.product(cohort.models(), gates.MODEL_CHECKS):
        limit = limits.get(c)
        value = (
            None
            if limit is None
            else limit * (1.0 if c in gates.AT_LEAST else rng.uniform(0.1, 0.9))
        )
        passed = not (m == "h2o" and c == "batch_gap")
        value = 0.041 if not passed else value
        if m == "h2o" and c.startswith("publisher"):
            value = None
        note = "looks ahead" if m == "h2o" else "left to right"
        checks.append(dict(model=m, check=c, value=value, limit=limit, passed=passed, note=note))
    tasks = ["lookup", "compare", "chain", "update", "yes or no", "counting"]
    solved = [
        dict(model=m, task=t, share=rng.uniform(0.35, 1)) for m in cohort.models() for t in tasks
    ]
    cover = [
        {"dataset": d, "kind": k, "rows": 9000, "inspected": 4200, "classes": 9, "no text": 3,
         "control token in text": 1, "too long": int(rng.integers(0, 300)), "fit": 1792,
         "select": 256, "probe": 1024, "test": 900,
         **{f"median_tokens_{m}": rng.uniform(200, 700) for m in cohort.models()}}
        for d, k in analysis.kinds().items()
    ]  # fmt: skip
    speed = [
        dict(model=m, read_tokens_per_second=9e4, train_tokens_per_second=9e3, stress_tokens=3070)
        for m in cohort.models()
    ]
    return {k: pd.DataFrame(v) for k, v in
            dict(checks=checks, solved=solved, coverage=cover, speed=speed).items()}  # fmt: skip


def _bridge(m, twin, d, r, rng, shift=0.0):
    rows = []
    for pair in range(24):
        low, high = -rng.uniform(1, 4), rng.uniform(1, 4)
        for depth, share in zip(DEPTHS[m], _sigmoid(DEPTHS[m], HANDOFF[m] + shift)):
            gap = low + (high - low) * share + rng.normal(0, 0.1)
            row = dict(pair=str(pair), depth=depth, gap=gap, clean_gap=high, corrupt_gap=low,
                       flipped=gap > 0, model=m, twin=twin, dataset=d, replicate=r)  # fmt: skip
            rows.append({**row, "site": "readout"})
            if m not in SCORABLE:
                rows.append({**row, "site": "decision", "gap": low + 0.8 * (gap - low)})
    return rows


def _curve(m, twin, d, r, rng, level, shift=0.0):
    h, depths = HANDOFF[m] + shift, DEPTHS[m]
    own = not twin or m in SCORABLE
    noise = lambda: rng.normal(0, 0.02, len(depths))  # noqa: E731
    table = pd.DataFrame({"depth": depths})
    table["raw_agreement"] = _sigmoid(depths, h + 6) + noise() if own else np.nan
    table["aligned_agreement"] = _sigmoid(depths, h - 1) + noise() if own else np.nan
    table["words_agreement"] = 0.3 if own else np.nan
    scale = level * (0.7 if twin else 1.0)
    for name, middle in (
        ("probe", h - 4),
        ("probe_half", h - 4),
        ("state", h - 10),
        ("question", h - 8),
    ):
        table[f"{name}_skill"] = scale * _sigmoid(depths, middle, 3) + noise() / 2
    table["planted_share"], table["shuffled_skill"] = 0.4, -0.001
    return table.assign(model=m, twin=twin, dataset=d, replicate=r).to_dict("records")


def experiment1():
    rng = np.random.default_rng(1)
    difficulty = {d: rng.uniform(0.08, 0.5) for d in analysis.kinds()}
    ladder, curves, bridge = [], [], []
    for t in study.tasks()["trace"]:
        m, twin, d, r = t.values()
        level = difficulty[d] * (0.7 if twin else 1)
        curves += _curve(m, twin, d, r, rng, difficulty[d])
        if not twin or m in SCORABLE:
            bridge += _bridge(m, twin, d, r, rng)
        for budget, extra in ((256, 0.0), (2048, 0.04)):
            values = dict(prior=0.0, native=level - 0.2, calibrated=level, readout=level + extra,
                          depth=level + extra, evidence=level + extra, pooled=level + extra, mixed=level + extra + 0.015, mlp=level + extra, frozen=level + extra + 0.01,
                          text=0.7 * level)  # fmt: skip
            if twin:
                values.pop("text"), values.pop("mixed")
            if twin and m not in SCORABLE:
                values.pop("native"), values.pop("calibrated")
            for method, v in values.items():
                v = v + rng.normal(0, 0.01) * (method != "prior")
                ladder.append({**t, "budget": budget, "method": method, "skill": v, "skill_far": v,
                               "loss": 1 - v, "accuracy": 0.5, "select_loss": 1 - v,
                               "auc": 0.5 + v / 2, "spearman": v,
                               "winner": "mlp" if method == "frozen" else None})  # fmt: skip
    facts, patched, binding = [], [], []
    for m, task, pair in itertools.product(
        cohort.models(), ("lookup", "compare", "chain", "update"), range(24)
    ):
        right = task != "chain" or m != "rev"
        base = dict(task=task, pair=pair, model=m, twin=False)
        facts.append({**base, "aligned": pair > 1, "clean_correct": right, "corrupt_correct": right,
                      "clean_gap": 3.0, "corrupt_gap": -3.0})  # fmt: skip
        s = _sigmoid(DEPTHS[m], HANDOFF[m] - 1 + (task == "chain") * 2)
        curve = {"readout": s, "rest": 1 - s, "fact": 1 - _sigmoid(DEPTHS[m], 8), "neutral": 0 * s,
                 "state": 0.1 * s * (1 - s), "question": 0.6 * s * (1 - s), "options": 0.2 * s,
                 "trailing": 1.2 * s * (1 - s)}  # fmt: skip
        for site, v in curve.items():
            for depth, x in zip(DEPTHS[m], v):
                patched.append({**base, "site": site, "depth": depth, "gap": -3 + 6 * x,
                                "flipped": x > 0.5, "left": False})  # fmt: skip
        if m != "rev":
            for depth, x in zip(DEPTHS[m], s):
                win = (
                    "base"
                    if rng.random() > x
                    else ("meaning" if depth < 26 and m != "h2o" else "slot")
                )
                binding.append({**base, "depth": depth, "both_correct": True, "winner": win})
    out = dict(
        ladder=ladder, curves=curves, bridge=bridge, facts=facts, patched=patched, binding=binding
    )
    frames = {k: pd.DataFrame(v) for k, v in out.items()}
    return {**frames, "check_facts": frames["facts"], "check_recovery": pd.DataFrame()}


def experiment2(one):
    rng = np.random.default_rng(2)
    level = one["ladder"].query("method == 'calibrated'").set_index(
        ["model", "twin", "dataset", "replicate", "budget"]
    )["skill"]  # fmt: skip
    arms, curves, bridge, reach, other = [], [], [], [], []
    for stage, t in [(s, t) for s in ("adapt", "windows") for t in study.tasks()[s]]:
        m, twin, d, r = t.values()
        for budget, arm in study.arms(t, stage):
            start = level[m, twin, d, r, budget]
            gain = {"lora": 0.09, "lora_readout": 0.10}.get(arm.split("-")[0], 0.0)
            if arm == "lora-shuffled":
                gain = -start
            if arm.startswith("window"):
                gain = 0.07 * np.exp(-((int(arm[6]) * 4 + 4 - HANDOFF[m]) ** 2) / 60)
            v = start + gain * (budget / 2048) ** 0.4 + rng.normal(0, 0.012)
            arms.append({**t, "budget": budget, "arm": arm, "skill": v, "skill_far": v, "loss": 1 - v,
                         "seconds": 600.0, "best_step": 300, "rate": 1e-4, "diverged": False})  # fmt: skip
        if twin or stage == "windows":
            continue
        curves += _curve(m, twin, d, r, rng, 0.35, shift=-1)
        bridge += _bridge(m, twin, d, r, rng, shift=-1)
        for network, v in (("released", 0.3), ("released_probe_rows", 0.28), ("adapted", 0.33)):
            reach.append({**t, "budget": 2048, "arm": "lora", "network": network,
                          "skill": v + rng.normal(0, 0.03)})  # fmt: skip
        other.append({**t, "released_loss": 1.0, "adapted_loss": 1 + rng.normal(0.1, 0.1)})
    out = dict(
        arms=arms, adapted_curves=curves, adapted_bridge=bridge, accessible=reach, elsewhere=other
    )
    return {k: pd.DataFrame(v) for k, v in out.items()}
