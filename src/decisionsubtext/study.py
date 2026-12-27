"""Every task of the study, its identity and its execution. The same code runs locally on toys.

    gate        one per model                          experiment 0
    controlled  one per model, plus the untuned twins
                that have a native readout             experiment 1
    trace       model x dataset x replicate            experiment 1
    adapt       model x dataset x replicate, and the
                twins that have a native readout       experiment 2
    windows     the eight depth windows of the models
                on the shared backbone                 experiment 2

What a task computes depends on prepared rows and weights only, never on another result. One rule
decides whether `windows` runs at all: experiment 1 must find hand-offs that differ by at least one
window (`window_rule`). Otherwise H2 cannot be tested, and the runs would be wasted. The rule reads
hand-offs and never a gain.
"""

from __future__ import annotations

import contextlib
import functools
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from decisionlift.core.utils.serialization import digest

from decisionsubtext import (
    analysis,
    benchmark,
    bundles,
    cohort,
    controlled,
    decoder,
    finetune,
    gates,
    readouts,
    rows,
    trace,
)
from decisionsubtext.config import git_state, load_config, study_versions

STAGES = ("gate", "controlled", "trace", "adapt", "windows")
OWNER = {
    "gate": "experiment0",
    "controlled": "experiment1",
    "trace": "experiment1",
    "adapt": "experiment2",
    "windows": "experiment2",
}


@dataclass
class Data:
    """One dataset as the study sees it. `values` holds raw targets for every row."""

    dataset_id: str
    kind: str
    requests: object  # row -> Request
    texts: object  # row -> str, for the word baseline
    values: np.ndarray
    classes: list | None
    parts: dict  # replicate -> parts
    nearest: dict = field(
        default_factory=dict
    )  # replicate -> similarity of each test row to training


@dataclass
class Site:
    """Where a run finds its inputs and puts its results."""

    root: Path
    load_model: object  # (name, twin) -> DecisionModel
    load_data: object  # dataset_id -> Data
    inputs: dict = field(default_factory=dict)  # digests of rows and weights
    device: str = "cuda"


def datasets() -> list[str]:
    return sorted(e["id"] for e in benchmark.selected_datasets())


@functools.lru_cache(maxsize=1)
def tasks() -> dict[str, list[dict]]:
    """Deterministic task lists. An array index always means the same task."""
    names = list(cohort.models())
    own = {n: cohort.group(n)["replicates"] for n in names}
    twins = dict.fromkeys(names, load_config("experiment1")["twins"]["replicates"])
    trained = dict.fromkeys(names, load_config("experiment2")["twins"]["replicates"])
    scorable = [n for n in names if not cohort.uses_option_states(cohort.models()[n]["readout"])]
    return {
        "gate": [{"model": m} for m in names],
        "controlled": [{"model": m, "twin": False} for m in names]
        + [{"model": m, "twin": True} for m in scorable],
        "trace": [
            {"model": m, "twin": twin, "dataset": d, "replicate": r}
            for twin, reps in ((False, own), (True, twins))
            for m in names
            for d in datasets()
            for r in reps[m]
        ],
        "adapt": [
            {"model": m, "twin": twin, "dataset": d, "replicate": r}
            for twin, chosen, reps in ((False, names, own), (True, scorable, trained))
            for m in chosen
            for d in datasets()
            for r in reps[m]
        ],
        "windows": [
            {"model": m, "twin": False, "dataset": d, "replicate": r}
            for m in names
            if cohort.group(m)["windows"]
            for d in datasets()
            for r in load_config("experiment2")["windows"]["replicates"]
        ],
    }


def arms(task, stage="adapt") -> list[tuple[int, str]]:
    """(budget, arm) pairs that one task of `adapt` or `windows` trains."""
    spec = load_config("experiment2")
    if task["twin"]:
        return [(spec["twins"]["budget"], spec["twins"]["arm"])]
    if stage == "windows":
        plan = spec["windows"]
        out = [(plan["budget"], f"window{i}") for i in range(plan["count"])]
    else:
        out = [
            (budget, arm)
            for budget, plan in spec["arms"].items()
            for arm, replicates in plan.items()
            if task["replicate"] in replicates
        ]
    controls, shared = spec["controls"], cohort.group(task["model"])["windows"]
    chosen = task["dataset"] in controls["datasets"] and task["replicate"] == controls["replicate"]
    if shared and chosen:
        same = [a for a in controls["arms"] if a.startswith("window") == (stage == "windows")]
        out += [(controls["budget"], arm) for arm in same]
    return out


def window_rule(site) -> dict:
    """Do the hand-offs of the shared backbone differ enough to test H2? Read from finished traces.

    It needs every released trace of those models, so nobody can look at a convenient part.
    """
    frames = []
    for task in tasks()["trace"]:
        if task["twin"] or not cohort.group(task["model"])["windows"]:
            continue
        where = folder(site, "trace", task)
        body = bundles.finished(where, identity(site, "trace", task))
        if body is None:
            raise RuntimeError(f"The window rule needs {where.stem}")
        if "bridge.parquet" in body["files"]:
            moved = bundles.table(where, "bridge")
            if not moved.empty:
                frames.append(moved)
    if not frames:
        return {"testable": False, "handoffs": {}}
    found = analysis.handoff_summary(analysis.bridge_handoffs(pd.concat(frames)))
    found = found.dropna(subset=["handoff"])
    handoffs = {m: float(h) for m, h in zip(found["model"], found["handoff"])}
    return {"testable": analysis.testable(found["handoff"]), "handoffs": handoffs}


def released(site) -> dict:
    """`window_rule`, stored after the first task computed it. The export computes it again."""
    path = site.root / "experiment2/results/window_rule.zip"
    who = {"versions": study_versions(*sorted(set(OWNER.values()))), "inputs": site.inputs}
    if (body := bundles.finished(path, who)) is None:
        rule = window_rule(site)
        # Another task of the same array may be faster, with the same traces.
        with contextlib.suppress(FileExistsError):
            bundles.write(path, who, {}, facts=rule, shared=True)
        return rule
    return body["facts"]


def label(stage, task) -> str:
    parts = [stage, task["model"]]
    if task.get("twin"):
        parts.append("twin")
    if "dataset" in task:
        parts += [task["dataset"], f"r{task['replicate']}"]
    return "--".join(parts)


def folder(site, stage, task, *extra) -> Path:
    name = "--".join([label(stage, task), *map(str, extra)])
    return site.root / OWNER[stage] / "results/bundles" / f"{name}.zip"


def identity(site, stage, task, **extra) -> dict:
    """What a result depends on: declared versions, model pins, prepared inputs and the task."""
    spec = cohort.models()[task["model"]]
    # A gate vouches for everything that runs after it, so it depends on every version.
    owners = [OWNER[stage]] if stage != "gate" else sorted(set(OWNER.values()))
    return {
        "stage": stage,
        "task": task,
        "versions": study_versions(*owners),
        "model": {k: spec[k] for k in ("repo", "revision", "parent")},
        "inputs": site.inputs,
        **extra,
    }


def outcome(data, parts, budget_rows):
    """Class index of every row. Regression levels are cut on the given training rows only."""
    goal = rows.target(data.values, data.kind, budget_rows, data.classes)
    raw = np.asarray(data.values, dtype=float) if data.kind == "score" else None
    return goal, raw


def distinct(data, replicate):
    """Test rows whose text does not resemble a training text. None when never measured."""
    near = data.nearest.get(replicate)
    return None if near is None else np.asarray(near) < load_config("experiment1")["near_duplicate"]


def check_pairs():
    """Controlled pairs for released-versus-adapted comparisons, apart from the main ones."""
    count = load_config("experiment2")["after_training"]["pairs"]
    return controlled.make_pairs(count, load_config("experiment1")["seed"] + 1)


def both_recoveries(facts, patched):
    """Recovery over solved pairs, and over all aligned pairs as a check on that selection."""
    parts = [trace.recovery(facts, patched, solved_only=s).assign(solved=s) for s in (True, False)]
    parts = [p for p in parts if len(p)] or parts[1:]
    return pd.concat(parts, ignore_index=True)


def _seed(*parts) -> int:
    return int(digest([load_config("experiment2")["seed"], *parts])[:8], 16)


# --------------------------------------------------------------------------- experiment 1
def run_controlled(site, task):
    where, who = folder(site, "controlled", task), identity(site, "controlled", task)
    if bundles.finished(where, who):
        return "reused"
    spec = load_config("experiment1")
    pairs = controlled.make_pairs(spec["controlled"]["pairs"], spec["seed"])
    model = site.load_model(task["model"], task["twin"])
    facts, patched = trace.patch_pairs(model, pairs)
    tables = {"facts": facts, "patched": patched, "binding": trace.binding(model, pairs)}
    if not task["twin"]:
        # The pairs that experiment 2 repeats on every adapted network.
        facts, patched = trace.patch_pairs(model, check_pairs())
        tables |= {"check_facts": facts, "check_recovery": both_recoveries(facts, patched)}
    bundles.write(where, who, {k: _tag(v, task) for k, v in tables.items()})
    return "written"


def _tag(frame, task, **extra):
    frame = pd.DataFrame(frame)
    for key, value in {**task, **extra}.items():
        frame[key] = value
    return frame


def run_trace(site, task):
    where, who = folder(site, "trace", task), identity(site, "trace", task)
    if bundles.finished(where, who):
        return "reused"
    data, device = site.load_data(task["dataset"]), site.device
    parts, far = data.parts[task["replicate"]], distinct(data, task["replicate"])
    model = site.load_model(task["model"], task["twin"])
    read = {**trace.read_parts(model, data.requests, parts), "temperature": model.scale(data.kind)}
    # Only pointer and candidate models publish a trained head that could be tuned further.
    head = model.readout if cohort.uses_option_states(model.kind) and not task["twin"] else None
    ladder, arrays = [], {"test_rows": np.array(parts["test"])}
    for budget in cohort.config()["rows"]["budgets"]:
        fit, select = rows.budget_rows(parts, budget)
        goal, raw = outcome(data, parts, fit)
        y, k = goal.labels, goal.classes
        words = None
        if not task["twin"]:
            words = trace.word_scores(data.texts, y, k, np.array(fit), select, parts["test"])
        table, kept = trace.ladder(
            read, y, k, parts, budget, raw=raw, far=far, head=head, words=words, device=device
        )
        if words is not None:
            words = words["test"]
            base = readouts.prior(y[fit], k)
            truth = None if raw is None else raw[parts["test"]]
            scored = trace.record(words, y[np.array(parts["test"])], base, truth, far)
            table.append({"budget": budget, "method": "text", **scored})
            kept["text"] = words
        ladder += [{**row, "labels": len(fit) + len(select)} for row in table]
        arrays |= {f"{m}_{budget}": v.astype(np.float32) for m, v in kept.items()}
    # Depth curves share the largest budget's outcome definition.
    goal, raw = outcome(data, parts, parts["fit"])
    curves = trace.depth_curves(
        model,
        read,
        goal.labels,
        goal.classes,
        parts,
        texts=data.texts,
        raw=raw,
        far=far,
        device=device,
    )
    tables = {"ladder": _tag(ladder, task), "curves": _tag(curves, task)}
    if model.has_native_readout:
        pairs = load_config("experiment1")["bridge"]["pairs"]
        moved = trace.bridge(model, read, parts["probe"], pairs=pairs)
        tables["bridge"] = _tag(moved, task)
    bundles.write(where, who, tables, arrays, {"options": goal.classes, "kind": data.kind})
    return "written"


# --------------------------------------------------------------------------- experiment 2
def elsewhere(name) -> list[str]:
    """Other datasets on which an adapted network answers again, spread over the sorted list."""
    names, count = datasets(), load_config("experiment2")["after_training"]["elsewhere"]
    step = max(1, len(names) // (count + 1))
    at = names.index(name)
    return [n for i in range(count) if (n := names[(at + (i + 1) * step) % len(names)]) != name]


def _native_scores(model, data, chosen):
    """The published answer format on another dataset, without any fitting."""
    encoded = [model.encode(data.requests[r]) for r in chosen]
    out = decoder.read(model, encoded, [])
    goal, _ = outcome(data, None, data.parts[0]["fit"])
    log_p = readouts.log_softmax(out["logits"] / model.scale(data.kind))
    y = goal.labels[np.asarray(chosen)]
    return readouts.scores(log_p, y, np.full(goal.classes, -np.log(goal.classes)))


def _after(site, task, model, adapted, data, frozen, y, k, raw, far, spec):
    """Repeat experiment 1's measurements on the adapted network. Returns tables."""
    parts, device = data.parts[task["replicate"]], site.device
    used = [*parts["fit"], *parts["select"]]
    keys = dict(raw=raw, far=far, device=device)
    read = trace.read_parts(adapted, data.requests, {p: parts[p] for p in ("probe", "test")})
    curves = trace.depth_curves(adapted, read, y, k, parts, texts=None, **keys)
    # Both networks have now seen the same labels, one through training and one through the readout.
    # `released_probe_rows` fits the released readout on exactly the adapted one's rows instead.
    accessible = [
        {"network": "released", **trace.accessible(frozen, y, k, parts, extra=used, **keys)},
        {"network": "released_probe_rows", **trace.accessible(frozen, y, k, parts, **keys)},
        {"network": "adapted", **trace.accessible(read, y, k, parts, **keys)},
    ]
    facts, patched = trace.patch_pairs(adapted, check_pairs())
    moved = trace.bridge(
        adapted, read, parts["probe"], pairs=load_config("experiment1")["bridge"]["pairs"]
    )
    tables = {"curves": curves, "accessible": accessible, "facts": facts}
    tables |= {"recovery": both_recoveries(facts, patched)}
    tables["bridge"] = moved
    other = []
    for name in elsewhere(task["dataset"]):
        found = site.load_data(name)
        chosen = found.parts[0]["test"][: spec["after_training"]["elsewhere_rows"]]
        after = _native_scores(adapted, found, chosen)
        other.append({"other": name, **{f"adapted_{n}": v for n, v in after.items()}})
    return {**tables, "elsewhere": other}


def run_adapt(site, task, stage="adapt"):
    spec, replicate = load_config("experiment2"), task["replicate"]
    pending = []
    for budget, arm in arms(task, stage):
        who = identity(site, stage, task, budget=budget, arm=arm)
        where = folder(site, stage, task, budget, arm)
        if not bundles.finished(where, who):
            pending.append((budget, arm, where, who))
    if not pending:
        return "reused"
    data, device = site.load_data(task["dataset"]), site.device
    parts, far = data.parts[replicate], distinct(data, replicate)
    model = site.load_model(task["model"], task["twin"])
    settings, after = spec["training"], spec["after_training"]
    primary = (after["budget"], after["arm"])
    # Only the measurements after training also need the released states of the other parts.
    wide = not task["twin"] and any((budget, arm) == primary for budget, arm, *_ in pending)
    order = [r for part in (rows.PARTS if wide else ("fit", "select")) for r in parts[part]]
    encoded = {r: model.encode(data.requests[r]) for r in {*order, *parts["test"]}}
    read = decoder.read(model, [encoded[r] for r in order], [], budget=settings["read_tokens"])
    frozen = {**read, "at": {r: i for i, r in enumerate(order)}}
    # Layers under a window never change, so their states are computed once. Lower windows go first.
    first = lambda arm: finetune.arm_layers(arm.partition("-")[0], model.layers)[0]  # noqa: E731
    lower = decoder.Below(list(encoded.values())) if stage == "windows" else None
    if lower is not None and lower.gib(model) > settings["stored_gib"]:
        lower = None
    for budget, arm, where, who in sorted(pending, key=lambda p: first(p[1])):
        fit, select = rows.budget_rows(parts, budget)
        goal, raw = outcome(data, parts, fit)
        y, k = goal.labels, goal.classes
        name, _, control = arm.partition("-")
        number = int(control.removeprefix("seed")) if control.startswith("seed") else 0
        # All arms of a cell share their randomness, so differences come from the arm alone.
        seed = _seed(task["model"], task["dataset"], replicate, budget, number)
        learn = y.copy()
        if control == "shuffled":
            for part in (fit, select):
                learn[part] = np.random.default_rng(seed).permutation(learn[part])
        start = finetune.frozen_start(frozen, learn, k, fit, select, device=device)
        began = time.perf_counter()
        if lower is not None:
            model.below = lower.at(model, first(arm), budget=settings["read_tokens"])
        trials = []
        adapted, head, history = finetune.train(
            model,
            name,
            [encoded[r] for r in fit],
            learn[fit],
            ([encoded[r] for r in select], learn[select]),
            k,
            start,
            settings,
            seed=seed,
            begin=start.loss,
            trial_history=trials,
        )
        seconds = time.perf_counter() - began
        try:
            test = [encoded[r] for r in parts["test"]]
            log_p = finetune.predict(adapted, head, test, budget=settings["read_tokens"])
            base = readouts.prior(learn[fit], k)
            truth = None if raw is None else raw[parts["test"]]
            row = trace.record(log_p, y[np.array(parts["test"])], base, truth, far)
            best = min(history, key=lambda h: h["select_loss"])
            # When the trial and full schedules coincide the selected trial is the final fit.
            reused = any(h is history[0] for h in trials)
            records = [
                {**h, "phase": "trial"} for h in trials if not reused or h["rate"] != best["rate"]
            ]
            records.extend({**h, "phase": "selected_trial" if reused else "final"} for h in history)
            row |= {
                "seconds": seconds,
                "rate": best["rate"],
                "best_step": best["step"],
                "select_loss": best["select_loss"],
                "diverged": not all(h["finite"] for h in records),
                "final_diverged": not all(h["finite"] for h in history),
                "parameters": finetune.parameter_count(adapted, head),
            }
            tables = {"arms": [row], "history": records}
            if (budget, arm, task["twin"]) == (*primary, False):
                tables |= _after(site, task, model, adapted, data, frozen, y, k, raw, far, spec)
            tables = {n: _tag(t, task, budget=budget, arm=arm) for n, t in tables.items()}
            arrays = {"test_rows": np.array(parts["test"]), "test": log_p.astype(np.float32)}
            keep = spec["keep_adapters"]
            wanted = (keep["budget"], keep["arm"], keep["replicate"], False)
            if (budget, arm, replicate, task["twin"]) == wanted:
                arrays |= {
                    f"adapter:{n}": v.float().numpy()
                    for n, v in finetune.adapter_state(adapted).items()
                }
                # The calibrated scale and class bias train alongside LoRA. Reloading
                # only the backbone adapters would produce different predictions.
                arrays |= {
                    f"head:{n}": v.detach().cpu().numpy() for n, v in head.state_dict().items()
                }
                arrays["target_edges"] = np.asarray(goal.edges, dtype=np.float64)
        finally:
            finetune.release(model, adapted)
            model.below = None
        if "elsewhere" in tables:
            # The released model on the same rows of the same other datasets.
            extra = []
            for other in tables["elsewhere"]["other"]:
                found = site.load_data(other)
                chosen = found.parts[0]["test"][: after["elsewhere_rows"]]
                extra.append(_native_scores(model, found, chosen))
            for metric in ("loss", "skill", "accuracy"):
                tables["elsewhere"][f"released_{metric}"] = [e[metric] for e in extra]
        bundles.write(where, who, tables, arrays, {"options": k, "kind": data.kind})
    return "written"


# --------------------------------------------------------------------------- experiment 0
def gate_requests(site, count):
    """Real requests over the three question types, chosen by the prepared row order."""
    by_kind = {}
    for name in datasets():
        data = site.load_data(name)
        by_kind.setdefault(data.kind, []).append(data)
    # Visit every dataset once before repeating any. Otherwise a wide choice dataset
    # can be missed when the three question types have different group sizes.
    groups = [by_kind[kind] for kind in sorted(by_kind)]
    order = [group[i] for i in range(max(map(len, groups))) for group in groups if i < len(group)]
    if count < len(order):
        raise ValueError("Gate requests must cover every dataset")
    out = []
    for i in range(count):
        data = order[i % len(order)]
        out.append(data.requests[data.parts[0]["probe"][i // len(order)]])
    return out


def run_gate(site, task, *, references=None, parent=None):
    """Measure one model. Only a pass becomes a gate bundle, and a retry measures everything again.

    `references(name, requests)` gives the publisher's probabilities or None. `parent(name, rows)`
    gives stock Transformers' final states of the untuned parent.
    """
    where, who = folder(site, "gate", task), identity(site, "gate", task)
    if bundles.finished(where, who):
        return "reused"
    spec, name = load_config("experiment0")["gates"], task["model"]
    seed = load_config("experiment1")["seed"]
    requests = gate_requests(site, spec["requests"])
    known = None if references is None else references(name, requests)
    notes = {}
    if parent is not None:
        notes["parent_state_gap"] = gates.parent_gap(site.load_model(name, True), requests, parent)
    report = gates.run(
        site.load_model(name, False),
        requests,
        settings=load_config("experiment2")["training"],
        spec=spec,
        pairs=controlled.make_pairs(spec["pairs"], seed + 2),
        typed=controlled.typed_items(spec["typed"], seed + 2),
        references=known,
        measured=notes,
    )
    checks = report.pop("checks")
    solved = [{"model": name, "task": t, "share": v} for t, v in report["solved"].items()]
    names = ("read_tokens_per_second", "train_tokens_per_second", "stress_tokens")
    speed = [{"model": name, **{k: report[k] for k in names}}]
    report["commit"] = git_state()[0]
    tables = {"checks": checks, "solved": solved, "speed": speed}
    if not report["passed"]:
        # Keep the evidence, but never where a later step looks for a pass.
        aside = site.root / "experiment0/results/rejected" / f"{where.stem}--{time.time_ns()}.zip"
        bundles.write(aside, who, tables, facts=report)
        failed = ", ".join(c["check"] for c in checks if not c["passed"])
        raise RuntimeError(f"{name} failed: {failed}")
    bundles.write(where, who, tables, facts=report)
    return "written"


def gates_passed(site) -> bool:
    """Research needs a passed, current gate for every model in the same run."""
    for task in tasks()["gate"]:
        body = bundles.finished(folder(site, "gate", task), identity(site, "gate", task))
        if not body or body["facts"].get("passed") is not True:
            return False
    return True


def gate_commits(site) -> set[str]:
    """The commits whose code passed the gates."""
    return {bundles.manifest(folder(site, "gate", t))["facts"]["commit"] for t in tasks()["gate"]}


RUNNERS = {
    "gate": run_gate,
    "controlled": run_controlled,
    "trace": run_trace,
    "adapt": run_adapt,
    "windows": functools.partial(run_adapt, stage="windows"),
}


def run(site, stage, index, **options):
    """Execute one array task. Research stages refuse to start before the gates pass."""
    task = tasks()[stage][index]
    if (
        stage != "gate"
        and site.device != "cpu"
        and load_config("experiment0").get("scientific_execution_enabled") is not True
    ):
        raise RuntimeError("Research stages are disabled")
    if stage != "gate" and not gates_passed(site):
        raise RuntimeError("Every model must pass its experiment0 gate in this run first")
    if stage == "windows" and not (rule := released(site))["testable"]:
        # A success: a failed attempt would keep the run from ever being sealed as complete.
        return f"not trained, because H2 is not testable: {rule['handoffs']}"
    return RUNNERS[stage](site, task, **options)
