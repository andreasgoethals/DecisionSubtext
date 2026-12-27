"""A complete miniature of the study on random models and two synthetic datasets."""

import functools
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import toy

from decisionsubtext import analysis, cohort, config, controlled, finetune, rows, study

DATASETS = ("TOY_NOUL", "TOY_SCORE")
SIZES = {
    "replicates": [0, 1],
    "max_tokens": 400,
    "fit": 24,
    "select": 8,
    "probe": 20,
    "test": 16,
    "budgets": {8: {"fit": 6, "select": 2}, 32: {"fit": 24, "select": 8}},
    "score_levels": 9,
}


def shrink(monkeypatch):
    """Small samples, budgets and training runs. The code paths stay the same."""
    real = config.load_config

    @functools.cache
    def small(name):
        body = real(name)
        if name == "experiment0":
            body["gates"] |= {"requests": 4, "pairs": 2, "typed": 2}
            # Random networks solve nothing, and tiny ones learn slowly.
            body["gates"]["limits"] |= {"usable_tasks": 0, "overfit_loss_share": 1.0}
        if name == "experiment1":
            body["controlled"]["pairs"] = 2
            body["bridge"]["pairs"] = 4
            body["usable"] = {"pairs": 1, "solved": 0.0}
        if name == "experiment2":
            body["arms"] = {32: body["arms"][2048], 8: body["arms"][256]}
            body["windows"] = {"budget": 32, "count": 2, "replicates": [0]}
            body["twins"]["budget"] = 32
            body["controls"] |= {
                "budget": 32,
                "arms": ["lora-seed1", "lora-shuffled", "window0-seed1"],
                "datasets": ["TOY_NOUL"],
            }
            body["training"] |= {
                "rank": 2,
                "min_steps": 2,
                "trial_epochs": 0,
                "epochs": 0,
                "evaluations": 1,
                "checkpointing": False,
            }
            body["after_training"] |= {
                "budget": 32,
                "pairs": 1,
                "elsewhere": 1,
                "elsewhere_rows": 6,
            }
            body["keep_adapters"]["budget"] = 32
            for h in body["hypotheses"].values():
                h["budget"] = 32
        return body

    monkeypatch.setitem(cohort.config(), "rows", SIZES)
    # One model per readout family keeps this fast. test_trace and test_finetune cover all ten.
    chosen = {k: v for k, v in cohort.models().items() if k in ("kev", "rev", "h2o", "gemma")}
    monkeypatch.setitem(cohort.config(), "models", chosen)
    # Two windows of a four-layer network, so that a boundary exists.
    monkeypatch.setattr(finetune, "WINDOW", 2)
    small_parents = {k: {**v, "layers": 4} for k, v in cohort.config()["parents"].items()}
    monkeypatch.setitem(cohort.config(), "parents", small_parents)
    for module in (study, analysis, config):
        monkeypatch.setattr(module, "load_config", small)
    # Two windows have one boundary, so the real rule would never release them here.
    monkeypatch.setattr(study, "window_rule", lambda site: {"testable": True, "handoffs": {}})
    monkeypatch.setattr(study, "datasets", lambda: list(DATASETS))
    study.tasks.cache_clear()
    return small


def data(name):
    """Text that holds the label for half of the information."""
    rng = np.random.default_rng(DATASETS.index(name))
    n = 160
    score = name == "TOY_SCORE"
    level = rng.integers(0, 9 if score else 2, n)
    texts = [
        f"{controlled.NAMES[rng.integers(30)]} has {controlled.COLOURS[k]} ticket {i}"
        for i, k in enumerate(level)
    ]
    options = (
        tuple((str(i), f"level {i}") for i in range(9))
        if score
        else (("false", None), ("true", None))
    )
    requests = [
        cohort.Request({"text": {"a": t}}, "score" if score else "noul", "Which?", options)
        for t in texts
    ]
    keys = [rows.text_key({"a": t}) for t in texts]
    parts = {}
    for r in SIZES["replicates"]:
        fold = {
            "test": [i for i in range(n) if i % 5 == r],
            "train": [i for i in range(n) if i % 5 != r],
        }
        out = rows.sample(name, r, fold, keys, lambda i: True, seed=1, sizes=SIZES)
        parts[r] = {k: out[k] for k in rows.PARTS}
    values = level + rng.random(n) if score else level.astype(bool)
    classes = None if score else [False, True]
    values = values if score else np.array(values.tolist(), dtype=object)
    near = {r: np.linspace(0, 1, len(p["test"])) for r, p in parts.items()}
    kind = "score" if score else "noul"
    return study.Data(name, kind, requests, texts, values, classes, parts, near)


def site(root):
    return study.Site(
        root,
        lambda name, twin: toy.model(name, layers=4, twin=twin),
        functools.cache(data),
        {"rows": "0" * 64, "weights": "1" * 64},
        "cpu",
    )


def run_all(root, workers=6):
    """Every research task, spread over processes. Tasks never read each other's results."""
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    command = [sys.executable, "-B", __file__, str(root), str(workers)]
    running = [
        subprocess.Popen([*command, str(i)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for i in range(workers)
    ]  # fmt: skip
    results = [(p.communicate()[0], p.returncode) for p in running]
    for text, code in results:
        assert code == 0, text.decode(errors="replace")[-4000:]


def _work(root, workers, number):
    shrink(pytest.MonkeyPatch())
    where = site(Path(root))
    plan = [(s, t) for s in study.STAGES[1:] for t in study.tasks()[s]]
    for stage, task in plan[int(number) :: int(workers)]:
        study.RUNNERS[stage](where, task)


if __name__ == "__main__":
    _work(*sys.argv[1:])
