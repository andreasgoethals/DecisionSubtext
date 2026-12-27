"""Training touches only what an arm names, starts at the frozen solution and leaks nothing."""

import numpy as np
import pytest
import torch
import toy

from decisionsubtext import cohort, controlled, decoder, finetune
from decisionsubtext.config import load_config

SETTINGS = {
    "rank": 4,
    "alpha": 8,
    "dropout": 0.0,
    "rates": [5e-3],
    "trial_epochs": 1,
    "head_lr": 5e-3,
    "weight_decay": 0.0,
    "batch": 8,
    "epochs": 1,
    "min_steps": 24,
    "warmup": 0.1,
    "evaluations": 4,
    "isolated_options": {"network": 3, "window": 2},
    "train_tokens": 4096,
    "read_tokens": 65536,
    "checkpointing": False,
    "plain_gib": 0,
}


def task(model, n=40):
    pairs = [controlled.make_pair("lookup", i, 9) for i in range(n)]
    return [model.encode(p.clean) for p in pairs], np.array([p.answer for p in pairs])


def begin(model, encoded, y):
    out = {**decoder.read(model, encoded, []), "at": {i: i for i in range(len(y))}}
    return finetune.frozen_start(out, y, 4, list(range(32)), list(range(32, len(y))))


def test_windows_tile_the_network():
    parts = [finetune.arm_layers(f"window{i}", 32) for i in range(8)]
    assert sum(parts, []) == list(range(32)) == finetune.arm_layers("lora", 32)
    # Each window has the same mix: three Gated DeltaNet layers and one full-attention layer.
    assert {sum(i % 4 == 3 for i in p) for p in parts} == {1}
    for wrong in ("window8", "window", "block0", "window1x"):
        with pytest.raises(ValueError):
            finetune.arm_layers(wrong, 32)


@pytest.mark.parametrize("name", list(cohort.models()))
def test_start_equals_the_frozen_solution(name):
    model = toy.model(name)
    encoded, y = task(model)
    start = begin(model, encoded, y)
    out = decoder.read(model, encoded, [])
    frozen = start.linear.predict(out["logits"])
    assert set(start.moments) == {
        "isolated": {"o"},
        "pointer": {"h", "o"},
        "candidate": {"h", "o"},
    }.get(model.kind, {"h"})
    for moments in (None, start.moments):
        head = finetune.Head(start.linear, 4, moments)
        np.testing.assert_allclose(finetune.predict(model, head, encoded), frozen, atol=1e-5)
        adapted = finetune.adapt(model, "lora", SETTINGS, seed=0)
        np.testing.assert_allclose(finetune.predict(adapted, head, encoded), frozen, atol=1e-5)
        finetune.release(model, adapted)


@pytest.mark.parametrize(
    ("name", "arm"),
    [
        ("kev", "lora_readout"),
        ("nox", "window0"),
        ("intern", "lora"),
        ("rev", "lora_readout"),
        ("h2o", "window0"),
    ],
)
def test_training_changes_only_the_arm_and_can_learn(name, arm):
    model = toy.model(name)
    encoded, y = task(model)
    before = {k: v.clone() for k, v in model.backbone.state_dict().items()}
    readout = {k: v.clone() for k, v in model.readout.state_dict().items()}
    start = begin(model, encoded, y)
    adapted, head, history = finetune.train(
        model, arm, encoded[:32], y[:32], (encoded[32:], y[32:]), 4, start, SETTINGS, seed=1
    )
    # The kept state is the best one `select` saw, and the start is a candidate.
    losses = [h["select_loss"] for h in history]
    kept = finetune._loss(finetune.predict(adapted, head, encoded[32:]), y[32:])
    assert kept == pytest.approx(min(losses), abs=1e-5) and kept <= losses[0] + 1e-6
    assert history[-1]["train_loss"] < history[1]["train_loss"] + 0.05
    layers = finetune.arm_layers(arm, model.layers)
    touched = {int(k.split("layers.")[1].split(".")[0]) for k in finetune.adapter_state(adapted)}
    assert touched == set(layers)
    kinds = {k.split(".lora_")[0].rsplit(".", 1)[1] for k in finetune.adapter_state(adapted)}
    assert kinds <= set(finetune.TARGETS)
    # Published tensors are untouched, during training and after release.
    finetune.release(model, adapted)
    after = model.backbone.state_dict()
    assert before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before)
    assert all(torch.equal(readout[k], v) for k, v in model.readout.state_dict().items())
    assert not any(p.requires_grad for p in model.backbone.parameters())


def test_checkpointing_gives_the_same_fit():
    fits = []
    for flag, room in ((False, 0), (True, 0), (True, 1e9)):
        model = toy.model("nox")
        encoded, y = task(model, 24)
        start = begin(model, [*encoded, *encoded], np.r_[y, y])
        settings = {**SETTINGS, "checkpointing": flag, "min_steps": 3, "batch": 8}
        settings |= {"plain_gib": room, "epochs": 1}
        _, _, history = finetune.train(
            model, "lora", encoded[:16], y[:16], (encoded[16:], y[16:]), 4, start, settings, seed=1
        )
        fits.append([h["select_loss"] for h in history])
    np.testing.assert_allclose(fits[0], fits[1], atol=1e-5)
    np.testing.assert_allclose(fits[0], fits[2], atol=1e-5)


def test_the_best_trial_replaces_an_identical_final_run(monkeypatch):
    """With few labels the trial takes as many steps as the final run, at the same seed and rate."""
    model = toy.model("kev")
    encoded, y = task(model)
    start = begin(model, encoded, y)
    settings = {**SETTINGS, "rates": [1e-3, 5e-3], "epochs": 3, "min_steps": 24, "dropout": 0.1}
    args = (encoded[:32], y[:32], (encoded[32:], y[32:]), 4, start, settings)
    runs, real = [], finetune.fit_once

    def counted(*a, **k):
        runs.append(k["rate"])
        return real(*a, **k)

    monkeypatch.setattr(finetune, "fit_once", counted)
    adapted, head, history = finetune.train(model, "lora", *args, seed=3, begin=start.loss)
    assert runs == [1e-3, 5e-3]
    kept = {k: v.clone() for k, v in finetune.adapter_state(adapted).items()}
    finetune.release(model, adapted)
    again, other, repeated = real(model, "lora", *args, rate=history[0]["rate"], epochs=3, seed=3)
    assert all(torch.equal(kept[k], v) for k, v in finetune.adapter_state(again).items())
    assert all(torch.equal(v, other.state_dict()[k]) for k, v in head.state_dict().items())
    # The loss of the start comes from the frozen read. It equals the one a fresh read gives.
    assert history[0]["select_loss"] == pytest.approx(repeated[0]["select_loss"], abs=1e-5)
    assert history[1:] == repeated[1:]
    finetune.release(model, again)


@pytest.mark.parametrize("name", list(cohort.shared()))
def test_a_window_trains_the_same_from_stored_states(name):
    model = toy.model(name, layers=8)
    encoded, y = task(model)
    start, lower = begin(model, encoded, y), decoder.Below(encoded)
    settings = {**SETTINGS, "min_steps": 8, "dropout": 0.1}
    args = ("window1", encoded[:32], y[:32], (encoded[32:], y[32:]), 4, start, settings)
    fits, real = [], decoder.forward
    for stored in (False, True):
        # Through an intermediate depth, as the windows of one task do.
        model.below = lower.at(model, 2) and lower.at(model, 4) if stored else None
        adapted, head, history = finetune.train(model, *args, seed=1)
        z = finetune.predict(adapted, head, encoded)
        fits.append((np.array([h["select_loss"] for h in history]), z))
        finetune.release(model, adapted)
    np.testing.assert_allclose(fits[0][0], fits[1][0], atol=1e-4)
    np.testing.assert_allclose(fits[0][1], fits[1][1], atol=1e-3)
    assert not any("forward" in vars(layer) for layer in decoder._base(model.backbone).layers)
    with pytest.raises(ValueError, match="do not run"):
        real(model, encoded[0].rows, depths=[1])
    # A wrong store must show, or the comparison above proves nothing.
    lower.states = {k: v + torch.randn_like(v) for k, v in lower.states.items()}
    wrong = decoder.read(model, encoded, [])["logits"]
    model.below = None
    assert np.abs(wrong - decoder.read(model, encoded, [])["logits"]).max() > 1e-3


def test_rev_sizing_includes_the_long_true_option():
    from dataclasses import replace

    model = toy.model("rev")
    item = task(model, 1)[0][0]
    long = replace(item.rows[-1], ids=item.rows[-1].ids * 4)
    item = replace(item, rows=(*item.rows[:-1], long))
    drawn, selected = finetune._training_rows(model, [item], [3], 2, np.random.default_rng(42))
    assert 3 in selected[0] and long in drawn and len(drawn) == 2
    assert finetune.activation_gib(model, drawn) == finetune.activation_gib(model, [long, long])


def test_row_order_is_independent_of_rev_sampling(monkeypatch):
    model = toy.model("rev")
    encoded, y = task(model)
    start = begin(model, encoded, y)
    settings = {**SETTINGS, "min_steps": 8, "isolated_options": {"network": 4, "window": 2}}
    observed, draw = [], finetune._training_rows

    def track(model, prompts, *args):
        observed.append([id(p) for p in prompts])
        return draw(model, prompts, *args)

    monkeypatch.setattr(finetune, "_training_rows", track)
    orders = []
    for arm in ("lora", "window0"):
        observed.clear()
        adapted, head, _ = finetune.train(
            model, arm, encoded[:32], y[:32], (encoded[32:], y[32:]), 4, start, settings, seed=5
        )
        assert (
            finetune.parameter_count(adapted, head)
            == sum(t.numel() for t in finetune.adapter_state(adapted).values()) + 5
        )
        orders.append(observed.copy())
        finetune.release(model, adapted)
    assert orders[0] == orders[1]


def test_sampled_options_always_include_the_truth():
    rng = np.random.default_rng(0)
    for _ in range(50):
        got = finetune._candidates(7, 30, 4, rng)
        assert len(set(got)) == 4 and 7 in got and got == sorted(got)
    assert finetune._candidates(1, 3, 4, rng) == [0, 1, 2]


def test_a_new_readout_can_use_every_state_the_published_one_reads():
    """Gradients reach both terms, and the isolated readout shares one vector over options."""
    for name in ("kev", "rev"):
        model = toy.model(name)
        encoded, y = task(model)
        start = begin(model, encoded, y)
        adapted, head, _ = finetune.train(
            model,
            "lora_readout",
            encoded[:32],
            y[:32],
            (encoded[:32], y[:32]),
            4,
            start,
            SETTINGS,
            seed=0,
        )
        assert set(head.weights) == set(start.moments)
        assert all(float(w.detach().abs().sum()) > 0 for w in head.weights.values())
        finetune.release(model, adapted)


def test_learning_rates_are_chosen_on_select_and_a_failure_keeps_the_start(monkeypatch):
    model = toy.model("intern")
    encoded, y = task(model)
    start = begin(model, encoded, y)
    settings = {**SETTINGS, "rates": [1e-6, 5e-3], "min_steps": 12}
    # Learnable by construction: the rows that choose are the rows that train.
    args = (encoded[:32], y[:32], (encoded[:32], y[:32]), 4, start)
    adapted, _, history = finetune.train(model, "lora", *args, settings, seed=0)
    assert {h["rate"] for h in history} == {5e-3}
    finetune.release(model, adapted)
    monkeypatch.setattr(
        torch.nn.utils, "clip_grad_norm_", lambda *a, **k: torch.tensor(float("nan"))
    )
    adapted, head, history = finetune.fit_once(
        model, "lora", *args, settings, rate=5e-3, epochs=1, seed=0
    )
    assert len(history) == 2 and history[0]["finite"]
    assert history[-1]["step"] == 1 and not history[-1]["finite"]
    kept = finetune._loss(finetune.predict(adapted, head, encoded[:32]), y[:32])
    assert kept == pytest.approx(history[0]["select_loss"])
    finetune.release(model, adapted)
    assert not any(m._forward_hooks for m in model.backbone.modules())


def test_an_exploded_network_ends_its_run_and_keeps_the_start(monkeypatch):
    """A high learning rate may overflow after a finite step. That must not kill the whole task."""
    model = toy.model("h2o")
    request = toy.requests()[1]
    encoded, labels = [model.encode(request)] * 8, np.array([0, 1] * 4)
    data = {**decoder.read(model, encoded, []), "at": {i: i for i in range(8)}}
    start = finetune.frozen_start(data, labels, 2, list(range(8)), list(range(8)))
    real, calls = finetune.predict, []

    def explode(*args, **kw):
        calls.append(1)
        if len(calls) > 2:
            raise FloatingPointError("Non-finite states or logits")
        return real(*args, **kw)

    monkeypatch.setattr(finetune, "predict", explode)
    settings = {**load_config("experiment2")["training"], "min_steps": 8, "evaluations": 4}
    adapted, _, history = finetune.fit_once(
        model, "lora", encoded, labels, (encoded, labels), 2, start, settings,
        rate=1e-4, epochs=0, seed=0,
    )  # fmt: skip
    finetune.release(model, adapted)
    assert len(history) == 3 and [h["finite"] for h in history] == [True, True, False]
    assert history[-1]["select_loss"] == np.inf
    assert np.isfinite(min(h["select_loss"] for h in history))
