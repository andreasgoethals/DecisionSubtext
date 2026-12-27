"""Experiment 0 on random models: every check reports, and only a pass opens the research."""

import json

import numpy as np
import pytest
import torch
import toy
import toy_study

from decisionsubtext import bundles, config, study


def test_gate_reports_every_check_and_blocks_research(monkeypatch, tmp_path):
    toy_study.shrink(monkeypatch)
    where = toy_study.site(tmp_path)
    with pytest.raises(RuntimeError, match="gate"):
        study.run(where, "trace", 0)

    def references(name, requests):
        model = toy.model(name)
        return study.gates._native(model, requests)[1]

    def parent(name, sequences):
        backbone = toy.model(name, twin=True).backbone
        return [backbone(input_ids=torch.tensor([s])).last_hidden_state[0, -1] for s in sequences]

    task = {"model": "kev"}
    assert study.run_gate(where, task, references=references, parent=parent) == "written"
    body = bundles.manifest(study.folder(where, "gate", task))
    assert body["facts"]["passed"] and json.dumps(body["facts"])
    assert list(bundles.table(study.folder(where, "gate", task), "checks")["check"]) == list(
        study.gates.MODEL_CHECKS
    )
    assert study.run_gate(where, {"model": "h2o"}) == "written"
    assert not study.gates_passed(where)

    def wrong(name, requests):
        return [np.eye(len(r.options))[0] for r in requests]

    # A failure leaves evidence but no gate, and a retry measures again instead of reusing it.
    for attempt in (1, 2):
        with pytest.raises(RuntimeError, match="publisher_gap"):
            study.run_gate(where, {"model": "rev"}, references=wrong)
        assert not study.folder(where, "gate", {"model": "rev"}).exists()
        kept = list((where.root / "experiment0/results/rejected").iterdir())
        assert len(kept) == attempt and not bundles.manifest(kept[0])["facts"]["passed"]
    assert study.run_gate(where, {"model": "rev"}, references=references) == "written"
    # Gemma's text part looks ahead and its question does not reach back into the text.
    assert study.run_gate(where, {"model": "gemma"}, references=references) == "written"
    checks = bundles.table(study.folder(where, "gate", {"model": "gemma"}), "checks")
    assert checks.set_index("check").loc["attention_mode", "note"].endswith(": text")
    assert study.gates_passed(where) and len(study.gate_commits(where)) == 1


def test_gate_rejects_missing_or_broadcast_reference_values():
    with pytest.raises(ValueError):
        study.gates._gaps([[1, 0], [1, 0]], [[1, 0]])
    with pytest.raises(ValueError):
        study.gates._gaps([[1, 0]], [[1]])
    layer = torch.nn.Linear(2, 2)
    before = study.gates._fingerprint(layer)
    with torch.no_grad():
        layer.weight.neg_()
    assert study.gates._fingerprint(layer) != before


def test_stress_requests_reach_the_token_limit():
    model = toy.model("kev")
    pair = study.controlled.make_pair("lookup", 0, 1)
    for limit in (400, 3072):
        tokens = model.encode(study.gates.filled(model, pair.clean, limit)).tokens
        assert limit - 16 <= tokens <= limit
    study.tasks.cache_clear()


@pytest.mark.parametrize("name", ["kev", "rev"])
def test_the_gate_also_trains_the_largest_batch_without_recomputation(name, monkeypatch):
    gates, finetune = study.gates, study.finetune
    monkeypatch.setitem(study.cohort.config(), "rows", {"max_tokens": 700})
    model = toy.model(name)
    pairs = [study.controlled.make_pair("lookup", i, 4) for i in range(8)]
    settings = {**config.load_config("experiment2")["training"], "batch": 4}
    options = settings["isolated_options"]["network"] if name == "rev" else 1
    whole = 700 * options * model.layers * model.width * 111 / 2**30
    settings["plain_gib"] = 1.5 * whole
    seen, real = [], finetune.decoder.forward

    def watched(m, rows, **kw):
        if torch.is_grad_enabled():
            flag = finetune.decoder._base(m.backbone).layers[0].gradient_checkpointing
            seen.append((finetune.activation_gib(m, rows), flag))
        return real(m, rows, **kw)

    monkeypatch.setattr(finetune.decoder, "forward", watched)
    facts, checks = {}, []
    from dataclasses import replace

    wide = replace(pairs[0].clean, options=tuple((f"c{i:03d}", f"option {i}") for i in range(30)))
    gates._training(
        model, [wide], pairs, settings, {}, lambda *a, **k: checks.append(a[0]), facts, 0
    )
    assert facts["stress_batches"] == 2
    assert facts["stress_sequences"] == (30 if name == "rev" else 1)
    # Close to the limit, never above it, and only heavier batches recompute their layers.
    assert 0.9 < facts["plain_gib"] / settings["plain_gib"] <= 1
    assert all(flag == (size > settings["plain_gib"]) for size, flag in seen)
    assert {flag for _, flag in seen} == {False, True} and "peak_memory_gib" in checks
