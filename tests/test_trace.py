"""Reading, patching, fitting and sampling: identities, planted signals and leakage."""

import numpy as np
import pandas as pd
import pytest
import torch
import toy

from decisionsubtext import cohort, controlled, decoder, readouts, rows, trace

NAMES = tuple(cohort.models())


@pytest.fixture(scope="module")
def pairs():
    return [controlled.make_pair(t, i, 5) for t in controlled.TASKS for i in range(2)]


@pytest.mark.parametrize("name", NAMES)
def test_batching_and_padding_do_not_change_answers(name, pairs):
    model = toy.model(name)
    encoded = [model.encode(p.clean) for p in pairs]
    alone = np.concatenate([decoder.read(model, [e], [0, 2, 4])["logits"] for e in encoded])
    together = decoder.read(model, encoded, [0, 2, 4])
    np.testing.assert_allclose(alone, together["logits"], atol=2e-5)
    # The last depth is the final state before the norm.
    again = decoder.normalize(model, torch.tensor(together["states"][..., -1, :])).numpy()
    np.testing.assert_allclose(again, together["final"], atol=1e-5)
    z = decoder.apply_readout(model, encoded, together["final"], together["options"])
    np.testing.assert_allclose(z, together["logits"], atol=2e-5)


@pytest.mark.parametrize("name", NAMES)
def test_models_see_only_what_their_publisher_lets_them_see(name, pairs):
    from decisionsubtext import gates

    row = toy.model(name).encode(pairs[0].clean).rows[0]
    expected = {"h2o": (True, True), "gemma": (True, False)}.get(name, (False, False))
    # Untrained networks react weakly, so any difference above rounding counts.
    found = gates.looks_ahead(toy.model(name), row, least=1e-6)
    assert (found["text"], found["prompt"]) == expected
    assert not any(gates.looks_ahead(toy.model(name, twin=True), row, least=1e-6).values())


def test_gemma_ignores_unread_tokens_once_keys_are_shared(pairs):
    """The last toy layer reuses keys, so replacing all other tokens before it changes nothing."""
    model = toy.model("gemma")
    clean, corrupt = (model.encode(p) for p in (pairs[0].clean, pairs[0].corrupt))
    row = corrupt.rows[0]
    at = [i for i in range(len(row.ids)) if i != row.decision]
    with torch.no_grad():
        _, store = decoder.forward(model, clean.rows, depths=[2, 3])

    def swapped(depth):
        given = [clean.rows[0].ids[i] for i in at]
        patch = decoder.Patch(depth, at, store[depth][0, at], given)
        return trace._logits(model, [corrupt], [[[patch]]])[0]

    own = trace._logits(model, [corrupt])[0]
    np.testing.assert_allclose(swapped(3), own, atol=1e-6)
    assert np.abs(swapped(2) - own).max() > 1e-6


@pytest.mark.parametrize("name", NAMES)
def test_patching_identities(name, pairs):
    model = toy.model(name)
    pair = pairs[0]
    clean, corrupt = model.encode(pair.clean), model.encode(pair.corrupt)
    assert trace._comparable(clean, corrupt)
    z = trace._logits(model, [clean, corrupt])
    depths = [0, 2, 4]
    with torch.no_grad():
        _, store = decoder.forward(model, clean.rows, depths=depths)
        _, own = decoder.forward(model, corrupt.rows, depths=depths)
    for depth in depths:
        everywhere, nothing = [], []
        for r, row in enumerate(corrupt.rows):
            at = list(range(len(row.ids)))
            given = list(clean.rows[r].ids)
            everywhere.append([decoder.Patch(depth, at, store[depth][r, at], given)])
            nothing.append([decoder.Patch(depth, at, own[depth][r, at])])
        moved, still = trace._logits(model, [corrupt, corrupt], [everywhere, nothing])
        # Copying every position reproduces the donor. Copying a run onto itself changes nothing.
        np.testing.assert_allclose(moved, z[0], atol=2e-5)
        np.testing.assert_allclose(still, z[1], atol=2e-5)
    # Hooks are gone afterwards.
    np.testing.assert_array_equal(trace._logits(model, [clean, corrupt]), z)


@pytest.mark.parametrize("name", NAMES)
def test_patches_are_exact_where_theory_fixes_them(name, pairs):
    model = toy.model(name)
    facts, patched = trace.patch_pairs(model, pairs, depths=[0, 4])
    assert facts["aligned"].all()
    table = patched.merge(facts, on=["task", "pair"]).set_index(["site", "depth"])

    def reaches(site, depth, target):
        rows = table.sort_index().loc[(site, depth)]
        # Untrained gaps can be tiny, so compare logits and not their ratio.
        return np.abs(rows["gap"] - rows[f"{target}_gap"]).max() < 2e-5

    # Only the changed fact differs in the embeddings, so copying it there restores everything.
    assert reaches("fact", 0, "clean") and reaches("readout", 0, "corrupt")
    assert reaches("rest", 0, "clean")
    # At the end the readout's own states hold everything and all other tokens hold nothing.
    assert reaches("readout", 4, "clean") and reaches("rest", 4, "corrupt")
    assert reaches("fact", 4, "corrupt")
    sites = set(patched["site"])
    if cohort.uses_option_states(model.kind):
        # A pointer also reads the option states, so the two sites split the effect.
        assert not reaches("options", 4, "corrupt") and not reaches("decision", 4, "clean")
    else:
        assert "decision" not in sites
    assert {"trailing", "neutral"} <= sites or cohort.models()[name]["layout"] == "kev"


def test_recovery_is_a_ratio_of_means_over_solved_pairs():
    facts = pd.DataFrame(
        {
            "task": "lookup",
            "pair": [0, 1, 2],
            "aligned": True,
            "clean_correct": [True, True, False],
            "corrupt_correct": True,
            "clean_gap": [4.0, 2.0, 100.0],
            "corrupt_gap": [-4.0, -2.0, 0.0],
        }
    )
    patched = pd.DataFrame(
        {"task": "lookup", "pair": [0, 1, 2], "site": "fact", "depth": 2, "gap": [4.0, -2.0, 0.0]}
    ).assign(flipped=[True, False, False])
    row = trace.recovery(facts, patched).iloc[0]
    assert row["pairs"] == 2 and row["recovery"] == pytest.approx(2 / 3)


def test_symbol_readouts_must_carry_the_slot_at_the_end(pairs):
    for name in ("intern", "h2o"):
        model = toy.model(name)
        out = trace.binding(model, pairs, depths=[0, 4])
        end = out[out["depth"] == 4]
        # The donor's final state gives the donor's slot scores, whatever the options mean.
        for pair in pairs:
            donor, answer, _, slot = controlled.binding_donor(pair)
            z = trace._logits(model, [model.encode(donor)])[0]
            row = end[(end["task"] == pair.task) & (end["pair"] == pair.index)].iloc[0]
            assert row["slot_gap"] == pytest.approx(z[slot] - z[answer], abs=2e-5)
        start = out[out["depth"] == 0]
        assert not start.empty
    assert trace.binding(toy.model("rev"), pairs).empty


def test_controlled_labels_follow_from_the_text():
    seen = set()
    for pair in controlled.make_pairs(60, 11):
        assert controlled.solve(pair.clean, pair.task) == pair.answer
        assert controlled.solve(pair.corrupt, pair.task) == pair.other
        assert pair.answer != pair.other and pair.clean.options == pair.corrupt.options
        if pair.task != "update":
            # The swap moves words but adds and removes none.
            assert sorted(pair.clean.state.split()) == sorted(pair.corrupt.state.split())
        donor, answer, meaning, slot = controlled.binding_donor(pair)
        assert controlled.solve(donor, pair.task) == slot
        assert donor.options[slot][1] == pair.clean.options[meaning][1]
        assert [k for k, _ in donor.options] == [k for k, _ in pair.clean.options]
        assert controlled.solve(pair.neutral, pair.task) == pair.other
        assert len({answer, meaning, slot}) == 3
        seen.add((pair.task, pair.answer))
    assert len(seen) == 16  # Every task uses every slot.
    assert controlled.make_pair("chain", 3, 1) == controlled.make_pair("chain", 3, 1)
    assert controlled.make_pair("chain", 3, 1) != controlled.make_pair("chain", 3, 2)


def test_handoff_interpolates_and_reports_absence():
    assert trace.crossing([0, 2, 4], [0.0, 0.25, 0.75]) == 3
    assert np.isnan(trace.crossing([0, 2, 4], [0.0, 0.1, 0.1]))
    frame = pd.DataFrame(
        [
            {
                "pair": p,
                "depth": d,
                "gap": g * (p + 1),
                "clean_gap": p + 1.0,
                "corrupt_gap": -p - 1.0,
            }
            for p in range(20)
            for d, g in ((0, -1), (2, -0.5), (4, 0.5))
        ]
    )
    assert trace.handoff(frame) == 3
    assert trace.handoff_draws(frame, resamples=5) == pytest.approx(np.full(6, 3))
    assert np.isnan(trace.handoff(frame[frame["pair"] < 5]))


def test_names_of_unequal_length_are_not_aligned():
    def item(ids):
        return cohort.Encoded((cohort.Row(tuple(ids), 0, 1, (2,), 3),), (0,), ())

    # Tokens 2 and 8 trade places.
    assert trace._comparable(item([0, 2, 4, 5, 6, 7, 8, 9]), item([0, 8, 4, 5, 6, 7, 2, 9]))
    # A one-token and a two-token name trade places: equal length, but the middle has shifted.
    long = [0, 2, *range(10, 20), 8, 9, 1]
    moved = [0, 8, 9, *range(10, 20), 2, 1]
    assert len(long) == len(moved)
    assert not trace._comparable(item(long), item(moved))


def test_a_pointer_cannot_be_credited_with_an_answer_held_elsewhere():
    """The reviewer's counterexample: only the FINAL option states hold the answer."""
    model = toy.model("kev")
    requests, y, parts = dataset(model, signal=True)
    data = {**trace.read_parts(model, requests, parts), "temperature": 1.0}
    rng = np.random.default_rng(0)
    for key in ("states", "option_states"):
        data[key] = data[key].copy()
        data[key][..., 0, :] = rng.normal(size=data[key].shape[-1])
    curves = trace.depth_curves(model, data, y, 2, parts)
    assert abs(np.nan_to_num(curves[0]["aligned_agreement"])) < 0.35
    assert curves[-1]["raw_agreement"] == 1 or np.isnan(curves[-1]["raw_agreement"])


def test_tuned_heads_start_at_the_calibrated_model_and_can_learn():
    h, z, y = planted()
    weak = z * 0.01
    select = (y[400:500], weak[400:500], h[400:500], None)
    base = readouts.prior(y[:400], 3)
    args = dict(native=weak[:400], states=h[:400], options=None, select=select)
    learned = readouts.tune("mlp", y[:400], 3, **args)(weak[500:], h[500:], None)
    assert readouts.scores(learned, y[500:], base)["skill"] > 0.35


def test_bridge_moves_the_answer_exactly_at_the_end():
    for name in ("kev", "rev", "h2o"):
        model = toy.model(name)
        requests, y, parts = dataset(model, signal=True)
        data = {**trace.read_parts(model, requests, parts), "temperature": 1.0}
        table = trace.bridge(model, data, parts["probe"], pairs=6)
        if table.empty:
            continue  # An untrained model may always give one answer.
        # Kev also reads option tokens. Only for Kev is the decision token alone another swap.
        assert set(table["site"]) == ({"readout", "decision"} if name == "kev" else {"readout"})
        end = table[(table["depth"] == 4) & (table["site"] == "readout")]
        np.testing.assert_allclose(end["gap"], end["clean_gap"], atol=5e-5)


# --------------------------------------------------------------------------- fits
def planted(n=600, width=12, classes=3, seed=0):
    rng = np.random.default_rng(seed)
    h = rng.normal(size=(n, width))
    z = 2.5 * h[:, :classes]
    y = (z + rng.gumbel(size=z.shape)).argmax(1)
    return h, z, y


def solve(h, native, y, cut=400):
    model = readouts.fit(
        y[:cut],
        3,
        native=None if native is None else native[:cut],
        states=None if h is None else h[:cut],
        select=(
            y[cut:500],
            None if native is None else native[cut:500],
            None if h is None else h[cut:500],
        ),
    )
    log_p = model.predict(None if native is None else native[500:], None if h is None else h[500:])
    base = readouts.prior(y[:cut], 3)
    return model, readouts.scores(log_p, y[500:], base)


def test_probe_finds_a_planted_signal_and_ignores_noise():
    h, z, y = planted()
    _, found = solve(h, None, y)
    assert found["skill"] > 0.4 and found["auc"] > 0.85
    _, noise = solve(np.random.default_rng(1).normal(size=h.shape), None, y)
    assert abs(noise["skill"]) < 0.05
    _, shuffled = solve(h, None, np.random.default_rng(2).permutation(y))
    assert abs(shuffled["skill"]) < 0.05


def test_calibration_undoes_scale_and_prior_shift():
    h, z, y = planted()
    distorted = 7 * z + np.array([4.0, 0, -4.0])
    raw = readouts.scores(
        readouts.log_softmax(distorted[500:]), y[500:], readouts.prior(y[:400], 3)
    )
    model, fixed = solve(None, distorted, y)
    assert fixed["skill"] > raw["skill"] + 0.2
    assert float(model.scale) == pytest.approx(1 / 7, rel=0.4)
    # With a perfect native score there is nothing left for a new readout to add.
    _, more = solve(h, distorted, y)
    assert abs(more["skill"] - fixed["skill"]) < 0.03


def test_shared_weights_for_isolated_options():
    rng = np.random.default_rng(0)
    h = rng.normal(size=(500, 3, 6))
    y = (3 * h[..., 0] + rng.gumbel(size=(500, 3))).argmax(1)
    model = readouts.fit(y[:350], 3, states=h[:350], select=(y[350:400], None, h[350:400]))
    log_p = model.predict(None, h[400:])
    assert model.terms["o"][0].shape == (6,)
    assert readouts.scores(log_p, y[400:], readouts.prior(y[:350], 3))["skill"] > 0.4


def test_translator_recovers_a_linear_map_in_both_shapes():
    rng = np.random.default_rng(0)
    for n in (20, 200):
        x = rng.normal(size=(n + 50, 40)) * 0.01
        x[:, :5] *= 100
        t = x[:, :5] @ rng.normal(size=(5, 7)) + 3
        mapping = readouts.translate(x[:n], t[:n], x[n : n + 25], t[n : n + 25])
        error = np.abs(mapping(x[n + 25 :]).numpy() - t[n + 25 :]).mean()
        assert error < 0.1


def test_scores_have_fixed_points():
    y = np.array([0, 1, 1, 0])
    base = readouts.prior(y, 2)
    assert readouts.scores(np.tile(base, (4, 1)), y, base)["skill"] == pytest.approx(0)
    sure = np.log(np.array([[1 - 1e-9, 1e-9], [1e-9, 1 - 1e-9]])[y])
    good = readouts.scores(sure, y, base)
    assert good["skill"] == pytest.approx(1, abs=1e-6) and good["auc"] == 1
    z = np.eye(2)[y]
    assert readouts.agreement(z, z, 0) == 1
    assert readouts.agreement(np.tile([1.0, 0], (4, 1)), z, 0) == 0
    assert np.isnan(readouts.agreement(z, np.tile([1.0, 0], (4, 1)), 0))


# --------------------------------------------------------------------------- rows
def sampling(n=400):
    keys = [f"text{i // 2}" for i in range(n)]  # Every text occurs twice.
    fold = {"train": list(range(n // 4, n)), "test": list(range(n // 4))}
    sizes = {"fit": 60, "select": 20, "probe": 30, "test": 25}
    return keys, fold, sizes


def test_parts_never_share_a_row_or_a_text():
    keys, fold, sizes = sampling()
    keys[100] = keys[0]  # One text appears on both sides of the outer split.

    def ok(row):
        return row >= 5

    def draw(replicate=0, **change):
        return rows.sample("d", replicate, fold, keys, ok, seed=1, sizes={**sizes, **change})

    out = draw()
    parts = {k: out[k] for k in rows.PARTS}
    assert {k: len(v) for k, v in parts.items()} == sizes
    assert out == draw() and out != draw(1)
    assert not set(range(5)) & {r for v in parts.values() for r in v}
    assert set(out["skipped"]) <= set(range(5))
    leaked = {**parts, "probe": [*parts["probe"][:-1], parts["test"][0]]}
    with pytest.raises(ValueError, match="share"):
        rows.check(leaked, fold, keys)
    same_text = parts["test"][1] ^ 1
    with pytest.raises(ValueError):
        rows.check({**parts, "fit": [*parts["fit"][:-1], same_text]}, fold, keys)
    with pytest.raises(ValueError, match="too few"):
        draw(fit=500)


def test_text_key_ignores_layout_only():
    a = rows.text_key({"t": "Great  Wine!", "u": 3})
    assert a == rows.text_key({"u": 3, "t": "great wine"})
    assert a != rows.text_key({"t": "great wines", "u": 3})
    assert a != rows.text_key({"u": "great wine", "t": 3})


def test_regression_levels_use_training_rows_only():
    values = np.arange(100.0)
    a = rows.target(values, "score", range(50))
    changed = values.copy()
    changed[50:] = -1e9
    assert a.edges == rows.target(changed, "score", range(50)).edges
    assert a.classes == 9 and set(a.labels[:50]) == set(range(9)) and (a.labels[50:] == 8).all()
    named = rows.target(["b", "a"], "choice", [0], classes=["a", "b"])
    assert named.labels.tolist() == [1, 0]


def dataset(model, *, signal, n=180, seed=0):
    """Requests whose text holds the label when `signal` is set."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    words = np.where(y == 1, "red", "blue") if signal else np.array(["green"] * n)
    requests = [
        cohort.Request(
            {"text": {"a": f"{rng.integers(1000)} {w} ticket {i}"}},
            "noul",
            "Is it red?",
            (("false", None), ("true", None)),
        )
        for i, w in enumerate(words)
    ]
    parts = {
        "fit": list(range(80)),
        "select": list(range(80, 100)),
        "probe": list(range(100, 150)),
        "test": list(range(150, n)),
    }
    return requests, y, parts


def hide(data, selected):
    """The same states with the selected rows destroyed."""
    out = dict(data)
    at = [data["at"][r] for r in selected]
    for key in (
        "states",
        "final",
        "options",
        "option_states",
        "state",
        "question",
        "pooled",
        "logits",
    ):
        if out[key] is not None:
            out[key] = out[key].copy()
            out[key][at] = 1e6
    return out


@pytest.mark.parametrize("name", ["kev", "rev", "h2o"])
def test_dataset_trace_runs_and_respects_the_test_labels(name, monkeypatch):
    monkeypatch.setitem(cohort.config()["rows"]["budgets"], 32, {"fit": 24, "select": 8})
    model = toy.model(name)
    requests, y, parts = dataset(model, signal=True)
    data = {**trace.read_parts(model, requests, parts), "temperature": 1.0}
    table, kept = trace.ladder(data, y, 2, parts, 32)
    methods = [r["method"] for r in table]
    assert methods == [
        *("prior", "native", "calibrated", "readout", "depth", "evidence", "pooled", "mlp"),
        "frozen",
    ]
    curves = trace.depth_curves(model, data, y, 2, parts)
    assert [r["depth"] for r in curves] == [0, 1, 2, 3, 4]
    assert curves[-1]["raw_agreement"] in (1.0,) or np.isnan(curves[-1]["raw_agreement"])
    # Changing every test label changes scores, never a fitted prediction.
    flipped = y.copy()
    flipped[parts["test"]] = 1 - flipped[parts["test"]]
    _, again = trace.ladder(data, flipped, 2, parts, 32)
    assert all(np.array_equal(kept[m], again[m]) for m in kept)
    # Ladder fits never read `probe`, and depth curves never read `fit` or `select`.
    masked = hide(data, parts["probe"])
    _, same = trace.ladder(masked, y, 2, parts, 32)
    assert all(np.array_equal(kept[m], same[m]) for m in kept)
    masked = hide(data, [*parts["fit"], *parts["select"]])
    pd.testing.assert_frame_equal(
        pd.DataFrame(curves), pd.DataFrame(trace.depth_curves(model, masked, y, 2, parts))
    )


def test_a_twin_without_a_head_has_probes_only():
    model = toy.model("nox", twin=True)
    requests, y, parts = dataset(model, signal=True)
    data = {**trace.read_parts(model, requests, parts), "temperature": 1.0}
    assert np.isnan(data["logits"]).all()
    curves = trace.depth_curves(model, data, y, 2, parts)
    assert "raw_agreement" not in curves[0] and "probe_skill" in curves[0]
    with pytest.raises(ValueError):
        trace.patch_pairs(model, [])


def test_words_join_the_frozen_readout_only_where_select_prefers_them():
    model = toy.model("h2o")
    requests, y, parts = dataset(model, signal=True)
    data = {**trace.read_parts(model, requests, parts), "temperature": 1.0}
    fit, select = parts["fit"], parts["select"]
    # The pooled state is the plain mean over the text's tokens at that depth.
    row = data["encoded"][3].rows[0]
    with torch.no_grad():
        store = decoder.forward(model, [row], depths=[2])[1][2][0, : row.state + 1]
    np.testing.assert_allclose(data["pooled"][3, data["depths"].index(2)], store.mean(0), atol=1e-5)
    truth = {k: np.log(np.eye(2)[y[np.array(v)]] * 0.98 + 0.01) for k, v in parts.items()}
    useless = {k: np.log(1.0 - np.exp(v)) for k, v in truth.items()}
    big = {
        "rows": {
            **cohort.config()["rows"],
            "budgets": {32: {"fit": len(fit), "select": len(select)}},
        }
    }
    found = {}
    for name, words in (("good", truth), ("bad", useless)):
        with pytest.MonkeyPatch.context() as patch:
            patch.setitem(cohort.config(), "rows", big["rows"])
            table, _ = trace.ladder(data, y, 2, parts, 32, words=words)
        found[name] = {r["method"]: r for r in table}
    assert found["good"]["mixed"]["skill"] > found["good"]["frozen"]["skill"]
    assert found["good"]["mixed"]["share"] < 0.7
    assert found["bad"]["mixed"]["share"] > 0.7
    # The word mixture is an opponent, never the frozen readout itself.
    assert found["good"]["frozen"]["skill"] == found["bad"]["frozen"]["skill"]


def test_text_baseline_learns_words_and_survives_a_missing_class():
    texts = [f"{('blue', 'red')[i % 2]} thing" for i in range(120)]
    y = np.arange(120) % 2
    fit, select, test = range(80), list(range(80, 100)), range(100, 120)
    base = readouts.prior(y[:80], 3)
    log_p = trace.text_baseline(texts, y, 3, np.array(fit), select, list(test))
    assert readouts.scores(log_p, y[100:], base)["skill"] > 0.8
    assert np.allclose(np.exp(log_p).sum(1), 1)


def test_learning_rates_have_independent_patience(monkeypatch):
    y = np.array([0, 1])
    h = np.eye(2)
    monkeypatch.setattr(readouts, "fit", lambda *a, **kw: readouts.Linear(torch.zeros(2)))
    original = readouts.functional.cross_entropy
    seen = []
    scores = iter([1.0] * 8 + list(range(9, -1, -1)) + [0.0] * 7)

    def loss(out, target):
        if torch.is_grad_enabled():
            return original(out, target)
        seen.append(next(scores))
        return seen[-1]

    monkeypatch.setattr(readouts.functional, "cross_entropy", loss)
    readouts.tune("mlp", y, 2, native=None, states=h, options=None, select=(y, None, h, None))
    assert min(seen) == 0
