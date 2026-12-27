"""The join with DecisionLift's published tables: verified, read-only and with known answers."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import synthetic

from decisionsubtext import analysis, budget, cohort, lift, report, study


def publish(folder, frames):
    folder.mkdir(exist_ok=True)
    listed = {}
    for name, frame in frames.items():
        frame.to_csv(folder / f"{name}.csv", index=False)
        body = (folder / f"{name}.csv").read_bytes()
        listed[f"{name}.csv"] = {"sha256": hashlib.sha256(body).hexdigest()}
    (folder / "MANIFEST.json").write_text(json.dumps({"files": listed}))
    return folder


@pytest.fixture(scope="module")
def measured():
    one = synthetic.experiment1()
    return one, synthetic.experiment2(one)


def published(one, two):
    """Gains that rise with what our models say and quality equal to ours."""
    table = analysis.join(one["ladder"], two["arms"], 2048)
    names = lift.shared()
    said = table[table["model"].isin(names)].groupby(["model", "dataset"])["calibrated"].mean()
    gains = [
        {"component": names[m], "predictor": p, "dataset": d, "gain": v / 2 + shift}
        for (m, d), v in said.items()
        for p, shift in (("linear", 0.1), ("catboost", -0.1))
    ]
    quality = [
        {"evaluation": "A1", "arm": "quality", "variant": "joint", "metric": "roc_auc",
         "component": names[m], "dataset": d, "value": 0.7}
        for m, d in said.index if d.startswith("BIN")
    ]  # fmt: skip
    board = pd.DataFrame({"component": list(names.values())})
    return {
        "paired_gains": pd.DataFrame(gains),
        "per_dataset": pd.DataFrame(quality),
        "leaderboard": board,
    }


def test_published_tables_are_verified_and_optional(measured, tmp_path, monkeypatch):
    monkeypatch.delenv("DECISIONSUBTEXT_LIFT_SUMMARIES", raising=False)
    assert lift.read() == {}
    assert lift.read(tmp_path / "nothing") == {}
    folder = publish(tmp_path / "summaries", published(*measured))
    monkeypatch.setenv("DECISIONSUBTEXT_LIFT_SUMMARIES", str(folder))
    assert "leaderboard" in lift.read()
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    assert set(lift.read(folder)) == {"leaderboard", "paired_gains", "per_dataset"}
    assert before == {p.name: p.read_bytes() for p in folder.iterdir()}
    (folder / "paired_gains.csv").write_text("changed")
    with pytest.raises(ValueError, match="differs"):
        lift.read(folder)


def test_joins_recover_what_was_planted(measured):
    one, two = measured
    theirs = published(one, two)
    table = lift.outlook(theirs, one["ladder"], two["arms"], 2048)
    assert set(table["model"]) == {"intern", "h2o", "nimble", "strands"} and len(table) == 4 * 18
    np.testing.assert_allclose(table["lift"], table["said"] / 2)
    tests = lift.associations(table).set_index("quantity")
    assert tests.loc["said", "correlation"] == pytest.approx(1)
    # Nothing is left for `held` to explain, although it contains `said` with a minus sign.
    assert pd.isna(tests.loc["held, given said", "correlation"])
    assert tests["p"].isna().all()
    direct = table.assign(lift=table["said"] + 3 * table["held"])
    assert lift.partial(direct, draws=500)["p"] < 0.01
    assert np.isnan(lift.partial(direct.iloc[1:], draws=10)["p"])
    assert np.isnan(lift.partial(direct.assign(lift=np.inf), draws=10)["p"])
    ladder = one["ladder"].assign(auc=0.7, spearman=np.nan)
    both = lift.anchor(theirs, ladder)
    assert len(both) == 4 * 3 and np.allclose(both["ours"], both["decisionlift"])
    handoff = report.measure(one, resamples=5)["handoff"]
    board = lift.board(one["ladder"], two["arms"], handoff, 2048, theirs)
    assert len(board) == 10 and board["DecisionLift gain, median"].notna().sum() == 4
    assert board["hand-off, share of network"].between(0, 1).all()
    assert (board["adapted"].diff().dropna() <= 0).all()


def test_a_shared_term_is_not_mistaken_for_a_relation():
    """The reviewer's counterexample: the gain follows `said` alone, and `held` contains -`said`."""
    rng, p, plain = np.random.default_rng(0), [], []
    for _ in range(60):
        rows = []
        for d in range(18):
            easy, best = rng.normal(size=2)
            for m in "abcd":
                said = easy + 0.2 * rng.normal()
                held = best + 0.2 * rng.normal() - said
                gain = said + 0.3 * rng.normal()
                kind = ("BIN", "MUL", "REG")[d % 3]
                rows.append((m, f"{kind}{d:02d}", said, held, gain))
        table = pd.DataFrame(rows, columns=["model", "dataset", "said", "held", "lift"])
        p.append(lift.partial(table, draws=200)["p"])
        plain.append(lift._correlation(lift._ranks(table, "held"), lift._ranks(table, "lift")))
    assert np.mean(plain) < -0.3 and np.mean(np.array(p) <= 0.05) < 0.15


def test_the_estimate_counts_the_plan():
    used = budget.usage(budget.assumed())
    assert used.groupby("stage").size().to_dict() == {
        k: len(v) for k, v in study.tasks().items() if k != "gate"
    }
    # One whole-network arm at 2,048 labels: two trials of one epoch and three epochs, of 224 steps.
    twin = used[(used["stage"] == "adapt") & (used["model"] == "gemma") & (used["steps"] == 1120)]
    assert len(twin) == 18
    low, middle, high = (budget.hours(k).to_numpy().sum() for k in ("fast", "expected", "slow"))
    assert low < middle < high
    assert set(budget.ROWS) == set(study.datasets()) and set(budget.SIZE) == set(
        cohort.config()["parents"]
    )
