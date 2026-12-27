"""The whole study in miniature: stages, resume, tampering, export and statistics."""

import io
import zipfile

import numpy as np
import pandas as pd
import pytest
import toy_study

from decisionsubtext import analysis, bundles, cohort, evidence, study

RULE = study.window_rule  # the real one, before the miniature replaces it


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """Every task of experiments 1 and 2 on toy models, run once for this file."""
    patch = pytest.MonkeyPatch()
    small = toy_study.shrink(patch)
    where = toy_study.site(tmp_path_factory.mktemp("run"))
    toy_study.run_all(where.root)
    frames = {}
    for name in ("experiment1", "experiment2"):
        target = evidence.export(where, name)
        frames[name] = evidence.unpack(target.read_bytes(), name)
    yield where, frames, small
    patch.undo()
    study.tasks.cache_clear()


def test_plan_covers_every_cell_once():
    study.tasks.cache_clear()
    plan = study.tasks()
    assert {k: len(v) for k, v in plan.items()} == {
        "gate": 10,
        "controlled": 10 + 5,
        # Five models on two replicates, five on one, and every untuned parent on one.
        "trace": 5 * 18 * 2 + 5 * 18 + 10 * 18,
        "adapt": 5 * 18 * 2 + 5 * 18 + 5 * 18,
        "windows": 5 * 18,
    }
    names = [study.label(s, t) for s, ts in plan.items() for t in ts]
    assert len(set(names)) == len(names)
    released = [t for t in plan["adapt"] if not t["twin"]]
    # First replicate: two whole-network arms per budget. Second replicate: one. Three controls on
    # three datasets of the shared backbone.
    assert sum(len(study.arms(t)) for t in released) == 180 * 4 + 90 * 2 + 5 * 3 * 3
    assert not any("window" in arm for t in released for _, arm in study.arms(t))
    # Eight windows once, and a second seed on three datasets.
    windows = plan["windows"]
    assert {t["model"] for t in windows} == set(cohort.shared())
    assert sum(len(study.arms(t, "windows")) for t in windows) == 90 * 8 + 5 * 3 * 8
    assert all(study.arms(t) == [(2048, "lora")] for t in plan["adapt"] if t["twin"])
    # No task carries a result of another one.
    assert all(
        set(t) == {"model", "twin", "dataset", "replicate"} for t in [*plan["adapt"], *windows]
    )


def test_exports_are_complete_and_metrics_only(finished, monkeypatch):
    where, frames, _ = finished
    one, receipt = frames["experiment1"]
    two, _ = frames["experiment2"]
    assert set(one["ladder"]["method"]) == {
        "evidence",
        "pooled",
        "mixed",
        "prior",
        "native",
        "calibrated",
        "readout",
        "depth",
        "head",
        "mlp",
        "frozen",
        "text",
    }
    assert np.allclose(one["ladder"].query("method == 'prior'")["skill"], 0)
    assert receipt["inputs"]["rows"] == "0" * 64 and len(receipt["bundles"]) == 7 + 22
    # Whole network: 4 models x 2 datasets x 4 arms, a second replicate of 3 x 2 x 2, 3 x 2 seeds
    # and permuted labels, 3 x 2 twins. Windows: 3 x 2 x 2 and one second seed for 3 models.
    assert len(two["arms"]) == 32 + 12 + 6 + 6 + 12 + 3
    assert set(two["history"]["phase"]) == {"trial", "selected_trial"}
    assert (two["arms"]["parameters"] > 0).all()
    assert set(two["accessible"]["network"]) == {"released", "released_probe_rows", "adapted"}
    # Both networks used the same number of labels.
    used = two["accessible"].pivot(
        index=["model", "dataset", "replicate"], columns="network", values="labels"
    )
    assert (used["released"] - used["adapted"] == 32).all()
    assert len(two["elsewhere"]) == 14 and two["elsewhere"]["released_loss"].notna().all()
    # A twin of a pointer model has no native answer.
    twins = one["ladder"][one["ladder"]["twin"]]
    assert "native" not in set(twins[twins["model"] == "kev"]["method"])
    assert "native" in set(twins[twins["model"] == "rev"]["method"])
    text = (where.root / "experiment1/results/experiment1_export.zip").read_bytes()
    assert b"ticket" not in text
    assert evidence.export(where, "experiment1", reuse=True).read_bytes() == text
    with monkeypatch.context() as patch:
        patch.setattr(evidence, "run_identity", lambda *args: {"commit": "changed"})
        with pytest.raises(FileExistsError):
            evidence.export(where, "experiment1", reuse=True)
    assert (where.root / "experiment1/results/experiment1_export.zip").read_bytes() == text
    with pytest.raises(FileExistsError):
        evidence.export(where, "experiment1")


def test_selection_and_score_coverage_is_required(finished):
    where, frames, _ = finished
    one = frames["experiment1"][0]
    ladder = one["ladder"]
    missing = ladder.drop(ladder.index[ladder["method"] == "frozen"][0])
    with pytest.raises(ValueError, match="Incomplete ladder"):
        evidence.validate({**one, "ladder": missing}, "experiment1")
    bad = ladder.copy()
    bad.loc[0, "skill"] = np.inf
    with pytest.raises(ValueError, match="non-finite scores"):
        evidence.validate({**one, "ladder": bad}, "experiment1")
    task = next(t for t in study.tasks()["adapt"] if not t["twin"] and t["dataset"] == "TOY_SCORE")
    with (
        zipfile.ZipFile(study.folder(where, "adapt", task, 32, "lora")) as archive,
        np.load(io.BytesIO(archive.read("arrays.npz"))) as stored,
    ):
        assert {"head:log_scale", "head:bias", "target_edges"} <= set(stored)
        assert stored["target_edges"].shape == (8,) and stored["head:bias"].shape == (9,)
        model = where.load_model(task["model"], False)
        data = where.load_data(task["dataset"])
        settings = study.load_config("experiment2")["training"]
        restored, head = study.finetune.restore_lora(model, stored, settings)
        try:
            rows = [model.encode(data.requests[i]) for i in stored["test_rows"]]
            predicted = study.finetune.predict(restored, head, rows)
            np.testing.assert_allclose(predicted, stored["test"], atol=1e-5)
        finally:
            study.finetune.release(model, restored)


def test_reruns_reuse_and_other_versions_are_refused(finished):
    where, _, _ = finished
    task = study.tasks()["trace"][0]
    assert study.run_trace(where, task) == "reused"
    assert study.run_adapt(where, study.tasks()["adapt"][0]) == "reused"
    other = study.Site(where.root, None, None, {"rows": "f" * 64}, "cpu")
    with pytest.raises(ValueError, match="another version"):
        study.run_trace(other, task)


def test_changed_bundles_and_exports_are_refused(finished, tmp_path):
    where, frames, _ = finished
    folder = tmp_path / "bundle.zip"
    bundles.write(folder, {"a": 1}, {"t": [{"x": 1}]}, {"v": np.ones(2)}, {"n": 1})
    assert bundles.finished(folder, {"a": 1}) and not bundles.finished(tmp_path / "no.zip", {})
    assert [p.name for p in tmp_path.iterdir()] == ["bundle.zip"]
    with pytest.raises(FileExistsError):
        bundles.write(folder, {"a": 1}, {})
    with zipfile.ZipFile(folder) as archive:
        members = {n: archive.read(n) for n in archive.namelist()}
    stream = io.BytesIO()
    pd.DataFrame([{"x": 2}]).to_parquet(stream)
    with zipfile.ZipFile(folder, "w") as archive:
        for name, body in {**members, "t.parquet": stream.getvalue()}.items():
            archive.writestr(name, body)
    with pytest.raises(ValueError, match="Changed file"):
        bundles.manifest(folder)
    tables, receipt = frames["experiment2"]
    kept = {k: receipt[k] for k in ("experiment", "versions", "window_rule")}
    short = {**tables, "arms": tables["arms"].iloc[1:]}
    with pytest.raises(ValueError, match="Incomplete arms"):
        evidence.unpack(evidence.pack(short, kept), "experiment2")
    twice = {**tables, "arms": pd.concat([tables["arms"], tables["arms"].iloc[:1]])}
    with pytest.raises(ValueError, match="Duplicate"):
        evidence.unpack(evidence.pack(twice, kept), "experiment2")
    old = {**kept, "versions": {"cohort": 0}}
    with pytest.raises(ValueError, match="another version"):
        evidence.unpack(evidence.pack(tables, old), "experiment2")


def test_windows_wait_for_hand_offs_that_differ(finished, monkeypatch):
    where, frames, _ = finished
    # The real rule reads the finished traces. Two windows can never test H2.
    monkeypatch.undo()
    with monkeypatch.context() as patch:
        patch.setattr(bundles, "table", lambda *a: pd.DataFrame())
        assert RULE(where) == {"testable": False, "handoffs": {}}
    real = RULE(where)
    assert not real["testable"] and set(real["handoffs"]) <= {"kev", "rev", "h2o"}
    monkeypatch.setattr(study, "gates_passed", lambda site: True)
    monkeypatch.setattr(study, "window_rule", RULE)
    # Refused as a success, so the run can still be sealed as complete.
    assert "not testable" in study.run(where, "windows", 0)
    # The next task reads the stored verdict instead of 180 traces.
    monkeypatch.setattr(study, "window_rule", None)
    assert study.released(where) == real
    monkeypatch.setattr(study, "window_rule", RULE)
    with pytest.raises(RuntimeError, match="window rule needs"):
        RULE(study.Site(where.root / "empty", None, None, where.inputs, "cpu"))
    # An export without windows is complete when the rule said so, and only then.
    tables, receipt = frames["experiment2"]
    kept = {k: receipt[k] for k in ("experiment", "versions")}
    short = {**tables, "arms": tables["arms"][~tables["arms"]["arm"].str.startswith("window")]}
    body = evidence.pack(short, {**kept, "window_rule": {"testable": False, "handoffs": {}}})
    found, _ = evidence.unpack(body, "experiment2")
    assert len(found["arms"]) == len(short["arms"])
    body = evidence.pack(short, {**kept, "window_rule": {"testable": True, "handoffs": {}}})
    with pytest.raises(ValueError, match="Incomplete arms"):
        evidence.unpack(body, "experiment2")


def test_analysis_runs_on_the_export(finished):
    _, frames, _ = finished
    one, two = frames["experiment1"][0], frames["experiment2"][0]
    handoff = pd.DataFrame({"model": list(cohort.models()), "handoff": [1.0, 2, 3, 4]})
    out = analysis.hypotheses(one["ladder"], two["arms"], handoff)
    assert list(out["hypothesis"]) == ["H1", "H2"]
    # Two windows have one boundary, so H2 must say it cannot be tested.
    assert out["p"].isna().tolist() == [False, True] and out["role"][1] == "exploratory"
    assert not analysis.robustness(one["ladder"], two["arms"], 32).empty
    assert len(analysis.decision_training(one["ladder"], two["arms"], 32)) == 6
    assert set(analysis.controls(two["arms"])["arm"]) == {"lora", "lora-seed1", "lora-shuffled"}
    if "bridge" in one:
        analysis.handoff_summary(analysis.bridge_handoffs(one["bridge"]))
        analysis.bridge_curves(one["bridge"])
    gains = analysis.accounting(one["ladder"], two["arms"], 32)
    np.testing.assert_allclose(
        gains["overlap"], gains["readout"] + gains["network"] - gains["both"]
    )
    assert len(analysis.rerouting(two["accessible"], one["ladder"], two["arms"], 32)) == 14
    assert {"mean", "low", "high"} <= set(analysis.curve_summary(one["curves"], "probe_skill"))
    analysis.handoffs(one["facts"], one["patched"], resamples=5)
    analysis.binding_shares(one["binding"])
    analysis.steps(one["ladder"], 8)
    analysis.reach_depth(one["curves"], "probe_skill")
