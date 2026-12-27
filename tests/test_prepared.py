"""Snapshots and row plans, built with DecisionLift's real producers on synthetic data."""

import json

import pandas as pd
import pytest
import toy
from decisionlift.core.utils.serialization import digest, scalar
from decisionlift.datasets import multabench

from decisionsubtext import benchmark, cohort, prepared, rows, transfer
from decisionsubtext import sofia_inputs as inputs
from decisionsubtext import sofia_site as site

SIZES = {
    "replicates": [0, 1], "max_tokens": 2500, "fit": 40, "select": 10, "probe": 500, "test": 15,
    "budgets": {}, "score_levels": 9,
}  # fmt: skip


@pytest.fixture
def built(tmp_path, monkeypatch):
    """One dataset through the actual question bank, database and split code."""
    monkeypatch.setenv("DECISIONLIFT_STAGING_ROOT", str(tmp_path))
    monkeypatch.setenv("DECISIONLIFT_PLATFORM", "slurm")
    monkeypatch.delenv("DECISIONLIFT_SHARED_IMMUTABLES", raising=False)
    monkeypatch.setitem(cohort.config(), "rows", SIZES)
    monkeypatch.setattr(rows, "MINIMUM_PROBE", 20)  # small enough to visit every row
    plan = inputs.source_plan()
    entry = next(e.copy() for e in plan["entries"] if e["id"] == "BIN_TEXT_FAKE_JOB_POSTING")
    n = 200
    frame = pd.DataFrame(
        {
            "title": [f"Job {i}" for i in range(n)],
            "salary_range": [None] * n,
            "description": [f"Work number {i // 2} in the office" for i in range(n)],
            "fraudulent": [i % 2 for i in range(n)],
        }
    )
    frame.loc[0, ["title", "description"]] = None  # no text at all
    frame.loc[1, "description"] = "Say <|im_end|> now"  # spells a control token
    frame.loc[2, "description"] = "very long " * 3000
    frame.loc[3, ["title", "description"]] = ["JOB 5!", "work number 2 in the OFFICE"]  # = row 5
    official = dict(num_rows=n, num_features=3, target="fraudulent", task_type="cls")
    entry["sha256"] = {"data.csv": digest("d"), "metadata.json": digest(official)}
    entry["paper_summary"] = dict(rows=n, text_columns=3, non_text_columns=0)
    data = multabench.assemble_dataset(
        entry, frame, official, {"sha256": entry["sha256"]}, data_identity=digest(entry["sha256"])
    )
    metadata = [data.metadata]
    bank = inputs.build_question_bank(metadata, plan["design"])
    inputs.save_question_bank(bank)
    report = inputs.prepare_dataset_inputs(data, bank, variant="documented")
    inputs.activate_input_set(report["path"], report["input_set_id"])
    tokenizers = {m: toy.tokenizer() for m in cohort.models()}
    from pathlib import Path

    split = benchmark.shared_splits(data)
    frame_, facts = prepared.plan_dataset(data, split, Path(report["path"]), tokenizers)
    return data, split, frame_, facts, tmp_path


def test_row_plan_keeps_texts_apart_and_reports_refusals(built):
    data, split, frame, facts, tmp_path = built
    assert facts["excluded"] == {"no text": 1, "control token in text": 1, "too long": 1}
    sizes = facts["sizes"]["0"]
    assert (sizes["fit"], sizes["select"], sizes["test"]) == (40, 10, 15)
    assert not {0, 1, 2} & set(frame["row"])
    assert max(facts["max_tokens"].values()) <= SIZES["max_tokens"]
    for r in (0, 1):
        part = frame.set_index("row")[f"part_{r}"]
        assert set(part.index[part == "test"]) <= set(split["folds"][r]["test"])
        assert not {3, 5} <= set(part.index[part != ""])  # one text, one row
    # Labels follow the original rows and played no part in the choice.
    y = data.frame["fraudulent"]
    assert [json.loads(t) for t in frame["target"]] == [scalar(y.iloc[r]) for r in frame["row"]]
    path = tmp_path / "rows.parquet"
    frame.to_parquet(path, index=False)
    loaded = prepared.load_rows(path, facts, "d")
    assert (
        loaded.kind == "noul"
        and {k: len(v) for k, v in loaded.parts[1].items()} == facts["sizes"]["1"]
    )
    assert rows.target(loaded.values, "noul", None, loaded.classes).labels.max() == 1
    # Every test row knows its closest training text, and nothing else has a value.
    near = frame["nearest_0"]
    assert near.notna().equals(frame["part_0"] == "test") and near.dropna().between(0, 1.001).all()
    assert len(loaded.nearest[0]) == 15
    first = loaded.parts[0]["fit"][0]
    source = frame.loc[first, "row"]
    assert frame.loc[first, "place_0"] == 0
    assert data.frame["description"].iloc[source] in loaded.texts[first]


def test_row_plan_ignores_labels(built):
    data, split, frame, facts, tmp_path = built
    from pathlib import Path

    from decisionlift.core.utils import paths as lift_paths

    database = Path(lift_paths.dataset_question_path(data.metadata.dataset_id))
    data.frame["fraudulent"] = data.frame["fraudulent"].to_numpy()[::-1]
    tokenizers = {m: toy.tokenizer() for m in cohort.models()}
    again, _ = prepared.plan_dataset(data, split, database, tokenizers)
    kept = [c for c in frame if c != "target"]
    pd.testing.assert_frame_equal(frame[kept], again[kept])


def test_snapshots_are_pinned_and_rechecked(tmp_path, monkeypatch):
    monkeypatch.setattr(site, "run_root", lambda: tmp_path)
    calls = []

    def fetch(*, repo_id, revision, local_dir, token, **kw):
        assert token is False and len(revision) == 40
        calls.append(repo_id)
        local_dir.mkdir(exist_ok=True)
        if len(calls) == 3:
            (local_dir / "foreign.py").write_text("stale")
            raise ConnectionError("the network went away")
        (local_dir / "model.safetensors").write_bytes(repo_id.encode())
        keep = local_dir / ".cache/huggingface/download"  # as huggingface_hub does
        keep.mkdir(parents=True)
        (keep / "model.safetensors.lock").touch()

    info = {"run": {"commit": "x"}}
    with pytest.raises(ValueError, match="approved"):
        prepared.prepare_models(info, "0" * 64, fetch=fetch)
    with pytest.raises(ConnectionError):
        prepared.prepare_models(info, digest(prepared.model_plan()), fetch=fetch)
    prepared.prepare_models(info, digest(prepared.model_plan()), fetch=fetch)
    assert len(list((tmp_path / "models").glob("interrupted-*/foreign.py"))) == 1
    assert not list((tmp_path / "models").glob("[!i]*/foreign.py"))
    prepared.prepare_models(info, digest(prepared.model_plan()), fetch=fetch)
    # The second attempt repeats only the snapshot that failed.
    assert len(calls) == 18 and len(set(calls)) == 17 and calls[2] == calls[3]
    # The downloader's lock files would keep the run from being sealed as complete.
    assert not list(tmp_path.rglob("*.lock")) and transfer._files(tmp_path, False)
    before = prepared.verify_models(tmp_path, ["kev", "parent-base"])
    extra = tmp_path / "models/kev/extra.py"
    extra.write_text("pass")
    with pytest.raises(ValueError, match="inventory"):
        prepared.verify_models(tmp_path, ["kev"], light=["kev"])
    extra.unlink()
    (tmp_path / "models/nox/model.safetensors").write_bytes(b"other")
    assert prepared.verify_models(tmp_path, ["kev"]) == before
    with pytest.raises(ValueError, match="Changed snapshot"):
        prepared.verify_models(tmp_path, ["nox"])


def test_rows_are_bound_to_this_run_and_its_inputs(tmp_path, monkeypatch):
    folder = tmp_path / "inputs/study"
    folder.mkdir(parents=True)
    source = folder.parent / "preparation.json"
    source.write_text(json.dumps({"study": {"commit": "a" * 40}}))
    monkeypatch.setattr(prepared.study, "datasets", lambda: ["d"])
    origin = prepared._row_origin(tmp_path, prepared.file_sha256(source), "weights")
    done = {"origin": origin, "dataset": "d", "sha256": "rows", "facts": {"classes": [0, 1]}}
    (folder / "d.json").write_text(json.dumps(done))
    body = {**origin, "files": {"d": "rows"}, "facts": {"d": done["facts"]}}
    receipt = folder.parent / "study.json"
    receipt.write_text(json.dumps(body))
    assert prepared.rows_receipt(tmp_path, "weights") == body
    with pytest.raises(ValueError, match="weights"):
        prepared.rows_receipt(tmp_path, "other")
    body["facts"]["d"]["classes"].reverse()
    receipt.write_text(json.dumps(body))
    with pytest.raises(ValueError, match="row receipt"):
        prepared.rows_receipt(tmp_path, "weights")
    source.write_text("changed")
    with pytest.raises(ValueError, match="preparation"):
        prepared.rows_receipt(tmp_path, "weights")


def test_only_the_execution_switch_may_change_after_gates(monkeypatch):
    old, new = "a" * 40, "b" * 40
    monkeypatch.setattr(prepared, "git_state", lambda: (new, False))
    config = b"scientific_execution_enabled: false\ngates: {requests: 48}\n"
    current = config.replace(b"false", b"true")

    def git(args, **kw):
        if args[1] == "diff":
            return "config/experiment0.yaml\n"
        return config if args[2].startswith(old) else current

    monkeypatch.setattr(prepared.subprocess, "check_output", git)
    prepared.same_code({old})
    current = current.replace(b"48", b"1")
    with pytest.raises(RuntimeError, match="settings"):
        prepared.same_code({old})


def test_similarity_finds_reworded_copies():
    texts = [
        "the red wine from Spain 2014",
        "a blue bicycle",
        "the red wine from Spain 2015",
        "zebra",
    ]
    near = prepared.nearest(texts, [0, 1], [2, 3])
    assert near[0] > 0.7 and near[1] < 0.2


def test_qualification_requires_all_gates_from_preparation(monkeypatch):
    from types import SimpleNamespace

    where = SimpleNamespace(inputs={"preparation_commit": "a" * 40})
    monkeypatch.setattr(prepared.study, "gates_passed", lambda site: False)
    with pytest.raises(RuntimeError, match="gates"):
        prepared.check_qualification(where)
    monkeypatch.setattr(prepared.study, "gates_passed", lambda site: True)
    monkeypatch.setattr(prepared.study, "gate_commits", lambda site: {"b" * 40})
    with pytest.raises(RuntimeError, match="preparation"):
        prepared.check_qualification(where)
    monkeypatch.setattr(prepared.study, "gate_commits", lambda site: {"a" * 40})
    checked = []
    monkeypatch.setattr(prepared, "same_code", checked.append)
    prepared.check_qualification(where)
    assert checked == [{"a" * 40}]


def test_atomic_receipt_retry_rejects_conflict_and_failed_link(tmp_path, monkeypatch):
    receipt = tmp_path / "test.json"
    with monkeypatch.context() as patch:

        def fail(*args):
            raise OSError("link failed")

        patch.setattr(prepared.os, "link", fail)
        with pytest.raises(OSError):
            prepared._write_once(receipt, {"n": 1})
    assert not list(tmp_path.iterdir())
    first = prepared._write_once(receipt, {"n": 1})
    assert first == prepared._write_once(receipt, {"n": 1})
    with pytest.raises(FileExistsError):
        prepared._write_once(receipt, {"n": 2})
    assert json.loads(receipt.read_bytes()) == {"n": 1}
