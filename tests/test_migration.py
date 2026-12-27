"""Local publication, recovery and launcher checks. Never contact a scheduler."""

import json
import os
import shutil
import sqlite3
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from decisionsubtext import benchmark, history, paths
from decisionsubtext.notebook import FigureSaver
from decisionsubtext.strands import adaptation, hidden_states


def test_history_atomic_roundtrip_and_conflicts(tmp_path, monkeypatch):
    legacy = tmp_path / "input"
    previous = legacy / "C/C0/results/notebook/_previous.ipynb"
    previous.parent.mkdir(parents=True)
    previous.write_bytes(b"archived notebook")
    vector = legacy / "scores.npy"
    np.save(vector, [np.nan, -0.0, 0.125])
    frozen = tmp_path / "history"
    with monkeypatch.context() as patch:

        def interrupt(*args):
            raise OSError("Interrupted")

        patch.setattr(history.os, "rename", interrupt)
        with pytest.raises(OSError, match="Interrupted"):
            history.publish(legacy, frozen)
    assert not frozen.exists()
    assert history.publish(legacy, frozen)[0] == 2
    assert (frozen / "notebooks/C0.ipynb").read_bytes() == previous.read_bytes()
    archive = frozen / history.PACK
    with ZipFile(archive) as reader:
        assert reader.namelist() == ["scores.npy"]
        assert history.publish(legacy, frozen)[0] == 2
        assert reader.read("scores.npy") == vector.read_bytes()
    second = tmp_path / "second"
    history.publish(legacy, second)
    index = second / history.INDEX
    data = json.loads(index.read_bytes())
    assert data["historical_only"]["C0"] == "experiment0"
    data["schema"] = "decisionsubtext.history.v1"
    data["historical_only"]["C0"] = "qualification"
    index.write_text(json.dumps(data))
    original = index.read_bytes()
    assert history.verify(legacy, second)[0] == 2 and index.read_bytes() == original
    assert (second / history.PACK).read_bytes() == archive.read_bytes()
    vector.write_bytes(b"conflict")
    with pytest.raises(ValueError, match="Changed"):
        history.publish(legacy, frozen)
    with ZipFile(archive) as reader:
        vector.write_bytes(reader.read("scores.npy"))
    with ZipFile(archive, "a") as out, pytest.warns(UserWarning, match="Duplicate"):
        out.writestr("scores.npy", b"conflict")
    with pytest.raises(ValueError, match="member"):
        history.verify(legacy, frozen)
    (legacy / "cache.sqlite3-wal").touch()
    with pytest.raises(ValueError, match="snapshot"):
        history.inventory(legacy)


def test_pinned_design_and_gate():
    assert benchmark.dependency_revision() == benchmark.REVISION
    assert len(benchmark.MAIN_MODELS) == 7
    assert len(benchmark.selected_datasets()) == 18
    assert set(benchmark.MAIN_MODELS).issubset(benchmark.registry.predictors())
    assert benchmark.strands_identity()["version"] == "216d1ccb46a9e9b036eb9187b248db98480f77d4"
    assert (
        benchmark.strands_identity()["runtime_revision"]
        == "b9fc83626bcca822d00f822d6c2e151b8d244ee9"
    )
    with pytest.raises(RuntimeError, match="disabled"):
        adaptation.run_fold("D", 0, "lora_only", execute=True)
    with pytest.raises(RuntimeError, match="disabled"):
        hidden_states.extract("D", execute=True)


def test_duplicate_extraction_rolls_back_whole_batch(tmp_path):
    store = tmp_path / "vectors.sqlite3"
    recipe = {"hidden_size": 2}
    positions = dict(state_end=1, question_end=3, answer=8, options=[4, 6], tokens=9)
    rows = [
        hidden_states.encode_record(i, "choice", positions, np.ones((6, 2)), None, [0.4, 0.6], 0.0)
        for i in [1, 2]
    ]
    hidden_states.write_records(store, recipe, rows[:1])
    with pytest.raises(sqlite3.IntegrityError):
        hidden_states.write_records(store, recipe, rows[::-1])
    assert hidden_states.done_inputs(store) == {1}
    hidden_states.write_records(store, recipe, rows[1:])
    assert hidden_states.done_inputs(store) == {1, 2}


def test_preserve_unowned_figures(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.OUTPUT_ROOT_ENV, str(tmp_path))
    folder = paths.figures_dir("experiment0")
    folder.mkdir(parents=True)
    path = folder / "01_pilot.pdf"
    path.write_bytes(b"reviewed")
    FigureSaver("experiment0")
    assert path.read_bytes() == b"reviewed"


def test_research_needs_sofia_and_an_enabled_revision(monkeypatch):
    from decisionsubtext import sofia

    monkeypatch.setenv("SLURM_CLUSTER_NAME", "other")
    with pytest.raises(ValueError, match="Tier-1 Sofia"):
        paths.output_root()
    for stage in sofia.RESEARCH:
        assert not sofia.enabled(stage)


def test_experiment0_checks_record_success_and_failure(tmp_path, monkeypatch):
    from decisionsubtext import experiment0

    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    for name in (
        "SLURM_CLUSTER_NAME",
        "SLURM_JOB_ID",
        "VSC_DATA",
        "DECISIONSUBTEXT_SOFIA_PROJECT",
        paths.OUTPUT_ROOT_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(experiment0, "run_identity", lambda *args: {"commit": "fixture"})
    assert experiment0.latest_local_check()["status"] == "pending"
    codes = iter([0, 7])

    def invoke(args, *, cwd, check):
        assert args[1:] == ["-B", "-m", "src.utils.dev", "check"]
        assert cwd == tmp_path and not check
        return subprocess.CompletedProcess(args, next(codes))

    monkeypatch.setattr(experiment0.subprocess, "run", invoke)
    assert experiment0.main(["local"]) == 0
    assert experiment0.latest_local_check()["status"] == "passed"
    assert experiment0.main(["local"]) == 7
    assert experiment0.latest_local_check()["status"] == "failed"
    assert len(list(paths.manifests_dir("experiment0", "local").glob("*.json"))) == 2
    monkeypatch.setenv("SLURM_CLUSTER_NAME", "sofia")
    with pytest.raises(RuntimeError, match="workstation"):
        experiment0.main(["local"])


def test_each_experiment_owns_its_sofia_stages(capsys):
    from decisionsubtext import experiment0, sofia

    experiment0.main(["sofia", "plan"])
    stages = json.loads(capsys.readouterr().out)["stages"]
    shown = experiment0.site_plan().set_index("stage")
    assert set(shown.index) == set(stages) == set(sofia.tasks())
    for stage in sofia.TEST_STAGES:
        assert stages[stage]["experiments"] == ["experiment0"] and stages[stage]["enabled"]
    assert stages["trace"]["experiments"] == ["experiment1"] and not stages["trace"]["enabled"]
    assert stages["adapt"]["experiments"] == ["experiment2"] and not stages["adapt"]["enabled"]


def test_fold_identity_uses_outer_training_labels_only():
    from types import SimpleNamespace

    import pandas as pd

    dataset = SimpleNamespace(
        metadata=SimpleNamespace(dataset_id="D", target="target", task_type="regression"),
        source={"data_identity": "fixture"},
        frame=pd.DataFrame({"target": list(range(20))}),
    )
    split = {"split_id": "s", "folds": [{"train": list(range(16)), "test": list(range(16, 20))}]}
    before = adaptation._fold_definition(dataset, split, 0, "head_only")
    dataset.frame.loc[16:, "target"] = -100
    assert before == adaptation._fold_definition(dataset, split, 0, "head_only")
    dataset.frame.loc[0, "target"] = 20
    assert before != adaptation._fold_definition(dataset, split, 0, "head_only")


def test_cpu_finalize_checks_three_fits_and_never_trains(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import pandas as pd
    from decisionlift.core.utils.serialization import file_sha256

    dataset = SimpleNamespace(
        metadata=SimpleNamespace(
            dataset_id="D",
            target="target",
            task_type="binary_classification",
            classes=[0, 1],
            text_columns=["text"],
        ),
        source={"data_identity": "fixture"},
        frame=pd.DataFrame({"target": [0, 1] * 16, "text": ["x"] * 32}),
    )
    train, test = list(range(24)), list(range(24, 32))
    split = {"split_id": "s", "folds": [{"train": train, "test": test}]}
    cfg = adaptation.config()
    recipe = {
        **adaptation._fold_definition(dataset, split, 0, "lora_only"),
        "sources": {"input_set_id": "input", "checkpoint": "checkpoint"},
        "code_version": adaptation.training_code_id(),
    }
    joint = np.arange(32)
    parts = adaptation.crossfit_parts(
        train, dataset_id="D", split_id="s", fold=0, seed=cfg["crossfit"]["seed"]
    )
    monkeypatch.setattr(adaptation, "_joint_inputs", lambda dataset_id: ("input", joint))
    monkeypatch.setattr(adaptation, "train_fit", lambda *a, **k: pytest.fail("unwanted training"))

    def finalize():
        return adaptation._train_bundle(
            dataset, split, 0, "lora_only", tmp_path, recipe, runtime=None, finalize_only=True
        )

    for part in range(3):
        with pytest.raises(ValueError, match=f"missing cross-fit part {part}"):
            finalize()
        assert not (tmp_path / "manifest.json").exists()
        opt, val, hold = adaptation._fit_rows(
            np.asarray(train), parts, joint, part, dataset_id="D", fold=0, cfg=cfg
        )
        scores = np.full((32, 2), np.nan)
        p = (part + 1) / 4
        scores[hold.tolist() + test] = [p, 1 - p]
        array = tmp_path / f"fit_{part}.npy"
        np.save(array, scores)
        report = {
            "part": part,
            "cell": "lora_only",
            "kind": "noul",
            "options": 2,
            "bin_edges": None,
            "optimizer_rows": opt.tolist(),
            "validation_rows": val.tolist(),
            "held_out_rows": hold.tolist(),
            "checkpoint": "checkpoint",
            "recipe": recipe,
            "sha256": file_sha256(array),
            "best_validation_loss": 0.3,
            "initial_validation_loss": 0.4,
            "input_overlap": adaptation.input_overlap(joint, opt, val, hold, test),
            "seconds": 1,
            "peak_gpu_bytes": 100,
            "history": [{"examples": len(opt), "optimizer_steps": 1, "validation_loss": 0.3}],
        }
        (tmp_path / f"fit_{part}.json").write_text(json.dumps(report))
    published = finalize()
    assert finalize()["artifact_id"] == published["artifact_id"]
    result = np.load(tmp_path / "probabilities.npy")
    np.testing.assert_array_equal(result[train, 0], (parts + 1) / 4)
    assert (result[test] == 0.5).all()
    (tmp_path / "fit_1.npy").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="missing or changed"):
        finalize()


def test_public_comparison_rejects_bad_folds():
    from types import SimpleNamespace

    from decisionsubtext.strands.leaderboard import _folds

    rows = [
        dict(
            fold=i, split_id="same", predictor_checkpoint="fixed", metric="auc", rows=15, score=0.6
        )
        for i in range(5)
    ]
    config = SimpleNamespace(per_fold=rows, status="ok")
    assert len(_folds(config, "auc")) == 5
    for invalid in [
        dict(split_id="other"),
        dict(fold=0),
        dict(score=np.nan),
        dict(predictor_checkpoint="changed"),
        dict(metric="rmse"),
        dict(rows=0),
    ]:
        with pytest.raises(ValueError):
            _folds(SimpleNamespace(per_fold=rows[:4] + [rows[-1] | invalid], status="ok"), "auc")


def test_managed_workspace_and_isolated_checkout(tmp_path, monkeypatch):
    from src.utils import dev
    from src.utils import paths as local

    # pytest scratch can itself be inside a registered workspace. Simulate a
    # separate home without hiding any registration below the fixture root.
    outer = {p / name for p in tmp_path.parents for name in (".project-root", ".git")}
    exists, lexists = Path.exists, os.path.lexists
    monkeypatch.setattr(Path, "exists", lambda p: p not in outer and exists(p))
    monkeypatch.setattr(os.path, "lexists", lambda p: p not in outer and lexists(p))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for key in ("PROJECT_WORK_DIR", "PROJECT_RUN_DIR", "UV_CACHE_DIR", "VSC_DATA"):
        monkeypatch.delenv(key, raising=False)
    main = tmp_path / "main"
    main.mkdir()
    monkeypatch.setattr(local, "REPO_ROOT", main)
    project = local.work_dir(claim=True)
    agent = project / "agents/codex/run-example"
    scratch = agent / "scratch"
    scratch.mkdir(parents=True)
    monkeypatch.setenv("PROJECT_RUN_DIR", str(scratch))
    monkeypatch.setenv("PROJECT_REPO_ROOT", str(main))
    routes = dev.locations()
    assert routes["TEMP"] == routes["TMPDIR"] == scratch
    assert routes["UV_PROJECT_ENVIRONMENT"] == project / ".venv"
    checkout = agent / "build"
    checkout.mkdir()
    monkeypatch.setattr(local, "REPO_ROOT", checkout)
    with pytest.raises(ValueError, match="managed scratch"):
        dev.locations()
    monkeypatch.delenv("PROJECT_RUN_DIR")
    nested = local.work_dir(claim=True)
    assert nested.parent == project / "checkouts" and len(nested.name) == 12
    assert Path((nested / ".project-root").read_text().strip()) == checkout
    assert dev.locations()["UV_PROJECT_ENVIRONMENT"] == nested / ".venv"
    assert dev.locations()["UV_CACHE_DIR"] == routes["UV_CACHE_DIR"]
    monkeypatch.setenv("PROJECT_WORK_DIR", str(project / "checkouts/wrong"))
    with pytest.raises(ValueError, match="hashed"):
        local.work_dir(claim=True)
    monkeypatch.setenv("PROJECT_WORK_DIR", str(project))
    with pytest.raises(ValueError, match="separate"):
        local.work_dir()


def test_launcher_requires_current_lock(tmp_path):
    import sys

    root = tmp_path / "source"
    shutil.copytree("src/utils", root / "src/utils", ignore=shutil.ignore_patterns("__pycache__"))
    (root / "pyproject.toml").write_text(
        '[project]\nname="test-lock"\nversion="1"\nrequires-python=">=3.12"\n'
    )
    env = dict(os.environ, UV_OFFLINE="true")
    env.pop("PROJECT_WORK_DIR", None)

    def invoke():
        return subprocess.run(
            [sys.executable, "-B", "-m", "src.utils.dev", "tree"],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )

    missing = invoke()
    assert missing.returncode and "Missing uv.lock" in missing.stderr
    # Test uv against the changed manifest without claiming a second workspace.
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "from src.utils.dev import _uv_args;print(*_uv_args(['tree']))",
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.split() == ["tree", "--locked"]
    lock = root / "uv.lock"
    shutil.copyfile("uv.lock", lock)
    previous = lock.read_bytes()
    stale = subprocess.run(
        ["uv", *result.stdout.split()],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert stale.returncode and "--locked" in stale.stderr
    assert lock.read_bytes() == previous


def test_offline_export_publisher_and_fold_rejections(tmp_path, monkeypatch):
    import export_fixture as fixture

    from decisionsubtext.strands import export, panel

    monkeypatch.setenv(paths.OUTPUT_ROOT_ENV, str(tmp_path))
    study = "experiment1"
    with pytest.raises(RuntimeError, match="fold store"):
        export.build(study)
    records = fixture.folds(fixture.experiment1_arms()[:4])
    for key, bad in [
        ("split_id", "other"),
        ("checkpoint_id", "different"),
        ("outer_fold", 1),
        ("value", np.nan),
    ]:
        invalid = records.copy()
        invalid.loc[0, key] = bad
        with pytest.raises(ValueError):
            export.build_tables(study, invalid)
    with pytest.raises(ValueError, match="five distinct"):
        export.build_tables(study, records.iloc[1:])
    with pytest.raises(ValueError, match="paired baseline"):
        export.build_tables(study, records[records.feature_set != "non_text"])
    monkeypatch.setattr(export, "collect_folds", lambda name: records)
    monkeypatch.setattr(export, "extraction_table", fixture.extraction)
    monkeypatch.setattr(export.study_export, "job_origin", lambda: "fixture")
    requests = []
    monkeypatch.setattr(export.study_export, "require_export_allocation", requests.append)
    monkeypatch.setattr(
        export,
        "run_identity",
        lambda *names: {"commit": "a" * 40, "dirty": False, "versions": export.versions(*names)},
    )
    monkeypatch.setattr(
        benchmark, "selected_datasets", lambda: [{"id": d} for d, _ in fixture.DATASETS]
    )
    monkeypatch.setattr(
        panel,
        "semantics_catalog",
        lambda: {"datasets": {d: {"task_type": t} for d, t in fixture.DATASETS}},
    )
    with pytest.raises(ValueError, match="headline panel"):
        export.build(study)
    assert not export.export_path(study).exists()
    records = fixture.folds(fixture.experiment1_arms())
    evidence = fixture.extraction()
    evidence.loc[17] = evidence.iloc[0].to_dict() | {
        "dataset_id": fixture.DATASETS[-1][0],
        "artifact_id": "extra",
    }
    monkeypatch.setattr(export, "extraction_table", lambda: evidence)
    export.build(study)
    assert requests == ["DecisionSubtext experiment1"] * 2
    frames, receipt = export.read_report(study)
    assert receipt["panel"] == "complete"
    assert receipt["run"]["versions"] == {"experiment1": 1}
    assert receipt["run"]["commit"]
    assert frames["folds"].equals(records)
    with pytest.raises(FileExistsError):
        export.build(study)
    assert export.read(study)[1]["sha256"] == receipt["sha256"]
