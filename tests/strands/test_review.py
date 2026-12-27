"""Regression tests for the study-level checks and the parallel report publisher."""

import hashlib
import json
import threading
from types import SimpleNamespace

import export_fixture as fx
import numpy as np
import pytest

from decisionsubtext import benchmark, paths, runner
from decisionsubtext.strands import adaptation, export, hidden_states, panel, views


def test_overlap_counts_exposures_and_ignores_absent_text():
    ids = np.array([3, 5, 5, 8, 3, -1, 8, 9, 5, 5, -1])
    counts = adaptation.input_overlap(ids, [0, 1], [2, 3], [4, 5, 6, 7], [8, 9, 10])
    assert counts == dict(
        validation_scored=2,
        validation_seen=1,
        held_scored=3,
        held_seen=2,
        test_scored=2,
        test_seen=2,
    )


def test_paired_recipe_comparisons_and_sensitivity():
    rows = fx.folds(fx.experiment2_arms()[:5])
    head = export.headline(rows)
    # Identical known scores across the whole synthetic panel.
    scores = dict(zip(views.CELLS.values(), [0.5, 0.51, 0.53, 0.58]))
    head["value"] = head.representation.map(scores).fillna(0.48)
    gains = export.group_b.dataset_gains(export.group_b.fold_gains(head))
    contrasts = export.contrast_gains(head, export.experiment2_contrasts())
    for name, value in (("lora_head_vs_zero_shot", 0.08), ("lora_head_vs_head_only", 0.07)):
        actual = contrasts.loc[contrasts.representation.eq(name), "raw_gain"]
        assert len(actual) == 126 and np.allclose(actual, value)
    assert np.allclose(views.recipe_interaction(gains).raw_gain, 0.04)
    table = views.sensitivity("experiment2", dict(dataset_gains=gains, contrasts=contrasts))
    assert len(table) == 4 and table.wins.eq(9).all()
    assert np.allclose(table.omit_one_min, table.omit_one_max)
    with pytest.raises(ValueError, match="four finite"):
        views.recipe_interaction(gains.iloc[1:])
    gains.loc[0, "raw_gain"] = np.nan
    with pytest.raises(ValueError, match="finite raw"):
        views.predictor_average(gains)


@pytest.mark.parametrize("study", ["experiment1", "experiment2"])
def test_scientific_panel_separate_from_checksum(tmp_path, monkeypatch, study):
    frames, receipt = fx.read(study, tmp_path)
    assert receipt["status"] == "verified_export"
    with pytest.raises(ValueError, match="exporter"):
        export.read_report(study, tmp_path / export.STUDIES[study]["file"])
    monkeypatch.setattr(benchmark, "selected_datasets", lambda: [{"id": d} for d, _ in fx.DATASETS])
    monkeypatch.setattr(
        panel,
        "semantics_catalog",
        lambda: {"datasets": {d: {"task_type": t} for d, t in fx.DATASETS}},
    )
    frames["coverage"] = export.coverage(frames["folds"], study)
    if study == "experiment1":
        with pytest.raises(ValueError, match="reproduction"):
            panel.validate(study, frames)
        evidence = frames["extraction"]
        evidence.loc[17] = evidence.iloc[0].to_dict() | {
            "dataset_id": fx.DATASETS[-1][0],
            "artifact_id": "extra",
        }
    else:
        fits = frames["fits"].assign(
            initial_validation_loss=0.5,
            selected_epoch=1,
            repeated_cutoffs=0,
            source_checkpoint="1" * 64,
            input_set_id="2" * 64,
            hidden_artifact="3" * 64,
            validation_seen=0,
            validation_scored=4,
            test_seen=0,
            test_scored=5,
            held_seen=1,
            held_scored=5,
        )
        fits["bundle_id"] = [
            hashlib.sha256(str((r.dataset_id, r.fold, r.cell)).encode()).hexdigest()
            for r in fits.itertuples()
        ]
        frames["fits"] = fits
        with pytest.raises(ValueError, match="training fit"):
            panel.validate(study, dict(frames, fits=fits.iloc[1:]))
        assert views.adaptation_audit(fits).fits.eq(15).all()
    panel.validate(study, frames)
    with pytest.raises(ValueError, match="headline panel"):
        panel.validate(study, dict(frames, folds=frames["folds"].iloc[5:]))
    with pytest.raises(ValueError, match="Dataset gains"):
        panel.validate(study, dict(frames, dataset_gains=frames["dataset_gains"].iloc[1:]))


def test_capture_all_positions_layers_and_hook_cleanup():
    import torch

    ids = [2, 4, 6, 8, 10, 12]
    positions = {"state_end": 0, "question_end": 1, "answer": 5, "options": [2, 4]}

    class Torso(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.middle = torch.nn.Identity()

        def forward(self, x):
            return SimpleNamespace(last_hidden_state=self.middle(x) * 3)

    class Head(torch.nn.Module):
        def forward(self, answer, options):
            return (options * answer[:, None, :]).sum(-1).log_softmax(-1)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.torso = Torso()
            self.head = Head()

        def forward(self, input_ids, attention_mask, opt_idx):
            x = self.torso(input_ids.float().unsqueeze(-1)).last_hidden_state
            return {"log_probs": self.head(x[:, -1], x[:, opt_idx[0]])}

    model = Model()
    request = dict(
        input_ids=torch.tensor([ids]),
        attention_mask=torch.ones((1, len(ids))),
        opt_idx=torch.tensor([[2, 4]]),
    )
    client = SimpleNamespace(
        torch=torch, model=SimpleNamespace(model=model), evaluate=lambda r: model(**r)
    )
    block, keys, probs, _ = hidden_states.capture_engine_vectors(
        client, request, model.torso.middle, ids, positions
    )
    assert block.flatten().tolist() == [2, 6, 4, 12, 12, 36]
    assert keys.flatten().tolist() == [18, 30] and np.isclose(probs.sum(), 1)
    with pytest.raises(ValueError, match="token IDs"):
        hidden_states.capture_engine_vectors(
            client, request, model.torso.middle, ids[::-1], positions
        )
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())


def test_parallel_failure_stages_everything_without_publication(tmp_path, monkeypatch):
    work = tmp_path / "work"
    (work / "temp").mkdir(parents=True)
    (work / ".project-root").write_text(str(tmp_path))
    monkeypatch.setenv("PROJECT_WORK_DIR", str(work))
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    monkeypatch.delenv(paths.OUTPUT_ROOT_ENV, raising=False)
    monkeypatch.setattr(runner.sys, "prefix", str(work / ".venv"))
    monkeypatch.setattr(runner, "_worker_count", lambda workers, count: 4)
    previous = paths.report_path("experiment0")
    previous.parent.mkdir(parents=True)
    previous.write_text("original")
    barrier = threading.Barrier(4, timeout=10)
    calls = []

    def execute(name, folder):
        report = folder / "reports" / paths.report_path(name).relative_to(paths.output_root())
        report.parent.mkdir(parents=True)
        report.write_text("new")
        barrier.wait()
        calls.append(name)
        if name == "experiment2":
            raise ValueError("kernel failed")
        return 1

    monkeypatch.setattr(runner, "_execute", execute)
    with pytest.raises(ValueError, match="kernel failed"):
        runner.run_all_notebooks()
    assert sorted(calls) == sorted(paths.EXPERIMENTS)
    assert previous.read_text() == "original"


def test_publish_preserves_changed_figures_and_combines_captions(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.OUTPUT_ROOT_ENV, str(tmp_path / "output"))
    stage = tmp_path / "reports"
    for name in paths.EXPERIMENTS:
        report = stage / name / "results/notebook" / paths.REPORT
        report.parent.mkdir(parents=True)
        report.write_text(name)
        figures = stage / "figures" / name
        figures.mkdir(parents=True)
        (figures / "01_test.pdf").write_bytes(b"fixture")
        (figures / "_figures.json").write_text(
            json.dumps(
                [dict(stem="01_test", caption=name, sha256=hashlib.sha256(b"fixture").hexdigest())]
            )
        )
    runner._publish(tmp_path, paths.EXPERIMENTS)
    runner._publish(tmp_path, paths.EXPERIMENTS)
    assert (paths.output_root() / paths.CAPTIONS).read_text().count("01_test") == 4
    (paths.figures_dir("synthesis") / "01_test.pdf").write_bytes(b"protected")
    paths.report_path("experiment0").write_text("prior")
    with pytest.raises(FileExistsError):
        runner._publish(tmp_path, paths.EXPERIMENTS)
    assert paths.report_path("experiment0").read_text() == "prior"
