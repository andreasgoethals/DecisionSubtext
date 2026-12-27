"""Every figure draws from an export-shaped table with invented numbers. Set FIGURE_DIR to look."""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest
import synthetic
from decisionlift.reporting import style

from decisionsubtext import analysis, report


@pytest.fixture(scope="module")
def drawn():
    style.apply()
    zero, one = synthetic.experiment0(), synthetic.experiment1()
    two = synthetic.experiment2(one)
    views = report.measure(one, two, resamples=20)
    items = []
    for group in (
        report.experiment0_figures(zero),
        report.experiment1_figures(one, views),
        report.experiment2_figures(one, two, views),
        report.synthesis_figures(one, two, views),
    ):
        for item in group:
            plt.close(item[0])  # Keep the canvas for inspection without a live pyplot manager.
            items.append(item)
    return items, views, one, two


def test_every_figure_has_a_name_a_caption_and_fits_the_page(drawn):
    items = drawn[0]
    names = [name for _, name, _ in items]
    assert len(set(names)) == len(names) >= 16
    for fig, name, caption in items:
        assert fig.get_figwidth() <= style.WIDTH_FULL + 1e-6 and fig.get_figheight() <= 4.81
        assert len(caption) > 60 and "synthetic" not in caption
        fig.canvas.draw()
        if folder := os.getenv("FIGURE_DIR"):
            fig.savefig(Path(folder) / f"{name}.png", dpi=130)
        plt.close(fig)


def test_views_recover_the_planted_structure(drawn):
    _, views, one, two = drawn
    found = views["handoff"].set_index("model")["handoff"]
    for model, depth in synthetic.HANDOFF.items():
        assert abs(found[model] - depth) < 1.2
    # A task that a model cannot do never gives it a hand-off.
    tasks = views["controlled_handoffs"]
    assert not ((tasks["model"] == "rev") & (tasks["task"] == "chain")).any()
    out = views["hypotheses"].set_index("hypothesis")
    assert out.loc["H1", "mean"] == pytest.approx(0.04, abs=0.01)
    # The invented bump is smooth, so its kink at the hand-off is small. Only its sign is planted.
    assert out.loc["H2", "mean"] > 0
    shuffled = analysis.controls(two["arms"]).query("arm == 'lora-shuffled'")["skill"]
    assert shuffled.abs().max() < 0.05
    assert isinstance(views["gains"], pd.DataFrame) and len(views["gains"]) == 5 * 18


def test_nothing_breaks_when_the_rule_keeps_windows_from_running(drawn):
    _, _, one, two = drawn
    short = {**two, "arms": two["arms"][~two["arms"]["arm"].str.startswith("window")]}
    views = report.measure(one, short, resamples=5)
    out = views["hypotheses"].set_index("hypothesis")
    assert out.loc["H1", "p"] < 0.001 and pd.isna(out.loc["H2", "mean"])
    table = report.claims(one, short, views).set_index("claim")["verdict"]
    assert table[[c for c in table.index if c.startswith("H2")]].tolist() == ["not testable"]
    for fig, *_ in (
        *report.experiment2_figures(one, short, views),
        *report.synthesis_figures(one, short, views),
    ):
        fig.canvas.draw()
        plt.close(fig)


def test_tables_cover_every_model(drawn):
    _, views, one, two = drawn
    assert len(report.probe_limits(one["curves"])) == 10
    check = report.reach_check(one["curves"], views["handoff"])
    assert len(check) == 10 and check.drop(columns="model").stack().between(0, 1).all()
    assert len(views["first_by_model"]) == 10
    assert views["windows"]["gain of whole network"].isna().sum() == 1
    verdicts = report.claims(one, two, views).set_index("claim")["verdict"]
    assert "supported" not in [v for c, v in verdicts.items() if c.startswith("H2")]


def test_synthesis_does_not_infer_accessibility_from_h1(drawn):
    _, views, one, two = drawn
    hypotheses = views["hypotheses"].copy()
    hypotheses.loc[hypotheses["hypothesis"] == "H1", "p"] = float("nan")
    table = report.claims(one, two, {**views, "hypotheses": hypotheses})
    assert table.loc[table["claim"].str.startswith("H1"), "verdict"].item() == "open"
    assert (
        table.loc[table["claim"].str.startswith("Adaptation makes"), "verdict"].item()
        == "descriptive only"
    )


def test_reports_do_not_mix_runs(monkeypatch):
    monkeypatch.setattr(report, "load", lambda n: ({"data": 1}, {"inputs": {"run_id": n}}))
    with pytest.raises(ValueError, match="different"):
        report.load_together("experiment1", "experiment2")


def execute(name, exports, monkeypatch, tmp_path):
    """Run a notebook's code cells in this process, with the given exports in place of files."""
    import nbformat
    from decisionlift.reporting import notebook_report

    from decisionsubtext import paths

    monkeypatch.setenv("DECISIONSUBTEXT_REPORT_STAGE", str(tmp_path))
    monkeypatch.setattr(report, "load", lambda n: exports.get(n, ({}, {})))
    monkeypatch.setattr(plt, "show", lambda: None)
    book = nbformat.read(paths.REPO_ROOT / "notebooks" / f"{name}.ipynb", as_version=4)
    space = {}
    for cell in book.cells:
        if cell.cell_type == "code":
            assert "def " not in cell.source
            assert all(o.output_type != "error" for o in cell.outputs)
            exec(compile(cell.source, name, "exec"), space)
    return "\n".join(notebook_report._sections), space["save"].entries


@pytest.mark.parametrize("name", ["experiment0", "experiment1", "experiment2", "synthesis"])
def test_notebooks_run_with_and_without_results(name, drawn, monkeypatch, tmp_path):
    _, _, one, two = drawn
    receipt = {"versions": {}, "run": {}, "inputs": {"rows": "synthetic"}}
    full = {
        "experiment0": (synthetic.experiment0(), receipt),
        "experiment1": (one, receipt),
        "experiment2": (two, receipt),
    }
    text, saved = execute(name, full, monkeypatch, tmp_path / "full")
    assert saved and report.WAITING not in text
    text, saved = execute(name, {}, monkeypatch, tmp_path / "empty")
    assert not saved and report.WAITING in text


def test_absent_pairs_count_in_coverage_and_controls_use_only_releases(drawn):
    _, _, one, two = drawn
    bridge = one["bridge"]
    table = analysis.bridge_handoffs(bridge[bridge["model"] != "rev"], cells=one["curves"])
    rev = analysis.handoff_summary(table).set_index("model").loc["rev"]
    assert rev["of"] == 18 and rev["datasets"] == 0 and pd.isna(rev["handoff"])
    arms = two["arms"].copy()
    arms.loc[arms["twin"], "skill"] = 100
    assert report.control_table(arms)["lora"].max() < 1
    duplicate = pd.concat([arms, arms[(arms["arm"] == "lora") & ~arms["twin"]]])
    with pytest.raises(pd.errors.MergeError):
        analysis.controls(duplicate)


def test_hand_off_medians_use_the_same_datasets(monkeypatch):
    cells = pd.DataFrame(
        {"model": ["rev"] * 3, "dataset": list("abc"), "twin": False, "handoff": [2, 6, 30]}
    )
    adapted = cells.assign(handoff=[4, 8, float("nan")])
    monkeypatch.setattr(analysis, "bridge_handoffs", lambda frame: frame)
    result = report.moved_handoffs(cells, adapted).iloc[0]
    assert (result["before"], result["after"], result["mean change"]) == (4, 6, 2)


def test_tied_windows_do_not_win_by_column_order(drawn):
    _, views, one, two = drawn
    arms = two["arms"].copy()
    arms.loc[arms["arm"].str.startswith("window"), "skill"] = 0
    table = analysis.window_checks(one["ladder"], arms, views["handoff"], report.large())
    assert len(table) == 5
    assert (table["share uniquely best"] == 0).all()
    assert (table["share tied for best"] == 1).all()
    assert table["best window"].str.contains(",").all()


def test_in_place_reports_and_summary_rebuild(tmp_path, monkeypatch):
    import nbformat

    from decisionsubtext import paths, runner

    work = tmp_path / "work"
    (work / "temp").mkdir(parents=True)
    (work / ".project-root").write_text(str(tmp_path))
    monkeypatch.setenv("PROJECT_WORK_DIR", str(work))
    monkeypatch.setattr(runner.sys, "prefix", str(work / ".venv"))
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    monkeypatch.delenv(paths.OUTPUT_ROOT_ENV, raising=False)
    notebooks = tmp_path / "notebooks"
    notebooks.mkdir()
    cells = [nbformat.v4.new_code_cell("print('new')")]
    source = notebooks / "experiment0.ipynb"
    nbformat.write(nbformat.v4.new_notebook(cells=cells), source)
    original = source.read_bytes()

    def fake(name, folder):
        report = folder / "reports" / paths.report_path(name).relative_to(paths.output_root())
        report.parent.mkdir(parents=True)
        report.write_bytes(b"new\n")
        book = nbformat.read(source, as_version=4)
        book.cells[0].execution_count = 1
        book.cells[0].outputs = [nbformat.v4.new_output("stream", name="stdout", text="new\n")]
        return 0, original, nbformat.writes(book).encode()

    monkeypatch.setattr(runner, "_execute", fake)
    assert runner.run_all_notebooks(only="experiment0", workers=1) == notebooks
    summary = paths.output_root() / paths.ALL_RESULTS
    assert "new" in summary.read_text() and (paths.output_root() / paths.CAPTIONS).exists()
    assert not list(paths.output_root().rglob("*.ipynb"))
    rendered = source.read_bytes()
    assert rendered != original
    prior = summary.read_bytes()
    runner.run_all_notebooks(summaries_only=True)
    assert summary.read_bytes() == prior
    with pytest.raises(RuntimeError, match="changed during execution"):
        runner.run_all_notebooks(only="experiment0", workers=1)
    assert source.read_bytes() == rendered
    paths.report_path("experiment0").write_text("wrong")
    with pytest.raises(ValueError, match="stdout differ"):
        runner.run_all_notebooks(summaries_only=True)
    assert summary.read_bytes() == prior


def test_prior_outputs_are_cleared_and_code_is_preserved(tmp_path, monkeypatch):
    import nbformat

    from decisionsubtext import paths, runner

    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    source = tmp_path / "notebooks/experiment1.ipynb"
    source.parent.mkdir()
    code = "print('rerun')"
    cell = nbformat.v4.new_code_cell(
        code,
        execution_count=1,
        outputs=[nbformat.v4.new_output("stream", name="stdout", text="old")],
    )
    nbformat.write(nbformat.v4.new_notebook(cells=[cell]), source)

    async def execute(self, *, cwd, env):
        assert cwd == str(source.parent)
        current = self.nb.cells[-1]
        assert not current.outputs and current.execution_count is None
        current.execution_count = 1
        current.outputs = [nbformat.v4.new_output("stream", name="stdout", text="rerun\n")]
        report = (
            Path(env["DECISIONSUBTEXT_REPORT_STAGE"])
            / "experiment1/results/notebook"
            / paths.REPORT
        )
        report.parent.mkdir(parents=True)
        report.write_bytes(b"rerun\n")

    monkeypatch.setattr(runner.NotebookClient, "async_execute", execute)
    _, original, rendered = runner._execute("experiment1", tmp_path)
    book = nbformat.reads(rendered.decode(), as_version=4)
    assert original == source.read_bytes() and book.cells[0].source == code
    assert runner._stdout(book) == "rerun\n"
