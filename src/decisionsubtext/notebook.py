"""Notebook figures and reports under the DecisionSubtext output root.

DecisionLift's `decisionlift.reporting` supplies the style, the tables and the report sections
(`begin_report`, `report_section`, `record`, `display_*`, `record_figure`). Its `FigureSaver`
and `finish_report` resolve folders through DecisionLift's layout registry, which has no
DecisionSubtext experiments, so this module provides the two output-side counterparts:

    <output root>/figures/<experiment>/NN_<name>.pdf    one PDF per figure
    <output root>/figures/<experiment>/_figures.json    ordered captions
    <output root>/CAPTIONS.md                   every experiment's captions
    <output root>/<experiment>/results/notebook/_stdout.txt   the complete printed report
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

from decisionlift.core.utils.files import atomic_output, atomic_text
from decisionlift.reporting import notebook_report

from decisionsubtext import paths

if TYPE_CHECKING:
    import matplotlib.pyplot as plt

DPI = 300
MANIFEST = paths.FIGURE_MANIFEST


def display_message(message: str) -> None:
    """Record plain text without importing the plotting stack for an empty report."""
    notebook_report.record(message)
    print(message)


def _slug(name: str) -> str:
    keep = [c if (c.isalnum() or c in "-_") else "_" for c in name.strip().lower()]
    return "".join(keep).strip("_") or "figure"


class FigureSaver:
    """Saves every figure of ONE experiment notebook, in drawing order, with its caption.

    Save only into unoccupied paths. Byte-identical reruns reuse existing figures.
    """

    def __init__(self, experiment: str) -> None:
        self.experiment = paths.experiment(experiment)
        stage = os.getenv("DECISIONSUBTEXT_REPORT_STAGE")
        self.folder = (
            Path(stage) / paths.FIGURES / experiment if stage else paths.figures_dir(experiment)
        )
        self.folder.mkdir(parents=True, exist_ok=True)
        self.entries: list[dict] = []

    def __call__(self, fig: plt.Figure, name: str, caption: str = "") -> Path:
        return self.save(fig, name, caption=caption)

    def save(self, fig: plt.Figure, name: str, *, caption: str = "") -> Path:
        if not caption.strip():
            raise ValueError("Every figure requires a descriptive caption.")
        index = len(self.entries) + 1
        stem = f"{index:02d}_{_slug(name)}"
        path = self.folder / f"{stem}.pdf"
        if path.resolve().parent != self.folder.resolve():
            raise ValueError("Figure names are plain names, not paths.")
        buffer = io.BytesIO()
        fig.savefig(buffer, format="pdf", dpi=DPI, metadata={"CreationDate": None})
        payload = buffer.getvalue()
        checksum = hashlib.sha256(payload).hexdigest()
        if path.exists():
            if path.read_bytes() != payload:
                raise FileExistsError(f"Existing figure differs: {path.name}")
        else:
            with atomic_output(path) as candidate:
                candidate.write_bytes(payload)
        self.entries.append(
            {
                "index": index,
                "stem": stem,
                "name": name,
                "caption": caption.strip(),
                "sha256": checksum,
            }
        )
        notebook_report.record_figure(fig, name, caption)
        return path

    def summary(self) -> str:
        manifest = self.folder / MANIFEST
        if manifest.exists() and json.loads(manifest.read_bytes()) != self.entries:
            raise FileExistsError(
                "Preserve the previous figure version before replacing its manifest"
            )
        if self.entries and not manifest.exists():
            atomic_text(manifest, json.dumps(self.entries, indent=2))
        if not self.entries:
            return f"{self.experiment}: no figures saved."
        lines = [
            f"{self.experiment}: {len(self.entries)} figures in output/figures/{self.experiment}"
        ]
        for e in self.entries:
            lines.append(f"  {e['index']:02d}  {e['name']}\n      {e['caption']}")
        return "\n".join(lines)


def write_captions() -> Path:
    """Rebuild `CAPTIONS.md` from every experiment's saved manifest."""
    lines = ["# Figure captions", ""]
    for experiment in sorted(paths.EXPERIMENTS):
        manifest = paths.figures_dir(experiment) / MANIFEST
        lines += [f"## {experiment}", ""]
        if not manifest.is_file():
            lines += ["_No figures produced._", ""]
            continue
        for entry in json.loads(manifest.read_text(encoding="utf-8")):
            lines += [f"**{entry['stem']}** {entry['caption']}", ""]
    target = paths.output_root() / paths.CAPTIONS
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_text(target, "\n".join(lines))
    return target


def finish_report(experiment: str, summary: str = "") -> str:
    """Print the complete report in section order and save it with the captions."""
    text = (
        f"{paths.experiment(experiment)}\n"
        + "\n\n".join(notebook_report._sections)
        + "\n\n"
        + summary
    )
    print(text)
    target = paths.report_path(experiment)
    stage = os.getenv("DECISIONSUBTEXT_REPORT_STAGE")
    if stage:
        target = Path(stage) / target.relative_to(paths.output_root())
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_text(target, text + "\n")
    if not stage and any(
        (paths.figures_dir(name) / MANIFEST).exists() for name in paths.EXPERIMENTS
    ):
        write_captions()
    return text
