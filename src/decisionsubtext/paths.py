"""Every DecisionSubtext output path: one output root, one folder per experiment.

    <output root>/<experiment>/{logs,manifests,results}/   experiment records and stores
    <output root>/figures/<experiment>/                    notebook figures and captions

The output root is ``$DECISIONSUBTEXT_OUTPUT_ROOT`` or, by default, ``output`` inside the
repository checkout. On Sofia it must name the output folder of the selected project run.
Research jobs are restricted to Tier-1 Sofia.

Inputs owned by DecisionLift (prepared question stores, checkpoints, token audits) are
resolved by DecisionLift's own ``decisionlift.core.utils.paths``; this module only builds DecisionSubtext's
outputs.
"""

from __future__ import annotations

import os
from pathlib import Path

from decisionlift.core.utils import paths as decisionlift_paths

from decisionsubtext import sofia_site

#: Environment variable selecting the output root.
OUTPUT_ROOT_ENV = "DECISIONSUBTEXT_OUTPUT_ROOT"
#: `parents[2]` because this file is `<repo>/src/decisionsubtext/paths.py`.
REPO_ROOT = Path(__file__).resolve().parents[2]
#: One name per experiment, used literally as config file, output folder, notebook and Slurm prefix.
EXPERIMENTS = ("experiment0", "experiment1", "experiment2", "synthesis")
FIGURES = "figures"
FIGURE_MANIFEST = "_figures.json"
CAPTIONS = "CAPTIONS.md"
ALL_RESULTS = "All_Results.md"
REPORT = "_stdout.txt"


def output_root() -> Path:
    """The configured output root (absolute)."""
    if sofia_site.is_sofia():
        return sofia_site.output_root()
    value = os.environ.get(OUTPUT_ROOT_ENV)
    if decisionlift_paths.on_vsc() or os.getenv("SLURM_JOB_ID") or os.getenv("SLURM_CLUSTER_NAME"):
        raise ValueError("DecisionSubtext compute jobs require Tier-1 Sofia")
    return Path(value).resolve() if value else (REPO_ROOT / "output").resolve()


def experiment(name: str) -> str:
    if name not in EXPERIMENTS:
        raise ValueError(
            f"Unknown DecisionSubtext experiment: {name!r} (choose {', '.join(EXPERIMENTS)})"
        )
    return name


def experiment_dir(name: str) -> Path:
    return output_root() / experiment(name)


def results_dir(name: str, *parts: str) -> Path:
    return experiment_dir(name).joinpath("results", *parts)


def manifests_dir(name: str, *parts: str) -> Path:
    return experiment_dir(name).joinpath("manifests", *parts)


def logs_dir(name: str, *parts: str) -> Path:
    return experiment_dir(name).joinpath("logs", *parts)


def figures_dir(name: str | None = None) -> Path:
    root = output_root() / FIGURES
    return root if name is None else root / experiment(name)


def report_path(name: str) -> Path:
    """The complete printed report of one notebook (`<experiment>/results/notebook/_stdout.txt`)."""
    return results_dir(name, "notebook", REPORT)


def store_dir(name: str, *parts: str) -> Path:
    """Large immutable stores (hidden states, pilots, fold bundles) under ``results/``.

    Never fall back to personal DATA on a cluster.
    """
    target = results_dir(name, *(decisionlift_paths.output_component(p) for p in parts))
    if sofia_site.is_sofia() and target.resolve() != target:
        raise ValueError("Linked Sofia store path")
    return target
