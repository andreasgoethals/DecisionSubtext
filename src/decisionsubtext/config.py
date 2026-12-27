"""Experiment configurations and run identities.

One YAML file per experiment under ``config/`` (`config/experiment1.yaml`). A file may declare
``extends: <name>``: another DecisionSubtext experiment, or a DecisionLift configuration such
as B1 (only the archived design parameters exposed by decisionsubtext.benchmark).

Identity follows DecisionLift's ``decisionlift.core.provenance``: every experiment declares an integer
``version:``; records, receipts and exports store ``run_identity(...)`` (those versions plus
the git commit and a dirty flag). Resume and verification compare versions only, so moving a
module never changes an identity; a scientific code change is recorded by bumping the
version. No source path or content is hashed.
"""

from __future__ import annotations

import copy
import functools
import subprocess
from pathlib import Path

import yaml

from decisionsubtext import paths

CONFIG_DIR = paths.REPO_ROOT / "config"


def config_path(name: str, folder: str = "") -> Path:
    return CONFIG_DIR / folder / f"{paths.experiment(name)}.yaml"


def _raw(name: str, folder: str = "") -> dict:
    with config_path(name, folder).open(encoding="utf-8") as handle:
        body = yaml.safe_load(handle)
    if not isinstance(body, dict):
        raise ValueError(f"Configuration {name} must be a mapping")
    return body


def _merge(parent: dict, child: dict) -> dict:
    result = copy.deepcopy(parent)
    for key, value in child.items():
        result[key] = (
            _merge(result[key], value)
            if isinstance(value, dict) and isinstance(result.get(key), dict)
            else value
        )
    return result


def load_config(name: str, *, folder: str = "", _seen: tuple[str, ...] = ()) -> dict:
    """A DecisionSubtext experiment configuration, with ``extends`` resolved and ``version`` removed.

    The integer ``version`` is run identity, not configuration content, so configuration
    digests stay unchanged when only the version is bumped (as in DecisionLift).
    """
    if name in _seen:
        raise ValueError("Cyclic configuration inheritance")
    child = _raw(name, folder)
    if isinstance(child.get("version"), int) and not isinstance(child["version"], bool):
        child.pop("version")
    parent = child.pop("extends", None)
    if parent is None:
        return child
    if parent in paths.EXPERIMENTS:
        base = load_config(parent, folder=folder, _seen=(*_seen, name))
    elif parent == "B1":
        from decisionsubtext.benchmark import protocol

        base = protocol()
    else:
        raise ValueError(f"Unknown parent configuration: {parent}")
    return _merge(base, child)


def config_version(name: str, folder: str = "") -> int:
    """The integer ``version:`` declared by an experiment's own file (never inherited)."""
    value = _raw(name, folder).get("version")
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"Config {name} declares no integer version")
    return value


def versions(*names: str, folder: str = "") -> dict[str, int]:
    """``{experiment: declared version}``."""
    return {name: config_version(name, folder) for name in dict.fromkeys(names)}


def study_versions(*names: str) -> dict[str, int]:
    """Versions of the shared cohort and of the named experiments."""
    with (CONFIG_DIR / "cohort.yaml").open(encoding="utf-8") as stream:
        shared = yaml.safe_load(stream)["version"]
    return {"cohort": shared, **versions(*names)}


def _git(*args):
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=paths.REPO_ROOT,
            text=True,
            capture_output=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


@functools.lru_cache(maxsize=1)
def git_state() -> tuple[str | None, bool | None]:
    """``(commit, dirty)`` of this checkout, or ``(None, None)`` without git."""
    commit = _git("rev-parse", "HEAD")
    if not commit:
        return None, None
    status = _git("status", "--porcelain")
    return commit, None if status is None else bool(status)


def run_identity(*names: str, folder: str = "") -> dict:
    """Record versions and Git state. Publication also requires a clean exporter commit."""
    commit, dirty = git_state()
    return {"versions": versions(*names, folder=folder), "commit": commit, "dirty": dirty}


def provenance() -> dict:
    """Notebook execution identity: experiment versions, this commit and DecisionLift's."""
    from decisionlift.core import provenance as decisionlift

    from decisionsubtext.benchmark import dependency_revision

    commit, dirty = git_state()
    lift_commit, lift_dirty = dependency_revision(), False
    return {
        "versions": versions(*paths.EXPERIMENTS),
        "git_head": commit,
        "git_dirty": dirty,
        "decisionlift_head": lift_commit,
        "decisionlift_dirty": lift_dirty,
        "environment": decisionlift.environment(),
    }
