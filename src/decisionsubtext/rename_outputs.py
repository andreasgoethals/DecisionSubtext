"""Rename output folders from the former Group C names to the DecisionSubtext names.

The outputs moved here from DecisionLift keep their old layout (``C/C0``, ``C/C1``, ``C/C2``,
``C/C_synthesis`` and ``figures/C/<same>``). This helper maps each to its experiment folder:

    C/C0           -> qualification            figures/C/C0           -> figures/qualification
    C/C1           -> experiment1              figures/C/C1           -> figures/experiment1
    C/C2           -> experiment2              figures/C/C2           -> figures/experiment2
    C/C_synthesis  -> synthesis                figures/C/C_synthesis  -> figures/synthesis

Use this mapping on disposable staging trees only. Use decisionsubtext.history for
the archive. Historical receipts must never become current qualification evidence.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from decisionsubtext import history, paths

#: Old folder (relative to the output root) -> new folder.
MAPPING = {
    "C/C0": "qualification",
    "C/C1": "experiment1",
    "C/C2": "experiment2",
    "C/C_synthesis": "synthesis",
    "figures/C/C0": "figures/qualification",
    "figures/C/C1": "figures/experiment1",
    "figures/C/C2": "figures/experiment2",
    "figures/C/C_synthesis": "figures/synthesis",
}
OLD_PARENTS = ("figures/C", "C")


def plan(root: Path | None = None) -> list[dict]:
    """One row per mapping: source, destination and the action ``--apply`` would take."""
    root = Path(root or paths.output_root())
    rows = []
    for old, new in MAPPING.items():
        source, target = root / old, root / new
        history.plain(source)
        history.plain(target)
        if not source.exists():
            action = "absent"
        elif target.exists():
            action = "blocked: destination exists"
        elif source.is_symlink() or not source.is_dir():
            action = "blocked: source is not a plain folder"
        else:
            action = "rename"
        files = sum(1 for p in source.rglob("*") if p.is_file()) if action == "rename" else 0
        rows.append(
            {
                "old": old,
                "new": new,
                "action": action,
                "files": files,
                "source": str(source),
                "target": str(target),
            }
        )
    return rows


def apply(root: Path | None = None) -> list[dict]:
    """Perform every ``rename`` of the plan; refuse to start if any row is blocked."""
    root = Path(root or paths.output_root())
    if (
        root.resolve()
        in {paths.output_root(), paths.REPO_ROOT / "output", paths.REPO_ROOT.parent / "output"}
        or (root / "manifests/group_c_move_receipt.json").exists()
    ):
        raise RuntimeError(
            "Preserve historical and current output roots. Use a disposable staging copy."
        )
    rows = plan(root)
    blocked = [r for r in rows if r["action"].startswith("blocked")]
    if blocked:
        raise RuntimeError(
            "Refusing to rename: " + "; ".join(f"{r['old']} ({r['action']})" for r in blocked)
        )
    for row in rows:
        if row["action"] == "rename":
            Path(row["target"]).parent.mkdir(parents=True, exist_ok=True)
            os.rename(row["source"], row["target"])
    for parent in OLD_PARENTS:
        folder = root / parent
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--root", type=Path, help=f"output root (default ${paths.OUTPUT_ROOT_ENV} or output)"
    )
    parser.add_argument(
        "--apply", action="store_true", help="perform the renames (default: dry run)"
    )
    args = parser.parse_args(argv)
    rows = apply(args.root) if args.apply else plan(args.root)
    print(f"Output root: {Path(args.root or paths.output_root())}")
    print("Applied:" if args.apply else "Dry run (nothing changed); pass --apply to rename:")
    for row in rows:
        print(f"  {row['old']:<24} -> {row['new']:<24} {row['action']} ({row['files']} files)")


if __name__ == "__main__":
    main()
