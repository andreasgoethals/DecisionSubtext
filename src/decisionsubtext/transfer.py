"""Seal closed Sofia runs, preview one-way Globus returns and verify the Leuven copy."""

import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path, PurePosixPath
from uuid import UUID

from decisionsubtext.publication import publish_once
from decisionsubtext.sofia_site import RETURN_MANIFEST as MANIFEST
from decisionsubtext.sofia_site import component, project_path, quiet

SCHEMA = "decisionsubtext.sofia-return.v2"
SOFIA = "d9e37ac8-6279-45a6-8622-0e7811aa8ace"
LEUVEN = "49da2af5-d757-4998-8dc1-b5cecb91893d"


def route(grant, group, run):
    """The GPFS collection already opens at /gpfs1/project. No arbitrary endpoints."""
    source = project_path(f"/sofia/projects/{component(grant)}/DecisionSubtext")
    target = PurePosixPath("/") / component(group) / "DecisionSubtext"
    suffix = PurePosixPath("runs") / component(run)
    return {"source": f"{SOFIA}:{source / suffix}/", "destination": f"{LEUVEN}:{target / suffix}/"}


def preview(grant, group, run):
    pair = route(grant, group, run)
    return f"globus transfer {pair['source']} {pair['destination']} --recursive --sync-level checksum --verify-checksum --dry-run"


def _root(grant, group, run, *, sofia):
    pair = route(grant, group, run)
    if sofia:
        root = Path(pair["source"].split(":", 1)[1])
    else:
        root = Path("/gpfs1/project") / pair["destination"].split(":/", 1)[1]
    if not root.is_absolute() or root != root.resolve() or not root.is_dir():
        raise ValueError("Expected physical site run directory")
    return root


def _metadata(path):
    if path.is_symlink() or path.is_junction():
        raise ValueError(f"Linked return entry: {path.name}")
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _files(root, interrupted):
    """Include all files, including hidden files and closed failure evidence."""
    entries = {}

    def fail(error):
        raise error

    for parent, dirs, names in os.walk(root, onerror=fail, followlinks=False):
        for name in dirs + names:
            path = Path(parent) / name
            identity = _metadata(path)
            if name in (".git", ".venv", ".snapshots", "__pycache__"):
                raise ValueError("Unexpected environment or repository in run")
            # DecisionLift deliberately retains its POSIX lock file after release.
            if (
                not interrupted
                and name not in (".download.lock", "token_audit.lock")
                and not (
                    name.endswith(".lock")
                    and re.fullmatch(
                        r"models/interrupted-[^/]+-[0-9a-f]{32}/\.cache/huggingface/download/.+",
                        path.relative_to(root).as_posix(),
                    )
                )
                and not re.fullmatch(r"strands_[0-9a-f]{64}\.lock", name)
                and (
                    name.endswith((".lock", "-shm", "-wal", "-journal", ".tmp", ".partial"))
                    or ".partial." in name
                )
            ):
                raise ValueError(f"Possible live or unfinished content: {name}")
            if name in dirs:
                continue
            if not path.is_file():
                raise ValueError("Expected regular files only")
            if path != root / MANIFEST:
                entries[path.relative_to(root).as_posix()] = identity
    if not entries:
        raise ValueError("Empty return set")
    return entries


def _inventory(root, pair, run, state, *, origin=None, check_plan=False):
    if origin is not None and (state != "checkpoint" or component(origin) == run):
        raise ValueError("Invalid checkpoint origin")
    if state not in ("complete", "interrupted", "checkpoint"):
        raise ValueError("Unknown closed generation state")
    interrupted = state == "interrupted"
    initial = _files(root, interrupted)
    rows, passed, attempted = [], set(), set()
    plans = set()
    if check_plan and not interrupted:
        # Only the Sofia source needs the study runtime. Leuven verifies against
        # the independently recorded digest of the immutable source inventory.
        from decisionlift.core.utils.serialization import digest

        from decisionsubtext import sofia

        current = sofia.tasks()
        expected = digest(current)
    for relative, stat in sorted(initial.items()):
        if not interrupted and relative.startswith("execution/") and relative.endswith(".json"):
            # A failed or preempted attempt stays as evidence once the same task has passed.
            attempt = json.loads((root / relative).read_bytes())
            if check_plan and not sofia.matches_plan(attempt, origin or run, current, expected):
                raise ValueError("Mismatched execution plan or task, return as interrupted")
            if attempt.get("cluster") != "sofia" or attempt.get("run_id") != (origin or run):
                raise ValueError("Foreign execution receipt")
            plan = attempt.get("plan_sha256")
            if (
                attempt.get("schema") != "decisionsubtext.sofia.execution.v3"
                or not re.fullmatch("[0-9a-f]{64}", plan or "")
                or not isinstance(attempt.get("task"), dict)
                or "index" not in attempt
                or attempt.get("status") not in {"running", "failed", "passed"}
            ):
                raise ValueError("Invalid execution receipt, return as interrupted")
            plans.add(plan)
            task = (
                attempt["stage"],
                attempt["index"],
                plan,
                json.dumps(attempt["task"], sort_keys=True),
            )
            attempted.add(task)
            if attempt.get("status") == "passed":
                passed.add(task)
        with (root / relative).open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        rows.append({"path": relative, "bytes": stat[2], "sha256": checksum})
    if len(plans) > 1:
        raise ValueError("Mixed execution plans, return as interrupted")
    if attempted != passed:
        raise ValueError("Incomplete execution evidence. Return the closed run as interrupted.")
    if initial != _files(root, interrupted):
        raise ValueError("Return set changed during hashing")
    return {
        "schema": SCHEMA,
        **pair,
        "run": run,
        "state": state,
        **({"origin": origin} if origin is not None else {}),
        "files": rows,
        "count": len(rows),
        "bytes": sum(r["bytes"] for r in rows),
    }


def _capture_logs(root, *, interrupted=False):
    """Slurm opens stdout before the worker can acquire a lock or refuse a sealed run."""
    folder = root.parent.parent / "scheduler" / root.name
    if root.parent.name != "runs" or (interrupted and not os.path.lexists(folder)):
        return
    if not folder.is_dir() or folder.resolve() != folder:
        raise ValueError("Expected physical scheduler log directory")

    def inventory():
        files = {}
        for path in folder.iterdir():
            files[path] = _metadata(path)
            if not path.is_file():
                raise ValueError("Unexpected scheduler log entry")
        return files

    before = inventory()
    for path in before:
        data = path.read_bytes()
        dest = root / "logs" / hashlib.sha256(data).hexdigest()
        if dest.resolve() != dest:
            raise ValueError("Linked log directory")
        dest.mkdir(exist_ok=True, parents=True)
        publish_once(dest / path.name, data, reuse=True)
    if inventory() != before:
        raise ValueError("Scheduler logs changed during capture")


def seal(grant, group, run, state, *, closed):
    if not closed:
        raise ValueError("First confirm all writers have stopped")
    root = _root(grant, group, run, sofia=True)
    with quiet(root):
        target = root / MANIFEST
        if target.exists() or target.is_symlink():
            raise FileExistsError("Preserve the previous generation")
        _capture_logs(root, interrupted=state == "interrupted")
        manifest = _inventory(root, route(grant, group, run), run, state, check_plan=True)
        return _publish(target, manifest, grant, group, run)


def checkpoint(grant, group, run, generation, *, closed):
    """Seal a separate full copy while the original Sofia run is quiescent."""
    if not closed or component(generation) == component(run):
        raise ValueError("Stop all writers and choose a new checkpoint ID")
    root = _root(grant, group, run, sofia=True)
    target = root.parent / generation
    pair = route(grant, group, generation)
    with quiet(root), quiet(target):
        if os.path.lexists(root / MANIFEST) or os.path.lexists(target):
            raise FileExistsError("Preserve the previous generation")
        _capture_logs(root)
        expected = _inventory(root, pair, generation, "checkpoint", origin=run, check_plan=True)
        before = _files(root, False)
        # No hard links. A later write to a log must never change this generation.
        shutil.copytree(root, target, symlinks=True)
        if (
            before != _files(root, False)
            or os.path.lexists(target / MANIFEST)
            or _inventory(target, pair, generation, "checkpoint", origin=run) != expected
        ):
            raise ValueError("Run changed during checkpoint. Preserve the incomplete copy.")
        return _publish(target / MANIFEST, expected, grant, group, generation)


def _publish(target, manifest, grant, group, run):
    data = json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode("utf-8")
    publish_once(target, data, staging=target.parent.parent / ".locks")
    return {
        "count": manifest["count"],
        "bytes": manifest["bytes"],
        "manifest_sha256": hashlib.sha256(data).hexdigest(),
        "preview": preview(grant, group, run),
    }


def verify(grant, group, run, sha256, task_id, status):
    """Operator supplies the observed Globus status. Recovery acceptance stays separate."""
    if status != "SUCCEEDED" or not UUID(task_id).int:
        raise ValueError("Require successful Globus task evidence")
    root = _root(grant, group, run, sofia=False)
    target = root / MANIFEST
    before = _metadata(target)
    data = target.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError("Unrecognized return manifest")
    manifest = json.loads(data)
    if (
        manifest
        != _inventory(
            root, route(grant, group, run), run, manifest["state"], origin=manifest.get("origin")
        )
        or _metadata(target) != before
    ):
        raise ValueError("Returned files, route or run differ")
    return {
        "files_verified": True,
        "recovery_verified": False,
        "task_id": task_id,
        "reported_status": status,
        "manifest_sha256": sha256,
        **{k: v for k, v in manifest.items() if k != "files"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    actions = {"preview": preview, "seal": seal, "checkpoint": checkpoint, "verify": verify}
    for name in actions:
        command = commands.add_parser(name)
        for arg in ("grant", "group", "run"):
            command.add_argument(arg)
        if name in ("seal", "checkpoint"):
            command.add_argument("--closed", action="store_true", required=True)
        if name == "checkpoint":
            command.add_argument("generation")
        if name == "seal":
            command.add_argument(
                "--state", required=True, choices=("complete", "interrupted", "checkpoint")
            )
        if name == "verify":
            command.add_argument("--sha256", required=True)
            command.add_argument("--task-id", required=True)
            command.add_argument("--status", required=True, choices=["SUCCEEDED"])
    args = vars(parser.parse_args())
    result = actions[args.pop("action")](**args)
    print(result if isinstance(result, str) else json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
