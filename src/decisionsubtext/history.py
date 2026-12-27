"""Freeze an archived result tree without promoting it to a current experiment.

The version directory is published once. Every path and byte, including each notebook's
original name, is represented exactly once. Never open an active database for conversion.
"""

import argparse
import hashlib
import json
import os
import shutil
import stat
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

MAPPING = {
    "C0": "experiment0",
    "C1": "experiment1",
    "C2": "experiment2",
    "C_synthesis": "synthesis",
}
PACK = "group-c.zip"
INDEX = "inventory.json"
SCHEMA = "decisionsubtext.history.v2"


def plain(path):
    for part in (path, *path.parents):
        if part.is_symlink() or part.is_junction():
            raise ValueError(f"Linked path: {part}")


def fingerprint(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(source):
    plain(source)
    rows = {}
    for path in sorted(source.rglob("*")):
        plain(path)
        if path.is_dir():
            continue
        if not stat.S_ISREG(path.stat().st_mode) or path.name.endswith(
            ("-wal", "-shm", "-journal", ".sqlite3", ".db")
        ):
            raise ValueError(f"Requires a separate snapshot: {path}")
        name = path.relative_to(source).as_posix()
        if "\\" in name or ":" in name or name.casefold() in rows:
            raise ValueError(f"Ambiguous path: {name}")
        with path.open("rb") as stream:
            rows[name.casefold()] = {
                "path": name,
                "bytes": path.stat().st_size,
                "sha256": fingerprint(stream),
            }
    if not rows:
        raise ValueError("Empty historical tree")
    return list(rows.values())


def destination(name):
    for old in MAPPING:
        if name == f"C/{old}/results/notebook/_previous.ipynb":
            return f"notebooks/{old}.ipynb"
    return PACK


def verify(source, version):
    """Independently read the source, external notebooks, index and each archive member."""
    plain(version)
    rows = inventory(source)
    index = json.loads((version / INDEX).read_bytes())
    # Frozen v1 indexes record the original names. Verify without rewriting them.
    schema = index.get("schema")
    mapping = MAPPING
    if schema == "decisionsubtext.history.v1":
        mapping = {**MAPPING, "C0": "qualification"}
    elif schema != SCHEMA:
        raise ValueError("Unknown historical inventory schema")
    if index != {"schema": schema, "historical_only": mapping, "files": rows}:
        raise ValueError("Changed source or inventory")
    expected = {destination(row["path"]) for row in rows} | {INDEX, PACK}
    if {r["path"] for r in inventory(version)} != expected:
        raise ValueError("Missing or unexpected output")
    with ZipFile(version / PACK) as archive:
        if archive.namelist() != [r["path"] for r in rows if destination(r["path"]) == PACK]:
            raise ValueError("Archive member list or order differs")
        for record in rows:
            name = record["path"]
            member = destination(name)
            with archive.open(name) if member == PACK else (version / member).open("rb") as stream:
                if fingerprint(stream) != record["sha256"]:
                    raise ValueError(f"Content mismatch: {name}")
    return len(rows), sum(record["bytes"] for record in rows)


def publish(source, version):
    source, version = source.absolute(), version.absolute()
    plain(source)
    plain(version)
    if source.is_relative_to(version) or version.is_relative_to(source):
        raise ValueError("Use separate source and version trees")
    if version.exists():
        return verify(source, version)
    rows = inventory(source)
    version.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=version.parent, prefix=f".{version.name}-"))
    with ZipFile(stage / PACK, "x") as archive:
        for record in rows:
            name = record["path"]
            path = source / name
            member = destination(name)
            if member != PACK:
                target = stage / member
                target.parent.mkdir(exist_ok=True)
                with path.open("rb") as stream, target.open("xb") as out:
                    shutil.copyfileobj(stream, out)
            else:
                info = ZipInfo(name)
                info.compress_type = ZIP_DEFLATED
                info.create_system = 3
                info.file_size = record["bytes"]
                with path.open("rb") as stream, archive.open(info, "w") as out:
                    shutil.copyfileobj(stream, out)
    index = {"schema": SCHEMA, "historical_only": MAPPING, "files": rows}
    (stage / INDEX).write_bytes((json.dumps(index, indent=2) + "\n").encode())
    verify(source, stage)
    if version.exists():
        raise FileExistsError(version)
    os.rename(stage, version)
    return verify(source, version)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "publish"))
    parser.add_argument("source", type=Path)
    parser.add_argument("version", type=Path)
    args = parser.parse_args()
    print((verify if args.action == "verify" else publish)(args.source, args.version))
