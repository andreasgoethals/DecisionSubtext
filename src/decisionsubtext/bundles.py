"""One sealed file per finished task: a ZIP of tables, arrays and a manifest with checksums.

A bundle is written beside its final place and published there in one step, so a file either holds a
complete result or does not exist. One file instead of a folder keeps the file count of a run low,
which shared filesystems and transfers need. A rerun reuses a bundle with the same identity and
refuses one with a different identity.
"""

from __future__ import annotations

import glob
import hashlib
import io
import json
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from decisionlift.core.utils.serialization import digest

SCHEMA = "decisionsubtext.bundle.v2"
MANIFEST = "manifest.json"


def write(
    path: Path, identity: dict, tables: dict, arrays=None, facts=None, *, shared=False
) -> dict:
    """Publish `tables` {name: DataFrame} and `arrays` {name: ndarray} under `identity`.

    `shared` allows several tasks to try at once, without the lock of one task. The first one wins.
    """
    if path.exists():
        raise FileExistsError(f"Preserve the existing bundle {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not shared:
        _set_aside(path)
    members = {}
    for name, frame in tables.items():
        stream = io.BytesIO()
        pd.DataFrame(frame).to_parquet(stream, index=False)
        members[f"{name}.parquet"] = stream.getvalue()
    if arrays:
        stream = io.BytesIO()
        np.savez_compressed(stream, **arrays)
        members["arrays.npz"] = stream.getvalue()
    files = {n: hashlib.sha256(b).hexdigest() for n, b in sorted(members.items())}
    body = {"schema": SCHEMA, "identity": identity, "files": files, "facts": facts or {}}
    body["bundle_id"] = digest(body)
    members[MANIFEST] = json.dumps(body, indent=1, allow_nan=False).encode()
    # The suffix keeps a run with an unfinished bundle from being sealed as complete.
    handle, stage = tempfile.mkstemp(prefix=f".{path.name}-", suffix=".partial", dir=path.parent)
    with os.fdopen(handle, "wb") as stream:
        # The members are compressed already.
        with zipfile.ZipFile(stream, "w", zipfile.ZIP_STORED) as archive:
            for name, content in members.items():
                archive.writestr(name, content)
        stream.flush()
        os.fsync(stream.fileno())
    # A rename could replace an existing file. A link never does.
    try:
        os.link(stage, path)
    finally:
        os.unlink(stage)
    return body


def _set_aside(path):
    """Move what a killed attempt left behind out of the way. The caller holds the task lock."""
    for old in sorted(path.parent.glob(f".{glob.escape(path.name)}-*.partial")):
        keep = path.parent.parent / "interrupted"
        keep.mkdir(exist_ok=True)
        os.rename(old, keep / old.name.removeprefix(".").removesuffix(".partial"))


def manifest(path: Path) -> dict:
    """Verify a bundle completely and return its manifest."""
    with zipfile.ZipFile(path) as archive:
        body = json.loads(archive.read(MANIFEST))
        claimed = body.pop("bundle_id")
        if body["schema"] != SCHEMA or digest(body) != claimed:
            raise ValueError(f"Changed manifest in {path.name}")
        if sorted(archive.namelist()) != sorted([*body["files"], MANIFEST]):
            raise ValueError(f"Unexpected files in {path.name}")
        for name, sha in body["files"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != sha:
                raise ValueError(f"Changed file {name} in {path.name}")
    return {**body, "bundle_id": claimed}


def finished(path: Path, identity: dict) -> dict | None:
    """The manifest of a verified bundle, or None. A different identity is an error."""
    if not path.exists():
        return None
    body = manifest(path)
    if body["identity"] != identity:
        raise ValueError(f"{path.name} belongs to another version. Start a new run.")
    return body


def table(path: Path, name: str) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        return pd.read_parquet(io.BytesIO(archive.read(f"{name}.parquet")))
