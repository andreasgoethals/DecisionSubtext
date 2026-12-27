"""Publish immutable Sofia evidence without exposing truncated final files."""

import os
import tempfile
from pathlib import Path


def publish_once(target, data, *, reuse=False, staging=None):
    """Only an exact retry can succeed if another attempt has already published."""
    if target.resolve() != target.absolute() or target.is_symlink():
        raise ValueError(f"Linked publication path: {target.name}")
    fd, name = tempfile.mkstemp(dir=staging or target.parent, suffix=".pending")
    pending = Path(name)
    try:
        with os.fdopen(fd, "wb") as stage:
            stage.write(data)
            stage.flush()
            os.fsync(stage.fileno())
        try:
            os.link(pending, target)
        except FileExistsError:
            if (
                not reuse
                or target.is_symlink()
                or not target.is_file()
                or target.read_bytes() != data
            ):
                raise
    finally:
        pending.unlink()
