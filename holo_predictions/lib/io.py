"""The sole output gateway: refuse writes outside this analysis directory."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent


def output_path(path):
    path = Path(path)
    path = (ROOT / path if not path.is_absolute() else path).resolve()
    if path == ROOT or ROOT not in path.parents:
        raise ValueError(f"Output outside holo_predictions refused: {path}")
    if path == ROOT / "PROMPT.md":
        raise ValueError("The supplied PROMPT.md is read-only")
    return path


def write_output(path, data=None, *, writer=None):
    """Atomically write bytes/text, or let writer(temp_path) serialize a result.

    All generated outputs, including logs, use this function. A temporary file
    stays in the destination directory, never in an external cache directory.
    """
    dest = output_path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".writing_", suffix=dest.suffix, dir=dest.parent)
    os.close(fd)
    try:
        if writer is not None:
            writer(Path(tmp))
        else:
            Path(tmp).write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
        output_path(dest)  # Revalidate before replacing the destination.
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return dest


def write_json(path, data):
    return write_output(path, json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
