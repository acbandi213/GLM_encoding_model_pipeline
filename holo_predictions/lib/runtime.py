"""Configure process-local caches before importing numerical/project libraries."""
import os
import sys
from .io import ROOT, write_output


def configure():
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    for name, relative in {
        "MPLCONFIGDIR": "matplotlib", "XDG_CACHE_HOME": "cache", "TORCH_HOME": "torch",
        "JOBLIB_TEMP_FOLDER": "joblib", "NUMBA_CACHE_DIR": "numba", "TMPDIR": "scratch",
    }.items():
        path = ROOT / "_tmp" / relative
        write_output(path / ".keep", "")
        os.environ[name] = str(path)


def require_baseline():
    if not list((ROOT / "_guard").glob("manifest_*.json")):
        raise RuntimeError("Take the guard snapshot before importing any project module.")
