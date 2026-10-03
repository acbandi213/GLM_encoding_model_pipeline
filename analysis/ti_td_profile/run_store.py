"""Build the local session store and the per-neuron lesion table (resumable; one session at a time).

    python -m analysis.ti_td_profile.run_store [--overwrite]
"""
from __future__ import annotations

import sys

from analysis.ti_td_profile.lib import paths as P, store   # noqa: F401  (paths first: thread pinning, scratch redirect)

if __name__ == '__main__':
    store.build(overwrite='--overwrite' in sys.argv)
