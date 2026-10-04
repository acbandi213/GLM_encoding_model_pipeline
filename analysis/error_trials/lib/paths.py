"""Paths and constants of the error-trial analysis. Import FIRST: analysis/ti_td_profile/lib/paths.py pins the BLAS threads
and points the reused loaders / labels at the local session store (~/scratch/ti_td_profile/store, read only here)."""
from __future__ import annotations

import os

from analysis.ti_td_profile.lib import paths as TP                         # noqa: F401  (thread pinning, store redirect)
from analysis.ti_td_profile.lib.paths import COL, SPLITS, N_JOBS, rss_gb    # noqa: F401

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # analysis/error_trials
SCRATCH = os.path.expanduser('~/scratch/error_trials')
RESULTS = os.path.join(HERE, 'results')
FIGURES = os.path.join(HERE, 'figures')
SEED = 20261004
MIN_UNITS = 6            # reader size n = min(n_TI, n_TD) of the label half, at least this (the paper's three-point rule)
MIN_CORRECT = 8          # correct trials per turn side in the decode half of a task (the paper's MIN_PER)
MIN_ERR_SIDE = 5         # error trials per turn side, session x task, for a balanced error-trial accuracy
FLAG_ERR = 20            # sessions x tasks with fewer error trials are flagged
N_DRAWS = 50             # draws of the random / matched readers (and of TI / TD when the class is larger than n)
N_REP = 20               # balanced subsamples of the correct trials per draw
SMOKE = ['IS-2-1L_2025-03-10', 'KO-5-1L_2026-03-05']
READERS = ('TI', 'matchTI', 'random', 'matchTD', 'TD', 'all')
TASK = {1: 'visual', 2: 'audio'}


def scratch(*parts):
    p = os.path.join(SCRATCH, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p
