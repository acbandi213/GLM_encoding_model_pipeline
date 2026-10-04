"""Paths and constants of the task-identity / CCGP(task) analysis. Import FIRST: analysis/ti_td_profile/lib/paths.py pins
the BLAS threads and points the reused loaders / labels at the local session store (~/scratch/ti_td_profile/store, read
only here). Nothing of the earlier analyses is modified on disk.

    ~/scratch/task_ccgp/cache/    per-session inputs built from the server (trial metadata, windows, FEF 8-direction tables)
    ~/scratch/task_ccgp/<store>/  per-session checkpoints
    analysis/task_ccgp/results/   small tables;   analysis/task_ccgp/figures/   PDF + PNG
"""
from __future__ import annotations

import os

from analysis.ti_td_profile.lib import paths as TP                         # noqa: F401  (thread pinning, store redirect)
from analysis.ti_td_profile.lib.paths import SPLITS, STORE, TASKS, SPECIES_LABEL, rss_gb    # noqa: F401
from analysis.reuse_separation.lib import paths as RSP

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # analysis/task_ccgp
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
SCRATCH = os.path.expanduser('~/scratch/task_ccgp')
RESULTS = os.path.join(HERE, 'results')
FIGURES = os.path.join(HERE, 'figures')
MOUSE_DATA = RSP.MOUSE_DATA
N_JOBS = int(os.environ.get('TASK_CCGP_N_JOBS', 4))                         # laptop 4; M2 Ultra: TASK_CCGP_N_JOBS=20
SEED = 2026100402

MIN_UNITS = 6            # group size n = min(n_TI, n_TD) of the label half, at least this (the paper's three-point rule)
MIN_PER = 8              # trials per task x turn (mouse) / task x hemifield (FEF) cell of the decode half (the paper's MIN_PER)
MIN_DIR = 4              # FEF: trials per task x direction cell of the decode half (16 cells)
MIN_CELL_ERR = 10        # mouse splits that use error trials: trials per task x cue side x turn cell (prompt)
MIN_BLOCK = 4            # block-held-out CV: trials per task x turn (hemifield) cell inside a held-out block
N_DRAWS = 50             # neuron draws of the random / matched / reference sets (and of TI / TD when the class is larger than n)
N_REP = 20               # balanced trial subsamples per neuron draw
N_FOLDS = 5
SMOKE = {'mouse': ['IS-2-1L_2025-03-10', 'KO-5-1L_2026-03-05'], 'fef': ['0136a', '0145a']}
SETS = ('TI', 'matchTI', 'random', 'matchTD', 'TD', 'context', 'nonchoice')
TAG_CODE = {'mouse': 0, 'fef': 1}
COMP_DIRS = (('A', 'B'), ('B', 'A'))                                        # (label half, decode half)
TASK = {'mouse': {1: 'visual', 2: 'audio'}, 'fef': {1: 'saccade', 2: 'pursuit'}}

COL = {'TI': '#3E8EC4', 'TD': '#1E1E1E', 'random': '#D9B44A', 'matchTI': '#9CC4E0', 'matchTD': '#8A8A8A',
       'context': '#8C6BB1', 'nonchoice': '#BBBBBB', 'T1': '#E270AC', 'T2': '#649276', 'Int': '#B0B0B0'}


def scratch(*parts):
    """Path of a checkpoint under ~/scratch/task_ccgp (parent directory created)."""
    p = os.path.join(SCRATCH, *parts)
    os.makedirs(os.path.dirname(p) if os.path.splitext(p)[1] else p, exist_ok=True)
    return p


def kids_gb():
    """Resident memory of the worker processes, GB."""
    import psutil
    return sum(c.memory_info().rss for c in psutil.Process().children(recursive=True)) / 2 ** 30
