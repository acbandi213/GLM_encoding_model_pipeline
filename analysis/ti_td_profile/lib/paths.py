"""Paths, constants and plot colours of the TI / TD profile analysis (laptop run: 16 GB RAM, data on the mounted server).

Import this module FIRST in every entry point: it pins the BLAS threads before numpy is loaded and points the two
earlier analysis packages (analysis/nulls_labelfree, analysis/reuse_separation), whose loaders, labels, subset draws and
decoder are reused here, at this analysis' own local scratch. Nothing of theirs is modified on disk; only their
module-level scratch paths are redirected in this process (and in every worker, which imports this module too).

    ~/scratch/ti_td_profile/store/     session store (one npz per session), label tables, the paper-setup redirects
    ~/scratch/ti_td_profile/item*/     per-session checkpoints
    analysis/ti_td_profile/results/    small tables;   analysis/ti_td_profile/figures/   PDF + PNG
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # analysis/ti_td_profile
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))                      # GLM_encoding_model
SCRATCH = os.path.expanduser('~/scratch/ti_td_profile')
STORE = os.path.join(SCRATCH, 'store')
RESULTS = os.path.join(HERE, 'results')
FIGURES = os.path.join(HERE, 'figures')
N_JOBS = 4                                                                  # laptop cap

import sys
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from analysis.nulls_labelfree import reuse as _reuse                       # noqa: E402
_reuse.SCRATCH = os.path.join(STORE, 'paper_setup')                         # fig_dir of the exec'd setup script
_reuse.REDIRECT_DIR = os.path.join(_reuse.SCRATCH, 'redirected')           # every write the setup script attempts lands here
_reuse.ALLOWED_ROOTS = (SCRATCH,)

from analysis.reuse_separation.lib import paths as RSP                     # noqa: E402
RSP.SCRATCH = STORE
RSP.N_JOBS = N_JOBS
from analysis.reuse_separation.lib import data as RSD, labels as RSL       # noqa: E402
RSD.SESS_DIR = os.path.join(STORE, 'sessions')
RSL.LAB_DIR = os.path.join(STORE, 'labels')

SPECIES = RSP.SPECIES                                                       # tag -> the dataset name the paper code uses
TASKS = RSP.TASKS                                                           # task 1, task 2
SPECIES_LABEL = {'mouse': 'Mouse PPC', 'fef': 'Macaque FEF'}
SPLITS = RSP.SPLITS                                                         # the paper's 10 interleaved label / decode splits
MIN_PER = RSP.MIN_PER                                                       # trials per (task x choice) cell
CUTS = {'mouse': (0.644, 0.500), 'fef': (0.570, 0.464)}                     # audited all-trial cuts: TI >=, TD <=
SEED = 20261003

COL = {'TI': '#3E8EC4', 'TD': '#1E1E1E', 'Int': '#B0B0B0', 'random': '#D9B44A', 'matchTI': '#9CC4E0', 'matchTD': '#8A8A8A',
       'T1': '#E270AC', 'T2': '#649276', 'sum': '#555555'}


def scratch(*parts):
    """Path of a checkpoint under ~/scratch/ti_td_profile (parent directory created)."""
    p = os.path.join(SCRATCH, *parts)
    os.makedirs(os.path.dirname(p) if os.path.splitext(p)[1] else p, exist_ok=True)
    return p


def rss_gb():
    """Resident memory of this process, GB."""
    import psutil
    return psutil.Process().memory_info().rss / 2 ** 30


def cuts(tag):
    """Exact all-trial cuts (TI >=, TD <=) of the paper's setup (CUTS holds the audited, rounded values)."""
    return tuple(RSD.meta()['cuts'][tag]['all'])


def sessions(tag):
    return RSD.sessions(tag)
