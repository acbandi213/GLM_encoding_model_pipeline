"""Paths, constants and plot colours of the XOR-removal analysis.

Import this module FIRST in every entry point and every module that defines a worker function: it pins the BLAS threads
before numpy is loaded and points the reused packages (analysis/reuse_separation, analysis/nulls_labelfree), whose
loaders, labels, subset draws and decoder are used here, at their inputs and at this analysis' own scratch. Nothing of
theirs is modified on disk; only their module-level paths are set in this process (and in every worker, which imports
this module too).

    inputs (read only)   session store and label tables built on 2026-10-02: ~/scratch/reuse_separation/{sessions,labels}
                         (on the laptop: ~/scratch/ti_td_profile/store/, or $XR_STORE)
    ~/scratch/xor_removal/     per-session checkpoints of this analysis
    analysis/xor_removal/results/   small tables;   analysis/xor_removal/figures/   PDF + PNG
"""
from __future__ import annotations

import os
import sys

for _v in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # analysis/xor_removal
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))                      # GLM_encoding_model
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
SCRATCH = os.path.expanduser('~/scratch/xor_removal')
RESULTS = os.path.join(HERE, 'results')
FIGURES = os.path.join(HERE, 'figures')


def _store():
    for d in (os.environ.get('XR_STORE'), '~/scratch/reuse_separation', '~/scratch/ti_td_profile/store'):
        if d and os.path.exists(os.path.join(os.path.expanduser(d), 'sessions', 'order.json')):
            return os.path.expanduser(d)
    raise FileNotFoundError('no session store found; build one with analysis.reuse_separation.lib.data.build_store or set XR_STORE')


STORE = _store()

from analysis.reuse_separation.lib import paths as RSP                     # noqa: E402
from analysis.reuse_separation.lib import data as RSD, labels as RSL       # noqa: E402
RSD.SESS_DIR = os.path.join(STORE, 'sessions')
RSL.LAB_DIR = os.path.join(STORE, 'labels')
RSP.SCRATCH = os.path.join(SCRATCH, 'reused')                               # any checkpoint a reused module writes lands here

_RAM_GB = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE') / 2 ** 30
N_JOBS = 20 if _RAM_GB >= 64 else 4                                         # M2 Ultra / 16 GB laptop
SPECIES = RSP.SPECIES                                                       # tag -> the dataset name the paper code uses
SPECIES_LABEL = {'mouse': 'Mouse PPC', 'fef': 'Macaque FEF'}
TASKS = RSP.TASKS                                                           # task 1, task 2
SPLITS = RSP.SPLITS                                                         # the paper's 10 interleaved label / decode splits
MIN_UNITS, MIN_PER = RSP.MIN_UNITS, RSP.MIN_PER                             # subset-size and trials-per-cell floors of the paper
N_DRAWS = 50                                                                # neuron-set redraws, each on its own balanced trial draw
SEED = 20261005
TAG_CODE = {'mouse': 0, 'fef': 1}
SMOKE = RSP.SMOKE                                                           # 2 sessions per species
CUTS = {'mouse': (0.644, 0.500), 'fef': (0.570, 0.464)}                     # audited all-trial cuts: TI >=, TD <=

COL = {'TI': '#3E8EC4', 'TD': '#1E1E1E', 'random': '#D9B44A', 'matchTI': '#9CC4E0', 'matchTD': '#8A8A8A', 'Int': '#C8C8C8',
       'full': '#555555', 'T1': '#E270AC', 'T2': '#649276'}


def smoke():
    return os.environ.get('XR_SMOKE') == '1'


def scratch(*parts):
    """Path of an output checkpoint (parent created). Smoke-test outputs go under scratch/smoke."""
    p = os.path.join(SCRATCH, *((('smoke',) if smoke() else ()) + parts))
    os.makedirs(os.path.dirname(p) if os.path.splitext(p)[1] else p, exist_ok=True)
    return p


def results(*parts):
    d = os.path.join(RESULTS, 'smoke') if smoke() else RESULTS
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, *parts)


def sessions(tag):
    return RSD.sessions(tag)
