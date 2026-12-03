"""Paths, constants and plot colours shared by every module of the reuse-vs-separation analysis.

Everything large is written under ~/scratch/reuse_separation (local, not iCloud); only small tables, figures and
the notebook live in analysis/reuse_separation/.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # analysis/reuse_separation
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))                      # GLM_encoding_model
SCRATCH = os.path.expanduser('~/scratch/reuse_separation')
RESULTS = os.path.join(HERE, 'results')
FIGURES = os.path.join(HERE, 'figures')
MOUSE_DATA = '/Volumes/Akhil Data/Akhil/ProcessedData'

N_JOBS = 20
SPECIES = {'mouse': 'Mouse PPC — choice', 'fef': 'Macaque FEF — hemifield'}   # tag -> the dataset name the paper code uses
TASKS = {'mouse': ('visual', 'audio'), 'fef': ('saccade', 'pursuit')}          # context 1, context 2
SPLITS = [('interleaved', s) for s in range(10)]                               # the paper's 10 interleaved label / decode splits
MIN_UNITS, MIN_PER = 6, 8                                                      # the paper's subset-size and trials-per-cell floors
N_DRAWS = 50                                                                   # subset redraws (prompt); the paper's figure uses 5
SMOKE = {'mouse': ['IS-2-1L_2025-03-10', 'KO-5-1L_2026-03-05'], 'fef': ['0136a', '0145a']}     # 2 sessions per species for smoke tests

# Fig. 3 / 4 colours
COL = {'TI': '#3E8EC4', 'random': '#D9B44A', 'TD': '#1E1E1E', 'T1': '#E270AC', 'T2': '#649276',
       'matchTI': '#9CC4E0', 'matchTD': '#8A8A8A', 'context': '#9467BD', 'nonchoice': '#B0B0B0', 'full': '#555555'}


def smoke():
    return os.environ.get('RS_SMOKE') == '1'


def scratch(*parts):
    """Path for an OUTPUT checkpoint (created). Smoke-test outputs go under scratch/smoke so they never pass for a full run;
    inputs (session store, labels, time-resolved arrays) are shared."""
    p = os.path.join(SCRATCH, *((('smoke',) if smoke() else ()) + parts))
    os.makedirs(os.path.dirname(p) if os.path.splitext(p)[1] else p, exist_ok=True)
    return p
