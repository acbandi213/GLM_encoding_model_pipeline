"""Paths, constants and pre-specified choices of the adapted-methods analyses (AM1-AM4).

Import this module FIRST in every entry point and in every module that defines a worker function: it pins the BLAS
threads before numpy is loaded and points the reused packages (analysis/reuse_separation, analysis/nulls_labelfree),
whose loaders, labels, subset draws and readout are used here, at their inputs and at this analysis' own scratch.
Nothing of theirs is modified on disk; only their module-level paths are set in this process (and in every worker,
which imports this module too).

    inputs (read only)   session store and label tables built on 2026-10-02: ~/scratch/reuse_separation/{sessions,labels}
                         mouse whole-trial activity  /Volumes/Akhil Data/Akhil/ProcessedData/<mouse>/<date>/glm_data_dict.pkl.gz
                         FEF raw spikes              /Volumes/Akhil Data/Akhil/FEF_Data/data/*_g0-*.mat
    ~/scratch/adapted_methods/cache/    the shared cache, one file per species and session (built once, read by AM1-AM4)
    ~/scratch/adapted_methods/am{1..4}/ per-session checkpoints
    analysis/adapted_methods/results/   small tables;   analysis/adapted_methods/figures/   PDF + PNG

Every constant below was fixed on 2026-10-11, before any AM result existed (see RUNLOG.md, "Pre-specified choices").
"""
from __future__ import annotations

import os
import sys

for _v in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # analysis/adapted_methods
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))                      # GLM_encoding_model
FEF_V2 = os.path.join(ROOT, 'NHP_FEF', 'FEF_v2')
for _p in (ROOT, FEF_V2):
    if _p not in sys.path:
        sys.path.insert(0, _p)
SCRATCH = os.path.expanduser('~/scratch/adapted_methods')
CACHE = os.path.join(SCRATCH, 'cache')
RESULTS = os.path.join(HERE, 'results')
FIGURES = os.path.join(HERE, 'figures')
MOUSE_DATA = '/Volumes/Akhil Data/Akhil/ProcessedData'


def _store():
    for d in (os.environ.get('AM_STORE'), '~/scratch/reuse_separation', '~/scratch/ti_td_profile/store'):
        if d and os.path.exists(os.path.join(os.path.expanduser(d), 'sessions', 'order.json')):
            return os.path.expanduser(d)
    raise FileNotFoundError('no session store found; build one with analysis.reuse_separation.lib.data.build_store or set AM_STORE')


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
TASKS = {'mouse': ('visual', 'auditory'), 'fef': ('saccade', 'pursuit')}    # task 1, task 2
SIDES = ('left', 'right')                                                   # y = 0, 1
MIN_UNITS, MIN_PER = RSP.MIN_UNITS, RSP.MIN_PER                             # the paper's subset-size (6) and trials-per-cell (8) floors
MIN_GROUP = 2 * MIN_UNITS                                                   # the paper's floor for whole-group quantities (12)
SMOKE = RSP.SMOKE                                                           # 2 sessions per species
SEED = 20261011
TAG_CODE = {'mouse': 0, 'fef': 1}

# ── the canonical label / decode split ──────────────────────────────────────────────────────────────────────────────
# Figure 4 has no single label half (10 interleaved splits x 2 directions). The new analyses use ONE of those 20 units:
# make_halves(seed=7, mode='interleaved'), labels from half A, readouts on half B. It is the default split of
# setup_population (index halves '0' / '1'; Fig 3, Fig 7 and FigS3 take the class from half '0' and measure on the other).
SPLIT_MODE, SPLIT_SEED, LABEL_HALF, DECODE_HALF = 'interleaved', 7, 'A', 'B'
SPLITS = RSP.SPLITS                                                         # all 10 interleaved splits (gate only)

# ── draws ───────────────────────────────────────────────────────────────────────────────────────────────────────────
N_DRAWS_TIME, N_DRAWS_WINDOW = 20, 50                                       # time-resolved / single-window analyses
N_FLIPS = 1000                                                              # sign-flip permutations (cluster-mass correction)
N_BOOT = 10000                                                              # hierarchical bootstrap resamples

# ── mouse time base (15.0 Hz imaging; one frame = 66.7 ms) ──────────────────────────────────────────────────────────
FS = 15.0
T_MIN_S = {'iti': 4.5, 'entry': 3.5}        # 10th percentile of cue -> anchor duration, pooled over pipeline trials, rounded
T_MIN_F = {'iti': 67, 'entry': 52}          # down to 0.5 s (run_inventory.py asserts both); in frames, rounded down
POST_F, PRE_CUE_F = 15, 15                  # +1 s after the turn anchor; -1 s before cue onset
WIN_F, STEP_F = 3, 1                        # 200 ms windows stepped 66.7 ms (the prompt's 200 / 100 ms is off the frame grid)
MOUSE_ANCHOR = 'iti'                        # "turn onset" of the paper = ITI start (arrival at the arm end); 'entry' = first
                                            # frame with maze y > 505 (the animal enters the turn), kept as a sensitivity anchor
ENTRY_Y = 505.0
MOUSE_SIGNAL = 'dff'                        # the pipeline's signal (dF/F minus the previous trial's last second, x100,
                                            # Gaussian sigma 0.8 frames); 'deconv' is cached for the AM4 timing sensitivity
# single-window epochs, frames relative to (anchor, start, stop); 'fig3f' is the pipeline's decode window (store X)
MOUSE_EPOCHS = {'early_cue': ('cue', 0, 15), 'm3m2': ('iti', -45, -30), 'dec': ('iti', -30, -15), 'm1m0': ('iti', -15, 0)}

# ── FEF time base (10 ms spike-count bins cut from the raw spike trains) ────────────────────────────────────────────
BIN_MS = 10
FEF_ALIGN = {                               # name: (task, anchor field, start ms, stop ms)
    'sac_targ': (1, 'target_on_ms', -200, 630),      # target onset -> minimum target-to-go interval (632 ms)
    'sac_go':   (1, 'go_cue_ms', -400, 100),         # go cue (fixation offset); the delay epoch is its last 300 ms
    'sac_move': (1, 'move_onset_ms', -400, 400),     # saccade onset
    'pur_targ': (2, 'target_on_ms', -200, 400),      # target-motion onset (step and ramp start together)
    'pur_move': (2, 'move_onset_ms', -400, 400),     # pursuit onset
}
FEF_WIN = {'am2': (100, 20), 'am4': (50, 10)}        # window, step (ms)
# single-window epochs (alignment, start ms, stop ms); 'move' is the pipeline's decode window (store X)
FEF_EPOCHS = {'sac_visual': ('sac_targ', 50, 200), 'sac_delay': ('sac_go', -300, 0), 'sac_presac': ('sac_move', -150, -50),
              'sac_move': ('sac_move', -50, 50), 'pur_early': ('pur_targ', 50, 150), 'pur_pre': ('pur_move', -150, -50),
              'pur_move': ('pur_move', -50, 50), 'pur_early_pursuit': ('pur_move', 50, 200)}

# ── colours and style (prompt) ──────────────────────────────────────────────────────────────────────────────────────
COL = {'TI': '#3E8EC4', 'TD': '#1E1E1E', 'random': '#D9B44A', 'Int': '#BBBBBB', 'matchTD': '#8A8A8A', 'matchTI': '#9CC4E0',
       'full': '#555555', 'T1': '#E270AC', 'T2': '#649276'}


def smoke():
    return os.environ.get('AM_SMOKE') == '1'


def scratch(*parts):
    """Path of an output checkpoint (parent created). Smoke-test outputs go under scratch/smoke."""
    p = os.path.join(SCRATCH, *((('smoke',) if smoke() else ()) + parts))
    os.makedirs(os.path.dirname(p) if os.path.splitext(p)[1] else p, exist_ok=True)
    return p


def results(*parts):
    """Path under results/ (results/smoke/ in a smoke test); parent created."""
    p = os.path.join(RESULTS, *((('smoke',) if smoke() else ()) + parts))
    os.makedirs(os.path.dirname(p) if os.path.splitext(p)[1] else p, exist_ok=True)
    return p


def figures(*parts):
    p = os.path.join(FIGURES, *((('smoke',) if smoke() else ()) + parts))
    os.makedirs(os.path.dirname(p) if os.path.splitext(p)[1] else p, exist_ok=True)
    return p


def sessions(tag):
    """Session ids of one species in the paper's order (the two smoke sessions when AM_SMOKE=1)."""
    s = RSD.sessions(tag)
    return [x for x in s if x in SMOKE[tag]] if smoke() else s


def cache_file(tag, sid):
    return os.path.join(CACHE, f'{tag}_{sid}.npz')
