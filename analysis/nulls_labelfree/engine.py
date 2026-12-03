"""The composition pipeline of Figure 4 run on any set of session arrays (real data now, surrogates later).

Unit of work = (species, trial split): the paper's comp_labels pools its quartile cuts over all sessions of a species,
so one task holds every session of that species. Inside a task only the notebook's own functions run (extracted by
reuse.function_namespace): comp_labels -> three_point_job / ablation_job for every session.

Sessions are stored reduced to their group columns (X[:, group], group -> 0..n-1, order kept). Every step of the
pipeline is per column (zctx, snCCGP) or draws by position (rng.choice), so this is exact; Phase 1 checks it
row-by-row against the notebook's cached tables.
"""
from __future__ import annotations

import json
import os
import shutil
import time
import uuid

for _v in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np
import pandas as pd

from analysis.nulls_labelfree import reuse

SESS_DIR = os.path.join(reuse.SCRATCH, 'sessions')


# ═══ session cache ═══════════════════════════════════════════════════════════════════════════════════════════════════
def dump_sessions(ns_pop, overwrite=False):
    """Write every session of both species to ~/scratch/ti_nulls/sessions/<tag>/<sid>.npz (group columns only) and the
    session order to order.json. Returns {tag: [sid, ...]}."""
    order = {}
    for tag, name in reuse.SPECIES.items():
        d = os.path.join(SESS_DIR, tag); os.makedirs(d, exist_ok=True)
        SESS = ns_pop['SESS_OF'][name]; order[tag] = list(SESS)
        for sid, e in SESS.items():
            f = os.path.join(d, f'{sid}.npz')
            if os.path.exists(f) and not overwrite:
                continue
            g = np.asarray(e['group'], int)
            np.savez(f, X=np.asarray(e['X'][:, g], np.float32), y=np.asarray(e['y'], int), ctx=np.asarray(e['ctx'], int),
                     group=g, animal=str(e['animal']))
    with open(os.path.join(SESS_DIR, 'order.json'), 'w') as fh:
        json.dump(order, fh)
    return order


_SESS_CACHE = {}


def load_sessions(tag):
    """{sid: dict(X, y, ctx, group=arange(n), group_orig, animal)} in the paper's session order (cached per process)."""
    if tag in _SESS_CACHE:
        return _SESS_CACHE[tag]
    with open(os.path.join(SESS_DIR, 'order.json')) as fh:
        order = json.load(fh)[tag]
    out = {}
    for sid in order:
        z = np.load(os.path.join(SESS_DIR, tag, f'{sid}.npz'))
        out[sid] = dict(X=z['X'], y=z['y'], ctx=z['ctx'], group=np.arange(z['X'].shape[1]), group_orig=z['group'],
                        animal=str(z['animal']))
    _SESS_CACHE[tag] = out
    return out


# ═══ one (species, split) pass ═══════════════════════════════════════════════════════════════════════════════════════
def run_split(tag, mode, seed, sessions=None, cache_dir=None, keep_cache=True, jobs=('three', 'ablation'), label_table=None):
    """Labels + three-point + ablation for every session of one species on one trial split, with the notebook's code.
    `sessions` defaults to the real data; pass surrogate sessions (same structure) to run a null.
    `label_table` (sid, col, half, cls — reduced column ids) replaces comp_labels, e.g. for relabelled indices.
    Returns dict(labels, three, ablation, seconds)."""
    t0 = time.time()
    ns = reuse.function_namespace()
    name = reuse.SPECIES[tag]
    sessions = load_sessions(tag) if sessions is None else sessions
    reuse.set_sessions(ns, {name: sessions})
    if cache_dir is None:
        cache_dir = os.path.join(reuse.SCRATCH, 'cache', 'tmp', f'{tag}_{mode}_s{seed}_{uuid.uuid4().hex}')
        keep_cache = keep_cache and label_table is None
    os.makedirs(cache_dir, exist_ok=True)
    ns['CACHE'] = cache_dir                              # comp_labels writes its per-split label table here, never elsewhere
    L = ns['comp_labels'](name, mode, seed) if label_table is None else label_table
    ns['LABELS'] = {(name, mode, seed): L}
    t_lab = time.time() - t0
    T3, TA = [], []
    for sid in sessions:
        if 'three' in jobs:
            T3 += ns['three_point_job'](name, sid, mode, seed)
        if 'ablation' in jobs:
            TA += ns['ablation_job'](name, sid, mode, seed)
    if not keep_cache:
        shutil.rmtree(cache_dir, ignore_errors=True)
    return dict(labels=L, three=pd.DataFrame(T3), ablation=pd.DataFrame(TA), seconds=time.time() - t0, seconds_labels=t_lab)


def to_original_cols(L, sessions):
    """Map the reduced column ids in a label table back to the paper's column ids (for comparison with its caches)."""
    L = L.copy()
    L['col'] = [int(sessions[s]['group_orig'][c]) for s, c in zip(L.sid, L.col)]
    return L
