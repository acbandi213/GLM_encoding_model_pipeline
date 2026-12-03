"""Time-resolved mouse activity for the clustering test (A4) and the timing features (B1 f4).

Rebuilt from the raw windows exactly as the epoch cache was (analysis/reports/geometry_battery/code/build_cache.py:
DataLoader.load_data_dff_only -> normalize_activity_previous_trial -> the same valid-trial mask), then averaged into
10 bins of 15 frames over raw frames 0:150 (1 s each at ~15 Hz: baseline, 3 x stimulus, 3 x pre-turn, 3 x post-turn).
Alignment is verified per session: the fig3f window mean recomputed here must equal the cached `fig3f` epoch.

    ~/scratch/ti_nulls/timecache/mouse/<sid>.npz   B (trials, 10, neurons) float32, check_max_abs_diff
"""
from __future__ import annotations

import os
import pickle
import sys

import numpy as np

from analysis.nulls_labelfree import reuse

sys.path.insert(0, os.path.join(reuse.ROOT, 'analysis', 'notebooks'))
OUT = os.path.join(reuse.SCRATCH, 'timecache', 'mouse')
BIN_EDGES = np.arange(0, 151, 15)
BIN_LABELS = ['base', 'stim1', 'stim2', 'stim3', 'pre3', 'pre2', 'pre1', 'post1', 'post2', 'post3']


def build_session(sid, fig3f_cached):
    from data_loading import DataLoader        # analysis/notebooks/data_loading.py, read-only reuse
    f = os.path.join(OUT, f'{sid}.npz')
    if os.path.exists(f):
        return sid, float(np.load(f)['check_max_abs_diff'])
    mouse, date = sid.split('_', 1)
    dl = DataLoader()
    t = dl.load_behavioral_data(mouse, date)
    dff = dl.load_data_dff_only(mouse, date).astype(np.float32)
    na = dl.normalize_activity_previous_trial(dff)
    del dff
    valid = (t['context'].isin([1, 2]) & t['choice'].isin([0, 1]) & t['outcome'].isin([0, 1])
             & t['prev_choice'].isin([0, 1])).to_numpy()
    na = na[valid]
    f3 = np.concatenate([na[:, 0:60, :], na[:, 75:120, :]], axis=1).mean(axis=1).astype(np.float32)
    check = float(np.abs(f3 - fig3f_cached).max())
    B = np.stack([na[:, a:b, :].mean(axis=1) for a, b in zip(BIN_EDGES[:-1], BIN_EDGES[1:])], axis=1).astype(np.float32)
    os.makedirs(OUT, exist_ok=True)
    np.savez(f, B=B, check_max_abs_diff=check)
    return sid, check


def build_all(n_jobs=3):
    from joblib import Parallel, delayed
    base = os.path.join('/Volumes/Akhil Data/Akhil/ProcessedData', 'gate0_epoch_cache.pkl')
    with open(base, 'rb') as fh:
        G0 = pickle.load(fh)
    jobs = [(k.replace('/', '_', 1), np.asarray(v['epochs']['fig3f'], np.float32)) for k, v in G0.items()]
    del G0
    return Parallel(n_jobs=n_jobs, backend='loky')(delayed(build_session)(s, f3) for s, f3 in jobs)


def load(sid):
    return np.load(os.path.join(OUT, f'{sid}.npz'))['B']
