"""Mouse M2 sessions in the paper's epoch-cache format.

`build_entry` repeats `analysis/reports/geometry_battery/code/build_cache.py` (the builder of `gate0_epoch_cache.pkl`)
step for step, minus the GLM neuron table: dF/F windows -> previous-trial normalisation -> epoch means -> the same
valid-trial mask (context 1/2, choice 0/1, outcome 0/1, prev_choice 0/1). Features are then read ONLY through
`sn.prepare_session(entry, 'fig3f')`, the one supported way to align trials and features.

`regression_test()` rebuilds a PPC session that is already in the paper cache and requires an exact match.
"""
from __future__ import annotations

import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
for _p in (ROOT, os.path.join(ROOT, 'analysis', 'notebooks')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import analysis.sn_ccgp as sn                      # noqa: E402
from data_loading import DataLoader                # noqa: E402

BASE = '/Volumes/Akhil Data/Akhil/ProcessedData'
G0_PATH = os.path.join(BASE, 'gate0_epoch_cache.pkl')
CACHE_DIR = os.path.join(HERE, 'cache')
M2_CACHE = os.path.join(CACHE_DIR, 'm2_epoch_cache.pkl')

# All recorded M2 sessions (Akhil, 2026-10-15; "IS-21R" = IS-3-1R, both IS-3-1R dates are M2)
M2_ALL = {'IS-2-1L': ['2025-04-10'],
          'JP-2-1L': ['2025-08-20', '2025-08-25'],
          'IS-3-1R': ['2024-12-27', '2024-12-28']}
# Sessions used in the figure (Akhil, 2026-10-15, after the first look): the two sessions with a choice code in both
# contexts. Excluded: JP-2-1L 08-20 (almost no choice code, within 0.51); IS-3-1R 12-27 (visual-only, audio 0.47);
# IS-3-1R 12-28 (weak, across 0.57).
M2_SESSIONS = {'IS-2-1L': ['2025-04-10'],
               'JP-2-1L': ['2025-08-25']}
# PPC sessions of the same mice, recorded within days (all in the paper's 39-session set)
PPC_SAME_MICE = {'IS-2-1L': ['2025-04-08', '2025-04-09'],
                 'JP-2-1L': ['2025-08-19', '2025-08-26']}

# identical to build_cache.py
EPOCH_SLICES = {'stim': [slice(15, 60)],
                'choice': [slice(60, 105)],
                'fig3f': [slice(0, 60), slice(75, 120)]}
MIN_PER = 8                                       # cd_decode's minimum trials per context x choice cell


def build_entry(mouse, date, psth=True):
    """One session as a gate0-cache-style entry {epochs, trials, neurons[, psth]}.

    psth: (context 1/2, choice 0/1, 179 frames, neurons) mean of the normalised activity over the valid trials, for the
    example-neuron plots."""
    dl = DataLoader(BASE)
    task_df = dl.load_behavioral_data(mouse, date)
    dff = dl.load_data_dff_only(mouse, date).astype(np.float32)
    na = dl.normalize_activity_previous_trial(dff)     # (trials, 179, neurons)
    del dff
    n_tr, n_fr, n_neu = na.shape
    if len(task_df) != n_tr:
        raise ValueError(f'{mouse}/{date}: {n_tr} imaging trials vs {len(task_df)} task_df rows')

    ep = {name: np.concatenate([na[:, s, :] for s in slices], axis=1).mean(axis=1).astype(np.float32)
          for name, slices in EPOCH_SLICES.items()}

    t = task_df.copy()
    t['trial_row'] = np.arange(n_tr)
    valid = (t['context'].isin([1, 2]) & t['choice'].isin([0, 1])
             & t['outcome'].isin([0, 1]) & t['prev_choice'].isin([0, 1]))
    t = t[valid].copy()
    t['ch'] = np.where(t['choice'] == 1, 1, -1)
    t['oc'] = np.where(t['outcome'] == 1, 1, -1)
    t['stim'] = t['ch'] * t['oc']
    t['pc'] = np.where(t['prev_choice'] == 1, 1, -1)
    rows = t['trial_row'].to_numpy()

    entry = {'epochs': {k: v[rows] for k, v in ep.items()},
             'trials': t[['trial_row', 'context', 'ch', 'oc', 'stim', 'pc']].reset_index(drop=True),
             'neurons': pd.DataFrame({'neuron_idx': np.arange(n_neu)})}
    if psth:
        P = np.full((2, 2, n_fr, n_neu), np.nan, np.float32)
        for ci, c in enumerate((1, 2)):
            for k, ch in enumerate((-1, 1)):
                m = rows[((t['context'] == c) & (t['ch'] == ch)).to_numpy()]
                if len(m):
                    P[ci, k] = na[m].mean(0)
        entry['psth'] = P
    return entry


def build_m2_cache(overwrite=False, verbose=True):
    """Build (or read) the M2 epoch cache {'mouse/date': entry} in analysis/transfer_extremes/cache/."""
    if os.path.exists(M2_CACHE) and not overwrite:
        with open(M2_CACHE, 'rb') as f:
            return pickle.load(f)
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = {}
    for mouse, dates in M2_ALL.items():
        for date in dates:
            t0 = time.time()
            cache[f'{mouse}/{date}'] = e = build_entry(mouse, date)
            if verbose:
                print(f'  {mouse}/{date}: {len(e["trials"]):4d} valid trials x {len(e["neurons"]):5d} ROIs ({time.time() - t0:.0f} s)')
    with open(M2_CACHE, 'wb') as f:
        pickle.dump(cache, f, protocol=4)
    return cache


def m2_sessions(all_sessions=False):
    """{sid: session dict} for the figure's M2 sessions (M2_SESSIONS), or every recorded one."""
    C = build_m2_cache()
    use = M2_ALL if all_sessions else M2_SESSIONS
    return {k: session_dict(C[k], k, 'M2') for k in (f'{m}/{d}' for m, ds in use.items() for d in ds)}


def session_dict(entry, sid, area):
    """The analysis format every module uses: X (trials x cells, fig3f), y (choice 1 = right), ctx, stim, animal."""
    t, X = sn.prepare_session(entry, 'fig3f')
    return dict(sid=sid, area=area, animal=sid.split('/')[0],
                X=np.asarray(X, np.float32), y=(t['ch'].to_numpy() > 0).astype(int),
                ctx=t['context'].to_numpy().astype(int), stim=(t['stim'].to_numpy() > 0).astype(int))


def trial_counts(S):
    """Valid-trial counts per context x choice for a {sid: session dict} mapping."""
    rows = []
    for sid, e in S.items():
        r = dict(sid=sid, area=e['area'], cells=e['X'].shape[1], trials=len(e['y']))
        for c in (1, 2):
            for ch in (0, 1):
                r[f'ctx{c}_ch{ch}'] = int(((e['ctx'] == c) & (e['y'] == ch)).sum())
        r['min_cell'] = min(r[k] for k in r if k.startswith('ctx'))
        rows.append(r)
    return pd.DataFrame(rows)


def regression_test(sid='IS-3-1R/2024-12-23', G0=None):
    """Rebuild a PPC session that is in gate0_epoch_cache.pkl and require an exact match (features and trial table)."""
    if G0 is None:
        with open(G0_PATH, 'rb') as f:
            G0 = pickle.load(f)
    mouse, date = sid.split('/')
    new = build_entry(mouse, date, psth=False)
    ref = G0[sid]
    same_X = np.array_equal(new['epochs']['fig3f'], np.asarray(ref['epochs']['fig3f'], np.float32))
    cols = ['trial_row', 'context', 'ch', 'oc', 'stim', 'pc']
    same_t = new['trials'][cols].reset_index(drop=True).equals(ref['trials'][cols].reset_index(drop=True))
    t1, X1 = sn.prepare_session(new, 'fig3f')
    t2, X2 = sn.prepare_session(ref, 'fig3f')
    same_prep = np.array_equal(X1, X2) and t1.equals(t2)
    return dict(sid=sid, fig3f_identical=bool(same_X), trials_identical=bool(same_t), prepare_identical=bool(same_prep),
                max_abs_diff=float(np.abs(new['epochs']['fig3f'] - np.asarray(ref['epochs']['fig3f'])).max()),
                shape=new['epochs']['fig3f'].shape)
