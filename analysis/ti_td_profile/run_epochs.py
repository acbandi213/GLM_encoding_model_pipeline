"""Stimulus- and choice-epoch trial matrices for the task decoding of Item 2 (added to the local store, one session at a time).

    python -m analysis.ti_td_profile.run_epochs mouse | fef

  mouse   'stim' (trial frames 15-60) and 'choice' (frames 60-105) epoch means of gate0_epoch_cache.pkl — the same
          cache, trials and normalisation as the decode window (sn.prepare_session).
  fef     stimulus epoch = spike count 50..150 ms after target onset in BOTH tasks. The stored `counts_visual` covers the
          saccade task only, so the counts are taken from target-locked 25-ms bins extracted from the raw session files
          with analysis/reuse_separation/lib/fef_target.py (verified there against `counts_baseline`). The FEF choice
          epoch is the movement window (+-50 ms around movement onset), i.e. the decode window already in the store.

Output: ~/scratch/ti_td_profile/store/epochs/<tag>/<sid>.npz with Xstim (and, mouse, Xchoice), rows as in the session store.
"""
from __future__ import annotations

import gc
import os
import pickle
import sys
import time

import numpy as np

from analysis.ti_td_profile.lib import paths as P
from analysis.reuse_separation.lib import data as RSD

OUT = os.path.join(P.STORE, 'epochs')
STIM_MS = (50.0, 150.0)


def mouse():
    import analysis.sn_ccgp as sn
    t0 = time.time()
    with open(os.path.join(P.RSP.MOUSE_DATA, 'gate0_epoch_cache.pkl'), 'rb') as f:
        G0 = pickle.load(f)
    print(f'epoch cache loaded in {time.time() - t0:.0f} s; RSS {P.rss_gb():.2f} GB', flush=True)
    os.makedirs(os.path.join(OUT, 'mouse'), exist_ok=True)
    for sid in RSD.sessions('mouse'):
        e = RSD.load('mouse', sid, cache=False); k = sid.replace('_', '/', 1)
        t, X = sn.prepare_session(G0[k], 'fig3f')
        assert np.array_equal(np.asarray(X, np.float32)[:, e['cand']], e['X']), f'{sid}: decode window differs from the store'
        out = {f'X{w}': np.asarray(sn.prepare_session(G0[k], w)[1], np.float32)[:, e['cand']] for w in ('stim', 'choice')}
        np.savez(os.path.join(OUT, 'mouse', f'{sid}.npz'), **out)
    print(f'mouse epochs: {time.time() - t0:.0f} s; RSS {P.rss_gb():.2f} GB', flush=True)


def fef():
    from analysis.reuse_separation.lib import fef_target as FT
    os.makedirs(os.path.join(OUT, 'fef'), exist_ok=True)
    todo = [s for s in RSD.sessions('fef') if not os.path.exists(os.path.join(OUT, 'fef', f'{s}.npz'))]
    b0, b1 = np.searchsorted(FT.EDGES_MS, STIM_MS)
    tt = time.time()
    for i, sid in enumerate(todo):
        t1 = time.time(); r0 = P.rss_gb()
        e = RSD.load('fef', sid, cache=False)
        FT.extract_session(FT.path_for(sid))
        mats, base = [], []
        for probe in e['probes']:
            s, hemi = str(probe).rsplit('_', 1); key = f'{s if s.startswith("Ya_") else "kendra_scrappy_" + s}_{hemi}'
            B, _ = FT.load(key)
            mats.append(B[:, :, b0:b1].sum(2)); base.append(B[:, :, int(np.searchsorted(FT.EDGES_MS, -100)):int(np.searchsorted(FT.EDGES_MS, 0))].sum(2))
            del B
        X = np.concatenate(mats, 1)[e['rows']][:, e['cand']].astype(np.float32)
        assert np.array_equal(np.concatenate(base, 1)[e['rows']][:, e['cand']].astype(np.float32), e['Xpre']), f'{sid}: rows / columns differ from the store'
        np.savez(os.path.join(OUT, 'fef', f'{sid}.npz'), Xstim=X)
        del mats, base, X; gc.collect()
        msg = f'  fef {sid}: {time.time() - t1:.0f} s; RSS {r0:.2f} -> {P.rss_gb():.2f} GB'
        if i == 0:
            msg += f'   [projected total: {(time.time() - t1) * len(todo) / 60:.0f} min for {len(todo)} sessions]'
        print(msg, flush=True)
    print(f'fef epochs: {(time.time() - tt) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    {'mouse': mouse, 'fef': fef}[sys.argv[1]]()
