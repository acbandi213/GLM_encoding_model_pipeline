"""Smoke test on 2 sessions per species: the Phase 3.1 / 4.1-4.2 / P3 engine, code checks, timing and projected runtime.
    python -m analysis.task_ccgp.run_smoke"""
from __future__ import annotations

import glob
import json
import os
import time
import warnings

import numpy as np
import pandas as pd

from analysis.task_ccgp.lib import paths as P, engine as E, decode as DC, neurons as NE, cache as CA
from analysis.reuse_separation.lib import data as RSD, decoders as D, geometry as G
from analysis import sn_ccgp as sn

SHOW = {'mouse': ['acc_task', 'acc_task_blk', 'ccgp_task', 'ccgp_task_blk', 'acc_xor', 'ccgp_choice'],
        'fef': ['acc_task', 'acc_task_blk', 'ccgp_task', 'ccgp_task_lodo', 'ccgp_task_hemi', 'ccgp_task_blk']}


def checks():
    """Exactness of the generic rule and of the single-neuron rule against the reused code."""
    rng = np.random.default_rng(0); Xb = rng.normal(size=(40, 4, 13, 9)).astype(np.float32); Xb[:, 2:] += .3
    r, ref, w = DC.mouse_split(Xb.mean(-2), Xb), D.ccgp(Xb), D.within_dichotomies(Xb)
    d = dict(ccgp_task=float(np.abs(r['ccgp_task'] - ref['task']).max()), ccgp_choice=float(np.abs(r['ccgp_choice'] - ref['choice']).max()),
             within_task=float(np.abs(DC.within(Xb, [0, 1], [2, 3]) - w['task']).max()), within_xor=float(np.abs(DC.within(Xb, [0, 3], [1, 2]) - w['xor']).max()))
    # single-neuron CCGP(task) against sn_ccgp._centroid_acc (the snCCGP estimator), one trial draw
    X1 = Xb[:1].astype(np.float64); m = X1.shape[2]; y = np.r_[np.zeros(m), np.ones(m)].astype(int)
    a = sn._centroid_acc(np.concatenate([X1[0, 0], X1[0, 2]]), y, np.concatenate([X1[0, 1], X1[0, 3]]), y)
    b = sn._centroid_acc(np.concatenate([X1[0, 1], X1[0, 3]]), y, np.concatenate([X1[0, 0], X1[0, 2]]), y)
    d['sn_ccgp_task'] = float(np.abs(NE.sn_ccgp_task_mouse(X1) - .5 * (a + b)).max())
    return d


if __name__ == '__main__':
    os.makedirs(os.path.join(P.RESULTS, 'smoke'), exist_ok=True); pd.set_option('display.width', 250); warnings.simplefilter('ignore')
    out = dict(checks=checks()); print('code checks, max |difference| to the reused functions:', out['checks'], flush=True)
    assert max(out['checks'].values()) < 1e-6
    Sm, proj = [], {}
    for tag in ('mouse', 'fef'):
        inv = pd.read_csv(os.path.join(P.RESULTS, f'inventory_{tag}_sessions.csv')).set_index('sid')
        ucol, mcol = ('units_P1', 'decode_cell4_correct_med') if tag == 'mouse' else ('units_P2', 'decode_cell16_min_med')
        work = inv[ucol] * inv.n_min_med * inv[mcol]                           # units x neurons x trials per cell
        rate = {}
        for sid in P.SMOKE[tag]:
            if tag == 'mouse':
                CA.build_mouse(sid)
            r0 = P.rss_gb(); t1 = time.time()
            E.unit(tag, sid, RSD.sessions(tag).index(sid), 0, 0); one = time.time() - t1
            S, C, N, dt = E.session_job(tag, sid, store='smoke', overwrite=True)
            rate[bool(inv.loc[sid, 'enters_blockCV'])] = dt / work[sid]
            print(f'{tag} {sid}: group {len(RSD.load(tag, sid, cache=False)["group"])}, n = {S.n.median():.0f}, units {S[["seed", "dir"]].drop_duplicates().shape[0]}, '
                  f'held-out pairs {S.n_pairs.max()}; one unit {one:.1f} s; session {dt:.0f} s at {P.N_JOBS} workers; RSS {r0:.2f} -> {P.rss_gb():.2f} GB (+ workers {P.kids_gb():.2f} GB)', flush=True)
            Sm.append(E.session_means(S)); out[f'{tag}_{sid}'] = dict(session_s=round(dt, 1), unit_s=round(one, 1), n=float(S.n.median()))
            if len(C):
                C.groupby(['tag', 'sid', 'set', 'kind', 'distance'], as_index=False).ccgp_task.mean().to_csv(os.path.join(P.RESULTS, 'smoke', f'curves_{sid}.csv'), index=False)
            N.groupby(['sid', 'pos', 'col']).mean(numeric_only=True).reset_index().to_csv(os.path.join(P.RESULTS, 'smoke', f'neurons_{sid}.csv'), index=False)
        r_blk, r_no = rate.get(True, max(rate.values())), rate.get(False, min(rate.values()))
        proj[tag] = float((work * np.where(inv.enters_blockCV, r_blk, r_no)).sum())
        print(f'{tag}: projected Phase 3.1 + per-neuron run for all sessions: {proj[tag] / 60:.1f} min at {P.N_JOBS} workers', flush=True)
    M = pd.concat(Sm, ignore_index=True); M.to_csv(os.path.join(P.RESULTS, 'smoke', 'session_means.csv'), index=False)
    # code check against the gate: choice transfer with a pooled z-score on all trials of the fig3f window
    f = glob.glob(os.path.join(P.SCRATCH, 'gate_store', 'gate', 'decode', 'mouse', '*.parquet'))
    if f:
        Gm = G.session_means(pd.concat([pd.read_parquet(x) for x in f], ignore_index=True), cols=['ccgp_choice'])
        a = M[(M.feat == 'fig3f') & (M.trials == 'all')][['sid', 'set', 'ccgp_choice']].merge(Gm[['sid', 'set', 'ccgp_choice']], on=['sid', 'set'], suffixes=('', '_gate'))
        a['diff'] = a.ccgp_choice - a.ccgp_choice_gate; out['gate_check_max_abs_diff'] = float(a['diff'].abs().max())
        print('\nchoice transfer (pooled z-score, all trials, fig3f) against the gate engine on the same sessions:'); print(a.round(4).to_string(index=False))
    for tag in ('mouse', 'fef'):
        d = M[(M.tag == tag) & (M.feat == ('dec' if tag == 'mouse' else 'move')) & M.trials.isin(['correct', 'all'])].copy()
        d['set'] = pd.Categorical(d['set'], P.SETS)
        print(f'\n{tag}, primary window, session means over units (2 smoke sessions; not a result):')
        print(d.sort_values(['sid', 'set'])[['sid', 'set', 'n', 'm', 'n_units'] + [c for c in SHOW[tag] if c in d] + ['smd_strength', 'smd_activity', 'snccgp_set']].round(3).to_string(index=False))
    out['projected_main_min'] = {k: round(v / 60, 1) for k, v in proj.items()}
    json.dump(out, open(os.path.join(P.RESULTS, 'smoke', 'smoke_summary.json'), 'w'), indent=1)
