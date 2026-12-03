"""Confound checks: FEF target side (lib/confound_fef.py) and mouse error trials (lib/confound_mouse.py).

    python -m analysis.xor_removal.run_confounds [--smoke] [--n-jobs N] [--overwrite]

Outputs in results/: fef_phi.csv, fef_confound_sessions.csv, fef_confound_subset_tests.csv, fef_confound_removal_sessions.csv,
fef_confound_removal_tests.csv, fef_step_tests.csv, fef_step_ccgp_tests.csv, fef_pursuit_tests.csv, fef_cross_sessions.csv, fef_cross_tests.csv,
mouse_error_cells.csv, mouse_error_sessions.csv, mouse_error_tests.csv.
"""
from __future__ import annotations

import argparse
import os

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--smoke', action='store_true')
ap.add_argument('--n-jobs', type=int, default=None)
ap.add_argument('--overwrite', action='store_true')
args = ap.parse_args()
if args.smoke:
    os.environ['XR_SMOKE'] = '1'

from analysis.xor_removal.lib import paths as P                             # noqa: E402  (first)

import json                                                                 # noqa: E402
import time                                                                 # noqa: E402

import numpy as np                                                          # noqa: E402
import pandas as pd                                                         # noqa: E402

from analysis.reuse_separation.lib import stats as ST                      # noqa: E402
from analysis.xor_removal.lib import confound_fef as CF, confound_mouse as CM, tables as TB   # noqa: E402

M3 = {'xor': 'acc_xor', 'task': 'acc_task', 'choice': 'acc_choice'}
ERR_MIN = (10, 5)                                                           # error trials per task x turn cell: the prompt's rule, and a looser one


def fef_tables(T, Cx):
    num = ['acc_xor', 'acc_task', 'acc_choice', 'ccgp_choice', 'n_units', 'm_trials']
    S = T.groupby(['variant', 'sid', 'animal', 'set'], as_index=False).agg(**{c: (c, 'mean') for c in num}, n_rows=('seed', 'size'))
    S.to_csv(P.results('fef_confound_sessions.csv'), index=False)
    W3 = S[S.variant.isin(['window_after', 'pre', 'post', 'bwd', 'fwd'])]
    SUB = TB.by_group(W3, lambda d: TB.subset_tests(d, M3), keys=('variant',)); SUB.to_csv(P.results('fef_confound_subset_tests.csv'), index=False)
    REM = TB.by_group(W3, lambda d: TB.removal_table(d, M3), keys=('variant',)); REM.to_csv(P.results('fef_confound_removal_sessions.csv'), index=False)
    RT = TB.by_group(REM, TB.removal_tests, keys=('variant',)); RT.to_csv(P.results('fef_confound_removal_tests.csv'), index=False)
    rows = []                                                              # forward- vs backward-step pursuit trials, the same neuron draws
    for st in CF.SETS:
        a = S[(S.variant == 'fwd') & (S.set == st)].set_index('sid'); b = S[(S.variant == 'bwd') & (S.set == st)].set_index('sid')
        W = pd.DataFrame(dict(forward=a.acc_xor, backward=b.acc_xor, animal=a.animal)).dropna()
        if len(W):
            rows.append(dict(set=st, **ST.paired(W, 'forward', 'backward', 'XOR, forward- vs backward-step pursuit trials', sign=-1)))
            rows.append(dict(set=st, **ST.one_sample(W, 'forward', 0.5, 'XOR, forward-step trials vs chance')))
    STEP = pd.DataFrame(rows); STEP.to_csv(P.results('fef_step_tests.csv'), index=False)
    rows = []                                                              # pursuit trials only: movement hemifield vs target side
    Pu = S[S.variant == 'pursuit'].rename(columns={'acc_choice': 'movement', 'acc_xor': 'target_side', 'acc_task': 'step_direction'})
    for st in CF.SETS:
        W = Pu[Pu.set == st].set_index('sid')[['movement', 'target_side', 'step_direction', 'animal']]
        if len(W):
            rows.append(dict(set=st, **ST.paired(W, 'target_side', 'movement', 'pursuit trials: target side vs movement hemifield')))
            rows += [dict(set=st, **ST.one_sample(W, k, 0.5, f'pursuit trials: {k} vs chance')) for k in ('movement', 'target_side', 'step_direction')]
    PUR = pd.DataFrame(rows); PUR.to_csv(P.results('fef_pursuit_tests.csv'), index=False)
    rows = []                                                              # direction transfer across tasks, by step direction (pooled z-score)
    for v in ('bwd', 'fwd'):
        W = ST.wide(S[S.variant == v], 'ccgp_choice')
        for st in ('TI', 'random', 'TD', 'full'):
            if st in W:
                rows.append(dict(variant=v, **ST.one_sample(W, st, 0.5, f'CCGP(direction), {st}, vs chance')))
        for cls in ('TI', 'TD'):
            if f'-{cls}' in W and f'-r{cls}' in W:
                W[f'd{cls}'] = W[f'-{cls}'] - W[f'-r{cls}']
                rows.append(dict(variant=v, **ST.one_sample(W, f'd{cls}', 0.0, f'Δ CCGP(direction), −{cls} vs random removal')))
    SC = pd.DataFrame(rows); SC.to_csv(P.results('fef_step_ccgp_tests.csv'), index=False)
    CS = Cx.groupby(['test', 'sid', 'animal', 'set'], as_index=False).agg(acc_xor_cross=('acc_xor_cross', 'mean'), n_test=('n_test', 'mean'), n_rows=('seed', 'size'))
    CS.to_csv(P.results('fef_cross_sessions.csv'), index=False)
    rows = [dict(test_trials=t, set=st, **ST.one_sample(d.set_index('sid'), 'acc_xor_cross', 0.5, 'movement-defined XOR label vs chance'))
            for (t, st), d in CS.groupby(['test', 'set'], sort=False)]
    CT = pd.DataFrame(rows); CT.to_csv(P.results('fef_cross_tests.csv'), index=False)
    return S, SUB, RT, STEP, PUR, CT, SC


def mouse_tables(T, cells):
    T = T.merge(cells[['sid', 'min_error_cell', 'min_correct_cell']], on='sid')
    T.drop(columns='job_seconds').to_csv(P.results('mouse_error_sessions.csv'), index=False)
    rows = []
    for k in ERR_MIN:
        E = T[(T.min_error_cell >= k) & T.acc_error.notna()]
        for dich, d in E.groupby('dichotomy', sort=False):
            W = d.pivot(index='sid', columns='set', values='acc_error').join(d.drop_duplicates('sid').set_index('sid').animal)
            H = d.pivot(index='sid', columns='set', values='acc_correct_heldout')
            for st in CM.SETS:
                if st in W:
                    r = ST.one_sample(W, st, 0.5, f'{st}: error-trial accuracy vs 0.5')
                    rows.append(dict(min_errors_per_cell=k, dichotomy=dich, **r, heldout_correct=float(H[st].mean()), sessions='; '.join(f'{s}: {v:.3f}' for s, v in W[st].dropna().items()) if len(W) <= 4 else ''))
            for a, b in (('TD', 'matchTD'), ('TD', 'TI'), ('TD', 'random'), ('TI', 'matchTI')):
                if a in W and b in W:
                    rows.append(dict(min_errors_per_cell=k, dichotomy=dich, **ST.paired(W, a, b, f'{a} vs {b}, error-trial accuracy'), heldout_correct=np.nan, sessions=''))
    R = pd.DataFrame(rows); R.to_csv(P.results('mouse_error_tests.csv'), index=False)
    return T, R


if __name__ == '__main__':
    n_jobs = P.N_JOBS if args.n_jobs is None else args.n_jobs
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 400); pd.set_option('display.max_colwidth', 70)
    timing = {}

    # ── FEF ──
    sids = P.SMOKE['fef'] if args.smoke else P.sessions('fef')
    t = time.time(); [CF.extras(s) for s in sids]; timing['fef_read_s'] = round(time.time() - t, 1)
    PHI = pd.DataFrame([CF.trial_table(s) for s in sids]); PHI.to_csv(P.results('fef_phi.csv'), index=False)
    T, Cx, wall = CF.run(sids, n_jobs=n_jobs, overwrite=args.overwrite)
    js = T.groupby('sid').job_seconds.first(); timing['fef'] = dict(wall_s=round(wall, 1), core_s_total=round(float(js.sum()), 1), n_jobs=n_jobs)
    S, SUB, RT, STEP, PUR, CT, SC = fef_tables(T, Cx)
    print(f'FEF: server read {timing["fef_read_s"]} s, decoding wall {wall:.0f} s, {js.sum() / 60:.1f} core-min')
    print('\n── XOR label vs target side ──'); print(PHI.round(3).to_string(index=False))
    print('\n── sessions per variant ──'); print(S.groupby(['variant', 'set']).sid.nunique().unstack(0).to_string())
    print('\n── means ──'); print(S.groupby(['variant', 'set'])[['acc_xor', 'acc_task', 'acc_choice']].mean().round(3).unstack(0).to_string())
    c = ['variant', 'metric', 'test', 'n', 'mean_a', 'mean_b', 'effect', 'ci_lo', 'ci_hi', 'p', 'frac_sessions']
    print('\n── subsets, XOR, by variant ──'); print(SUB[SUB.metric == 'XOR'][c].round(4).to_string(index=False))
    c = ['variant', 'metric', 'removed', 'control', 'n', 'effect', 'ci_lo', 'ci_hi', 'p', 'frac_below']
    print('\n── removal, XOR, by variant ──'); print(RT[RT.metric == 'XOR'][c].round(4).to_string(index=False))
    c = ['set', 'test', 'n', 'mean_a', 'mean_b', 'effect', 'ci_lo', 'ci_hi', 'p', 'frac_sessions', 'per_animal']
    print('\n── forward vs backward step ──'); print(STEP[c].round(4).to_string(index=False) if len(STEP) else 'none')
    print('\n── direction transfer across tasks by step direction ──'); print(SC[['variant', 'test', 'n', 'mean_a', 'effect', 'ci_lo', 'ci_hi', 'p', 'frac_sessions']].round(4).to_string(index=False) if len(SC) else 'none')
    print('\n── pursuit trials: movement vs target side ──'); print(PUR[c].round(4).to_string(index=False) if len(PUR) else 'none')
    print('\n── cross-step XOR ──'); print(CT[['test_trials', 'set', 'n', 'mean_a', 'ci_lo', 'ci_hi', 'p', 'frac_sessions']].round(4).to_string(index=False) if len(CT) else 'none')

    # ── mouse ──
    sids = P.SMOKE['mouse'] if args.smoke else P.sessions('mouse')
    cells = pd.DataFrame([CM.error_cells(s) for s in sids]); cells.to_csv(P.results('mouse_error_cells.csv'), index=False)
    T, wall = CM.run(sids, n_jobs=n_jobs, overwrite=args.overwrite)
    js = T.groupby('sid').job_seconds.first(); timing['mouse_error'] = dict(wall_s=round(wall, 1), core_s_total=round(float(js.sum()), 1), n_jobs=n_jobs)
    T, R = mouse_tables(T, cells)
    print(f'\nmouse error trials: wall {wall:.0f} s, {js.sum() / 60:.1f} core-min; sessions with >= 10 / >= 5 errors per cell: '
          f'{int((cells.min_error_cell >= 10).sum())} / {int((cells.min_error_cell >= 5).sum())}')
    if len(R):
        print(R[['min_errors_per_cell', 'dichotomy', 'test', 'n', 'mean_a', 'mean_b', 'effect', 'ci_lo', 'ci_hi', 'p', 'frac_sessions', 'heldout_correct', 'sessions']].round(4).to_string(index=False))
    f = P.results('timing.json'); old = json.load(open(f)) if os.path.exists(f) else {}
    for k, v in timing.items():
        if k not in old or not isinstance(v, dict) or v['wall_s'] > old[k].get('wall_s', 0):
            old[k] = dict(v, date=time.strftime('%Y-%m-%d %H:%M')) if isinstance(v, dict) else v
    json.dump(old, open(f, 'w'), indent=1)
