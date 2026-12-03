"""Matched-noise check of the faithful mouse pair (2026-10-27).

The measured read-out calibrates measurement noise per pair (k x each unit's within-condition SD) so that within-task accuracy matches
PPC (0.600). On the g = 1 29-task networks that needed k = 11.25 for T-maze Vis / Aud but only k = 0.19 for Go Mod1 / Mod2, and the
T-maze TD-only readout came out near chance (0.48) while it is fully reversed without noise (0.01). This runs both pairs through the
same paper_link read-out on a common grid of k, which includes each pair's own calibrated value, so the two can be compared at the
same noise.

Also reported per k: the absolute noise (median over active units of k x within-condition SD, in rate units), because the same k
means different absolute noise in the two pairs.

    python -m multitask_ti_td.noise_swap [run]   -> results/paper_link/noise_swap/<run>.csv
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from . import q1 as Q
from . import paper_link as L

RUN = 'tm_relu_partial_g100'
PAIRS = ('mouse_like', 'mouse_tmaze')
K_GRID = [0.0, 0.1875, 0.5, 1.0, 2.0, 4.0, 11.25]


def within_sd(X, y, ctx):
    R = X.copy()
    for c in np.unique(ctx):
        for v in (0, 1):
            m = (ctx == c) & (y == v)
            if m.any():
                R[m] -= X[m].mean(0)
    return R.std(0)


def run_one(run, pair, k, F, n_jobs=8):
    from joblib import Parallel, delayed
    from ti_td_network_model import analysis as A
    seeds = list(F['seeds']); a, b = L.PAIRS[pair]['tasks']
    keep = Q.ok_seeds(run, a, b, seeds)
    sess = {seeds[i]: L.make_session(F, run, pair, i, k) for i in keep}
    # absolute noise: k x within-condition SD of the noise-free subsampled activity, median over active units
    w = Q.primary_window(a, b); abs_sd = []
    for i in keep:
        X, y, ctx = Q._subsample(F, a, b, w, i, L.PAIRS[pair]['n_cell'], 7)
        act = (X[ctx == 1].mean(0) > 1e-4) | (X[ctx == 2].mean(0) > 1e-4)
        abs_sd.append(np.median(k * within_sd(X, y, ctx)[act]))
    Is = Parallel(n_jobs=n_jobs)(delayed(L.index_job)(sess[s], s) for s in sess)
    cuts = A.pooled_cuts(Is, prop_ti=L.PROP, prop_td=L.PROP)
    Is = [A.apply_cuts(I, cuts) for I in Is]
    res = Parallel(n_jobs=n_jobs)(delayed(L.decode_and_more)(sess[I.seed.iloc[0]], I, int(I.seed.iloc[0]), L.PAIRS[pair]['sub']) for I in Is)
    D = pd.concat([r[0] for r in res]); Fv = pd.concat([r[1] for r in res])
    return D, Fv, float(np.median(abs_sd)), len(keep)


def summarize(D, Fv):
    # same definitions as results/paper_link/tmaze_partial_summary.csv
    D = D[D['mode'] == 'interleaved']
    m = D.groupby(['seed', 'set']).across_cd.mean().unstack()
    td = Fv[Fv.cls_all == 'TD']
    return dict(within=D[D.set == 'full'].within_cd.mean(), across=m['full'].mean(),
                TD=m['TD'].mean(), rand=m['random'].mean(), TI=m['TI'].mean(),
                rem_TI=(m['-TI'] - m['-rTI']).mean(), rem_TD=(m['-TD'] - m['-rTD']).mean(),
                TD_onetask=(td.ftv_d.abs() >= 0.5).mean(), TD_reversed=((td.ftv_d.abs() < 0.5) & (td.d1 * td.d2 < 0)).mean())


if __name__ == '__main__':
    run = sys.argv[1] if len(sys.argv) > 1 else RUN
    F = Q.load_features(run); rows = []
    for pair in PAIRS:
        for k in K_GRID:
            D, Fv, abs_sd, n = run_one(run, pair, k, F)
            r = dict(run=run, pair=pair, k=k, abs_noise=abs_sd, n_net=n, **summarize(D, Fv)); rows.append(r)
            print(' '.join(f'{c}={v:.3f}' if isinstance(v, float) else f'{c}={v}' for c, v in r.items()), flush=True)
    od = os.path.join(L.OUT, 'noise_swap'); os.makedirs(od, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(od, f'{run}.csv'), index=False)
