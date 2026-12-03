"""Fractional task variance (Yang et al. 2019, Nat Neurosci, Fig. 4) for the choice, model and data (2026-10-19).

For unit i and task t, the choice task variance TV_t(i) = the variance of the unit's choice-conditioned mean response in that task,
((mean_R - mean_L) / 2)^2, minus its sampling bias (s_R^2 / n_R + s_L^2 / n_L) / 4 so that trial noise does not inflate it, floored at 0.
    FTV(i) = (TV_1 - TV_2) / (TV_1 + TV_2)        -1 = choice-selective in task 2 only, +1 = task 1 only, 0 = equally in both.
FTV is blind to the SIGN of the tuning: a unit that keeps its preference (TI) and a unit that reverses it can both have FTV ~ 0. The
generalization index sees the sign but not where the tuning lives. Together they split the TD tail into
    'reversed'  |FTV| small: tuned in both tasks with opposite preference (the macaque TD profile)
    'one-task'  |FTV| large: tuned in one task only (the mouse TD profile: tuning lost in the other task).
Raw rates (no per-task z-scoring, which would equalise the two tasks by construction). Units: the choice group (data = the GLM choice /
direction class, model = the group) with TV_1 + TV_2 > 0.

    python -m ti_td_network_model.ftv model          # results_measured/tables/ftv.csv (+ ftv_noisefree.csv: 200-trial noise-free sessions)
    python -m ti_td_network_model.ftv data           # data_tails20/ftv_data.csv (sandbox sessions, the Figure 4 window)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ONE_TASK = 0.5            # |FTV| >= 0.5: >= 3x more choice variance in one task than the other


def task_variance(X, y, ctx, c):
    m = ctx == c
    a, b = X[m & (y == 1)], X[m & (y == 0)]
    d = (a.mean(0) - b.mean(0)) / 2
    bias = (a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b)) / 4
    return np.clip(d ** 2 - bias, 0, None)


def dprime2(X, y, ctx, c):
    """Gain-free version: squared choice d' in task c minus its sampling bias (1 / n_R + 1 / n_L), floored at 0, and the signed d'."""
    m = ctx == c
    a, b = X[m & (y == 1)], X[m & (y == 0)]
    sd = np.sqrt(0.5 * (a.var(0, ddof=1) + b.var(0, ddof=1))); sd[sd == 0] = np.nan
    d = (a.mean(0) - b.mean(0)) / sd
    return np.clip(d ** 2 - (1 / len(a) + 1 / len(b)), 0, None), d


def _frac(t1, t2):
    s = t1 + t2
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(s > 0, (t1 - t2) / s, np.nan)


def ftv(X, y, ctx):
    """Returns tv1, tv2, FTV (raw variance, Yang et al.), FTV_d (squared d', gain-free), signed d'1, d'2."""
    X = np.asarray(X, float)
    t1, t2 = task_variance(X, y, ctx, 1), task_variance(X, y, ctx, 2)
    q1, d1 = dprime2(X, y, ctx, 1); q2, d2 = dprime2(X, y, ctx, 2)
    return t1, t2, _frac(t1, t2), _frac(q1, q2), d1, d2


def model(read='results_measured'):
    rows = []
    root = os.path.join(HERE, read)
    for pair in ('mouse_like', 'monkey_like'):
        for cond in sorted(os.listdir(os.path.join(root, pair))):
            for s in range(10):
                o = os.path.join(root, pair, cond, f'seed{s}')
                if not os.path.exists(os.path.join(o, 'index.parquet')):
                    continue
                I = pd.read_parquet(os.path.join(o, 'index.parquet'))
                a = I[I.half == 'all'].set_index('unit').sort_index()
                for tag, src in (('measured', o), ('noisefree', os.path.join(HERE, 'results_v2', pair, cond, f'seed{s}'))):
                    z = np.load(os.path.join(src, 'session.npz'))
                    t1, t2, f, fd, e1, e2 = ftv(z['X'], z['y'], z['ctx'])
                    g = a.group.to_numpy() & np.isfinite(a.snCCGP.to_numpy())
                    rows.append(pd.DataFrame(dict(pair=pair, condition=cond, seed=s, readout=tag, unit=a.index[g], cls=a.cls.to_numpy()[g],
                                                  snCCGP=a.snCCGP.to_numpy()[g], d1=a.d1.to_numpy()[g], d2=a.d2.to_numpy()[g],
                                                  tv1=t1[g], tv2=t2[g], ftv=f[g], ftv_d=fd[g], dp1=e1[g], dp2=e2[g])))
    T = pd.concat(rows, ignore_index=True)
    T.to_csv(os.path.join(root, 'tables', 'ftv.csv'), index=False)
    return T


def data():
    import contextlib
    import io
    sys.path.insert(0, os.path.join(ROOT, 'paper_figures'))
    cwd = os.getcwd(); os.chdir(os.path.join(ROOT, 'paper_figures'))
    try:
        from analysis.sandbox import sandbox as sb
        with contextlib.redirect_stdout(io.StringIO()):
            sb.init('/tmp/')
    finally:
        os.chdir(cwd)
    L = pd.read_csv(os.path.join(HERE, 'data_tails20', 'labels_all.csv'))
    rows = []
    for name, d in sb.SESS_OF.items():
        for sid, e in d.items():
            t1, t2, f, fd, e1, e2 = ftv(e['X'], e['y'], e['ctx'])
            l = L[(L.dataset == name) & (L.sid == sid)]
            c = l.col.to_numpy().astype(int)
            rows.append(pd.DataFrame(dict(dataset=name, sid=sid, col=c, cls=l.cls.to_numpy(), snCCGP=l.snCCGP.to_numpy(),
                                          sn_within=l.sn_within.to_numpy(), tv1=t1[c], tv2=t2[c], ftv=f[c], ftv_d=fd[c], dp1=e1[c], dp2=e2[c])))
    T = pd.concat(rows, ignore_index=True)
    T.to_csv(os.path.join(HERE, 'data_tails20', 'ftv_data.csv'), index=False)
    return T


def summary(T, by):
    T = T[np.isfinite(T.ftv)]
    return T.groupby(by).apply(lambda d: pd.Series(dict(
        n=len(d), one_task=(d.ftv.abs() >= ONE_TASK).mean(), one_task_d=(d.ftv_d.abs() >= ONE_TASK).mean(),
        # among units tuned in BOTH tasks by the gain-free measure: how many have opposite preferences
        both=(d.ftv_d.abs() < ONE_TASK).mean(), both_reversed=((d.ftv_d.abs() < ONE_TASK) & (d.dp1 * d.dp2 < 0)).mean(),
        mean_ftv_d=d.ftv_d.mean()))).round(3)


if __name__ == '__main__':
    pd.set_option('display.width', 200)
    if sys.argv[1] == 'model':
        T = model(); print(summary(T[T.condition == 'unconstrained'], ['pair', 'readout', 'cls']).to_string())
    else:
        T = data(); print(summary(T, ['dataset', 'cls']).to_string())
