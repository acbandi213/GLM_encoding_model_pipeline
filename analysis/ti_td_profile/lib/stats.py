"""Statistics of the TI / TD profile analysis. Session is the unit; species are never pooled.

Paired / one-sample session tests, the Wilcoxon signed-rank and the hierarchical bootstrap (animals, then sessions; with
two animals — the macaque — sessions are resampled within each animal) are the ones of analysis/reuse_separation/lib/stats.py.
Added here:

  spearman_summary   Spearman correlation computed within each session and summarised across sessions; the pooled
                     correlation of the session-demeaned values is reported next to it
  binned             means of y in quantile bins of x with a hierarchical-bootstrap CI (sessions are the resampled unit)
  knee               continuous two-segment regression with the knot at the TD cut, session fixed effects
  class_means        session means of a quantity for TI, intermediate and TD neurons
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from analysis.reuse_separation.lib.stats import hier_boot_ci, one_sample, paired, wsr, _animal_str   # noqa: F401

MIN_NEURONS = 10          # neurons per session for a within-session correlation
MIN_CLASS = 3             # neurons per class and session for a session mean


def _hier_indices(animals, rng):
    """One hierarchical resample of session positions (animals, then sessions within each drawn animal)."""
    a = np.asarray(animals); ids = np.unique(a)
    groups = [np.flatnonzero(a == i) for i in ids]
    pick = rng.integers(0, len(ids), len(ids)) if len(ids) >= 3 else np.arange(len(ids))
    return np.concatenate([groups[i][rng.integers(0, len(groups[i]), len(groups[i]))] for i in pick])


def spearman_sessions(df, x, y, min_n=MIN_NEURONS, partial=None):
    """One row per session: Spearman rho of x and y over that session's neurons (optionally partialling out `partial`)."""
    rows = []
    for sid, d in df.groupby('sid', sort=False):
        d = d[[x, y, 'animal'] + ([partial] if partial else [])].dropna()
        if len(d) < min_n or d[x].nunique() < 3 or d[y].nunique() < 3:
            continue
        r = dict(sid=sid, animal=d.animal.iloc[0], n=len(d), rho=float(spearmanr(d[x], d[y]).correlation))
        if partial:
            rx, ry, rz = rankdata(d[x]), rankdata(d[y]), rankdata(d[partial])
            res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
            r['rho_partial'] = float(np.corrcoef(res(rx), res(ry))[0, 1])
        rows.append(r)
    return pd.DataFrame(rows)


def spearman_summary(df, x, y, label=None, min_n=MIN_NEURONS, partial=None):
    """(summary row, per-session table). rho_mean = mean of the within-session correlations, CI = hierarchical bootstrap,
    p = Wilcoxon of the session correlations against 0; rho_pooled = Spearman of the session-demeaned values, all neurons."""
    R = spearman_sessions(df, x, y, min_n, partial)
    d = df[[x, y, 'sid']].dropna()
    xd = d[x] - d.groupby('sid')[x].transform('mean'); yd = d[y] - d.groupby('sid')[y].transform('mean')
    lo, hi = hier_boot_ci(R.rho, R.animal)
    out = dict(test=label or f'{y} vs {x}', n_sessions=len(R), n_neurons=int(R.n.sum()), rho_mean=R.rho.mean(), ci_lo=lo, ci_hi=hi,
               p=wsr(R.rho), frac_sessions_pos=float((R.rho > 0).mean()), rho_pooled_demeaned=float(spearmanr(xd, yd).correlation),
               n_animals=R.animal.nunique(), per_animal=_animal_str(R.rho, R.animal))
    if partial:
        plo, phi = hier_boot_ci(R.rho_partial, R.animal)
        out.update(rho_partial=R.rho_partial.mean(), partial_ci_lo=plo, partial_ci_hi=phi, p_partial=wsr(R.rho_partial))
    return out, R


def binned(df, x, y, n_bins=20, n_boot=1000, seed=0):
    """Mean of y in n_bins quantile bins of x; 95% CI from a hierarchical bootstrap of sessions (bin edges fixed)."""
    d = df[[x, y, 'sid', 'animal']].dropna()
    edges = np.unique(np.quantile(d[x], np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.searchsorted(edges, d[x].to_numpy(), side='right') - 1, 0, len(edges) - 2)
    sid, s_ix = np.unique(d.sid.to_numpy(), return_inverse=True)
    nb = len(edges) - 1
    S = np.zeros((len(sid), nb)); N = np.zeros((len(sid), nb)); SX = np.zeros((len(sid), nb))
    np.add.at(S, (s_ix, b), d[y].to_numpy()); np.add.at(N, (s_ix, b), 1.0); np.add.at(SX, (s_ix, b), d[x].to_numpy())
    animal = d.drop_duplicates('sid').set_index('sid').animal.reindex(sid).to_numpy()
    rng = np.random.default_rng(seed); B = np.empty((n_boot, nb))
    for i in range(n_boot):
        k = _hier_indices(animal, rng)
        with np.errstate(invalid='ignore', divide='ignore'):
            B[i] = S[k].sum(0) / N[k].sum(0)
    lo, hi = np.nanpercentile(B, [2.5, 97.5], axis=0)
    return pd.DataFrame(dict(x=SX.sum(0) / N.sum(0), mean=S.sum(0) / N.sum(0), lo=lo, hi=hi, n=N.sum(0).astype(int),
                             x_lo=edges[:-1], x_hi=edges[1:]))


def knee(df, x, y, knot, n_boot=2000, seed=0):
    """y = a_session + b_below * min(x, knot) + b_above * max(x - knot, 0). Returns the two slopes and their difference with
    hierarchical-bootstrap CIs (sessions resampled). A knee at the knot shows as b_below != b_above; a smooth relation as
    equal slopes."""
    d = df[[x, y, 'sid', 'animal']].dropna()
    lo_ = np.minimum(d[x], knot); hi_ = np.maximum(d[x] - knot, 0.0)
    M = pd.DataFrame(dict(lo=lo_, hi=hi_, y=d[y], sid=d.sid))
    for c in ('lo', 'hi', 'y'):
        M[c] = M[c] - M.groupby('sid')[c].transform('mean')
    sid, s_ix = np.unique(M.sid.to_numpy(), return_inverse=True)
    X = M[['lo', 'hi']].to_numpy(); yv = M.y.to_numpy()
    XtX = np.zeros((len(sid), 2, 2)); Xty = np.zeros((len(sid), 2))
    np.add.at(XtX, s_ix, X[:, :, None] * X[:, None, :]); np.add.at(Xty, s_ix, X * yv[:, None])
    solve = lambda k: np.linalg.lstsq(XtX[k].sum(0), Xty[k].sum(0), rcond=None)[0]
    b = solve(np.arange(len(sid)))
    animal = d.drop_duplicates('sid').set_index('sid').animal.reindex(sid).to_numpy()
    rng = np.random.default_rng(seed)
    B = np.array([solve(_hier_indices(animal, rng)) for _ in range(n_boot)])
    ci = lambda v: tuple(np.percentile(v, [2.5, 97.5]))
    return dict(knot=knot, n_below=int((d[x] <= knot).sum()), n_above=int((d[x] > knot).sum()),
                slope_below=b[0], below_lo=ci(B[:, 0])[0], below_hi=ci(B[:, 0])[1],
                slope_above=b[1], above_lo=ci(B[:, 1])[0], above_hi=ci(B[:, 1])[1],
                slope_diff=b[0] - b[1], diff_lo=ci(B[:, 0] - B[:, 1])[0], diff_hi=ci(B[:, 0] - B[:, 1])[1])


def class_means(df, col, cls='ti_td', min_n=MIN_CLASS):
    """Per-session mean of `col` for TI, Int and TD neurons (NaN where a session has fewer than min_n neurons of a class)."""
    g = df.groupby(['sid', cls])[col].agg(['mean', 'size']).reset_index()
    g.loc[g['size'] < min_n, 'mean'] = np.nan
    W = g.pivot(index='sid', columns=cls, values='mean').reindex(columns=['TI', 'Int', 'TD'])
    return W.join(df.drop_duplicates('sid').set_index('sid').animal)


def fmt_p(p):
    return 'n/a' if not np.isfinite(p) else (f'{p:.1e}' if p < 1e-3 else f'{p:.3f}')
