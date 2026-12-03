"""Q4 — per-neuron model terms along the snCCGP continuum (no TI / TD labels involved).

For every choice / direction neuron and every (split, direction): snCCGP comes from the LABEL half (the paper's
estimator, as stored by lib/labels.py); the model is fitted on the DECODE half, so the two are computed on disjoint trials.

    r = b0 + b1 * choice + b2 * task + b3 * choice * task          choice, task coded -1 / +1, r z-scored over the decode half

OLS. The design is unbalanced, so the terms are tested as TYPE-III effects: each b_k is the contrast of the four
unweighted cell means (b1 = (-m0 + m1 - m2 + m3) / 4, ...), SS_k = b_k^2 / sum_c(a_c^2 / n_c). Because the three
contrasts share the same |a_c| = 1/4, the type-III shares reduce to   share_k = b_k^2 / (b1^2 + b2^2 + b3^2).

Squared estimates are inflated by trial noise (E[b_k^2] = beta_k^2 + s^2 * sum_c(1 / n_c) / 16), most for weakly
tuned neurons, so two noise-corrected quantities are stored as well:
    v_k  = b_k^2 - s^2 * sum_c(1 / n_c) / 16      unbiased estimate of beta_k^2 (s^2 = pooled within-cell variance); may be < 0
    r2   = model R^2 (fraction of decode-half variance explained by the three terms)
Bin-level corrected shares are ratios of sums of v_k over the neurons of a bin (lib/q4 stats).

sign flip: the simple effect of choice is (b1 - b3) in task 1 and (b1 + b3) in task 2; flip = opposite signs.

FEF responses are spike counts, so a Poisson model with the same four terms (log link) is fitted too: the saturated
model reproduces the cell means, and each term's contribution is the deviance lost when it alone is dropped
(type-III analogue), from a small batched Newton fit on the four cells' sufficient statistics.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from analysis.nulls_labelfree import reuse
from analysis.reuse_separation.lib import data, decoders as D, labels as LB, paths as P

A = np.array([[-1, 1, -1, 1], [-1, -1, 1, 1], [1, -1, -1, 1]], float) / 4.0      # rows: choice, task, choice x task
TERMS = ('choice', 'task', 'inter')


def ols_terms(Z, cond):
    """Z (trials, n) z-scored responses, cond in 0..3. Returns dict of (n,) arrays."""
    nc = np.bincount(cond, minlength=4).astype(float)
    m = np.stack([Z[cond == c].mean(0) for c in range(4)])                       # (4, n)
    b = A @ m                                                                    # (3, n)
    sse = sum(((Z[cond == c] - m[c]) ** 2).sum(0) for c in range(4))
    s2 = sse / (len(cond) - 4)
    bias = s2 * (1.0 / nc).sum() / 16.0
    sst = ((Z - Z.mean(0)) ** 2).sum(0)
    tot = (b ** 2).sum(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        share = np.where(tot > 0, b ** 2 / tot, np.nan)
        r2 = np.where(sst > 0, 1 - sse / sst, np.nan)
    out = dict(r2=r2, flip=(np.sign(b[0] - b[2]) * np.sign(b[0] + b[2]) < 0).astype(float),
               simple_t1=b[0] - b[2], simple_t2=b[0] + b[2])
    for i, k in enumerate(TERMS):
        out[f'b_{k}'], out[f'share_{k}'], out[f'v_{k}'] = b[i], share[i], b[i] ** 2 - bias
    return out


def _poisson_fit(S, n, X, n_iter=40):
    """Poisson GLM on cell-aggregated data. S (4, N) spike sums, n (4,) trial counts, X (4, p). Returns cell-level deviance (N,)."""
    N = S.shape[1]
    rate = S / n[:, None]
    beta = np.zeros((X.shape[1], N)); beta[0] = np.log(np.maximum(rate.mean(0), 1e-6))     # column 0 is the intercept
    for _ in range(n_iter):
        mu = np.exp(np.clip(X @ beta, -30, 30)) * n[:, None]                               # (4, N) expected sums
        g = X.T @ (S - mu)                                                                 # (p, N)
        H = np.einsum('cp,cn,cq->npq', X, mu, X) + 1e-8 * np.eye(X.shape[1])               # (N, p, p)
        step = np.linalg.solve(H, g.T[..., None])[..., 0].T
        beta += np.clip(step, -2, 2)
    mu = np.exp(np.clip(X @ beta, -30, 30)) * n[:, None]
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(S > 0, S * np.log(S / mu), 0.0)
    return 2 * (t - (S - mu)).sum(0)


def poisson_terms(C, cond):
    """C (trials, n) spike counts. Deviance attributable to each term (drop-one, type-III analogue) and its share."""
    nc = np.bincount(cond, minlength=4).astype(float)
    S = np.stack([C[cond == c].sum(0) for c in range(4)]).astype(float)
    Xf = np.column_stack([np.ones(4), 4 * A.T])                                            # intercept, choice, task, interaction (+-1)
    dev = {k: _poisson_fit(S, nc, np.delete(Xf, i + 1, axis=1)) for i, k in enumerate(TERMS)}
    tot = sum(dev.values())
    null = _poisson_fit(S, nc, Xf[:, :1])
    out = {}
    with np.errstate(divide='ignore', invalid='ignore'):
        for k in TERMS:
            out[f'pdev_{k}'] = dev[k]; out[f'pshare_{k}'] = np.where(tot > 0, dev[k] / tot, np.nan)
    out['pdev_null'] = null
    return out


def session_job(tag, sid, splits=None, overwrite=False):
    f = P.scratch('terms', tag, f'{sid}.parquet')
    if os.path.exists(f) and not overwrite:
        return pd.read_parquet(f)
    t0 = time.time()
    ns = reuse.function_namespace()
    e = data.load(tag, sid); g = e['group']
    parts = []
    for mode, seed in (P.SPLITS if splits is None else splits):
        Ah, Bh = ns['make_halves'](e['y'], e['ctx'], seed=seed, mode=mode)
        lab = LB.session_labels(tag, sid, mode, seed, len(g))
        for lh, dh in (('A', 'B'), ('B', 'A')):
            m = Ah if dh == 'A' else Bh
            cond = D.conditions(e['y'][m], e['ctx'][m])
            if np.bincount(cond, minlength=4).min() < P.MIN_PER:
                continue
            Xd = e['X'][m][:, g].astype(float)
            q = ols_terms(D.zpool(Xd), cond)
            if tag == 'fef':
                q.update(poisson_terms(Xd, cond))
            L = lab[lh]
            parts.append(pd.DataFrame(dict(tag=tag, sid=sid, animal=e['animal'], mode=mode, seed=seed, dir=f'{lh}>{dh}',
                                           col=np.arange(len(g)), snCCGP=L['snCCGP'], sn_within=L['sn_within'], cls=L['cls'],
                                           strength=L['strength'], **q)))
    T = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    T['job_seconds'] = time.time() - t0
    T.to_parquet(f)
    return T


def run(tags=('mouse', 'fef'), sids=None, n_jobs=P.N_JOBS, **kw):
    from joblib import Parallel, delayed
    jobs = [(t, s) for t in tags for s in (data.sessions(t) if sids is None else sids[t])]
    t0 = time.time()
    out = Parallel(n_jobs=min(n_jobs, len(jobs)), backend='loky')(delayed(session_job)(t, s, **kw) for t, s in jobs)
    out = [o for o in out if len(o)]
    return (pd.concat(out, ignore_index=True) if out else pd.DataFrame()), time.time() - t0
