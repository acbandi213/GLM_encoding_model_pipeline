"""The pipeline readout, batched over time bins.

The readout of Figures 4 and 7 is `cd_decode` (analysis/paper/setup_population.py): weights = difference of the two
class means on the training trials, unit norm; threshold = midpoint of the two class-mean projections; a trial is
called "right" when its projection exceeds the threshold; plain accuracy; no regularisation and no free parameter.
It is closed form, so the time-resolved maps use the SAME readout, solved for all train bins at once and scored on
every test bin with one matrix product (never retrained per test bin):

    fit(X, y)                     X (trials, n, B) -> W (B, n), thr (B,), ok (B,)
    score_ct(W, thr, X, y)        accuracy (B_train, B_test) of every train-bin readout on every test bin
    within_ct(X, y, seed)         5-fold cross-validated (B, B) map inside one task (StratifiedKFold(5, shuffle,
                                  random_state=seed), fold accuracies averaged: cd_decode's rule)
    across_ct(Xa, ya, Xb, yb)     train on all trials of task a at t, test on all trials of task b at t'
    single(X, y, ctx, seed)       within / across / cosine on one window: must equal cd_decode (run_validate.py checks)

Baseline handling (the caller chooses, on the decode-half trials given, label-free):
    ztask   z-score every neuron within each task, per bin  = the pipeline's convention (`zctx`). The test task's data
            are centred on their own task mean, so the task baseline never reaches the readout (this is also Tafazoli's
            per-task mean subtraction at each time bin, plus a variance scaling).
    zpool   z-score every neuron over both tasks, per bin: the readout is applied truly unchanged, intercept fixed.

Also here: the L2-logistic readout used for the AM3 weight analysis (the pipeline readout has no multivariate weights:
its weight on a neuron is that neuron's own mean difference) and Haufe activation patterns.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold

N_FOLDS = 5


# ═══ normalisation ═══════════════════════════════════════════════════════════════════════════════════════════════════
def _z(X):
    mu = X.mean(0, keepdims=True); sd = X.std(0, keepdims=True); sd = np.where(sd == 0, 1.0, sd)
    return (X - mu) / sd


def ztask(X, ctx):
    """z-score within each task over the trials given, per neuron (and per bin when X is 3-D). Equals zctx on 2-D input."""
    Z = np.array(X, np.float64, copy=True)
    for c in (1, 2):
        m = ctx == c
        if m.any():
            Z[m] = _z(Z[m])
    return Z


def zpool(X):
    return _z(np.asarray(X, np.float64))


# ═══ coding-direction readout ════════════════════════════════════════════════════════════════════════════════════════
def fit(X, y):
    """X (trials, n) or (trials, n, B); y in {0, 1}. Returns W (B, n) unit norm, thr (B,), ok (B,) (norm > 0)."""
    X = np.asarray(X, np.float64)
    if X.ndim == 2:
        X = X[:, :, None]
    mu1, mu0 = X[y == 1].mean(0), X[y == 0].mean(0)                    # (n, B)
    w = (mu1 - mu0).T                                                   # (B, n)
    nrm = np.linalg.norm(w, axis=1, keepdims=True)
    ok = nrm[:, 0] > 0
    W = np.divide(w, nrm, out=np.zeros_like(w), where=nrm > 0)
    thr = 0.5 * ((W * mu1.T).sum(1) + (W * mu0.T).sum(1))
    return W, thr, ok


def project(W, thr, X):
    """Signed distance to each train-bin hyperplane: (trials, B_train, B_test)."""
    X = np.asarray(X, np.float64)
    if X.ndim == 2:
        X = X[:, :, None]
    return np.einsum('tn,rnb->rtb', W, X) - thr[None, :, None]


def score_ct(W, thr, ok, X, y):
    """Accuracy (B_train, B_test) of the readouts (W, thr) on trials X (trials, n, B_test) with labels y. NaN where a
    readout has no direction (zero norm)."""
    pred = project(W, thr, X) > 0
    acc = (pred == (np.asarray(y)[:, None, None] == 1)).mean(0)
    acc[~ok] = np.nan
    return acc


def diag_score(W, thr, ok, X, y):
    """Accuracy of each train-bin readout on its own bin: (B,). X must have the same bins as the readouts."""
    X = np.asarray(X, np.float64)
    pred = (np.einsum('bn,rnb->rb', W, X) - thr[None, :]) > 0
    acc = (pred == (np.asarray(y)[:, None] == 1)).mean(0)
    acc[~ok] = np.nan
    return acc


def within_ct(X, y, seed=42, diag_only=False):
    """5-fold cross-validated accuracy inside one task: (B, B), or (B,) with diag_only. Fold rule of cd_decode."""
    X = np.asarray(X, np.float64)
    if X.ndim == 2:
        X = X[:, :, None]
    accs = []
    for tr, te in StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed).split(X[:, :, 0], y):
        W, thr, ok = fit(X[tr], y[tr])
        accs.append(diag_score(W, thr, ok, X[te], y[te]) if diag_only else score_ct(W, thr, ok, X[te], y[te]))
    with np.errstate(invalid='ignore'):
        return np.nanmean(accs, axis=0)


def across_ct(Xa, ya, Xb, yb, diag_only=False):
    """Train on all trials of task a at every bin, test on all trials of task b at every bin: (B_a, B_b)."""
    W, thr, ok = fit(Xa, ya)
    if diag_only:
        return diag_score(W, thr, ok, Xb, yb)
    Xb = np.asarray(Xb, np.float64)
    return score_ct(W, thr, ok, Xb if Xb.ndim == 3 else Xb[:, :, None], yb)


def can_decode(y, ctx, min_per):
    """cd_decode's floor: each task has both sides with at least min_per trials."""
    return all(len(np.unique(y[ctx == c])) == 2 and np.bincount(y[ctx == c], minlength=2).min() >= min_per for c in (1, 2))


def single(X, y, ctx, seed=42, min_per=8):
    """cd_decode on one window, through the batched functions: dict(within_cd, across_cd, cos_cd) or None."""
    X = np.asarray(X, np.float64); y = np.asarray(y, int); ctx = np.asarray(ctx, int)
    if not can_decode(y, ctx, min_per):
        return None
    m1, m2 = ctx == 1, ctx == 2
    f1, f2 = fit(X[m1], y[m1]), fit(X[m2], y[m2])
    if not (f1[2][0] and f2[2][0]):
        return None
    within = [within_ct(X[m], y[m], seed=seed)[0, 0] for m in (m1, m2)]
    if not np.all(np.isfinite(within)):
        return None
    a12 = score_ct(*f1, X[m2][:, :, None], y[m2])[0, 0]; a21 = score_ct(*f2, X[m1][:, :, None], y[m1])[0, 0]
    return dict(within_cd=float(np.mean(within)), across_cd=float(0.5 * (a12 + a21)), cos_cd=float(f1[0][0] @ f2[0][0]))


# ═══ L2-logistic readout and activation patterns (AM3) ═══════════════════════════════════════════════════════════════
def logit_fit(X, y, lam, max_iter=2000):
    """L2-regularised logistic regression, minimising mean log-loss + (lam / 2) * |w|^2 (the parameterisation of the
    source papers: Osako lam = 1/20, Tafazoli 1/60). sklearn's C = 1 / (lam * n_trials). Returns (w (n,), intercept)."""
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(penalty='l2', C=1.0 / (lam * len(y)), solver='lbfgs', max_iter=max_iter)
    m.fit(X, y)
    return m.coef_[0].copy(), float(m.intercept_[0])


def haufe(X, w):
    """Activation pattern of a linear readout (Haufe et al. 2014): a = cov(X) w / var(X w)."""
    Xc = X - X.mean(0)
    s = Xc @ w
    v = float(s @ s)
    return (Xc.T @ s) / v if v > 0 else np.full(X.shape[1], np.nan)
