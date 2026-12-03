"""Gate 0 audit engine — population decoding under controlled trial sets.

Reuses the Fig-3f estimator exactly (StandardScaler + LinearSVC(C=1.0,
class_weight='balanced', max_iter=5000), StratifiedKFold(5, shuffle, rs=42)).

Everything reads the epoch cache: per-session (trials x neurons) epoch-averaged
dF/F (previous-trial normalized), plus a trial table with +/-1 coded
context / ch / oc / stim / pc, plus a neuron table with FDE, CPI, class.

Trial-set variants let us ask what the published panels' trial selection does:
  correct   -> outcome == +1   (Fig 3f). Here stim == ch identically (phi = 1).
  all       -> every trial     (Fig 2g). phi(ch, stim) ~ 0.44.
  balanced  -> equal counts in all four (stim x ch) cells, subsampled, repeated.
  ipw       -> all trials, sample weights 1/n_cell over the four cells.
"""
import numpy as np, pandas as pd
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold

CTX = (1, 2)


def clf(C=1.0):
    return Pipeline([('sc', StandardScaler()),
                     ('svm', LinearSVC(C=C, class_weight='balanced',
                                       max_iter=5000, dual=True))])


# ── trial selection ──────────────────────────────────────────────────────────

def cell_id(t):
    """0..3 index of the (stim, ch) cell, both in {-1,+1}."""
    return ((t['stim'].to_numpy() > 0).astype(int) * 2
            + (t['ch'].to_numpy() > 0).astype(int))


def select_trials(t, variant, rng=None, K=None):
    """Return (row_positions, sample_weight or None) within one context's trials."""
    n = len(t)
    if variant == 'all':
        return np.arange(n), None
    if variant == 'correct':
        return np.flatnonzero(t['oc'].to_numpy() > 0), None
    if variant == 'error':
        return np.flatnonzero(t['oc'].to_numpy() < 0), None
    cid = cell_id(t)
    counts = np.array([(cid == c).sum() for c in range(4)])
    if variant == 'balanced':
        k = counts.min() if K is None else min(K, counts.min())
        if k < 1:
            return None, None
        idx = np.concatenate([rng.choice(np.flatnonzero(cid == c), size=k, replace=False)
                              for c in range(4)])
        return idx, None
    if variant == 'ipw':
        if counts.min() < 1:
            return None, None
        w = np.array([1.0 / counts[c] for c in cid])
        return np.arange(n), w * (n / w.sum())
    raise ValueError(variant)


# ── decoding ─────────────────────────────────────────────────────────────────

def _fit(X, y, w=None):
    c = clf()
    if w is None:
        return c.fit(X, y)
    return c.fit(X, y, svm__sample_weight=w)


def _score(c, X, y, w=None):
    return c.score(X, y) if w is None else c.score(X, y, sample_weight=w)


def _within_cv(X, y, w=None, n_splits=5, seed=42):
    if len(np.unique(y)) < 2:
        return np.nan
    k = min(n_splits, int(np.bincount(y).min()))
    if k < 2:
        return np.nan
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    a = []
    for tr, te in cv.split(X, y):
        if len(np.unique(y[tr])) < 2:
            continue
        c = _fit(X[tr], y[tr], None if w is None else w[tr])
        a.append(_score(c, X[te], y[te], None if w is None else w[te]))
    return float(np.mean(a)) if a else np.nan


def decode_session(ep, trials, nidx, label='ch', variant='correct',
                   rng=None, K=None, min_trials=8):
    """within/across accuracy for one session, one neuron population.

    Returns dict with within, across, and the 2x2 matrix. `across` is signed:
    a sign-reversed generalization gives < 0.5 (no max()-folding).
    """
    Xc, yc, wc = {}, {}, {}
    for c in CTX:
        m = trials['context'].to_numpy() == c
        t = trials[m]
        sel, w = select_trials(t, variant, rng, K)
        if sel is None or len(sel) < min_trials:
            return None
        rows = np.flatnonzero(m)[sel]
        y = (trials[label].to_numpy()[rows] > 0).astype(int)
        if len(np.unique(y)) < 2 or np.bincount(y).min() < 2:
            return None
        Xc[c], yc[c] = ep[np.ix_(rows, nidx)], y
        wc[c] = None if w is None else w[sel]

    M = {}
    for a in CTX:
        for b in CTX:
            if a == b:
                M[f'{a}_{b}'] = _within_cv(Xc[a], yc[a], wc[a])
            else:
                c = _fit(Xc[a], yc[a], wc[a])
                M[f'{a}_{b}'] = _score(c, Xc[b], yc[b], wc[b])
    return {'within': float(np.nanmean([M[f'{c}_{c}'] for c in CTX])),
            'across': float(np.nanmean([M['1_2'], M['2_1']])),
            'mat': M,
            'n_trials': int(sum(len(v) for v in yc.values())),
            'n_neurons': len(nidx)}


def transfer_session(ep, trials, nidx, train='correct', test='error', label='ch'):
    """Train within a context on `train` trials, test on `test` trials of the SAME
    context. Scored against `label`. Balanced accuracy so unequal L/R cannot bias it.

    On correct trials stim == ch. If the decoder reads CHOICE, accuracy on error
    trials stays > 0.5. If it reads STIMULUS, it falls < 0.5.
    """
    out = {}
    for c in CTX:
        m = trials['context'].to_numpy() == c
        t = trials[m]
        itr, _ = select_trials(t, train)
        ite, _ = select_trials(t, test)
        if itr is None or ite is None or len(itr) < 8 or len(ite) < 6:
            continue
        rtr, rte = np.flatnonzero(m)[itr], np.flatnonzero(m)[ite]
        ytr = (trials[label].to_numpy()[rtr] > 0).astype(int)
        yte = (trials[label].to_numpy()[rte] > 0).astype(int)
        if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
            continue
        if np.bincount(yte).min() < 3:
            continue
        p = _fit(ep[np.ix_(rtr, nidx)], ytr).predict(ep[np.ix_(rte, nidx)])
        out[c] = float(np.mean([(p[yte == k] == k).mean() for k in (0, 1)]))
    return float(np.mean(list(out.values()))) if out else np.nan


# ── neuron populations ───────────────────────────────────────────────────────

def populations(neu, ci_thr=0.1, cd_thr=0.8, resp_thr=0.1):
    r = neu['test_frac_dev'].to_numpy() > resp_thr
    a = np.abs(neu['vis_aud_ci'].to_numpy())
    return {'CI': np.flatnonzero(r & (a < ci_thr)),
            'CD': np.flatnonzero(r & (a > cd_thr)),
            'resp': np.flatnonzero(r),
            'all': np.arange(len(neu))}
