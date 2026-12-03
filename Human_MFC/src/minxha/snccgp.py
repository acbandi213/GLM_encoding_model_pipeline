"""Single-neuron cross-task generalization (snCCGP) for the human recordings.

The estimator is **not reimplemented**. `_decode_matrix` / `_summarise` / `classify_taxonomy` /
`null_pvalues` are imported from the mouse repository's `analysis/sn_ccgp.py`, so the human numbers
come out of the same validated code as the mouse and FEF ones and the three species are directly
comparable. Context is the cognitive task (1 = categorization, 2 = memory) in place of the animal
sensory context.

One substitution is forced by the data. `sn_ccgp.ipw_weights` orthogonalises stimulus against choice
over the four (stimulus x choice) cells within each context. Human categorization accuracy is 0.966,
so choice and "target category present" are collinear there and 13 of 25 sessions have an empty
cell — the weighting is degenerate and silently drops sessions (Gate 0). `choice_balanced_weights`
balances CHOICE ONLY within each task and is used throughout. The consequence is stated plainly
rather than worked around: **within categorization these data cannot separate choice from the
category-match that produced it.** Cross-task transfer is still interpretable, because the stimulus
mapped onto "yes" is entirely different in the two tasks, so a transferring code cannot be a
stimulus code.

Nothing is folded to max(a, 1 - a). A neuron whose choice preference reverses between tasks scores
below chance, and that is the Remapping class, not noise.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

GLM_DIR = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
if GLM_DIR not in sys.path:
    sys.path.insert(0, GLM_DIR)
from analysis.sn_ccgp import (_decode_matrix, _summarise, classify_taxonomy,  # noqa: E402
                              null_pvalues)

from .preprocessing import choice_balanced_weights  # noqa: E402

CAT, MEM = 1, 2
STATS = ('sn_within', 'sn_within_1', 'sn_within_2', 'snCCGP', 'snGap')


def _inputs(session, role_series, role, window):
    """Activity, choice and task for the trials of one session assigned to `role`."""
    t = session['trials']
    m = (role_series == role).to_numpy()
    X = session['X'][window][m]
    y = (t['response'].to_numpy()[m] > 0).astype(int)
    ctx = t['context'].to_numpy()[m].astype(int)
    return X, y, ctx


def session_snccgp(session, role_series, role='S', window='reply_pre', method='fast') -> dict:
    """Per-neuron within-task accuracy and snCCGP from one session's `role` trials."""
    X, y, ctx = _inputs(session, role_series, role, window)
    if len(np.unique(ctx)) < 2 or min((y[ctx == c].std() for c in np.unique(ctx))) == 0:
        return {}
    w = choice_balanced_weights(y, ctx)
    if w is None or not np.isfinite(w).all():
        return {}
    return _summarise(_decode_matrix(X, y, ctx, method=method, w=w))


def session_null(session, role_series, role='S', window='reply_pre', n_perm=200, seed=0) -> dict:
    """Null from permuting CHOICE WITHIN TASK.

    The animal null permutes within (context x stimulus) to preserve stimulus structure. That is a
    near no-op here -- categorization is at ceiling, so choice and stimulus are the same vector on
    ~97% of its trials. Permuting within task therefore tests choice information against chance and
    does NOT control the stimulus confound in categorization. Stated, not hidden.
    """
    X, y, ctx = _inputs(session, role_series, role, window)
    if len(np.unique(ctx)) < 2:
        return {}
    groups = [np.flatnonzero(ctx == c) for c in np.unique(ctx)]
    rng = np.random.default_rng(seed)
    out = {s: np.full((n_perm, X.shape[1]), np.nan) for s in ('sn_within_1', 'sn_within_2', 'snCCGP')}
    for p in range(n_perm):
        yp = y.copy()
        for g in groups:
            yp[g] = rng.permutation(y[g])
        w = choice_balanced_weights(yp, ctx)
        if w is None or not np.isfinite(w).all():
            continue
        r = _summarise(_decode_matrix(X, yp, ctx, method='fast', w=w))
        for s in out:
            out[s][p] = r[s]
    return out


def split_half_reliability(session, role_series, role='S', window='reply_pre',
                           n_repeats=20, seed=0) -> tuple:
    """Per-repeat halves of the `role` trials, stratified by (task x truth x choice).

    Returns (A, B) lists of per-neuron snCCGP arrays -- one pair per repeat. Correlating them is
    left to the caller so that neurons can be POOLED ACROSS SESSIONS before the correlation: with a
    median of 21 neurons per session, a per-session correlation is not estimable.
    """
    t = session['trials']
    m = (role_series == role).to_numpy()
    X = session['X'][window][m]
    y = (t['response'].to_numpy()[m] > 0).astype(int)
    ctx = t['context'].to_numpy()[m].astype(int)
    truth = (t['truth'].to_numpy()[m] > 0).astype(int)
    cid = ctx * 4 + truth * 2 + y
    A, B = [], []
    for rep in range(n_repeats):
        rng = np.random.default_rng(seed + 1000 * rep)
        mask = np.zeros(len(y), bool)
        for u in np.unique(cid):
            g = np.flatnonzero(cid == u)
            mask[rng.permutation(g)[:len(g) // 2]] = True
        vals = {}
        ok = True
        for half, mm in (('A', mask), ('B', ~mask)):
            if len(np.unique(ctx[mm])) < 2:
                ok = False
                break
            w = choice_balanced_weights(y[mm], ctx[mm])
            if w is None or not np.isfinite(w).all():
                ok = False
                break
            vals[half] = _summarise(_decode_matrix(X[mm], y[mm], ctx[mm], method='fast', w=w))['snCCGP']
        if ok:
            A.append(vals['A'])
            B.append(vals['B'])
    return A, B


def spearman_brown(r: float) -> float:
    return 2 * r / (1 + r) if np.isfinite(r) and r > -1 else np.nan


def quantile_classes(snccgp, eligible, lo=0.25, hi=0.75) -> np.ndarray:
    """TD / Int / TI by quantile of snCCGP among ELIGIBLE neurons, cutoffs from the pooled cohort.

    Session-specific quantiles would fix every session's TI percentage at 25% by construction and
    destroy the composition comparison, so the cutoffs are estimated once over the whole selection
    cohort (plan §7.2). Ties are assigned by the quantile boundaries, never split at random.
    """
    out = np.full(len(snccgp), 'Ineligible', dtype=object)
    v = np.asarray(snccgp, float)
    e = np.asarray(eligible, bool) & np.isfinite(v)
    if e.sum() < 8:
        return out
    q_lo, q_hi = np.quantile(v[e], [lo, hi])
    out[e] = 'Int'
    out[e & (v <= q_lo)] = 'TD'
    out[e & (v >= q_hi)] = 'TI'
    return out
