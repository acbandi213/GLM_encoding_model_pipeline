"""The decoder-weight choice gate — one rule for every dataset (M2, PPC, FEF, human). Akhil, 2026-10-15.

A cell's weight on the choice decoder of one task is its entry in the paper's coding direction before unit-norming:
z-score the cell within the task (`zctx`), then mean(Z | choice 1) − mean(Z | choice 0). The un-normalised weight does not
depend on how many other cells the population has (FEF tens, M2 up to 2,838 per session).

Null: choice labels shuffled within the task (n_perm times, the same shuffles for every cell of a session), two-sided
p = (1 + #{|w_perm| ≥ |w|}) / (1 + n_perm). A cell is a CHOICE NEURON if p < 1 − 0.95^0.5 ≈ 0.0253 in EITHER task —
the Šidák rule the human eligibility gate already used (Human_MFC/build_nb3.py).

Within one task, z-scoring scales a cell's weight by a constant that is the same for every shuffle, so the test is a
permutation test of the class-mean difference.
"""
from __future__ import annotations

import numpy as np

ALPHA_TASK = 1.0 - 0.95 ** 0.5
CONTEXTS = (1, 2)


def zctx(X, ctx):
    """The paper's per-context z-score (setup_population.py), copied verbatim in behaviour."""
    Z = np.array(X, float, copy=True)
    for c in CONTEXTS:
        m = ctx == c
        mu = Z[m].mean(0)
        sd = Z[m].std(0)
        sd[sd == 0] = 1.0
        Z[m] = (Z[m] - mu) / sd
    return Z


def weights(X, y, ctx):
    """{context: per-cell decoder weight} on z-scored activity."""
    Z = zctx(X, ctx)
    return {c: Z[(ctx == c) & (y == 1)].mean(0) - Z[(ctx == c) & (y == 0)].mean(0) for c in CONTEXTS}


def decoder_weight_gate(X, y, ctx, n_perm=1000, seed=0, alpha=ALPHA_TASK):
    """Per cell: w1, w2 (weights), p1, p2 (two-sided shuffle p), choice (bool). Vectorised: one matrix product per task."""
    X = np.asarray(X, float)
    y = np.asarray(y, int)
    ctx = np.asarray(ctx, int)
    Z = zctx(X, ctx)
    rng = np.random.default_rng(seed)
    out = {}
    for c in CONTEXTS:
        m = np.flatnonzero(ctx == c)
        yc, Zc = y[m], Z[m]
        n1, n0 = int(yc.sum()), int((1 - yc).sum())
        if n1 < 2 or n0 < 2:
            out[f'w{c}'] = np.full(X.shape[1], np.nan)
            out[f'p{c}'] = np.ones(X.shape[1])
            continue
        lab = lambda yy: np.where(yy == 1, 1.0 / n1, -1.0 / n0)
        w = lab(yc) @ Zc
        L = np.stack([lab(rng.permutation(yc)) for _ in range(n_perm)])     # (n_perm, n_trials)
        Wp = L @ Zc                                                          # (n_perm, cells)
        out[f'w{c}'] = w
        out[f'p{c}'] = (1 + (np.abs(Wp) >= np.abs(w)[None]).sum(0)) / (1 + n_perm)
    out['choice'] = (out['p1'] < alpha) | (out['p2'] < alpha)
    return out
