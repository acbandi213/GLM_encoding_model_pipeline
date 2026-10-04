"""The pipeline's coding-direction rule (analysis/reuse_separation/lib/decoders.py: cd_rule, _acc) on balanced condition
tensors with any number of condition cells and any train / test assignment of cells.

    Xb  (B, C, m, n)    B balanced trial draws (neuron draws x trial subsamples) x C condition cells x m trials x n neurons
    a rule is fitted on the cell MEANS of the training cells (class mean = mean of its cells, so cells weigh equally) and
    scored on every trial of the test cells; accuracy is balanced over the two classes. The threshold is the midpoint of
    the two training class means on the weight vector and is never re-estimated (fixed intercept).

For C = 4 (task x turn) `ccgp_task4` / `within` reproduce decoders.ccgp / decoders.within_dichotomies exactly (checked in
run_smoke.py).
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

from analysis.reuse_separation.lib import decoders as D

N_FOLDS = D.N_FOLDS


def balanced(cell, C, m, rng, B):
    """(B, C, m) trial indices: m trials of every cell without replacement, in random order."""
    idx = np.empty((B, C, m), np.int64)
    for c in range(C):
        pool = np.flatnonzero(cell == c)
        idx[:, c] = pool[np.argsort(rng.random((B, len(pool))), axis=1)[:, :m]]
    return idx


def gather(Z, idx, cols):
    """Z (trials, n_all), idx (B, C, m), cols (B, n) -> (B, C, m, n)."""
    return Z[idx[..., None], cols[:, None, None, :]]


def rule_acc(mu, Xte, tr0, tr1, te0, te1):
    """mu (B, C, n) cell means of the training trials; Xte (B, C, m, n). Class 1 = cells tr1 (train) / te1 (test)."""
    w, thr, ok = D.cd_rule(mu[:, tr1].mean(1), mu[:, tr0].mean(1))
    return D._acc(Xte[:, te0], Xte[:, te1], w, thr, ok)


def within(Xb, c0, c1, n_folds=N_FOLDS):
    """5-fold accuracy of the dichotomy cells c0 vs c1 with every cell in train and test (fold = position mod 5)."""
    m = Xb.shape[-2]; fold = np.arange(m) % n_folds; acc = []
    for f in range(n_folds):
        te = fold == f
        if not te.any() or te.all():
            continue
        acc.append(rule_acc(Xb[:, :, ~te].mean(-2), Xb[:, :, te], c0, c1, c0, c1))
    with np.errstate(invalid='ignore'):
        return np.nanmean(acc, axis=0)


# ═══ mouse: cells 0 = T1-L, 1 = T1-R, 2 = T2-L, 3 = T2-R (decoders.conditions) ════════════════════════════════════════
def mouse_split(mu, Xte):
    """CCGP(task) across turn, CCGP(choice) across task and the task rule of all four cells, fitted on the cell means
    `mu` and scored on `Xte`. `task_heldout` is only meaningful when `mu` and `Xte` come from different trials (blocks)."""
    return dict(ccgp_task=.5 * (rule_acc(mu, Xte, [0], [2], [1], [3]) + rule_acc(mu, Xte, [1], [3], [0], [2])),
                ccgp_choice=.5 * (rule_acc(mu, Xte, [0], [1], [2], [3]) + rule_acc(mu, Xte, [2], [3], [0], [1])),
                task_heldout=rule_acc(mu, Xte, [0, 1], [2, 3], [0, 1], [2, 3]))


# cells task x cue side x turn: c = 4 * (task - 1) + 2 * cue + turn; correct when cue == turn
CUE = {'L': ([0, 1], [4, 5]), 'R': ([2, 3], [6, 7])}            # (task-1 cells, task-2 cells) of one cue side
OUT = {'correct': ([0, 3], [4, 7]), 'error': ([1, 2], [5, 6])}


def mouse_error_splits(mu, Xb):
    cue = .5 * (rule_acc(mu, Xb, *CUE['L'], *CUE['R']) + rule_acc(mu, Xb, *CUE['R'], *CUE['L']))
    return dict(ccgp_task_cue=cue, ccgp_task_outcome=rule_acc(mu, Xb, *OUT['correct'], *OUT['error']))


# ═══ FEF: cells c = 8 * (task - 1) + direction bin (0 = 0 deg, ..., 7 = 315 deg) ══════════════════════════════════════
SPLITS70 = [np.array(c) for c in combinations(range(8), 4)]
LEFT, RIGHT = [3, 4, 5], [7, 0, 1]
_circ = lambda a, b: np.minimum(np.abs(a - b), 8 - np.abs(a - b)) * 45.0
DIST70 = np.array([np.mean([_circ(a, b) for a in S for b in np.setdiff1d(np.arange(8), S)]) for S in SPLITS70])
PAIRS = [(a, b) for a in range(8) for b in range(8) if a != b]
DISTP = np.array([_circ(a, b) for a, b in PAIRS])


def _sp(d):
    d = list(d); return d, [8 + x for x in d]


def fef_split(mu, Xte, splits70=None):
    """Every FEF CCGP(task) split of the pre-registration, rule from `mu`, scored on `Xte`. Returns (scalars, curves):
    scalars {name: (B,)}, curves {(kind, distance): (B,)}."""
    ev = lambda tr, te: rule_acc(mu, Xte, *_sp(tr), *_sp(te))
    use = range(len(SPLITS70)) if splits70 is None else splits70
    v70 = np.stack([ev(SPLITS70[i], np.setdiff1d(np.arange(8), SPLITS70[i])) for i in use])
    d70 = DIST70[list(use)]
    lodo = np.mean([ev(np.setdiff1d(np.arange(8), [d]), [d]) for d in range(8)], axis=0)
    hemi = .5 * (ev(LEFT, RIGHT) + ev(RIGHT, LEFT))
    vp = np.stack([ev([a], [b]) for a, b in PAIRS])
    sc = dict(ccgp_task=v70.mean(0), ccgp_task_lodo=lodo, ccgp_task_hemi=hemi, task_heldout=ev(range(8), range(8)))
    cu = {('split70', float(d)): v70[d70 == d].mean(0) for d in np.unique(d70)}
    cu.update({('pair', float(d)): vp[DISTP == d].mean(0) for d in np.unique(DISTP)})
    return sc, cu


# ═══ block-held-out ══════════════════════════════════════════════════════════════════════════════════════════════════
def heldout_pairs(cell, task, block, t, C, min_te, min_tr):
    """[(train trial positions, test trial positions)] for every pair (one block of each task) that can be held out:
    every test cell of the pair has >= min_te trials and every cell keeps >= min_tr training trials."""
    out = []
    B = {c: sorted(np.unique(block[task == c]), key=lambda r: t[block == r].min()) for c in (1, 2)}
    if min(len(B[1]), len(B[2])) < 2:
        return out
    for b1 in B[1]:
        for b2 in B[2]:
            te = (block == b1) | (block == b2)
            if np.bincount(cell[te], minlength=C).min() >= min_te and np.bincount(cell[~te], minlength=C).min() >= min_tr:
                out.append((np.flatnonzero(~te), np.flatnonzero(te)))
    return out
