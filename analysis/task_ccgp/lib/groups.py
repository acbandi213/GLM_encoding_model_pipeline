"""Neuron sets of one unit (label half), all of size n = min(n_TI, n_TD):

    TI, TD            the class (drawn when it has more than n neurons)
    random            n neurons of the choice / direction group
    matchTI, matchTD  one group neuron outside the class per drawn class neuron, nearest neighbour without replacement
                      (targets in random order, the algorithm of nulls_labelfree.a0_tuning.nn_pairs) in TWO dimensions:
                      label-half tuning strength (mean over the two tasks of |d'|) and label-half activity, each z-scored
                      over the group neurons of the session
    context           n neurons of the GLM context class outside the group;  nonchoice: n responsive neurons outside it

Returned as candidate-matrix columns (draws, n), with the match quality of every set: mean label-half snCCGP, tuning
strength and activity, and the standardised mean difference of the two matched features to the class it matches.
"""
from __future__ import annotations

import numpy as np

from analysis.task_ccgp.lib import paths as P


def nn_match2(targets, pool, Fz, rng):
    """One pool neuron per target, nearest in the rows of Fz (z-scored features), without replacement."""
    pool = list(pool); out = []
    for t in rng.permutation(targets):
        j = int(np.argmin(((Fz[pool] - Fz[t]) ** 2).sum(1)))
        out.append(pool.pop(j))
    return np.array(out, int)


def _smd(a, b):
    s = np.sqrt(.5 * (a.var(ddof=1) + b.var(ddof=1)))
    return float((a.mean() - b.mean()) / s) if s > 0 else np.nan


def draw_sets(rng, lab, g, pools, act, n_draws=P.N_DRAWS):
    """lab: one half of labels.session_labels (ti, td, strength, snCCGP by group position); g: group -> candidate column;
    act: label-half activity by group position. Returns ({set: (draws, n) columns}, {set: quality dict})."""
    ti, td, st = lab['ti'], lab['td'], lab['strength']
    n = min(len(ti), len(td))
    if n < P.MIN_UNITS:
        return {}, {}
    valid = np.flatnonzero(np.isfinite(st) & np.isfinite(act))
    Fz = np.zeros((len(g), 2))                                   # a class neuron without a finite feature sits at the mean
    for j, v in enumerate((st, act)):
        sd = v[valid].std(); Fz[valid, j] = (v[valid] - v[valid].mean()) / (sd if sd > 0 else 1.0)
    pick = lambda pool: np.stack([pool if len(pool) == n else rng.choice(pool, n, replace=False) for _ in range(n_draws)])
    pos = {'TI': pick(ti), 'TD': pick(td), 'random': np.stack([rng.choice(len(g), n, replace=False) for _ in range(n_draws)])}
    for cls, full in (('TI', ti), ('TD', td)):
        pool = np.setdiff1d(valid, full)
        if len(pool) >= n:
            pos[f'match{cls}'] = np.stack([nn_match2(t, pool, Fz, rng) for t in pos[cls]])
    sets = {k: g[v] for k, v in pos.items()}
    qual = {}
    for k, v in pos.items():
        q = dict(snccgp_set=float(np.nanmean(lab['snCCGP'][v])), strength_set=float(np.nanmean(st[v])), activity_set=float(np.nanmean(act[v])))
        if k.startswith('match'):
            ref = pos[k[5:]]
            q['smd_strength'] = float(np.nanmean([_smd(st[a], st[b]) for a, b in zip(v, ref)]))
            q['smd_activity'] = float(np.nanmean([_smd(act[a], act[b]) for a, b in zip(v, ref)]))
        qual[k] = q
    for k in ('context', 'nonchoice'):
        if len(pools[k]) >= n:
            sets[k] = np.stack([rng.choice(pools[k], n, replace=False) for _ in range(n_draws)]); qual[k] = {}
    return sets, qual
