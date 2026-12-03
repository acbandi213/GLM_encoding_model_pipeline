"""Neuron sets of one session, from the label half. All subsets have n = min(n_TI, n_TD) neurons (the paper's
three-point rule) and are returned as positions in the cached neuron axis (the choice / direction group).

    TI, TD      the class (drawn without replacement when it has more than n neurons, else the class itself)
    random      n neurons of the group
    matchTD     one neuron outside TD per drawn TD neuron: nearest neighbour without replacement (targets in random
                order; the algorithm of nulls_labelfree.a0_tuning.nn_pairs, in two dimensions as in
                task_ccgp/lib/groups.py: nn_match2) on label-half tuning strength (mean over the two tasks of |d'|)
                and label-half mean activity, each z-scored over the group neurons of the session.
                pool='nonTD': any group neuron outside TD (AM2);  pool='Int': intermediate neurons only (AM4).
    matchTI     the same for TI (reported for completeness; nearest-neighbour matching cannot reach TI tuning strength
                in most sessions, see match quality)
"""
from __future__ import annotations

import numpy as np

from analysis.adapted_methods.lib import paths as P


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


def classes(c):
    cls = c['n_cls']
    return np.flatnonzero(cls == 'TI'), np.flatnonzero(cls == 'TD'), np.flatnonzero(cls == 'Int')


def n_matched(c):
    ti, td, _ = classes(c)
    return min(len(ti), len(td))


def features(c):
    """z-scored (strength, activity) of every group neuron; neurons without a finite feature sit at the mean."""
    st, act = c['n_strength'].astype(float), c['n_activity'].astype(float)
    valid = np.flatnonzero(np.isfinite(st) & np.isfinite(act))
    Fz = np.zeros((len(st), 2))
    for j, v in enumerate((st, act)):
        sd = v[valid].std(); Fz[valid, j] = (v[valid] - v[valid].mean()) / (sd if sd > 0 else 1.0)
    return Fz, valid


def draw(c, rng, n_draws, pool='nonTD', kinds=('TI', 'TD', 'random', 'matchTD')):
    """{set: (n_draws, n) positions}, {set: match-quality dict}. Empty dicts if n < MIN_UNITS."""
    ti, td, it = classes(c); n = min(len(ti), len(td)); N = len(c['n_cls'])
    if n < P.MIN_UNITS:
        return {}, {}
    pick = lambda p: np.stack([p if len(p) == n else rng.choice(p, n, replace=False) for _ in range(n_draws)])
    sets = {'TI': pick(ti), 'TD': pick(td), 'random': np.stack([rng.choice(N, n, replace=False) for _ in range(n_draws)])}
    Fz, valid = features(c)
    st, act = c['n_strength'].astype(float), c['n_activity'].astype(float)
    for cls, full in (('TD', td), ('TI', ti)):
        if f'match{cls}' not in kinds:
            continue
        pl = np.intersect1d(it, valid) if pool == 'Int' else np.setdiff1d(valid, full)
        if len(pl) >= n:
            sets[f'match{cls}'] = np.stack([nn_match2(t, pl, Fz, rng) for t in sets[cls]])
    sets = {k: v for k, v in sets.items() if k in kinds}
    qual = {}
    for k, v in sets.items():
        q = dict(n=n, snccgp=float(np.nanmean(c['n_snCCGP'][v])), strength=float(np.nanmean(st[v])), activity=float(np.nanmean(act[v])))
        if k.startswith('match'):
            ref = sets[k[5:]] if k[5:] in sets else pick(td if k == 'matchTD' else ti)
            q['smd_strength'] = float(np.nanmean([_smd(st[a], st[b]) for a, b in zip(v, ref)]))
            q['smd_activity'] = float(np.nanmean([_smd(act[a], act[b]) for a, b in zip(v, ref)]))
        qual[k] = q
    return sets, qual


def rng_for(tag, sid, *salt):
    """One generator per (analysis salt, species, session): seeds are logged in RUNLOG.md."""
    return np.random.default_rng([P.SEED, P.TAG_CODE[tag], P.RSD.sessions(tag).index(sid), *[int(s) for s in salt]])
