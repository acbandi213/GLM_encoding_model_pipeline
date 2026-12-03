"""XOR / Task / Choice decoding by neuron subset and by removal, one session at a time.

For each of the paper's 10 interleaved splits and both directions (TI / TD labels and tuning strength from one half,
every decoder trained and tested on the other half):

  subsets, size n = min(n_TI, n_TD) >= 6 (the paper's three-point rule), redrawn N_DRAWS times
    TI, TD, random            from the choice / direction group
    matchTI, matchTD          group neurons outside the class, nearest neighbour without replacement on label-half
                              tuning strength (mean over the two tasks of |d'|)
    calTI / calmatchTI, ...   caliper version: class neurons with a partner within 0.1 d', and those partners
  removals from the full group (>= 12 neurons)
    full, -TI, -TD            the whole group; the group without every TI / TD neuron
    -rTI, -rTD                without the same number of random group neurons (the paper's ablation rule)
    -mTI, -mTD                without the same number of tuning-matched neurons outside the class
    -calTI / -calmTI, ...     without the caliper-matched class neurons / without their partners

  quantities, each neuron draw on its own balanced four-condition trial draw (lib/decoders of reuse_separation):
    acc_xor, acc_task, acc_choice   5-fold accuracy with all four conditions in train and test, pooled z-score
    xor_zctx                        XOR after the paper's per-task z-score (a readout that is told the task)
    pipe_across / pipe_within       the paper's own cd_decode on all decode-half trials, per-task z-score;
                                    pipe_across is the Fig. 4 across-task number = CCGP(choice)
    ccgp_choice, ccgp_task, sd      as in the 2026-10-02 run (pooled z-score)

The subset draws of the 2026-10-02 engine are reused as they are (reuse_separation/lib/geometry._draw_sets); only the
tuning-matched removals are added here. trials = 'all' (the pipeline's trials, Fig. 4) or 'correct' (mouse: correct
trials of the decode half only; labels still come from all trials of the label half).

Checkpoint: ~/scratch/xor_removal/<store>/<trials>/<tag>/<sid>.parquet, one row per (split, direction, set).
"""
from __future__ import annotations

from analysis.xor_removal.lib import paths as P                             # first: threads, store paths

import os
import time

import numpy as np
import pandas as pd

from analysis.nulls_labelfree import reuse
from analysis.nulls_labelfree.a0_tuning import nn_pairs
from analysis.reuse_separation.lib import data as RSD, decoders as D, geometry as G, labels as LB

SUBSETS = ('TI', 'TD', 'random', 'matchTI', 'matchTD', 'calTI', 'calmatchTI', 'calTD', 'calmatchTD')
REMOVALS = ('full', '-TI', '-TD', '-rTI', '-rTD', '-mTI', '-mTD', '-calTI', '-calmTI', '-calTD', '-calmTD')
TRIALS_CODE = {'all': 0, 'correct': 1}
_NO_POOLS = dict(context=np.array([], int), nonchoice=np.array([], int))    # the context / non-choice sets are not used here


def draw_sets(rng, lab, g, n_draws):
    """{set: candidate-matrix columns, (n,) or (n_draws, n)}, mean label-half tuning strength of each subset, and mean
    tuning strength of the neurons each removal takes out."""
    sets, strength = G._draw_sets(rng, lab, g, _NO_POOLS, n_draws)
    ti, td, st = lab['ti'], lab['td'], lab['strength']
    valid = np.flatnonzero(np.isfinite(st)); allg = np.arange(len(g))
    if 'full' in sets:
        for cls, pool in (('TI', ti), ('TD', td)):
            k = len(pool); cand = np.setdiff1d(valid, pool)
            if f'-{cls}' not in sets or len(cand) < k:
                continue
            pairs = [nn_pairs(pool, cand, st, rng) for _ in range(n_draws)]                 # (class neurons, partners, |Δ strength|)
            sets[f'-m{cls}'] = g[np.stack([np.setdiff1d(allg, mm) for _, mm, _ in pairs])]
            near = [np.flatnonzero(dd <= G.CALIPER) for _, _, dd in pairs]
            kc = min(len(i) for i in near)
            if kc >= P.MIN_UNITS and len(g) - kc >= P.MIN_UNITS:
                sel = [rng.choice(i, kc, replace=False) for i in near]
                sets[f'-cal{cls}'] = g[np.stack([np.setdiff1d(allg, tt[s]) for (tt, _, _), s in zip(pairs, sel)])]
                sets[f'-calm{cls}'] = g[np.stack([np.setdiff1d(allg, mm[s]) for (_, mm, _), s in zip(pairs, sel)])]
    inv = np.full(int(g.max()) + 1, -1); inv[g] = allg
    tot, cnt = np.nansum(st), int(np.isfinite(st).sum())
    removed = {}
    for name, cols in sets.items():
        if name.startswith('-'):
            kept = st[inv[np.atleast_2d(cols)]]
            with np.errstate(invalid='ignore', divide='ignore'):
                removed[name] = float(np.mean((tot - np.nansum(kept, 1)) / (cnt - np.isfinite(kept).sum(1))))
    return sets, strength, removed


def evaluate(Zp, cond, m, sets, rng, n_draws, Zc=None, y=None, c=None, ns=None):
    """{set: quantities}. Zp: pooled-z responses (trials, candidates); cond: 0..3 condition of every trial; m: trials per
    condition in a balanced draw. With Zc (per-task z) the paper's cd_decode is run on all the trials as well."""
    out = {}
    for name, cols in sets.items():
        idx = D.balanced_index(cond, m, rng, n_draws)
        q = {k: float(np.nanmean(v)) for k, v in D.geometry(D.gather(Zp, idx, cols)).items()}
        if Zc is not None:
            q['xor_zctx'] = float(np.nanmean(D.within_dichotomies(D.gather(Zc, idx, cols), ('xor',))['xor']))
            cl = np.atleast_2d(cols)
            r = ns['_mean_res']([ns['cd_decode'](Zc[:, cl[i]], y, c, seed=42 + i) for i in range(len(cl))])
            if r:
                q.update(pipe_within=r['within_cd'], pipe_across=r['across_cd'])
        q['n_units'] = int(np.shape(cols)[-1])
        out[name] = q
    return out


def session_job(tag, sid, trials='all', n_draws=P.N_DRAWS, splits=None, overwrite=False, store='main', draws='own'):
    """draws='paper': the notebook's own TI / TD / random draws (5 per set, its RNG), used by the gate only."""
    f = P.scratch(store, trials, tag, f'{sid}.parquet')
    if os.path.exists(f) and not overwrite:
        return pd.read_parquet(f)
    t0 = time.time()
    ns = reuse.function_namespace()
    e = RSD.load(tag, sid); g = np.asarray(e['group'], int)
    order = RSD.sessions(tag)
    ok = np.ones(len(e['y']), bool) if trials == 'all' else (e['oc'] > 0)
    rows = []
    for mode, seed in (P.SPLITS if splits is None else splits):
        A, B = ns['make_halves'](e['y'], e['ctx'], seed=seed, mode=mode)
        lab = LB.session_labels(tag, sid, mode, seed, len(g))
        for di, (lh, dh) in enumerate((('A', 'B'), ('B', 'A'))):
            msk = (A if dh == 'A' else B) & ok
            y, c = e['y'][msk], e['ctx'][msk]
            cond = D.conditions(y, c)
            mmin = int(np.bincount(cond, minlength=4).min())
            if mmin < P.MIN_PER:
                continue
            Xd = e['X'][msk]
            Zp, Zc = D.zpool(Xd), ns['zctx'](Xd, c)
            rng = np.random.default_rng([P.SEED, P.TAG_CODE[tag], order.index(sid), seed, di, TRIALS_CODE[trials]])
            if draws == 'paper':
                sets, strength, removed, nd = G.paper_three_point_sets(lab[lh], g, seed, order.index(sid)), {}, {}, 5
            else:
                (sets, strength, removed), nd = draw_sets(rng, lab[lh], g, n_draws), n_draws
            for name, q in evaluate(Zp, cond, mmin, sets, rng, nd, Zc, y, c, ns).items():
                rows.append(dict(tag=tag, sid=sid, animal=e['animal'], trials=trials, mode=mode, seed=seed, dir=f'{lh}>{dh}', set=name,
                                 m_trials=mmin, n_ti=len(lab[lh]['ti']), n_td=len(lab[lh]['td']), n_group=len(g),
                                 strength=strength.get(name, np.nan), strength_removed=removed.get(name, np.nan), **q))
    T = pd.DataFrame(rows)
    T['job_seconds'] = time.time() - t0
    T.to_parquet(f)
    return T


def run(trials='all', tags=('mouse', 'fef'), sids=None, n_jobs=P.N_JOBS, **kw):
    """All sessions (or `sids` = {tag: [sid, ...]}) in parallel; returns the concatenated row table and wall seconds."""
    from joblib import Parallel, delayed
    jobs = [(t, s) for t in tags for s in (RSD.sessions(t) if sids is None else sids[t])]
    jobs.sort(key=lambda j: -len(RSD.load(*j, cache=False)['group']))            # largest sessions first
    t0 = time.time()
    out = Parallel(n_jobs=min(n_jobs, len(jobs)), backend='loky')(delayed(session_job)(t, s, trials, **kw) for t, s in jobs)
    out = [o for o in out if len(o)]
    return (pd.concat(out, ignore_index=True) if out else pd.DataFrame()), time.time() - t0


def session_means(T, by=('tag', 'trials', 'sid', 'animal', 'set')):
    """One row per session and set: mean over splits and directions (the paper's aggregation)."""
    num = [c for c in T.columns if T[c].dtype.kind == 'f' and c != 'job_seconds']
    ints = [c for c in ('n_units', 'm_trials', 'n_ti', 'n_td', 'n_group') if c in T.columns]
    return T.groupby(list(by), as_index=False).agg(**{c: (c, 'mean') for c in num + ints}, n_rows=('seed', 'size'))
