"""Q1-Q3 engine: every population quantity for every neuron set of one session, on the decode half of every split.

For each of the paper's 10 interleaved splits and both directions (labels from one half, decoding on the other):

  neuron sets (subsets are size n = min(n_TI, n_TD), the paper's three-point rule, redrawn N_DRAWS times)
    TI, TD, random            from the choice / direction group
    matchTI, matchTD          group neurons outside the class, nearest neighbour without replacement on label-half
                              tuning strength (mean over the two tasks of |d'|) to the drawn class neurons
    calTI / calmatchTI, ...   caliper version: only class neurons with a partner within 0.1 d' and those partners
    context                   GLM context class (outside the group);  nonchoice: any responsive neuron outside the group
    full, -TI, -TD, -rTI, -rTD   the whole group, the group without every TI / TD neuron, and without the same number
                              of random group neurons (the paper's ablation rule)

  quantities (lib/decoders.py), each neuron draw on its own balanced four-condition trial draw, pooled z-score:
    acc_choice / acc_task / acc_xor (5-fold, all four conditions), sd, ccgp_choice, ccgp_task, wt_choice
    xor_zctx                  XOR accuracy after the paper's per-task z-score (a readout that is told the task)
    task_heldout, pseudo_task drift controls for task identity (exploratory): task decoder trained on the early block /
                              time half of each task and tested on the late one; early-vs-late decoding within task
    pipe_within / pipe_across / pipe_cos   the paper's own cd_decode (per-task z-score, all decode-half trials)

Checkpoint: ~/scratch/reuse_separation/geometry/<feature>/<tag>/<sid>.parquet, one row per (split, direction, set).
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from analysis.nulls_labelfree import reuse
from analysis.nulls_labelfree.a0_tuning import nn_match, nn_pairs
from analysis.reuse_separation.lib import data, decoders as D, labels as LB, paths as P

FEATURES = {'decode': 'X', 'prestim': 'Xpre', 'prestim_1s': 'Xpre_1s'}
FEATURE_CODE = {'decode': 0, 'prestim': 1, 'prestim_1s': 2}
TAG_CODE = {'mouse': 0, 'fef': 1}
CALIPER = 0.1
SUBSETS = ('TI', 'TD', 'random', 'matchTI', 'matchTD', 'context', 'nonchoice')
REMOVALS = ('full', '-TI', '-TD', '-rTI', '-rTD')


def time_cells(ctx, tsec, block):
    """Per trial: 2 * (task - 1) + (0 early / 1 late). Early / late = first vs last block of that task when it has
    several blocks in time (trials of middle blocks get -1), else a median split in time. Returns (cells, has_blocks)."""
    cell = np.full(len(ctx), -1); has = True
    for c in (1, 2):
        i = np.flatnonzero(ctx == c)
        runs = block[i]
        ur = sorted(set(runs), key=lambda r: tsec[i][runs == r].min())      # runs of this task, in time order
        if len(ur) >= 2:
            cell[i[runs == ur[0]]] = 2 * (c - 1); cell[i[runs == ur[-1]]] = 2 * (c - 1) + 1
        else:
            has = False
            late = tsec[i] > np.median(tsec[i])
            cell[i] = 2 * (c - 1) + late.astype(int)
    return cell, has


def _draw_sets(rng, lab, g, pools, n_draws):
    """{set name: (D, n) candidate-matrix columns}, plus mean label-half tuning strength per set."""
    ti, td, st = lab['ti'], lab['td'], lab['strength']
    valid = np.flatnonzero(np.isfinite(st))
    sets, strength = {}, {}
    n = min(len(ti), len(td))
    if n >= P.MIN_UNITS:
        TI = np.stack([ti if len(ti) == n else rng.choice(ti, n, replace=False) for _ in range(n_draws)])
        TD = np.stack([td if len(td) == n else rng.choice(td, n, replace=False) for _ in range(n_draws)])
        RD = np.stack([rng.choice(len(g), n, replace=False) for _ in range(n_draws)])
        pool_ti, pool_td = np.setdiff1d(valid, ti), np.setdiff1d(valid, td)
        grp = {'TI': TI, 'TD': TD, 'random': RD}
        if len(pool_ti) >= n:
            grp['matchTI'] = np.stack([nn_match(t, pool_ti, st, rng) for t in TI])
        if len(pool_td) >= n:
            grp['matchTD'] = np.stack([nn_match(t, pool_td, st, rng) for t in TD])
        for cls, full, pool in (('TI', ti, pool_ti), ('TD', td, pool_td)):      # caliper pairs (secondary)
            a, b = [], []
            for _ in range(n_draws):
                tt, mm, dd = nn_pairs(full, pool, st, rng)
                keep = np.flatnonzero(dd <= CALIPER)
                if len(keep) < P.MIN_UNITS:
                    a = []; break
                a.append((tt[keep], mm[keep]))
            if a:
                k = min(min(len(x[0]) for x in a), n)
                sel = [rng.choice(len(x[0]), k, replace=False) for x in a]
                grp[f'cal{cls}'] = np.stack([x[0][s] for x, s in zip(a, sel)])
                grp[f'calmatch{cls}'] = np.stack([x[1][s] for x, s in zip(a, sel)])
        for k, v in grp.items():
            sets[k] = g[v]; strength[k] = float(np.nanmean(st[v]))
        for k in ('context', 'nonchoice'):
            if len(pools[k]) >= n:
                sets[k] = np.stack([rng.choice(pools[k], n, replace=False) for _ in range(n_draws)]); strength[k] = np.nan
    if len(g) >= 2 * P.MIN_UNITS:
        allg = np.arange(len(g))
        sets['full'] = g[allg]; strength['full'] = float(np.nanmean(st))
        for cls, pool in (('TI', ti), ('TD', td)):
            k = len(pool)
            if k < 1 or len(g) - k < P.MIN_UNITS:
                continue
            sets[f'-{cls}'] = g[np.setdiff1d(allg, pool)]
            sets[f'-r{cls}'] = g[np.stack([np.setdiff1d(allg, rng.choice(allg, k, replace=False)) for _ in range(n_draws)])]
            strength[f'-{cls}'] = strength[f'-r{cls}'] = np.nan
    return sets, strength


def paper_three_point_sets(lab, g, seed, sid_index, n_draws=5):
    """TI / TD / random draws exactly as the notebook's three_point_job makes them (comp_rng salt 1, re-created for each
    direction, class draws before the random draws). Used only by the gate, to separate code from Monte-Carlo noise."""
    ti, td = lab['ti'], lab['td']; n = min(len(ti), len(td))
    if n < P.MIN_UNITS:
        return {}
    rng = np.random.default_rng(1_000_003 * 1 + 1_009 * seed + sid_index)
    pos = np.arange(len(g))
    TI = [ti if len(ti) == n else rng.choice(ti, n, replace=False) for _ in range(n_draws)]
    TD = [td if len(td) == n else rng.choice(td, n, replace=False) for _ in range(n_draws)]
    RD = [rng.choice(pos, n, replace=False) for _ in range(n_draws)]
    return {'TI': g[np.stack(TI)], 'TD': g[np.stack(TD)], 'random': g[np.stack(RD)]}


def session_job(tag, sid, feature='decode', n_draws=P.N_DRAWS, splits=None, overwrite=False, n_pipe=None, only=None,
                store='geometry', draws='own'):
    """`only` restricts the neuron sets (the gate runs TI / TD / random alone, stored under store='gate');
    draws='paper' replaces the neuron draws by the notebook's own (5 per set, its RNG)."""
    f = P.scratch(store, feature, tag, f'{sid}.parquet')
    if os.path.exists(f) and not overwrite:
        return pd.read_parquet(f)
    t0 = time.time()
    ns = reuse.function_namespace()
    make_halves, zctx, cd_decode, mean_res = ns['make_halves'], ns['zctx'], ns['cd_decode'], ns['_mean_res']
    e = data.load(tag, sid); pools = data.pools(e); g = pools['group']
    order = data.sessions(tag)
    Xall = e[FEATURES[feature]]; trial_ok = np.ones(len(e['y']), bool) if feature == 'decode' else e['pre_ok'].astype(bool)
    extra = {}
    if feature != 'decode' and tag == 'mouse':                      # benchmark: task identity from running alone
        extra['kinematics'] = np.column_stack([e['kin_pre'], e['frames_to_stim']]).astype(float)
    rows = []
    for mode, seed in (P.SPLITS if splits is None else splits):
        A, B = make_halves(e['y'], e['ctx'], seed=seed, mode=mode)
        lab = LB.session_labels(tag, sid, mode, seed, len(g))
        for di, (lh, dh) in enumerate((('A', 'B'), ('B', 'A'))):
            m = (A if dh == 'A' else B) & trial_ok
            y, c = e['y'][m], e['ctx'][m]
            cond = D.conditions(y, c)
            mmin = int(np.bincount(cond, minlength=4).min())
            if mmin < P.MIN_PER:
                continue
            Xd = Xall[m]
            Zp, Zc = D.zpool(Xd), zctx(Xd, c)
            tcell, has_blocks = time_cells(c, e['tsec'][m], e['block'][m])
            tmin = int(np.bincount(tcell[tcell >= 0], minlength=4).min())
            rng = np.random.default_rng([20261002, TAG_CODE[tag], order.index(sid), seed, di, FEATURE_CODE[feature]])
            sets, strength = _draw_sets(rng, lab[lh], g, pools, n_draws)
            Zk = {k: D.zpool(v[m]) for k, v in extra.items()}
            if only is not None:
                sets = {k: v for k, v in sets.items() if k in only}; Zk = {}
            if draws == 'paper':
                sets = paper_three_point_sets(lab[lh], g, seed, order.index(sid)); Zk = {}; n_draws = 5
            for name in list(sets) + list(Zk):
                Z, cols = (Zp, sets[name]) if name in sets else (Zk[name], np.arange(Zk[name].shape[1]))
                idx = D.balanced_index(cond, mmin, rng, n_draws)
                q = {k: float(np.nanmean(v)) for k, v in D.geometry(D.gather(Z, idx, cols)).items()}
                if name in sets:
                    q['xor_zctx'] = float(np.nanmean(D.within_dichotomies(D.gather(Zc, idx, cols), ('xor',))['xor']))
                if tmin >= P.MIN_PER:
                    Xt = D.gather(Z, D.balanced_index(tcell, tmin, rng, n_draws), cols)
                    q['task_heldout'] = float(np.nanmean(D.ccgp(Xt, ('task',))['task']))
                    q['pseudo_task'] = float(np.nanmean(D.within_dichotomies(Xt, ('choice',))['choice']))
                if feature == 'decode' and name in sets:               # the paper's own decoder on the same neuron sets
                    cl = cols if cols.ndim == 2 else cols[None]
                    k = len(cl) if n_pipe is None else min(n_pipe, len(cl))
                    r = mean_res([cd_decode(Zc[:, cl[i]], y, c, seed=42 + i) for i in range(k)])
                    if r:
                        q.update(pipe_within=r['within_cd'], pipe_across=r['across_cd'], pipe_cos=r['cos_cd'])
                rows.append(dict(tag=tag, sid=sid, animal=e['animal'], feature=feature, mode=mode, seed=seed, dir=f'{lh}>{dh}',
                                 set=name, n_units=int(np.shape(cols)[-1]), m_trials=mmin, m_time=tmin, has_blocks=has_blocks,
                                 strength=strength.get(name, np.nan), **q))
    T = pd.DataFrame(rows)
    T['job_seconds'] = time.time() - t0
    T.to_parquet(f)
    return T


def run(tags=('mouse', 'fef'), feature='decode', sids=None, n_jobs=P.N_JOBS, **kw):
    """All sessions (or `sids` = {tag: [sid, ...]}) in parallel; returns the concatenated row table and wall seconds."""
    from joblib import Parallel, delayed
    jobs = [(t, s) for t in tags for s in (data.sessions(t) if sids is None else sids[t])]
    t0 = time.time()
    out = Parallel(n_jobs=min(n_jobs, len(jobs)), backend='loky')(delayed(session_job)(t, s, feature, **kw) for t, s in jobs)
    out = [o for o in out if len(o)]
    return (pd.concat(out, ignore_index=True) if out else pd.DataFrame()), time.time() - t0


def session_means(T, cols=None):
    """One row per (tag, sid, set): mean over splits and directions (the paper's aggregation)."""
    num = [c for c in T.columns if T[c].dtype.kind == 'f' and c not in ('strength', 'job_seconds')] if cols is None else cols
    S = T.groupby(['tag', 'sid', 'animal', 'feature', 'set'], as_index=False).agg(
        **{c: (c, 'mean') for c in num}, n_units=('n_units', 'mean'), n_rows=('seed', 'size'), strength=('strength', 'mean'),
        has_blocks=('has_blocks', 'first'))
    return S
