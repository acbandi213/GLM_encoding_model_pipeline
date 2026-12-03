"""Part A0 — is TI / TD just strong / weak tuning?  Controls on the real data (10 interleaved splits, both directions).

1. Two normalised transfer indices replace snCCGP as the label, computed on the label half only for neurons with
   sn_within >= 0.55 (the others stay 'Int'): (i) signed ratio sign(d′_A)·d′_B / |d′_A| (task A = visual / saccade),
   (ii) (snCCGP − 0.5) / (sn_within − 0.5). Pooled quartiles per (split, half) exactly as comp_labels; three-point and
   ablation then run unchanged (engine.run_split with the relabelled table).
2. Tuning-matched random controls: with the paper's own TI / TD labels, each three-point TI (TD) draw is paired with
   neurons from the rest of the group matched one-to-one (nearest neighbour, without replacement) on label-half
   tuning strength = mean over the two tasks of |d′|. Across, within and across − within for TI, TD, their matched
   controls and plain random.
"""
from __future__ import annotations

import os
import shutil
import uuid

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from analysis.nulls_labelfree import reuse, engine, surrogate as SG

SPLITS = [('interleaved', s) for s in range(10)]
GATE = 0.55
OUT = os.path.join(reuse.SCRATCH, 'a0')


# ═══ 1. relabelled indices ══════════════════════════════════════════════════════════════════════════════════════════
def half_table(tag, mode, seed):
    """Per neuron and label half: snCCGP, sn_within, d′ in task 1 and task 2 (reduced column ids)."""
    ns = reuse.function_namespace()
    parts = []
    for sid, e in engine.load_sessions(tag).items():
        A, B = ns['make_halves'](e['y'], e['ctx'], seed=seed, mode=mode)
        for h, m in (('A', A), ('B', B)):
            X, y, c = e['X'][m], e['y'][m], e['ctx'][m]
            cc, ww = ns['snccgp'](X[:, e['group']], y, c)
            d1, d2 = SG.task_stats(X, y, c == 1)['d'], SG.task_stats(X, y, c == 2)['d']
            parts.append(pd.DataFrame(dict(sid=sid, col=e['group'], half=h, snCCGP=cc, sn_within=ww, d1=d1, d2=d2)))
    return pd.concat(parts, ignore_index=True)


def relabel(H, index):
    H = H.copy()
    with np.errstate(divide='ignore', invalid='ignore'):
        H['value'] = (np.sign(H.d1) * H.d2 / np.abs(H.d1)) if index == 'ratio' else (H.snCCGP - .5) / (H.sn_within - .5)
    H['gate'] = (H.sn_within >= GATE) & np.isfinite(H.value)
    H['cls'] = 'Int'
    for h, g in H[H.gate].groupby('half'):
        hi, lo = g.value.quantile(.75), g.value.quantile(.25)
        H.loc[g.index, 'cls'] = np.where(g.value >= hi, 'TI', np.where(g.value <= lo, 'TD', 'Int'))
    return H


def _relabel_task(tag, mode, seed):
    H = half_table(tag, mode, seed)
    out = {}
    for index in ('snCCGP', 'ratio', 'acc'):
        if index == 'snCCGP':
            continue                               # the paper's labels: already in Phase 1
        L = relabel(H, index)
        r = engine.run_split(tag, mode, seed, label_table=L[['sid', 'col', 'half', 'cls', 'value', 'gate']])
        out[index] = (L.assign(mode=mode, seed=seed, tag=tag), r['three'].assign(index=index), r['ablation'].assign(index=index))
    return out


def run_relabelled(n_jobs=4):
    f3, fa, fl = (os.path.join(OUT, f'relabel_{k}.parquet') for k in ('three', 'ablation', 'labels'))
    if all(os.path.exists(f) for f in (f3, fa, fl)):
        return pd.read_parquet(f3), pd.read_parquet(fa), pd.read_parquet(fl)
    out = Parallel(n_jobs=n_jobs, backend='loky')(delayed(_relabel_task)(tag, m, s) for tag in reuse.SPECIES for m, s in SPLITS)
    T3 = pd.concat([o[i][1] for o in out for i in o], ignore_index=True)
    TA = pd.concat([o[i][2] for o in out for i in o], ignore_index=True)
    L = pd.concat([o[i][0].assign(index=i) for o in out for i in o], ignore_index=True)
    os.makedirs(OUT, exist_ok=True)
    T3.to_parquet(f3); TA.to_parquet(fa); L.to_parquet(fl)
    return T3, TA, L


def relabelled_stats(T3, TA):
    """three_point_stats / ablation_stats of the notebook, per index."""
    ns = reuse.function_namespace()
    rows3, rowsA = [], []
    for index in T3['index'].unique():
        sess_of = {reuse.SPECIES[t]: engine.load_sessions(t) for t in reuse.SPECIES}
        reuse.set_sessions(ns, sess_of)
        COMP3, ABL = reuse.aggregate(ns, T3[T3['index'] == index].drop(columns='index'), TA[TA['index'] == index].drop(columns='index'))
        rows3.append(ns['three_point_stats'](COMP3).assign(index=index))
        rowsA.append(ns['ablation_stats'](ns['ablation_deltas'](ABL)).assign(index=index))
    return pd.concat(rows3, ignore_index=True), pd.concat(rowsA, ignore_index=True)


# ═══ 2. tuning-matched random controls ═══════════════════════════════════════════════════════════════════════════════
CALIPER = 0.1                   # |Δ tuning strength| (d′ units) allowed in the caliper-matched version


def nn_pairs(targets, pool, strength, rng):
    """One pool neuron per target, nearest in tuning strength, without replacement (targets in random order).
    Returns (targets in matching order, matches, |Δ strength|)."""
    pool = list(pool); t_out, m_out, d_out = [], [], []
    for t in rng.permutation(targets):
        if not pool:
            break
        j = int(np.argmin(np.abs(strength[pool] - strength[t])))
        t_out.append(t); m_out.append(pool.pop(j)); d_out.append(abs(strength[m_out[-1]] - strength[t]))
    return np.array(t_out, int), np.array(m_out, int), np.array(d_out)


def nn_match(targets, pool, strength, rng):
    return nn_pairs(targets, pool, strength, rng)[1]


def _matched_task(tag, mode, seed, n_draws=5):
    ns = reuse.function_namespace(); name = reuse.SPECIES[tag]; S = engine.load_sessions(tag)
    reuse.set_sessions(ns, {name: S})
    tmp = os.path.join(reuse.SCRATCH, 'cache', 'tmp', f'a0m_{uuid.uuid4().hex}'); os.makedirs(tmp, exist_ok=True)
    ns['CACHE'] = tmp
    ns['LABELS'] = {(name, mode, seed): ns['comp_labels'](name, mode, seed)}
    shutil.rmtree(tmp, ignore_errors=True)
    order = list(S); rows = []
    for sid, e in S.items():
        A, B = ns['make_halves'](e['y'], e['ctx'], seed=seed, mode=mode)
        strength = {}
        for h, m in (('A', A), ('B', B)):
            X, y, c = e['X'][m], e['y'][m], e['ctx'][m]
            strength[h] = .5 * (np.abs(SG.task_stats(X, y, c == 1)['d']) + np.abs(SG.task_stats(X, y, c == 2)['d']))
        for d, ti, td, g, Xd, yd, cd in ns['comp_setup'](name, sid, mode, seed):
            st = strength[d.split('>')[0]]
            n = min(len(ti), len(td))
            if n < ns['MIN_UNITS']:
                continue
            rng = np.random.default_rng([77, SG.SPECIES_CODE[tag], seed, order.index(sid), 0 if d == 'A>B' else 1])
            for i in range(n_draws):
                ti_s = ti if len(ti) == n else rng.choice(ti, n, replace=False)
                td_s = td if len(td) == n else rng.choice(td, n, replace=False)
                pops = {'TI': ti_s, 'TD': td_s, 'matched_TI': nn_match(ti_s, np.setdiff1d(g, ti), st, rng),
                        'matched_TD': nn_match(td_s, np.setdiff1d(g, td), st, rng), 'random': rng.choice(g, n, replace=False)}
                # caliper version: only the class neurons that have a partner within CALIPER, and those partners
                for cls, full, cls_pool in (('TI', ti, ti), ('TD', td, td)):
                    tt, mm, dd = nn_pairs(full, np.setdiff1d(g, cls_pool), st, rng)
                    keep = dd <= CALIPER
                    if keep.sum() >= ns['MIN_UNITS']:
                        k = min(int(keep.sum()), n)
                        sel = rng.choice(np.flatnonzero(keep), k, replace=False)
                        pops[f'caliper_{cls}'], pops[f'caliper_matched_{cls}'] = tt[sel], mm[sel]
                for pop, cols in pops.items():
                    if len(cols) < (n if not pop.startswith('caliper') else ns['MIN_UNITS']):
                        continue
                    r = ns['cd_decode'](Xd[:, cols], yd, cd, seed=42 + i)
                    if r:
                        rows.append(dict(species=tag, sid=sid, animal=e['animal'], mode=mode, seed=seed, dir=d, draw=i, pop=pop,
                                         n_units=n, strength=float(st[cols].mean()), **r))
    return rows


def run_matched(n_jobs=4):
    f = os.path.join(OUT, 'matched.parquet')
    if os.path.exists(f):
        return pd.read_parquet(f)
    out = Parallel(n_jobs=n_jobs, backend='loky')(delayed(_matched_task)(tag, m, s) for tag in reuse.SPECIES for m, s in SPLITS)
    M = pd.DataFrame([r for rows in out for r in rows])
    os.makedirs(OUT, exist_ok=True); M.to_parquet(f)
    return M


def matched_sessions(M):
    S = M.groupby(['species', 'sid', 'animal', 'pop'], as_index=False)[['across_cd', 'within_cd', 'strength']].mean()
    S['aw'] = S.across_cd - S.within_cd
    return S
