"""Phase 1 — reproduction gate.

Three checks, all on every session:
  1. reference  : the notebook's own three_point_job (Fig4_composition.ipynb, extracted by AST) run on this analysis'
                  session store -> three_point_stats. This is the paper's number, recomputed.
  2. new path   : lib/geometry.session_job (this analysis' subset draws and split loop, N_DRAWS = 50, own RNG) with the
                  paper's cd_decode on the same decode-half data -> the same three-point table. Must agree with the
                  audited values to +-0.01.
  3. decoder    : the batched coding-direction rule of lib/decoders.py against cd_decode on real data
                  (across-task accuracy identical on identical trials; 5-fold within-task accuracy within 0.005).
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from analysis.nulls_labelfree import reuse
from analysis.reuse_separation.lib import data, decoders as D, geometry as G, labels as LB, paths as P

AUDITED = {('mouse', 'TD'): 0.548, ('mouse', 'random'): 0.808, ('mouse', 'TI'): 0.908, ('mouse', 'n'): 35,
           ('fef', 'TD'): 0.321, ('fef', 'random'): 0.580, ('fef', 'TI'): 0.778, ('fef', 'n'): 17}
TOL = 0.01


# ═══ 1. the notebook's own three-point ═══════════════════════════════════════════════════════════════════════════════
def _reference_task(tag, mode, seed):
    ns = LB.paper_ns(tag); name = P.SPECIES[tag]
    ns['LABELS'] = {(name, mode, seed): LB.label_table(tag, mode, seed, ns)[['sid', 'col', 'half', 'snCCGP', 'sn_within', 'cls']]}
    rows = []
    for sid in ns['SESS_OF'][name]:
        rows += ns['three_point_job'](name, sid, mode, seed)
    return pd.DataFrame(rows)


def reference(n_jobs=P.N_JOBS):
    f = P.scratch('gate', 'reference_three_point.parquet')
    if os.path.exists(f):
        return pd.read_parquet(f)
    LB.build_all()                                           # labels first, in the parent (workers then only read)
    out = Parallel(n_jobs=n_jobs, backend='loky')(delayed(_reference_task)(t, m, s) for t in P.SPECIES for m, s in P.SPLITS)
    T3 = pd.concat(out, ignore_index=True)
    T3.to_parquet(f)
    return T3


def reference_stats(T3):
    ns = reuse.function_namespace()
    reuse.set_sessions(ns, {P.SPECIES[t]: data.paper_sessions(t) for t in P.SPECIES})
    _, src = reuse.extract(reuse.NB_FIG4, ['COMP3'])
    ns['T3'] = T3
    exec(compile(src, reuse.NB_FIG4, 'exec'), ns)            # the notebook's own aggregation statements
    return ns['three_point_stats'](ns['COMP3']), ns['COMP3']


# ═══ 2. this analysis' code path ═════════════════════════════════════════════════════════════════════════════════════
def new_path(n_jobs=P.N_JOBS, draws='own'):
    """draws='own': N_DRAWS = 50 independent draws per set (what Q1-Q5 use). draws='paper': the notebook's own 5 draws,
    which isolates the code path from Monte-Carlo noise in the neuron draws."""
    kw = dict(only=('TI', 'TD', 'random'), store='gate') if draws == 'own' else dict(store='gate_paper_draws', draws='paper')
    T, wall = G.run(feature='decode', n_jobs=n_jobs, **kw)
    S = G.session_means(T, cols=['pipe_within', 'pipe_across', 'pipe_cos', 'ccgp_choice', 'wt_choice'])
    return T, S, wall


def three_point_table(S, col='pipe_across'):
    rows = []
    for tag, d in S.groupby('tag', sort=False):
        W = d.pivot(index='sid', columns='set', values=col).dropna()
        rows.append(dict(tag=tag, n=len(W), TD=W.TD.mean(), random=W.random.mean(), TI=W.TI.mean()))
    return pd.DataFrame(rows)


def compare(S3_ref, S_paper, S_own):
    """audited | the notebook's code | this analysis' code path with the notebook's draws | with its own 50 draws."""
    npd, own = three_point_table(S_paper).set_index('tag'), three_point_table(S_own).set_index('tag')
    rows = []
    for tag in P.SPECIES:
        ref = S3_ref[(S3_ref.dataset == P.SPECIES[tag]) & (S3_ref.y == 'across_cd')].iloc[0]
        for p in ('TD', 'random', 'TI', 'n'):
            a = AUDITED[(tag, p)]; tol = 0 if p == 'n' else TOL
            v = dict(notebook_code=float(ref[p]), new_path_paper_draws=float(npd.loc[tag, p]), new_path_50_draws=float(own.loc[tag, p]))
            rows.append(dict(species=tag, quantity='three-point n sessions' if p == 'n' else f'three-point across {p}', audited=a, **v,
                             diff_paper_draws=v['new_path_paper_draws'] - a, diff_50_draws=v['new_path_50_draws'] - a,
                             pass_paper_draws=abs(v['new_path_paper_draws'] - a) <= tol + 1e-12,
                             pass_50_draws=abs(v['new_path_50_draws'] - a) <= tol + 1e-12))
    return pd.DataFrame(rows)


# ═══ 3. decoder validation ═══════════════════════════════════════════════════════════════════════════════════════════
def _validate_session(tag, sid, n_draws=20):
    """Balanced four-condition trial draws of the full group (per-task z-score, split 0): batched rule vs cd_decode."""
    ns = reuse.function_namespace()
    e = data.load(tag, sid); g = e['group']
    A, B = ns['make_halves'](e['y'], e['ctx'], seed=0, mode='interleaved')
    y, c = e['y'][B], e['ctx'][B]; cond = D.conditions(y, c)
    mmin = int(np.bincount(cond, minlength=4).min())
    if mmin < P.MIN_PER or len(g) < P.MIN_UNITS:
        return None
    Z = ns['zctx'](e['X'][B], c)
    rng = np.random.default_rng([7, G.TAG_CODE[tag], data.sessions(tag).index(sid)])
    idx = D.balanced_index(cond, mmin, rng, n_draws)
    Xb = D.gather(Z, idx, g)
    mine_across = D.ccgp(Xb, ('choice',))['choice']; mine_within = D.within_task_choice(Xb)
    ref_a, ref_w = [], []
    for d in range(n_draws):
        ii = idx[d].ravel()
        r = ns['cd_decode'](Z[ii][:, g], y[ii], c[ii], seed=42 + d)
        ref_a.append(r['across_cd']); ref_w.append(r['within_cd'])
    return dict(tag=tag, sid=sid, n_units=len(g), m=mmin, across_new=float(np.mean(mine_across)), across_cd_decode=float(np.mean(ref_a)),
                max_abs_diff_across=float(np.max(np.abs(mine_across - np.array(ref_a)))),
                within_new=float(np.mean(mine_within)), within_cd_decode=float(np.mean(ref_w)))


def validate(n_jobs=P.N_JOBS):
    jobs = [(t, s) for t in P.SPECIES for s in data.sessions(t)]
    out = Parallel(n_jobs=n_jobs, backend='loky')(delayed(_validate_session)(t, s) for t, s in jobs)
    V = pd.DataFrame([o for o in out if o])
    summ = V.groupby('tag').agg(n=('sid', 'size'), max_abs_diff_across=('max_abs_diff_across', 'max'),
                                within_new=('within_new', 'mean'), within_cd_decode=('within_cd_decode', 'mean')).reset_index()
    summ['within_diff'] = summ.within_new - summ.within_cd_decode
    return V, summ


def run(n_jobs=P.N_JOBS):
    T = {}
    t = time.time(); T3 = reference(n_jobs); T['reference_s'] = time.time() - t
    S3, COMP3 = reference_stats(T3)
    t = time.time(); Tn, Sn, wall = new_path(n_jobs); T['new_path_s'] = time.time() - t
    Tp, Sp, _ = new_path(n_jobs, draws='paper')
    t = time.time(); V, Vs = validate(n_jobs); T['validate_s'] = time.time() - t
    C = compare(S3, Sp, Sn)
    # row-level: the same code path with the notebook's draws against the notebook's own rows
    ref = T3.assign(tag=T3.dataset.map({v: k for k, v in P.SPECIES.items()})).rename(columns={'pop': 'set'})
    M = Tp.merge(ref, on=['tag', 'sid', 'mode', 'seed', 'dir', 'set'], how='outer', indicator=True)
    T['rowcheck'] = dict(n_rows=len(M), n_unmatched=int((M._merge != 'both').sum()),
                         max_abs_diff=float(np.nanmax(np.abs(np.r_[M.pipe_across - M.across_cd, M.pipe_within - M.within_cd]))))
    os.makedirs(P.RESULTS, exist_ok=True)
    C.to_csv(os.path.join(P.RESULTS, 'gate_reproduction.csv'), index=False)
    Vs.to_csv(os.path.join(P.RESULTS, 'gate_decoder_validation.csv'), index=False)
    V.to_csv(os.path.join(P.RESULTS, 'gate_decoder_validation_sessions.csv'), index=False)
    return dict(compare=C, validation=Vs, validation_sessions=V, reference_stats=S3, new_sessions=Sn, timings=T)
