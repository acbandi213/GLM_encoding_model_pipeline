"""Phase 1 — reproduction gate, and the validation of this analysis' own code path.

  reference()        the notebook's own three_point_job (Fig4_composition.ipynb, extracted by AST) on all 10 splits x 2
                     directions -> three_point_stats. This is the audited Figure 4 number, recomputed.
  group_level()      the paper's cd_decode on the whole choice / direction group, decode half, per-task z-score, all 20
                     split-directions (reuse_separation.lib.geometry.session_job) -> within / across / cosine.
  fig2()             the Figure 2 all-neuron population numbers and axis cosine (setup_fig2.py + pg_alignment), read-only.
  new_path()         THIS analysis' code path (shared cache, canonical split, lib/readout.py):
                       rowcheck   with the notebook's own neuron draws on split 7, labels A -> decode B, against the
                                  notebook's rows of that split-direction (must be identical)
                       own        with this analysis' own 50 draws (the numbers the new analyses inherit)
  readout_check()    lib/readout.single against cd_decode on identical data, every session.

All job functions live in this module so that loky workers import lib/paths.py first.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from analysis.adapted_methods.lib import paths as P
from analysis.adapted_methods.lib import cache as CA, labels as LB, readout as RO, subsets as SU
from analysis.nulls_labelfree import reuse
from analysis.reuse_separation.lib import gate as RG, geometry as G

AUDITED = {('mouse', 'three-point across TD'): 0.548, ('mouse', 'three-point across random'): 0.808, ('mouse', 'three-point across TI'): 0.908,
           ('mouse', 'three-point n sessions'): 35, ('fef', 'three-point across TD'): 0.321, ('fef', 'three-point across random'): 0.580,
           ('fef', 'three-point across TI'): 0.778, ('fef', 'three-point n sessions'): 17,
           ('mouse', 'population within (Fig 2, all neurons)'): 0.90, ('mouse', 'population across (Fig 2, all neurons)'): 0.83,
           ('fef', 'population within (Fig 2, all neurons)'): 0.85, ('fef', 'population across (Fig 2, all neurons)'): 0.63,
           ('mouse', 'coding-direction cosine (Fig 2, all neurons)'): 0.40, ('fef', 'coding-direction cosine (Fig 2, all neurons)'): 0.14}
GROUP_REF = {('mouse', 'group within'): 0.9215, ('mouse', 'group across'): 0.8731, ('mouse', 'group cosine'): 0.6220, ('mouse', 'group n sessions'): 37,
             ('fef', 'group within'): 0.8776, ('fef', 'group across'): 0.6471, ('fef', 'group cosine'): 0.2277, ('fef', 'group n sessions'): 21}
TOL = 0.01


# ═══ the notebook's own code ═════════════════════════════════════════════════════════════════════════════════════════
def _reference_task(tag, mode, seed):
    return RG._reference_task(tag, mode, seed)


def reference(n_jobs=P.N_JOBS):
    out = Parallel(n_jobs=n_jobs, backend='loky')(delayed(_reference_task)(t, m, s) for t in P.SPECIES for m, s in P.SPLITS)
    T3 = pd.concat(out, ignore_index=True)
    S3, COMP3 = RG.reference_stats(T3)
    return T3, S3, COMP3


def _group_task(tag, sid):
    return G.session_job(tag, sid, 'decode', only=('full',), store='gate_full', overwrite=True, n_draws=5)


def group_level(n_jobs=P.N_JOBS):
    jobs = [(t, s) for t in P.SPECIES for s in P.RSD.sessions(t)]
    out = Parallel(n_jobs=n_jobs, backend='loky')(delayed(_group_task)(t, s) for t, s in jobs)
    T = pd.concat([o for o in out if len(o)], ignore_index=True)
    S = T.groupby(['tag', 'sid', 'animal'], as_index=False)[['pipe_within', 'pipe_across', 'pipe_cos']].mean()
    return T, S


def fig2():
    """Figure 2 numbers per session through the paper's own setup (loads the 26 GB pickle; ~1 min, ~66 GB RAM peak)."""
    ns2 = reuse.load_fig2()
    rows = []
    for tag in ('mouse', 'fef'):
        Pg = ns2['PG'][tag]
        sess = Pg['sess'][['session', 'animal', 'within', 'across']].copy()
        al = ns2['pg_session_level'](ns2['pg_alignment'](Pg['units']))[['session', 'cos_across', 'cos_within', 'cos_full']]
        sess = sess.merge(al, on='session', how='left'); sess['species'] = tag
        rows.append(sess)
    h = dict(ns2['_SOURCE_HASH'])
    del ns2
    return pd.concat(rows, ignore_index=True), h


# ═══ this analysis' code path (shared cache, canonical split) ════════════════════════════════════════════════════════
def decode_half(c):
    """Decode-half window response of the pipeline's decode window, per-task z-scored (the pipeline's convention)."""
    X, _ = CA.epoch(c, 'fig3f' if c['tag'] == 'mouse' else 'move')
    m = c['decode']
    y, ctx = c['y'][m], c['ctx'][m]
    return RO.ztask(X[m], ctx), y, ctx


def _new_task(tag, sid, n_draws):
    c = CA.load(tag, sid, memo=False)
    Z, y, ctx = decode_half(c)
    n = Z.shape[1]
    ns = LB.ns()
    out = dict(tag=tag, sid=sid, animal=c['animal'], n_group=n, n_TI=int((c['n_cls'] == 'TI').sum()), n_TD=int((c['n_cls'] == 'TD').sum()),
               decodable=bool(RO.can_decode(y, ctx, P.MIN_PER)))
    if not out['decodable']:
        return out, []
    # the readout itself against cd_decode, whole group
    mine, ref = RO.single(Z, y, ctx, seed=42), ns['cd_decode'](Z, y, ctx, seed=42)
    if mine and ref:
        out.update(full_within=mine['within_cd'], full_across=mine['across_cd'], full_cos=mine['cos_cd'],
                   d_within=abs(mine['within_cd'] - ref['within_cd']), d_across=abs(mine['across_cd'] - ref['across_cd']),
                   d_cos=abs(mine['cos_cd'] - ref['cos_cd']))
    lab = P.RSL.session_labels(tag, sid, P.SPLIT_MODE, P.SPLIT_SEED, n)[P.LABEL_HALF]
    assert np.array_equal(lab['cls'], c['n_cls']), f'{sid}: cached labels differ from the label table'
    rows = []
    # (a) the notebook's draws on this split-direction -> must equal the notebook's rows
    for name, cols in G.paper_three_point_sets(lab, np.arange(n), P.SPLIT_SEED, P.RSD.sessions(tag).index(sid)).items():
        r = ns['_mean_res']([RO.single(Z[:, cols[i]], y, ctx, seed=42 + i) for i in range(len(cols))])
        if r:
            rows.append(dict(tag=tag, sid=sid, set=name, draws='paper', within=r['within_cd'], across=r['across_cd'], cos=r['cos_cd']))
    # (b) this analysis' own draws
    sets, qual = SU.draw(c, SU.rng_for(tag, sid, 1), n_draws, kinds=('TI', 'TD', 'random', 'matchTD'))
    for name, cols in sets.items():
        r = ns['_mean_res']([RO.single(Z[:, cols[i]], y, ctx, seed=42 + i) for i in range(len(cols))])
        if r:
            rows.append(dict(tag=tag, sid=sid, set=name, draws='own', within=r['within_cd'], across=r['across_cd'], cos=r['cos_cd'],
                             **{f'q_{k}': v for k, v in qual[name].items()}))
    return out, rows


def new_path(n_jobs=P.N_JOBS, n_draws=P.N_DRAWS_WINDOW):
    jobs = [(t, s) for t in P.SPECIES for s in P.RSD.sessions(t)]
    out = Parallel(n_jobs=n_jobs, backend='loky')(delayed(_new_task)(t, s, n_draws) for t, s in jobs)
    S = pd.DataFrame([o[0] for o in out]); R = pd.DataFrame([r for o in out for r in o[1]])
    return S, R


def rowcheck(R, T3):
    """This code path with the notebook's draws against the notebook's own rows of split 7, direction A>B."""
    ref = T3[(T3['mode'] == P.SPLIT_MODE) & (T3.seed == P.SPLIT_SEED) & (T3['dir'] == f'{P.LABEL_HALF}>{P.DECODE_HALF}')].copy()
    ref['tag'] = ref.dataset.map({v: k for k, v in P.SPECIES.items()})
    ref = ref.rename(columns={'pop': 'set'})[['tag', 'sid', 'set', 'across_cd', 'within_cd']]
    M = R[R.draws == 'paper'].merge(ref, on=['tag', 'sid', 'set'], how='outer', indicator=True)
    both = M[M._merge == 'both']
    return dict(n_rows=len(M), n_unmatched=int((M._merge != 'both').sum()),
                max_abs_diff_across=float(np.abs(both.across - both.across_cd).max()) if len(both) else np.nan,
                max_abs_diff_within=float(np.abs(both.within - both.within_cd).max()) if len(both) else np.nan), M


def three_point(R, draws, col='across'):
    rows = []
    for tag, d in R[R.draws == draws].groupby('tag', sort=False):
        W = d.pivot(index='sid', columns='set', values=col)
        W3 = W[['TD', 'random', 'TI']].dropna()
        row = dict(tag=tag, n=len(W3), TD=W3.TD.mean(), random=W3.random.mean(), TI=W3.TI.mean())
        if 'matchTD' in W:
            row['matchTD'] = W.loc[W3.index, 'matchTD'].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def timed(fn, *a, **k):
    t = time.time(); r = fn(*a, **k)
    return r, time.time() - t
