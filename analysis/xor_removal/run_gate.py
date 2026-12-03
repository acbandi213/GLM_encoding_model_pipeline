"""Gate: reproduce the Fig. 4 three-point across-task numbers with this analysis' code path.

    python -m analysis.xor_removal.run_gate

  1. reference : the notebook's own three_point_job (Fig4_composition.ipynb, extracted by AST), recomputed now.
  2. this path : lib/engine.session_job with the notebook's neuron draws -> must equal the notebook's rows, and the
                 three-point means must be within +-0.01 of the audited values.
  3. decoder   : the batched coding-direction rule against cd_decode on identical trials.
The three-point with this analysis' own 50 draws is reported by run_main (it is a by-product of the main run).
"""
from __future__ import annotations

from analysis.xor_removal.lib import paths as P                             # first

import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from analysis.nulls_labelfree import reuse
from analysis.reuse_separation.lib import gate as RG, labels as LB
from analysis.xor_removal.lib import engine as EN


def _reference_task(tag, mode, seed):                                       # defined here so that workers import lib/paths first
    return RG._reference_task(tag, mode, seed)


def _validate_session(tag, sid):
    return RG._validate_session(tag, sid)


def three_point(S, col='pipe_across'):
    rows = []
    for tag, d in S.groupby('tag', sort=False):
        W = d.pivot(index='sid', columns='set', values=col)[['TD', 'random', 'TI']].dropna()
        rows.append(dict(tag=tag, n=len(W), TD=W.TD.mean(), random=W.random.mean(), TI=W.TI.mean()))
    return pd.DataFrame(rows).set_index('tag')


def compare(ref_stats, mine, label):
    rows = []
    for tag in P.SPECIES:
        ref = ref_stats[(ref_stats.dataset == P.SPECIES[tag]) & (ref_stats.y == 'across_cd')].iloc[0]
        for p in ('TD', 'random', 'TI', 'n'):
            a = RG.AUDITED[(tag, p)]; v = float(mine.loc[tag, p]); tol = 0 if p == 'n' else RG.TOL
            rows.append({'species': tag, 'quantity': 'n sessions' if p == 'n' else f'across {p}', 'audited': a, 'notebook_code': float(ref[p]),
                         label: v, 'diff': v - a, 'pass': abs(v - a) <= tol + 1e-12})
    return pd.DataFrame(rows)


if __name__ == '__main__':
    t0 = time.time(); T = {}
    h = reuse.function_namespace()['_SOURCE_HASH']
    h0 = json.load(open(P.os.path.join(P.STORE, 'sessions', 'meta.json')))['source_hash']
    same = all(h[k] == h0[k] for k in h)
    print(f'paper code hash {h}; hash when the session store and labels were built {({k: h0[k] for k in h})}: {"same" if same else "DIFFERENT"}')

    t = time.time()
    out = Parallel(n_jobs=P.N_JOBS, backend='loky')(delayed(_reference_task)(tg, m, s) for tg in P.SPECIES for m, s in P.SPLITS)
    T3 = pd.concat(out, ignore_index=True); T['reference_s'] = round(time.time() - t, 1)
    S3, _ = RG.reference_stats(T3)

    t = time.time()
    Tp, _ = EN.run(trials='all', store='gate_paper_draws', draws='paper', overwrite=True)
    T['this_path_s'] = round(time.time() - t, 1)
    C = compare(S3, three_point(EN.session_means(Tp)), 'this_path_notebook_draws')

    ref = T3.assign(tag=T3.dataset.map({v: k for k, v in P.SPECIES.items()})).rename(columns={'pop': 'set'})
    M = Tp.merge(ref, on=['tag', 'sid', 'mode', 'seed', 'dir', 'set'], how='outer', indicator=True)
    rowcheck = dict(n_rows=len(M), n_unmatched=int((M._merge != 'both').sum()),
                    max_abs_diff=float(np.nanmax(np.abs(np.r_[M.pipe_across - M.across_cd, M.pipe_within - M.within_cd]))))

    t = time.time()
    jobs = [(tg, s) for tg in P.SPECIES for s in P.sessions(tg)]
    V = pd.DataFrame([o for o in Parallel(n_jobs=P.N_JOBS, backend='loky')(delayed(_validate_session)(tg, s) for tg, s in jobs) if o])
    Vs = V.groupby('tag').agg(n=('sid', 'size'), max_abs_diff_across=('max_abs_diff_across', 'max'), within_new=('within_new', 'mean'),
                              within_cd_decode=('within_cd_decode', 'mean')).reset_index()
    Vs['within_diff'] = Vs.within_new - Vs.within_cd_decode
    T['validate_s'] = round(time.time() - t, 1)

    ok = bool(same and C['pass'].all() and rowcheck['n_unmatched'] == 0 and rowcheck['max_abs_diff'] < 1e-9
              and (Vs.max_abs_diff_across < 1e-9).all() and (Vs.within_diff.abs() <= 0.005).all())
    pd.set_option('display.width', 200)
    print('\n── three-point across (audited | the notebook code, recomputed | this code path with the notebook draws) ──')
    print(C.round(4).to_string(index=False))
    print(f'\nrow check against the notebook rows: {rowcheck}')
    print('\n── decoder validation (batched rule vs cd_decode on identical balanced trials) ──')
    print(Vs.round(5).to_string(index=False))
    print(f'\nGATE {"PASSED" if ok else "FAILED"}   ({time.time() - t0:.0f} s; {T})')
    C.to_csv(P.results('gate_reproduction.csv'), index=False); Vs.to_csv(P.results('gate_decoder_validation.csv'), index=False)
    json.dump(dict(passed=ok, tolerance=RG.TOL, rowcheck=rowcheck, timings=T, source_hash=h, source_hash_same_as_store=same),
              open(P.results('gate_summary.json'), 'w'), indent=1)
    raise SystemExit(0 if ok else 1)
