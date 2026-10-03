"""Phase 1 gate on the laptop: the Fig. 4 three-point numbers, reproduced with the loaders, labels and subset code that
Items 1-2 use (the local session store, the per-split label tables, the decode-half rule).

The checks are the ones of analysis/reuse_separation/lib/gate.py, run here one session at a time (no parallelism over
sessions):
  reference    the notebook's own three_point_job (extracted by AST from Fig4_composition.ipynb) on the local store
  paper draws  the session engine of analysis/reuse_separation/lib/geometry.py with the notebook's own neuron draws
               (isolates the code path from Monte-Carlo noise; must equal the reference row by row)
  own draws    the same engine with 50 independent draws per subset (the draw code Item 2 builds on)
  decoder      the batched coding-direction rule (used for task decoding in Item 2) against the paper's cd_decode
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from analysis.ti_td_profile.lib import paths as P
from analysis.reuse_separation.lib import data as RSD, gate as RSG, geometry as G, labels as LB

COLS = ['pipe_within', 'pipe_across', 'pipe_cos', 'ccgp_choice', 'wt_choice']


def _serial(fn, jobs, what):
    """Run fn(*job) over jobs one at a time; time the first job and print the projected total."""
    out, t0 = [], time.time()
    for i, j in enumerate(jobs):
        t1 = time.time()
        out.append(fn(*j)); RSD._CACHE.clear()
        if i == 0:
            print(f'  {what}: first job {time.time() - t1:.1f} s -> projected {(time.time() - t1) * len(jobs) / 60:.1f} min for {len(jobs)} jobs; '
                  f'RSS {P.rss_gb():.2f} GB', flush=True)
    print(f'  {what}: {time.time() - t0:.0f} s; RSS {P.rss_gb():.2f} GB', flush=True)
    return out, time.time() - t0


def run():
    T = {}
    t = time.time(); LB.build_all(); T['labels_s'] = time.time() - t
    print(f'  label tables (10 splits x 2 species): {T["labels_s"]:.0f} s', flush=True)

    f = P.scratch('store', 'gate', 'reference_three_point.parquet')
    if os.path.exists(f):
        T3 = pd.read_parquet(f)
    else:
        out, T['reference_s'] = _serial(RSG._reference_task, [(t_, m, s) for t_ in P.SPECIES for m, s in P.SPLITS], 'reference (notebook code)')
        T3 = pd.concat(out, ignore_index=True); T3.to_parquet(f)
    S3, _ = RSG.reference_stats(T3)

    jobs = [(t_, s) for t_ in P.SPECIES for s in RSD.sessions(t_)]
    out, T['paper_draws_s'] = _serial(lambda t_, s: G.session_job(t_, s, 'decode', store='gate_paper_draws', draws='paper'), jobs, 'engine, notebook draws')
    Tp = pd.concat([o for o in out if len(o)], ignore_index=True)
    out, T['own_draws_s'] = _serial(lambda t_, s: G.session_job(t_, s, 'decode', only=('TI', 'TD', 'random'), store='gate'), jobs, 'engine, 50 own draws')
    Tn = pd.concat([o for o in out if len(o)], ignore_index=True)
    out, T['validate_s'] = _serial(RSG._validate_session, jobs, 'decoder validation')
    V = pd.DataFrame([o for o in out if o])
    Vs = V.groupby('tag').agg(n=('sid', 'size'), max_abs_diff_across=('max_abs_diff_across', 'max'),
                              within_new=('within_new', 'mean'), within_cd_decode=('within_cd_decode', 'mean')).reset_index()
    Vs['within_diff'] = Vs.within_new - Vs.within_cd_decode

    C = RSG.compare(S3, G.session_means(Tp, cols=COLS), G.session_means(Tn, cols=COLS))
    ref = T3.assign(tag=T3.dataset.map({v: k for k, v in P.SPECIES.items()})).rename(columns={'pop': 'set'})
    M = Tp.merge(ref, on=['tag', 'sid', 'mode', 'seed', 'dir', 'set'], how='outer', indicator=True)
    T['rowcheck'] = dict(n_rows=len(M), n_unmatched=int((M._merge != 'both').sum()),
                         max_abs_diff=float(np.nanmax(np.abs(np.r_[M.pipe_across - M.across_cd, M.pipe_within - M.within_cd]))))
    os.makedirs(P.RESULTS, exist_ok=True)
    C.to_csv(os.path.join(P.RESULTS, 'gate_reproduction.csv'), index=False)
    Vs.to_csv(os.path.join(P.RESULTS, 'gate_decoder_validation.csv'), index=False)
    return dict(compare=C, validation=Vs, timings=T)
