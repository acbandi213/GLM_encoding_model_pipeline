"""Phase 1 gate: the Fig. 4 three-point across-task numbers (TD / random / TI), recomputed today from the local session
store with the loaders, labels, halves and decoder this analysis reuses (analysis/reuse_separation/lib/geometry.py), into
this analysis' own scratch (earlier checkpoints are not read for the numbers and not overwritten).

  paper draws   the engine with the notebook's own 5 neuron draws per set (must reproduce the audited numbers)
  own draws     the engine with 50 independent draws per set
  row check     the paper-draw rows against the notebook-code rows cached on 2026-10-03 (read only)

    python -m analysis.task_ccgp.run_gate"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

from analysis.task_ccgp.lib import paths as P
from analysis.reuse_separation.lib import paths as RSP, data as RSD, gate as RSG, geometry as G

COLS = ['pipe_within', 'pipe_across', 'pipe_cos', 'ccgp_choice', 'wt_choice']

if __name__ == '__main__':
    t0 = time.time(); os.makedirs(P.RESULTS, exist_ok=True)
    RSP.SCRATCH = P.scratch('gate_store')                         # outputs of the reused engine land here (inputs: the session store)
    jobs = [(t, s) for t in P.TP.SPECIES for s in RSD.sessions(t)]
    out = {}
    for name, kw in (('paper', dict(store='gate_paper_draws', draws='paper')), ('own', dict(only=('TI', 'TD', 'random'), store='gate'))):
        t1 = time.time(); rows = []
        for i, (t, s) in enumerate(jobs):
            t2 = time.time(); rows.append(G.session_job(t, s, 'decode', **kw)); RSD._CACHE.clear()
            if i == 0:
                print(f'  {name} draws: first session {time.time() - t2:.1f} s -> projected {(time.time() - t2) * len(jobs) / 60:.1f} min; RSS {P.rss_gb():.2f} GB', flush=True)
        out[name] = pd.concat([r for r in rows if len(r)], ignore_index=True)
        print(f'  {name} draws: {time.time() - t1:.0f} s; RSS {P.rss_gb():.2f} GB', flush=True)
    Sp, So = (G.session_means(out[k], cols=COLS) for k in ('paper', 'own'))
    tp, to = RSG.three_point_table(Sp).set_index('tag'), RSG.three_point_table(So).set_index('tag')
    rows = []
    for tag in ('mouse', 'fef'):
        for p in ('TD', 'random', 'TI', 'n'):
            a = RSG.AUDITED[(tag, p)]; tol = 0 if p == 'n' else RSG.TOL
            rows.append(dict(species=tag, quantity='n sessions' if p == 'n' else f'three-point across {p}', target=a,
                             paper_draws=float(tp.loc[tag, p]), own_50_draws=float(to.loc[tag, p]),
                             diff_paper_draws=float(tp.loc[tag, p]) - a, diff_50_draws=float(to.loc[tag, p]) - a,
                             pass_paper_draws=abs(float(tp.loc[tag, p]) - a) <= tol + 1e-12, pass_50_draws=abs(float(to.loc[tag, p]) - a) <= tol + 1e-12))
    C = pd.DataFrame(rows); C.to_csv(os.path.join(P.RESULTS, 'gate_reproduction.csv'), index=False)
    pd.set_option('display.width', 200); print(C.round(4).to_string(index=False))
    f = os.path.join(P.STORE, 'gate', 'reference_three_point.parquet'); rc = {}
    if os.path.exists(f):
        T3 = pd.read_parquet(f)
        ref = T3.assign(tag=T3.dataset.map({v: k for k, v in P.TP.SPECIES.items()})).rename(columns={'pop': 'set'})
        M = out['paper'].merge(ref, on=['tag', 'sid', 'mode', 'seed', 'dir', 'set'], how='outer', indicator=True)
        rc = dict(n_rows=len(M), n_unmatched=int((M._merge != 'both').sum()),
                  max_abs_diff=float(np.nanmax(np.abs(np.r_[M.pipe_across - M.across_cd, M.pipe_within - M.within_cd]))))
        print('row check against the notebook-code rows:', rc)
    ok = bool(C.pass_paper_draws.all())
    print(f'GATE {"PASSED" if ok else "FAILED"} on the notebook draws; 50 own draws within tolerance: {bool(C.pass_50_draws.all())} ({time.time() - t0:.0f} s; RSS {P.rss_gb():.2f} GB)')
    json.dump(dict(passed=ok, pass_50_draws=bool(C.pass_50_draws.all()), wall_s=round(time.time() - t0, 1), rowcheck=rc), open(os.path.join(P.RESULTS, 'gate_summary.json'), 'w'), indent=1)
