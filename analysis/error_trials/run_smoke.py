"""Smoke test on 2 sessions: Phases 2-4 engine, timing and projected full runtime.   python -m analysis.error_trials.run_smoke"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import psutil

from analysis.error_trials.lib import paths as P, engine as E
from analysis.reuse_separation.lib import data as RSD

if __name__ == '__main__':
    os.makedirs(os.path.join(P.RESULTS, 'smoke'), exist_ok=True)
    pd.set_option('display.width', 250)
    G, secs = [], {}
    for sid in P.SMOKE:
        r0 = P.rss_gb(); t1 = time.time()
        _, _, n = E.unit(sid, RSD.sessions('mouse').index(sid), 0, 0)          # one unit, in this process
        one = time.time() - t1
        g, N, dt = E.session_job(sid, store='smoke', overwrite=True)
        kids = sum(c.memory_info().rss for c in psutil.Process().children(recursive=True)) / 2 ** 30
        secs[sid] = dt; G.append(g)
        e = RSD.load('mouse', sid, cache=False)
        print(f'{sid}: {len(e["group"])} choice neurons, reader n = {n}; one unit {one:.1f} s; session {dt:.1f} s at {P.N_JOBS} workers; RSS {r0:.2f} -> {P.rss_gb():.2f} GB (+ workers {kids:.2f} GB)', flush=True)
        # checks
        d = g[(g.reader == 'TI') & (g['mode'] == 'within')]
        assert ((d.cue == d.turn) == d.correct).all()
        with np.errstate(invalid='ignore'):
            N['idx'] = np.clip(N.sel_err * np.sign(N.sel_cor) / N.sel_cor.abs(), -2, 2)
        print('   per-neuron index (mean over units), by label-half class:', N.groupby('cls_label').idx.mean().round(3).to_dict())
    G = pd.concat(G, ignore_index=True)
    A = E.accuracies(G); A.to_csv(os.path.join(P.RESULTS, 'smoke', 'accuracies.csv'), index=False)
    A['reader'] = pd.Categorical(A.reader, P.READERS)
    print(A.sort_values(['mode', 'sid', 'task', 'reader'])[['mode', 'sid', 'task', 'reader', 'n_reader', 'acc_correct', 'acc_error', 'action_index', 'n_correct', 'n_error', 'n_error_min_side']].round(3).to_string(index=False))
    sizes = {s: len(RSD.load('mouse', s, cache=False)['group']) for s in RSD.sessions('mouse')}
    rate = np.mean([secs[s] / sizes[s] for s in P.SMOKE])
    print(f'\nprojected full run (39 sessions, scaled by number of choice neurons): {rate * sum(sizes.values()) / 60:.1f} min at {P.N_JOBS} workers')
