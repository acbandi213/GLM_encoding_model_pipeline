"""AM4 — order of task-specific and shared choice signals, and single-trial lead-lag.

    python -m analysis.adapted_methods.run_am4 [--smoke] [--species mouse fef] [--sessions SID ...] [--overwrite]
                                               [--jobs N] [--stage compute|stats|plots|all]

  compute   one job per session (joblib / loky; one session in memory per worker): lib/am4.py: session_job. Checkpoint
            ~/scratch/adapted_methods/am4/<species>/<session>.npz; a session with a checkpoint is skipped unless
            --overwrite. Seconds per session are stored in the checkpoint and collected in results/am4/timing.json.
            A session that raises does not stop the run: it is printed here and listed in skipped.csv by the stats stage.
  stats     every checkpoint of the species in scope -> results/am4/ (session tables, skipped.csv, tests.csv,
            verdicts.csv, arrays for the figures). --sessions restricts the compute stage only.
  plots     results/am4/ -> figures/am4/fig1..fig5 (PDF and PNG).

--smoke runs the two smoke sessions per species and writes under results/smoke, figures/smoke and scratch/smoke.
"""
from __future__ import annotations

import os
import sys

if '--smoke' in sys.argv:                                                   # before lib/paths.py is imported
    os.environ['AM_SMOKE'] = '1'

import argparse                                                             # noqa: E402
import json                                                                 # noqa: E402
import time                                                                 # noqa: E402

from analysis.adapted_methods.lib import paths as P                         # noqa: E402  (first: pins the BLAS threads)
import numpy as np                                                          # noqa: E402
from joblib import Parallel, delayed                                        # noqa: E402

from analysis.adapted_methods.lib import am4 as A                           # noqa: E402
from analysis.adapted_methods.lib import cache as CA                        # noqa: E402


def compute(species, sessions, overwrite, n_jobs):
    jobs = [(t, s) for t in species for s in P.sessions(t) if (not sessions or s in sessions) and CA.exists(t, s)]
    jobs.sort(key=lambda j: -os.path.getsize(P.cache_file(*j)))            # largest sessions first
    t0 = time.time()
    out = Parallel(n_jobs=n_jobs, backend='loky', verbose=5)(delayed(A.session_job)(t, s, overwrite) for t, s in jobs)
    return out, time.time() - t0


def timing(species, n_jobs, wall=None):
    """Seconds per session from the checkpoints, by species, and the projected wall time of the full run."""
    T = {'per_session': {}, 'summary': {}}
    for tag in species:
        sec = {}
        for sid in P.sessions(tag):
            f = A.checkpoint(tag, sid)
            if os.path.exists(f):
                sec[sid] = float(json.loads(str(np.load(f)['tables']))['meta']['seconds'])
        T['per_session'][tag] = sec
        if sec:
            v = np.array(list(sec.values()))
            T['summary'][tag] = dict(n=len(v), mean_s=float(v.mean()), median_s=float(np.median(v)), max_s=float(v.max()), total_s=float(v.sum()))
    full = {tag: len(P.RSD.sessions(tag)) for tag in species}
    cpu = sum(T['summary'][tag]['mean_s'] * full[tag] for tag in T['summary'])
    T['projection'] = dict(n_sessions_full=full, workers=20, projected_cpu_s=cpu,
                           projected_wall_s=max(cpu / 20, max((T['summary'][t]['max_s'] for t in T['summary']), default=0.0)),
                           note='mean seconds per session of the sessions run x all sessions of the species / 20 workers')
    if wall is not None:
        T['this_run'] = dict(wall_s=wall, n_jobs=n_jobs, smoke=P.smoke())
    with open(P.results(A.AM, 'timing.json'), 'w') as fh:
        json.dump(T, fh, indent=1)
    return T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--species', nargs='*', default=list(P.SPECIES), choices=list(P.SPECIES))
    ap.add_argument('--sessions', nargs='*', default=None)
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--jobs', type=int, default=P.N_JOBS)
    ap.add_argument('--stage', choices=('compute', 'stats', 'plots', 'all'), default='all')
    a = ap.parse_args()
    wall = None
    if a.stage in ('compute', 'all'):
        out, wall = compute(a.species, a.sessions, a.overwrite, a.jobs)
        failed = [o for o in out if 'error' in o]
        print(f'compute: {len(out)} sessions ({sum(o["cached"] for o in out)} from checkpoints, {len(failed)} failed) in {wall:.0f} s')
        for o in failed:
            print(f'  FAILED {o["tag"]} {o["sid"]}: {o["error"]}')
    if a.stage in ('compute', 'stats', 'all'):
        T = timing(a.species, a.jobs, wall)
        print(json.dumps(dict(T['summary'], projection=T['projection']), indent=1))
    if a.stage in ('stats', 'all'):
        import pandas as pd
        pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 110); pd.set_option('display.max_rows', 200)
        Tst, V = A.stats(tuple(a.species))
        print(Tst[Tst.primary][['id', 'species', 'n', 'mean_a', 'mean_b', 'effect', 'ci_lo', 'ci_hi', 'p', 'frac_sessions']].to_string(index=False))
        print(V[['id', 'verdict', 'deciding_number']].to_string(index=False))
    if a.stage in ('plots', 'all'):
        from analysis.adapted_methods.lib import plots_am4 as PL
        for f in PL.all_figures():
            print('figure', f)


if __name__ == '__main__':
    main()
