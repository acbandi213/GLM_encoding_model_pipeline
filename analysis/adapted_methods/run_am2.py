"""AM2 — cross-temporal, cross-task decoding. Entry point.

    python -m analysis.adapted_methods.run_am2 [--smoke] [--species mouse fef] [--sessions SID ...] [--overwrite]
                                               [--jobs N] [--stage compute|stats|plots|all] [--anchor iti|entry]

  compute   one job per session (joblib / loky): maps, FEF targeted tests, mouse summary -> one checkpoint per session in
            ~/scratch/adapted_methods/am2/<species>/<session>.npz; existing checkpoints are kept unless --overwrite
  stats     checkpoints -> results/am2/: session stacks with cluster-mass statistics (maps_<species>_<pair>.npz,
            targeted_fef.npz), session tables, clusters.csv, tests.csv, verdicts.csv, skipped.csv, timing.json
  plots     figures/am2/fig1..fig4 (PDF + PNG), drawn from results/am2/ only

--species and --sessions restrict the compute stage; stats and plots always use every checkpoint that exists.
--smoke runs the two smoke sessions per species and writes under results/smoke, figures/smoke and scratch/smoke.
--anchor entry is the sensitivity run of RUNLOG choice 6: the mouse analyses with "turn" = the frame the animal enters the
turn (T_min 3.5 s) instead of ITI start. It runs the mouse only and writes to am2_entry/ (scratch, results, figures:
Figures 3 and 4), so the primary run is never overwritten.
"""
from __future__ import annotations

import os
import sys

if '--smoke' in sys.argv:                                                   # before lib/paths.py is imported
    os.environ['AM_SMOKE'] = '1'

import argparse                                                             # noqa: E402
import time                                                                 # noqa: E402

from analysis.adapted_methods.lib import paths as P                         # noqa: E402  (first)
from analysis.adapted_methods.lib import am2 as AM                          # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--species', nargs='*', default=list(P.SPECIES), choices=list(P.SPECIES))
    ap.add_argument('--sessions', nargs='*', default=None)
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--jobs', type=int, default=P.N_JOBS)
    ap.add_argument('--stage', default='all', choices=('compute', 'stats', 'plots', 'all'))
    ap.add_argument('--anchor', default=P.MOUSE_ANCHOR, choices=tuple(P.T_MIN_F))
    a = ap.parse_args()
    primary = a.anchor == P.MOUSE_ANCHOR
    P.MOUSE_ANCHOR = a.anchor                                               # the workers get it through session_job
    stages = ('compute', 'stats', 'plots') if a.stage == 'all' else (a.stage,)
    seconds = {}
    if 'compute' in stages:
        t0 = time.time()
        out = AM.compute(a.species if primary else ['mouse'], a.sessions, a.jobs, a.overwrite)
        if not all(o['resumed'] for o in out):                              # a pure resume keeps the recorded wall time
            seconds['compute'] = time.time() - t0
        for o in out:
            print(f"  {o['tag']:5s} {o['sid']:22s} {o['seconds']:7.1f} s{'  (checkpoint kept)' if o['resumed'] else ''}", flush=True)
    if 'stats' in stages:
        t0 = time.time()
        n = AM.collect(a.jobs)
        T = AM.tests()
        V = AM.verdicts(T)
        seconds['stats'] = time.time() - t0
        print('rows written:', n, '| tests:', len(T), flush=True)
        print(V[['id', 'verdict', 'deciding_number']].to_string(index=False), flush=True)
    if 'plots' in stages:
        from analysis.adapted_methods.lib import plots_am2 as PL
        t0 = time.time()
        for fn in PL.FIGURES if primary else PL.MOUSE_FIGURES:
            print('figure:', fn(), flush=True)
        seconds['plots'] = time.time() - t0
    tm = AM.write_timing(seconds, a.jobs)
    print('seconds per stage:', {k: round(v, 1) for k, v in tm['stage_seconds'].items()}, '| per session:',
          {k: round(v['mean'], 1) for k, v in tm['summary'].items()},
          f"| projected compute wall time, full run, 20 workers: {tm['projected_compute_wall_seconds_20_workers']:.0f} s", flush=True)


if __name__ == '__main__':
    main()
