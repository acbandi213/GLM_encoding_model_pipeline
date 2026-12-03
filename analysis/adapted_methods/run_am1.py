"""AM1 — label-free test of the continuum (lib/am1.py holds the computation, lib/plots_am1.py the figures).

    python -m analysis.adapted_methods.run_am1 [--smoke] [--species mouse fef] [--sessions SID ...] [--overwrite]
                                               [--jobs N] [--stage compute|stats|plots|all]

  compute   stage 1, parallel over sessions: response vectors of every choice neuron on the decode half and the
            session-level companions; one checkpoint per session (scratch/am1/<species>/<session>.npz), resumed unless
            --overwrite.
  stats     stage 2, one species at a time on the pooled neurons: the index tests, ePAIRS, the mixture sweep and the
            cluster-index tests (null draws and mixture fits use the workers); then the exploratory stability check of
            the clusters (refits at the selected k, k beyond the range; its own checkpoint) and every table of
            results/am1/. A species that is not in --species keeps its rows: its pooled result is read back from its
            checkpoint.
  plots     the five figures, drawn from results/am1/ only.

The timing line ends with a projection of the full run at 20 workers (also in results/am1/timing.json).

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
import pandas as pd                                                         # noqa: E402
from joblib import Parallel, delayed                                        # noqa: E402

from analysis.adapted_methods.lib import am1 as A, cache as CA              # noqa: E402


def _job(tag, sid, overwrite):
    try:
        return A.session_job(tag, sid, overwrite)
    except Exception as exc:                                                # noqa: BLE001
        return dict(tag=tag, sid=sid, seconds=np.nan, error=f'{type(exc).__name__}: {exc}')


def _projection(per, pooled, jobs):
    """Rough projection of the full run at P.N_JOBS workers from the timings at hand (pooled: seconds of every pooled
    step per species, jobs: the workers they were measured with). Stage 1 scales with the number of sessions. In the
    pooled stage the ePAIRS null draws scale with the square of the number of neurons; the index and mixture steps scale
    linearly (the mixtures also with the number of initialisations, which a smoke test cuts)."""
    out = {}
    for tag, sec in pooled.items():
        count = lambda ss: sum(int(np.load(P.cache_file(tag, s), allow_pickle=False)['n_cls'].size) for s in ss if CA.exists(tag, s))
        full = P.RSD.sessions(tag)
        n_full, n_here = count(full), count(per.get(tag, {}))
        if not n_here:
            continue
        ratio, inits = n_full / n_here, A.N_INIT[0] / A.n_init()[0]
        stage1 = float(np.mean(list(per[tag].values()))) * len(full) / P.N_JOBS
        stage2 = (sec['epairs'] * ratio ** 2 + sec['index'] * ratio + sec['clusters'] * ratio * inits) * jobs[tag] / P.N_JOBS
        out[tag] = dict(sessions=len(full), neurons=n_full, stage1_seconds=stage1, pooled_seconds=stage2, total_seconds=stage1 + stage2)
    return out


def _timing(species, sids, n_jobs, wall):
    """results/am1/timing.json: seconds of every session job and of the pooled stage (both from the checkpoints, so a
    resumed run does not change them), the wall time of each stage in this invocation (short when resumed), and the
    projection of the full run at P.N_JOBS workers."""
    f = P.results('am1', 'timing.json')
    T = json.load(open(f)) if os.path.exists(f) else {}
    per = T.get('per_session_seconds', {})
    for tag in species:
        per[tag] = {sid: float(np.load(P.scratch('am1', tag, sid + '.npz'))['seconds']) for sid in sids[tag]
                    if os.path.exists(P.scratch('am1', tag, sid + '.npz'))}
    T.update(smoke=P.smoke(), n_jobs=n_jobs, per_session_seconds=per,
             mean_seconds_per_session={t: float(np.mean(list(v.values()))) for t, v in per.items() if v},
             wall_seconds_this_invocation=wall)
    s = P.results('am1', 'summary.json')
    if os.path.exists(s):
        summ = json.load(open(s))
        T['pooled_seconds'] = {t: v['seconds'] for t, v in summ.items()}
        T['projected_full_run_seconds'] = _projection(per, T['pooled_seconds'], {t: v['n_jobs'] for t, v in summ.items()})
    with open(f, 'w') as fh:
        json.dump(T, fh, indent=1)
    return T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--species', nargs='*', default=['mouse', 'fef'], choices=['mouse', 'fef'])
    ap.add_argument('--sessions', nargs='*', default=None)
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--jobs', type=int, default=P.N_JOBS)
    ap.add_argument('--stage', choices=['compute', 'stats', 'plots', 'all'], default='all')
    a = ap.parse_args()
    sids = {t: [s for s in P.sessions(t) if (a.sessions is None or s in a.sessions) and CA.exists(t, s)] for t in a.species}
    wall = {}

    if a.stage in ('compute', 'all'):
        t0 = time.time()
        jobs = [(t, s) for t in a.species for s in sids[t]]
        out = Parallel(n_jobs=min(a.jobs, max(len(jobs), 1)), backend='loky')(delayed(_job)(t, s, a.overwrite) for t, s in jobs)
        wall['compute'] = time.time() - t0
        D = pd.DataFrame(out)
        print(D.to_string(index=False))
        print(f'stage 1: {len(jobs)} sessions, wall {wall["compute"]:.1f} s; errors: {int(D.error.notna().sum()) if "error" in D else 0}')

    if a.stage in ('stats', 'all'):
        t0 = time.time()
        RR = {t: A.pooled(t, sids[t], n_jobs=a.jobs, overwrite=a.overwrite) if t in a.species and sids[t] else A.stored(t) for t in ('mouse', 'fef')}
        for t, R in RR.items():                                             # exploratory: refits at the selected k, k beyond the range (own checkpoint)
            if R is not None:
                R['stability'] = A.stability(t, R['sids'], R, n_jobs=a.jobs, overwrite=a.overwrite and t in a.species)
        tests, verdicts = A.write_tables(RR)
        wall['stats'] = time.time() - t0
        pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 70)
        cols = ['test_id', 'primary', 'species', 'n', 'mean_a', 'mean_b', 'effect', 'p', 'sess_n', 'sess_effect', 'sess_ci_lo', 'sess_ci_hi', 'p_wilcoxon', 'frac_sessions']
        print(tests[cols].to_string(index=False, float_format=lambda v: f'{v:.4g}'))
        print(verdicts.drop(columns=['prediction', 'rule', 'rule_v1']).to_string(index=False))
        print(f'stage 2: wall {wall["stats"]:.1f} s; pooled seconds {({t: R["seconds"] for t, R in RR.items() if R is not None})}')

    if a.stage in ('plots', 'all'):
        t0 = time.time()
        from analysis.adapted_methods.lib import plots_am1 as PL
        for f in PL.make_all():
            print(f)
        wall['plots'] = time.time() - t0

    T = _timing(a.species, sids, a.jobs, wall)
    print('timing:', json.dumps({k: T[k] for k in ('mean_seconds_per_session', 'pooled_seconds', 'wall_seconds_this_invocation') if k in T}))
    for tag, p in T.get('projected_full_run_seconds', {}).items():
        print(f'projected full run, {P.SPECIES_LABEL[tag]} at {P.N_JOBS} workers: {p["sessions"]} sessions, {p["neurons"]} neurons; stage 1 '
              f'{p["stage1_seconds"]:.0f} s + pooled stage {p["pooled_seconds"]:.0f} s = {p["total_seconds"] / 60:.1f} min')


if __name__ == '__main__':
    main()
