"""AM3 - how readouts weight the continuum (computation in lib/am3.py, figures in lib/plots_am3.py).

    python -m analysis.adapted_methods.run_am3 [--smoke] [--species mouse fef] [--sessions SID ...] [--overwrite]
                                               [--jobs N] [--stage compute|stats|plots|all]

  compute   one joblib job per session -> ~/scratch/adapted_methods/am3/<species>/<session>.npz (resumed unless
            --overwrite; --species / --sessions restrict this stage only)
  stats     every checkpoint of both species -> results/am3/: neurons.csv.gz, sessions.csv, accuracy.csv, curves.csv,
            lowess.csv, time_<species>.npz, time_clusters.csv, tests.csv, verdicts.csv, skipped.csv, timing.json, meta.json
  plots     figures/am3/fig1..fig5 (PDF + PNG), from the results files only

--smoke runs the two smoke sessions per species and writes under results/smoke, figures/smoke and scratch/smoke.
"""
from __future__ import annotations

import os
import sys

if '--smoke' in sys.argv:                                                   # before lib/paths.py is imported
    os.environ['AM_SMOKE'] = '1'

from analysis.adapted_methods.lib import paths as P                         # noqa: E402  (first)

import argparse                                                             # noqa: E402
import json                                                                 # noqa: E402
import time                                                                 # noqa: E402

import numpy as np                                                          # noqa: E402
import pandas as pd                                                         # noqa: E402

from analysis.adapted_methods.lib import am3 as A                           # noqa: E402


def compute(a):
    jobs = [(t, s) for t in a.species for s in P.sessions(t) if not a.sessions or s in a.sessions]
    t0 = time.time()
    out = A.compute(jobs, n_jobs=a.jobs, overwrite=a.overwrite)
    for o in out:
        print(f"  {o['tag']:5s} {o['sid']:22s} {o['seconds']:7.1f} s{'  (checkpoint)' if o['cached'] else ''}")
    print(f'compute: {len(jobs)} sessions, {time.time() - t0:.0f} s wall at {a.jobs} workers')


def stats(a):
    t0 = time.time()
    cks = A.load_all()
    if not cks:
        raise SystemExit('no AM3 checkpoint found; run --stage compute first')
    res = lambda name: P.results(A.AM, name)
    parts = [A.derive(k) for k in cks]
    N = pd.concat([p[0] for p in parts], ignore_index=True)
    S = pd.DataFrame([r for p in parts for r in p[1]])
    N.to_csv(res('neurons.csv.gz'), index=False, float_format='%.5g')
    S.to_csv(res('sessions.csv'), index=False)
    A.skipped(cks).to_csv(res('skipped.csv'), index=False)
    if len(S):                                                              # how well every readout works, and in how many sessions
        acc = S[S.acc.notna()].assign(above=lambda d: d.acc_p < A.ALPHA).groupby(['tag', 'window', 'readout', 'kind'], sort=False).agg(
            n=('acc', 'size'), acc=('acc', 'mean'), acc_sem=('acc', 'sem'), acc_min=('acc', 'min'), acc_task1=('acc_t1', 'mean'),
            acc_task2=('acc_t2', 'mean'), null_95th=('acc_null95', 'mean'), n_above_null=('above', 'sum'),
            train_trials_median=('ntr', 'median')).reset_index()
        acc.loc[~acc.kind.isin(A.CI_KINDS), 'n_above_null'] = np.nan             # the label-shuffle null exists for logit and cd only
        acc.to_csv(res('accuracy.csv'), index=False)
    C, L = A.curves(N)
    C.to_csv(res('curves.csv'), index=False); L.to_csv(res('lowess.csv'), index=False)
    clusters = []
    for tag in P.SPECIES:
        Z, rows = A.time_summary(cks, tag)
        f = res(f'time_{tag}.npz')
        if Z is None:
            if os.path.exists(f):
                os.remove(f)
            continue
        np.savez_compressed(f, **Z); clusters += rows
    pd.DataFrame(clusters, columns=['tag', 'readout', 'kind', 'quantity', 'sign', 't_start', 't_end', 'mass', 'size', 'p', 'n_sessions']).to_csv(
        res('time_clusters.csv'), index=False)
    T = A.tests(S, n_jobs=a.jobs)
    T.to_csv(res('tests.csv'), index=False)
    V = A.verdicts(T, S)
    V.to_csv(res('verdicts.csv'), index=False)
    with open(res('timing.json'), 'w') as fh:
        json.dump(A.timing(cks), fh, indent=1)
    n_ok = {tag: {p: int(sum(k[f'ok_{p}'] for k in cks if k['tag'] == tag)) for p in A.WINDOWS[tag] + ('time',)} for tag in P.SPECIES}
    with open(res('meta.json'), 'w') as fh:
        json.dump(dict(smoke=P.smoke(), cuts=A.cuts(cks), n_sessions_with_checkpoint={t: sum(k['tag'] == t for k in cks) for t in P.SPECIES},
                       n_sessions_eligible=n_ok, n_sessions_group=A.group_sessions(S), match_quality=A.match_quality(cks), windows=A.WINDOWS,
                       primary_window={t: w[0] for t, w in A.WINDOWS.items()}, time_align=A.TIME_ALIGN, time_readouts=A.TIME_READOUTS,
                       lam=A.LAM, lams=A.LAMS, n_sub=A.N_SUB, n_sub_time=A.N_SUB_TIME, n_boot_weights=A.N_BOOT_W, n_shuffles=A.N_SHUF,
                       n_match_draws=A.N_MATCH, n_bins=A.N_BINS, lowess_frac=A.LOWESS_FRAC, min_group=P.MIN_GROUP, min_units=P.MIN_UNITS,
                       min_per=P.MIN_PER, split=dict(mode=P.SPLIT_MODE, seed=P.SPLIT_SEED, label=P.LABEL_HALF, decode=P.DECODE_HALF),
                       seed=P.SEED, salts=A.SALT, deviations=A.DEVIATIONS), fh, indent=1)
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 110); pd.set_option('display.max_columns', 30)
    print(f'stats: {len(cks)} checkpoints, eligible sessions {n_ok}, {time.time() - t0:.0f} s')
    if len(T):
        print(T[T.primary][['test_id', 'species', 'n', 'mean', 'effect', 'ci_lo', 'ci_hi', 'p_wilcoxon', 'frac_sessions_positive']].to_string(index=False))
    print(V[['id', 'verdict', 'verdict_patterns', 'weights_and_patterns_agree', 'leading_verdict', 'deciding_number']].to_string(index=False))


def plots(a):
    from analysis.adapted_methods.lib import plots_am3 as PL
    for f in PL.all_figures():
        print('figure', f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--species', nargs='+', choices=list(P.SPECIES), default=list(P.SPECIES))
    ap.add_argument('--sessions', nargs='+', default=None)
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--jobs', type=int, default=P.N_JOBS)
    ap.add_argument('--stage', choices=('compute', 'stats', 'plots', 'all'), default='all')
    a = ap.parse_args()
    for stage, fn in (('compute', compute), ('stats', stats), ('plots', plots)):
        if a.stage in (stage, 'all'):
            fn(a)


if __name__ == '__main__':
    main()
