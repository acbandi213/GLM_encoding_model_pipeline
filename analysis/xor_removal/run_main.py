"""XOR / Task / Choice by subset and by removal, all sessions.

    python -m analysis.xor_removal.run_main [--smoke] [--n-jobs N] [--overwrite]

Trial sets: 'all' = the pipeline's trials (Fig. 4; primary) for both species, 'correct' = correct trials of the decode
half (mouse; sensitivity). Outputs in results/: sessions.csv, subset_tests.csv, removal_sessions.csv, removal_tests.csv,
match_quality.csv, removal_sd_tests.csv, removal_coupling.csv, three_point_own_draws.csv, crosscheck_2026-10-02.csv, timing.json.
"""
from __future__ import annotations

import argparse
import os

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--smoke', action='store_true', help='2 sessions per species; outputs under scratch/smoke and results/smoke')
ap.add_argument('--n-jobs', type=int, default=None)
ap.add_argument('--overwrite', action='store_true')
args = ap.parse_args()
if args.smoke:
    os.environ['XR_SMOKE'] = '1'                                            # before any worker is spawned

from analysis.xor_removal.lib import paths as P                             # noqa: E402  (first)

import json                                                                 # noqa: E402
import time                                                                 # noqa: E402

import numpy as np                                                          # noqa: E402
import pandas as pd                                                         # noqa: E402

from analysis.reuse_separation.lib import gate as RG, stats as ST          # noqa: E402
from analysis.xor_removal.lib import engine as EN, tables as TB            # noqa: E402

OLD = os.path.join(P.ROOT, 'analysis', 'reuse_separation', 'results', 'q1_sessions.csv')
SHARED = ['TI', 'TD', 'random', 'matchTI', 'matchTD', 'calTI', 'calmatchTI', 'calTD', 'calmatchTD', 'full', '-TI', '-TD', '-rTI', '-rTD']


def crosscheck(S):
    """Sets shared with the 2026-10-02 run (same code path, different random draws): session-level agreement."""
    if not os.path.exists(OLD):
        return pd.DataFrame()
    O = pd.read_csv(OLD); N = S[S.trials == 'all']
    rows = []
    for col in ('acc_xor', 'acc_task', 'acc_choice', 'pipe_across'):
        M = N[['tag', 'sid', 'set', col]].merge(O[['tag', 'sid', 'set', col]], on=['tag', 'sid', 'set'], suffixes=('_new', '_old'))
        M = M[M.set.isin(SHARED)].dropna()
        for (tag, st), d in M.groupby(['tag', 'set']):
            df = d[col + '_new'] - d[col + '_old']
            rows.append(dict(tag=tag, set=st, caliper_set='cal' in st, quantity=col, n=len(d), mean_new=d[col + '_new'].mean(), mean_2026_10_02=d[col + '_old'].mean(),
                             diff_of_means=df.mean(), max_abs_session_diff=df.abs().max()))
    return pd.DataFrame(rows)


def three_point(S):
    rows = []
    for tag, d in S[S.trials == 'all'].groupby('tag', sort=False):
        W = d.pivot(index='sid', columns='set', values='pipe_across')[['TD', 'random', 'TI']].dropna()
        for p in ('TD', 'random', 'TI'):
            rows.append(dict(species=tag, quantity=f'across {p}', audited=RG.AUDITED[(tag, p)], own_50_draws=W[p].mean(), diff=W[p].mean() - RG.AUDITED[(tag, p)]))
        rows.append(dict(species=tag, quantity='n sessions', audited=RG.AUDITED[(tag, 'n')], own_50_draws=len(W), diff=len(W) - RG.AUDITED[(tag, 'n')]))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    n_jobs = P.N_JOBS if args.n_jobs is None else args.n_jobs
    sids = dict(P.SMOKE) if args.smoke else None
    timing = {}; parts = []
    for trials, tags in (('all', ('mouse', 'fef')), ('correct', ('mouse',))):
        T, wall = EN.run(trials, tags, sids=sids, n_jobs=n_jobs, overwrite=args.overwrite)
        js = T.groupby(['tag', 'sid']).job_seconds.first()
        timing[trials] = dict(wall_s=round(wall, 1), n_jobs=n_jobs, core_s_total=round(float(js.sum()), 1),
                              core_s_per_session={f'{t}/{s}': round(float(v), 1) for (t, s), v in js.items()})
        print(f'{trials}: {T.sid.nunique()} sessions with rows, wall {wall:.0f} s, {js.sum() / 60:.1f} core-min', flush=True)
        parts.append(T)
    T = pd.concat(parts, ignore_index=True)
    S = EN.session_means(T)
    keep = ['tag', 'trials', 'sid', 'animal', 'set', 'n_units', 'n_rows', 'm_trials', 'n_ti', 'n_td', 'n_group', 'strength', 'strength_removed',
            'acc_xor', 'acc_task', 'acc_choice', 'xor_zctx', 'pipe_across', 'pipe_within', 'ccgp_choice', 'ccgp_task', 'sd']
    S[keep].to_csv(P.results('sessions.csv'), index=False)
    SUB = TB.by_group(S, TB.subset_tests); SUB.to_csv(P.results('subset_tests.csv'), index=False)
    REM = TB.by_group(S, TB.removal_table); REM.to_csv(P.results('removal_sessions.csv'), index=False)
    RT = TB.by_group(REM, TB.removal_tests); RT.to_csv(P.results('removal_tests.csv'), index=False)
    MQ = TB.by_group(S, TB.match_quality); MQ.to_csv(P.results('match_quality.csv'), index=False)
    SDT = TB.by_group(S, lambda d: TB.removal_tests(TB.removal_table(d, {'sd': 'sd'}))); SDT.to_csv(P.results('removal_sd_tests.csv'), index=False)
    CPL = TB.by_group(REM, TB.coupling); CPL.to_csv(P.results('removal_coupling.csv'), index=False)
    TP = three_point(S); TP.to_csv(P.results('three_point_own_draws.csv'), index=False)
    CC = crosscheck(S); CC.to_csv(P.results('crosscheck_2026-10-02.csv'), index=False)
    f = P.results('timing.json'); old = json.load(open(f)) if os.path.exists(f) else {}
    for k, v in timing.items():                                            # a re-run that only read checkpoints keeps the computing run's times
        if k not in old or v['wall_s'] > old[k]['wall_s']:
            old[k] = dict(v, date=time.strftime('%Y-%m-%d %H:%M'))
    json.dump(old, open(f, 'w'), indent=1)

    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 400); pd.set_option('display.max_colwidth', 60)
    print('\n── sessions per set ──'); print(S.groupby(['tag', 'trials', 'set']).sid.nunique().unstack([0, 1]).to_string())
    print('\n── means ──'); print(S.groupby(['tag', 'trials', 'set'])[['n_units', 'acc_xor', 'acc_task', 'acc_choice', 'pipe_across']].mean().round(3).to_string())
    c = ['tag', 'trials', 'metric', 'test', 'n', 'mean_a', 'mean_b', 'effect', 'ci_lo', 'ci_hi', 'p', 'frac_sessions']
    print('\n── subsets, XOR ──'); print(SUB[SUB.metric == 'XOR'][c].round(4).to_string(index=False))
    c = ['tag', 'trials', 'metric', 'removed', 'control', 'n', 'effect', 'ci_lo', 'ci_hi', 'p', 'frac_below']
    print('\n── removal ──'); print(RT[c].round(4).to_string(index=False))
    print('\n── shattering dimensionality by removal ──'); print(SDT[c].round(4).to_string(index=False))
    print('\n── Δ CCGP vs Δ XOR across sessions ──'); print(CPL.round(3).to_string(index=False))
    print('\n── tuning match quality ──'); print(MQ.round(3).to_string(index=False))
    print('\n── three-point across with this analysis\' own 50 draws ──'); print(TP.round(4).to_string(index=False))
    if len(CC):
        print('\n── cross-check against the 2026-10-02 run (shared sets, all trials) ──')
        print(CC.groupby(['tag', 'caliper_set', 'quantity']).agg(sets=('set', 'size'), max_abs_diff_of_means=('diff_of_means', lambda v: v.abs().max()),
                                                   max_abs_session_diff=('max_abs_session_diff', 'max')).round(4).to_string())
