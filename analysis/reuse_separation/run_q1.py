"""Q1 — do TD neurons carry the choice x task interaction? XOR decoding by neuron subset, and by removal.

    python -m analysis.reuse_separation.run_q1 [--smoke]

Outputs (results/): q1_sessions.csv (one row per session and neuron set), q1_tests.csv, q1_removal_sessions.csv,
q1_match_quality.csv. The heavy step is lib/geometry (shared with Q2 and Q3, checkpointed per session).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.reuse_separation.lib import cli, geometry as G, labels as LB, stats as ST

SUBSETS = ['TD', 'matchTD', 'random', 'matchTI', 'TI', 'calTD', 'calmatchTD', 'calTI', 'calmatchTI', 'context', 'nonchoice']


def removal_table(d):
    """Per session: Δ = accuracy after removing the class − after removing the same number of random group neurons."""
    X, C = ST.wide(d, 'acc_xor'), ST.wide(d, 'pipe_across')
    R = pd.DataFrame(dict(animal=X.animal, xor_full=X.get('full'), ccgp_full=C.get('full')))
    for cls in ('TI', 'TD'):
        if f'-{cls}' in X and f'-r{cls}' in X:
            R[f'dxor_{cls}'] = X[f'-{cls}'] - X[f'-r{cls}']; R[f'dccgp_{cls}'] = C[f'-{cls}'] - C[f'-r{cls}']
    if {'dxor_TI', 'dxor_TD'} <= set(R):
        R['dissociation'] = (R.dxor_TD - R.dxor_TI) - (R.dccgp_TD - R.dccgp_TI)      # < 0 under the hypothesis
    return R.dropna(subset=[c for c in R if c.startswith('d')], how='all').reset_index()


def tests(S):
    rows, rem = [], []
    for tag, d in S.groupby('tag', sort=False):
        for col, lab in (('acc_xor', 'XOR (pooled z)'), ('xor_zctx', 'XOR (per-task z: readout told the task)')):
            W = ST.wide(d, col)
            has = lambda *k: all(x in W for x in k)
            T = []
            if has('TD', 'matchTD'): T.append((ST.paired(W, 'TD', 'matchTD', 'TD vs tuning-matched random'), col == 'acc_xor'))
            if has('TD', 'random'): T.append((ST.paired(W, 'TD', 'random', 'TD vs random'), False))
            if has('TI', 'matchTI'): T.append((ST.paired(W, 'TI', 'matchTI', 'TI vs tuning-matched random', sign=-1), False))
            if has('TI', 'random'): T.append((ST.paired(W, 'TI', 'random', 'TI vs random', sign=-1), False))
            if has('TD', 'TI'): T.append((ST.paired(W, 'TD', 'TI', 'TD vs TI'), False))
            if has('calTD', 'calmatchTD'): T.append((ST.paired(W, 'calTD', 'calmatchTD', 'TD vs caliper-matched (|Δd′| ≤ 0.1)'), False))
            if has('calTI', 'calmatchTI'): T.append((ST.paired(W, 'calTI', 'calmatchTI', 'TI vs caliper-matched (|Δd′| ≤ 0.1)', sign=-1), False))
            for k in ('TI', 'TD', 'random', 'context', 'full'):
                if k in W: T.append((ST.one_sample(W, k, 0.5, f'{k} vs chance'), False))
            rows += [dict(tag=tag, question='Q1a subsets', metric=lab, primary=p, **t) for t, p in T]
        R = removal_table(d); R.insert(0, 'tag', tag); rem.append(R)
        for c, lab, prim in (('dxor_TD', 'Δ XOR, −TD vs matched random removal', False), ('dxor_TI', 'Δ XOR, −TI vs matched random removal', False),
                             ('dccgp_TI', 'Δ CCGP(choice), −TI vs matched random removal', False), ('dccgp_TD', 'Δ CCGP(choice), −TD vs matched random removal', False),
                             ('dissociation', 'removal asymmetry: [ΔXOR(−TD) − ΔXOR(−TI)] − [ΔCCGP(−TD) − ΔCCGP(−TI)]', True)):
            if c in R:
                rows.append(dict(tag=tag, question='Q1b removal', metric=lab, primary=prim, **ST.one_sample(R.set_index('sid'), c, 0.0, f'{c} vs 0')))
    return pd.DataFrame(rows), pd.concat(rem, ignore_index=True)


def match_quality(S):
    """Label-half tuning strength (mean |d'| over the two tasks) of each class and of its matched control."""
    rows = []
    for tag, d in S.groupby('tag', sort=False):
        W = ST.wide(d, 'strength')
        for a, b in (('TI', 'matchTI'), ('TD', 'matchTD'), ('calTI', 'calmatchTI'), ('calTD', 'calmatchTD'), ('TI', 'random'), ('TD', 'random')):
            if a in W and b in W:
                w = W[[a, b]].dropna(); sd = np.sqrt((w[a].var() + w[b].var()) / 2)
                rows.append(dict(tag=tag, target=a, control=b, n=len(w), strength_target=w[a].mean(), strength_control=w[b].mean(),
                                 mean_diff=(w[a] - w[b]).mean(), smd=(w[a] - w[b]).mean() / sd if sd > 0 else np.nan))
    return pd.DataFrame(rows)


def main():
    args = cli.parse(__doc__)
    LB.build_all()
    T, wall = G.run(feature='decode', sids=cli.sids(args), n_jobs=args.n_jobs, overwrite=args.overwrite)
    cli.log_timing(args, 'geometry_decode', wall, cli.job_seconds(T))
    S = G.session_means(T)
    TT, R = tests(S); MQ = match_quality(S)
    keep = ['tag', 'sid', 'animal', 'set', 'n_units', 'n_rows', 'strength', 'acc_xor', 'xor_zctx', 'acc_choice', 'acc_task', 'pipe_across', 'pipe_within']
    cli.save(args, 'q1_sessions.csv', S[S.set.isin(SUBSETS + ['full', '-TI', '-TD', '-rTI', '-rTD'])][keep])
    cli.save(args, 'q1_tests.csv', TT); cli.save(args, 'q1_removal_sessions.csv', R); cli.save(args, 'q1_match_quality.csv', MQ)
    print(f'\nQ1 — geometry wall {wall:.0f} s; sessions: ' + ', '.join(f'{t} {d.sid.nunique()}' for t, d in S.groupby('tag')))
    cli.show(S.groupby(['tag', 'set'])[['n_units', 'acc_xor', 'xor_zctx', 'pipe_across']].mean().reset_index())
    cli.show(TT, ['tag', 'question', 'metric', 'test', 'primary', 'n', 'mean_a', 'mean_b', 'effect', 'ci_lo', 'ci_hi', 'p', 'frac_sessions'])
    cli.show(MQ)


if __name__ == '__main__':
    main()
