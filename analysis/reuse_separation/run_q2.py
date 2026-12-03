"""Q2 — do TD neurons carry task identity (an additive task axis)? Decode window and pre-stimulus window.

    python -m analysis.reuse_separation.run_q2 [--smoke]

Windows: `decode` (the paper's decode window), `prestim` (mouse: trial start -> stimulus onset, raw dF/F; FEF: -100..0 ms
before target onset), and for the mouse `prestim_1s` (-1..0 s before stimulus onset; sensitivity). Labels always come
from the decode-window label half; only the features that are decoded change.

Quantities per neuron set: acc_task (5-fold, all four conditions), ccgp_task (train on left trials, test on right),
and two drift controls (exploratory): task_heldout (trained on the early block / time half of each task, tested on the
late one) and pseudo_task (early vs late within task).

Outputs (results/): q2_sessions.csv, q2_tests.csv.
"""
from __future__ import annotations

import pandas as pd

from analysis.reuse_separation.lib import cli, geometry as G, labels as LB, stats as ST

SETS = ['TI', 'TD', 'random', 'matchTI', 'matchTD', 'context', 'nonchoice', 'full', 'kinematics']
COLS = ['acc_task', 'ccgp_task', 'task_heldout', 'pseudo_task']
LABEL = {'acc_task': 'task identity (5-fold)', 'ccgp_task': 'CCGP(task): train left, test right',
         'task_heldout': 'task, trained early block / tested late block (drift control)', 'pseudo_task': 'early vs late within task (drift benchmark)'}


def tests(S):
    rows = []
    for (tag, feat), d in S.groupby(['tag', 'feature'], sort=False):
        for col in COLS:
            if col not in d or d[col].notna().sum() == 0:
                continue
            W = ST.wide(d, col)
            has = lambda *k: all(x in W for x in k)
            T = []
            if has('TD', 'TI'): T.append((ST.paired(W, 'TD', 'TI', 'TD vs TI'), feat == 'prestim' and col == 'acc_task'))
            if has('TD', 'random'): T.append((ST.paired(W, 'TD', 'random', 'TD vs random'), False))
            if has('TD', 'matchTD'): T.append((ST.paired(W, 'TD', 'matchTD', 'TD vs tuning-matched random'), False))
            if has('context', 'TD'): T.append((ST.paired(W, 'context', 'TD', 'context class vs TD'), False))
            if has('nonchoice', 'TD'): T.append((ST.paired(W, 'nonchoice', 'TD', 'non-choice random vs TD'), False))
            if has('context', 'full'): T.append((ST.paired(W, 'context', 'full', 'context class (n matched to TI) vs full choice group'), False))
            for k in ('TI', 'TD', 'random', 'context', 'nonchoice', 'full', 'kinematics'):
                if k in W: T.append((ST.one_sample(W, k, 0.5, f'{k} vs chance'), False))
            rows += [dict(tag=tag, window=feat, metric=LABEL[col], primary=p, **t) for t, p in T]
    return pd.DataFrame(rows)


def main():
    args = cli.parse(__doc__)
    LB.build_all()
    parts = []
    for feat, tags in (('decode', ('mouse', 'fef')), ('prestim', ('mouse', 'fef')), ('prestim_1s', ('mouse',))):
        sids = cli.sids(args)
        T, wall = G.run(tags=tags, feature=feat, sids=sids, n_jobs=args.n_jobs, overwrite=args.overwrite and feat != 'decode')
        cli.log_timing(args, f'geometry_{feat}', wall, cli.job_seconds(T))
        parts.append(G.session_means(T))
    S = pd.concat(parts, ignore_index=True)
    S = S[S.set.isin(SETS)]
    TT = tests(S)
    cli.save(args, 'q2_sessions.csv', S[['tag', 'sid', 'animal', 'feature', 'set', 'n_units', 'n_rows', 'has_blocks'] + [c for c in COLS if c in S]])
    cli.save(args, 'q2_tests.csv', TT)
    print('\nQ2 — task identity by neuron set (session means)')
    cli.show(S.groupby(['tag', 'feature', 'set'])[COLS].mean().reset_index(), n=80)
    cli.show(TT[TT.test.isin(['TD vs TI', 'context class vs TD', 'TD vs tuning-matched random'])],
             ['tag', 'window', 'metric', 'test', 'primary', 'n', 'mean_a', 'mean_b', 'effect', 'ci_lo', 'ci_hi', 'p'], n=80)


if __name__ == '__main__':
    main()
