"""Q3 — generalization vs separability (Bernardi-style): CCGP(choice), CCGP(task) and shattering dimensionality for the
full choice / direction group, the removal conditions, and the TI-only / TD-only subsets.

    python -m analysis.reuse_separation.run_q3 [--smoke]

CCGP(choice) is reported twice: `pipe_across` = the paper's across-task accuracy (cd_decode, per-task z-score, all
decode-half trials; the Fig. 4 number, used for the figure axis) and `ccgp_choice` = the same rule on balanced trials
with a pooled z-score (the convention of every other quantity here). SD = mean 5-fold accuracy over the three balanced
dichotomies (choice, task, XOR), pooled z-score.

Outputs (results/): q3_sessions.csv, q3_conditions.csv (means and hierarchical-bootstrap CIs per condition), q3_tests.csv.
Reads the lib/geometry decode checkpoint (computes it if missing).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.reuse_separation.lib import cli, geometry as G, labels as LB, stats as ST

SETS = ['full', '-TI', '-TD', '-rTI', '-rTD', 'TI', 'TD', 'random']
COLS = ['pipe_across', 'ccgp_choice', 'ccgp_task', 'sd', 'acc_choice', 'acc_task', 'acc_xor', 'wt_choice']


def conditions(S):
    rows = []
    for (tag, name), d in S.groupby(['tag', 'set'], sort=False):
        r = dict(tag=tag, set=name, n=d.sid.nunique(), n_units=d.n_units.mean())
        for c in COLS:
            lo, hi = ST.hier_boot_ci(d[c], d.animal, n_boot=2000)
            r.update({c: d[c].mean(), f'{c}_lo': lo, f'{c}_hi': hi})
        rows.append(r)
    return pd.DataFrame(rows)


def tests(S):
    rows, per = [], []
    for tag, d in S.groupby('tag', sort=False):
        W = {c: ST.wide(d, c) for c in COLS}
        R = pd.DataFrame(dict(animal=W['sd'].animal))
        for cls in ('TI', 'TD'):
            if f'-{cls}' not in W['sd'] or f'-r{cls}' not in W['sd']:
                continue
            for c in COLS:
                R[f'd_{c}_{cls}'] = W[c][f'-{cls}'] - W[c][f'-r{cls}']
        per.append(R.reset_index().assign(tag=tag))
        spec = [('d_sd_TD', 'Δ SD, −TD vs matched random removal', True), ('d_pipe_across_TD', 'Δ CCGP(choice, paper), −TD vs matched random removal', True),
                ('d_sd_TI', 'Δ SD, −TI vs matched random removal', True), ('d_pipe_across_TI', 'Δ CCGP(choice, paper), −TI vs matched random removal', True),
                ('d_acc_xor_TD', 'Δ XOR, −TD', False), ('d_acc_task_TD', 'Δ task, −TD', False), ('d_acc_choice_TD', 'Δ choice (within-dichotomy), −TD', False),
                ('d_acc_xor_TI', 'Δ XOR, −TI', False), ('d_acc_task_TI', 'Δ task, −TI', False), ('d_acc_choice_TI', 'Δ choice (within-dichotomy), −TI', False),
                ('d_ccgp_choice_TD', 'Δ CCGP(choice, balanced pooled z), −TD', False), ('d_ccgp_choice_TI', 'Δ CCGP(choice, balanced pooled z), −TI', False),
                ('d_ccgp_task_TD', 'Δ CCGP(task), −TD', False), ('d_ccgp_task_TI', 'Δ CCGP(task), −TI', False)]
        for c, lab, prim in spec:
            if c in R:
                rows.append(dict(tag=tag, question='Q3 removal arrows', metric=lab, primary=prim, **ST.one_sample(R, c, 0.0, f'{c} vs 0')))
        if {'d_sd_TD', 'd_sd_TI'} <= set(R):
            rows.append(dict(tag=tag, question='Q3 removal arrows', metric='Δ SD: −TD vs −TI', primary=False, **ST.paired(R, 'd_sd_TD', 'd_sd_TI', sign=-1)))
            rows.append(dict(tag=tag, question='Q3 removal arrows', metric='Δ CCGP(choice, paper): −TI vs −TD', primary=False,
                             **ST.paired(R, 'd_pipe_across_TI', 'd_pipe_across_TD', sign=-1)))
        for c in ('pipe_across', 'sd', 'acc_choice', 'acc_task', 'acc_xor', 'ccgp_task'):
            if 'TI' in W[c] and 'TD' in W[c]:
                rows.append(dict(tag=tag, question='Q3 TI-only vs TD-only', metric=c, primary=False, **ST.paired(W[c], 'TI', 'TD', 'TI vs TD')))
    return pd.DataFrame(rows), pd.concat(per, ignore_index=True)


def main():
    args = cli.parse(__doc__)
    LB.build_all()
    T, wall = G.run(feature='decode', sids=cli.sids(args), n_jobs=args.n_jobs)
    S = G.session_means(T)
    S = S[S.set.isin(SETS)]
    C = conditions(S); TT, R = tests(S)
    cli.save(args, 'q3_sessions.csv', S[['tag', 'sid', 'animal', 'set', 'n_units', 'n_rows'] + COLS])
    cli.save(args, 'q3_conditions.csv', C); cli.save(args, 'q3_tests.csv', TT); cli.save(args, 'q3_removal_sessions.csv', R)
    print('\nQ3 — condition means')
    cli.show(C, ['tag', 'set', 'n', 'n_units'] + COLS)
    cli.show(TT, ['tag', 'question', 'metric', 'test', 'primary', 'n', 'mean_a', 'mean_b', 'effect', 'ci_lo', 'ci_hi', 'p', 'frac_sessions'])


if __name__ == '__main__':
    main()
