"""Session-level tests of the conflict XOR analysis -> results/tests_*.csv, results/gate.csv.

    python -m analysis.xor_conflict.summarize

Unit = session pair (9; 3 mice). Paired Wilcoxon signed-rank tests (exact; the smallest possible p with 9 pairs is 0.004).
"""
from __future__ import annotations

from analysis.xor_conflict import lib as L

import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

Q = ['within', 'across', 'rcx', 'stim', 'stim_ob', 'followvis', 'outcome', 'rule']
CQ = ['c_rcx', 'c_stim', 'c_choice', 'c_rule', 'c_target', 'c_followvis', 'c_outcome']
NAME = {'within': 'choice within rule', 'across': 'choice across rule', 'rcx': 'rule x choice XOR', 'stim': 'stimulus configuration (choice balanced)',
        'stim_ob': 'stimulus configuration (outcome balanced)', 'followvis': 'chose visually cued side', 'outcome': 'outcome', 'rule': 'rule',
        'c_rcx': 'cube: rule x choice XOR', 'c_stim': 'cube: stimulus configuration', 'c_choice': 'cube: choice', 'c_rule': 'cube: rule',
        'c_target': 'cube: rewarded side', 'c_followvis': 'cube: chose visually cued side', 'c_outcome': 'cube: outcome'}
PAIRS_REM = (('-TD', '-rTD'), ('-TI', '-rTI'), ('-IntTD', '-rTD'), ('-TD', '-TI'), ('-T1', '-rT1'), ('-T2', '-rT2'), ('-T3', '-rT3'))
PAIRS_SUB = (('TD', 'TI'), ('TD', 'random'), ('TD', 'Int'), ('TI', 'random'))


def paired(a, b, mice):
    d = (a - b).dropna()
    if len(d) < 2:
        return dict(n=len(d))
    p = wilcoxon(d).pvalue if len(d) >= 6 and (d != 0).any() else np.nan
    return dict(n=len(d), mean_a=a[d.index].mean(), mean_b=b[d.index].mean(), effect=d.mean(), sem=d.sem(), p=p, sessions_below=f'{int((d < 0).sum())}/{len(d)}',
                per_mouse=', '.join(f'{m} {v:+.3f}' for m, v in d.groupby(mice[d.index]).mean().items()))


def table(S, quantities, pairs, kind):
    rows = []
    for g, d in S.groupby('group', sort=False):
        mice = d.drop_duplicates('pair').set_index('pair').mouse
        for q in quantities:
            if q not in d or d[q].notna().sum() == 0:
                continue
            W = d[d.kind == kind].pivot(index='pair', columns='set', values=q) if 'kind' in d else d.pivot(index='pair', columns='set', values=q)
            for a, b in pairs:
                if a in W and b in W:
                    rows.append(dict(group=g, quantity=q, name=NAME.get(q, q), test=f'{a} vs {b}', **paired(W[a], W[b], mice)))
    return pd.DataFrame(rows)


def vs_chance(S, quantities, sets, kind=None):
    rows = []
    for g, d in S.groupby('group', sort=False):
        mice = d.drop_duplicates('pair').set_index('pair').mouse
        for q in quantities:
            for s in sets:
                v = d[(d.set == s) & ((d.kind == kind) if kind else True)].set_index('pair')[q].dropna() if q in d else pd.Series(dtype=float)
                if len(v):
                    rows.append(dict(group=g, quantity=q, name=NAME.get(q, q), set=s, **paired(v, pd.Series(.5, index=v.index), mice)))
    return pd.DataFrame(rows).rename(columns={'mean_a': 'mean', 'sessions_below': 'sessions_below_0.5'}).drop(columns=['mean_b', 'effect'], errors='ignore')


if __name__ == '__main__':
    R = lambda n: pd.read_csv(L.results(n))
    S, F, M = R('sessions.csv'), R('frozen.csv'), R('matched.csv')
    table(S, Q + CQ, PAIRS_REM, 'removal').to_csv(L.results('tests_removal.csv'), index=False)
    table(S, Q + CQ, PAIRS_SUB, 'subset').to_csv(L.results('tests_subsets.csv'), index=False)
    vs_chance(S, Q + CQ, ['full'], 'removal').to_csv(L.results('tests_full_vs_chance.csv'), index=False)
    FQ = [c for c in F.columns if c.startswith(('uni_', 'conf_'))]
    vs_chance(F, FQ, ['full', 'TD', 'TI', 'Int', 'random']).to_csv(L.results('tests_frozen_vs_chance.csv'), index=False)
    pd.concat([table(F, FQ, (('-TD', '-rTD'), ('-TI', '-rTI'), ('-IntTD', '-rTD')), 'removal'), table(F, FQ, PAIRS_SUB, 'subset')]).to_csv(L.results('tests_frozen.csv'), index=False)
    # priming vs conflict, same labels and trial numbers: the removal effect in each recording and their difference
    rows = []
    MQ = ['uni_xor', 'conf_stim', 'conf_stim_ob', 'conf_rcx', 'uni_across', 'conf_across', 'uni_within', 'conf_within']
    for g, d in M.groupby('group', sort=False):
        mice = d.drop_duplicates('pair').set_index('pair').mouse
        W = {q: d.pivot(index='pair', columns='set', values=q) for q in MQ}
        for cls in ('TD', 'TI'):
            eff = {q: W[q][f'-{cls}'] - W[q][f'-r{cls}'] for q in MQ}
            for q in MQ:
                rows.append(dict(group=g, removed=cls, test=f'{q}: -{cls} vs random', **paired(W[q][f'-{cls}'], W[q][f'-r{cls}'], mice)))
            for cq, uq in (('conf_stim', 'uni_xor'), ('conf_stim_ob', 'uni_xor'), ('conf_rcx', 'uni_xor'), ('conf_across', 'uni_across')):
                rows.append(dict(group=g, removed=cls, test=f'effect on {cq} minus effect on {uq}', **paired(eff[cq], eff[uq], mice)))
    pd.DataFrame(rows).to_csv(L.results('tests_matched.csv'), index=False)
    # single neurons: class means per session
    N = R('neurons.csv'); cv = [c for c in N.columns if '_cv_' in c]; rows = []
    for g, d in N.groupby('group', sort=False):
        mice = d.drop_duplicates('pair').set_index('pair').mouse; m = d.groupby(['pair', 'cls'])[cv].mean().unstack()
        for q in cv:
            for a, b in (('TD', 'TI'), ('TD', 'Int')):
                rows.append(dict(group=g, quantity=q, test=f'{a} vs {b}', **paired(m[q][a], m[q][b], mice)))
    pd.DataFrame(rows).to_csv(L.results('tests_neurons.csv'), index=False)
    # gate: the published four-condition conflict numbers (LinearSVC, n = min(15, n_TI, n_TD)) next to this run's subsets (coding-direction rule, n = min(n_TI, n_TD))
    c4 = pd.read_csv(os.path.join(L.FIG5_CACHE, 'c4_four_condition_uni_defined.csv')); c4 = c4[c4.matched & (c4.task == 'conflict')]
    mine = S[(S.group == 'both') & (S.kind == 'subset') & S.set.isin(['TI', 'TD', 'random'])]
    G = c4.merge(mine, left_on=['pair', 'pop'], right_on=['pair', 'set'], suffixes=('_fig6', '_this'))
    gate = pd.DataFrame([dict(population=p, n_pairs=len(d), across_fig6=d.across_fig6.mean(), across_this=d.across_this.mean(), within_fig6=d.within_fig6.mean(), within_this=d.within_this.mean(),
                              r_across=np.corrcoef(d.across_fig6, d.across_this)[0, 1]) for p, d in G.groupby('pop')])
    gate.to_csv(L.results('gate.csv'), index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(gate.round(3).to_string(index=False))
    T = R('tests_removal.csv'); print(T[(T.group == 'both') & T.quantity.isin(['across', 'rcx', 'stim', 'stim_ob'])][['quantity', 'test', 'n', 'effect', 'p', 'sessions_below', 'per_mouse']].round(4).to_string(index=False))
    print(R('tests_full_vs_chance.csv').query("group == 'both'")[['name', 'n', 'mean', 'p', 'sessions_below_0.5']].round(3).to_string(index=False))
    print(R('tests_matched.csv').query("group == 'both'")[['removed', 'test', 'n', 'effect', 'p', 'sessions_below']].round(4).to_string(index=False))
