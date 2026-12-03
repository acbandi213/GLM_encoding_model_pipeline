"""Session-level tables and tests. Session is the unit; species are never pooled; statistics from
analysis/reuse_separation/lib/stats.py (paired Wilcoxon, hierarchical bootstrap: animals then sessions; with two animals
sessions are resampled within animal)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.reuse_separation.lib import stats as ST

METRICS = {'xor': 'acc_xor', 'task': 'acc_task', 'choice': 'acc_choice', 'ccgp': 'pipe_across'}
METRIC_LABEL = {'xor': 'XOR', 'task': 'Task', 'choice': 'Choice', 'ccgp': 'CCGP(choice)', 'sd': 'SD (mean of XOR, Task, Choice)'}
CONTROL_LABEL = {'rand': 'random removal', 'match': 'tuning-matched removal', 'cal': 'caliper pairs: class neurons vs partners removed',
                 'raw': 'full group (no control)'}
PAIRS = (('TD', 'matchTD', 'TD vs tuning-matched', 1), ('TD', 'random', 'TD vs random', 1), ('TI', 'matchTI', 'TI vs tuning-matched', -1),
         ('TI', 'random', 'TI vs random', -1), ('TD', 'TI', 'TD vs TI', 1),
         ('calTD', 'calmatchTD', 'TD vs caliper-matched (|Δd′| ≤ 0.1)', 1), ('calTI', 'calmatchTI', 'TI vs caliper-matched (|Δd′| ≤ 0.1)', -1))


def subset_tests(d, metrics=METRICS):
    """d: session means of one species and trial set. Paired tests between subsets and each subset against 0.5."""
    rows = []
    for metric, col in metrics.items():
        if col not in d or d[col].notna().sum() == 0:
            continue
        W = ST.wide(d, col)
        for a, b, lab, sign in PAIRS:
            if a in W and b in W:
                rows.append(dict(metric=METRIC_LABEL.get(metric, metric), **ST.paired(W, a, b, lab, sign=sign)))
        for k in ('TI', 'TD', 'random', 'matchTI', 'matchTD', 'full'):
            if k in W:
                rows.append(dict(metric=METRIC_LABEL.get(metric, metric), **ST.one_sample(W, k, 0.5, f'{k} vs chance')))
    return pd.DataFrame(rows)


def removal_table(d, metrics=METRICS):
    """Per session: Δ metric = accuracy after removing the class − after the control removal (rand: the same number of
    random group neurons; match: the same number of tuning-matched neurons outside the class; cal: caliper pairs;
    raw: − the full group)."""
    R = None
    for metric, col in metrics.items():
        if col not in d or d[col].notna().sum() == 0:
            continue
        W = ST.wide(d, col)
        if R is None:
            R = pd.DataFrame(dict(animal=W.animal))
        if 'full' in W:
            R[f'{metric}_full'] = W['full']
        for cls in ('TI', 'TD'):
            for ctl, a, b in (('rand', f'-{cls}', f'-r{cls}'), ('match', f'-{cls}', f'-m{cls}'), ('cal', f'-cal{cls}', f'-calm{cls}'), ('raw', f'-{cls}', 'full')):
                if a in W and b in W:
                    R[f'd{metric}_{cls}_{ctl}'] = W[a] - W[b]
    for ctl in ('rand', 'match', 'cal'):
        need = [f'd{m}_{c}_{ctl}' for m in ('xor', 'ccgp') for c in ('TI', 'TD')]
        if R is not None and all(n in R for n in need):
            R[f'asym_{ctl}'] = (R[f'dxor_TD_{ctl}'] - R[f'dxor_TI_{ctl}']) - (R[f'dccgp_TD_{ctl}'] - R[f'dccgp_TI_{ctl}'])
    dcols = [c for c in R.columns if c.startswith('d') or c.startswith('asym')]
    return R.dropna(subset=dcols, how='all').reset_index()


def removal_tests(R):
    """One row per Δ: mean against 0 (Wilcoxon, hierarchical-bootstrap CI), fraction of sessions below 0, per-animal means."""
    W = R.set_index('sid'); rows = []
    for c in W.columns:
        if c.startswith('d'):
            metric, cls, ctl = c[1:].split('_')
            r = ST.one_sample(W, c, 0.0, f'Δ {METRIC_LABEL[metric]}, −{cls}')
            rows.append(dict(metric=METRIC_LABEL[metric], removed=cls, control=CONTROL_LABEL[ctl], column=c, **r, frac_below=float((W[c].dropna() < 0).mean())))
    for ctl in ('rand', 'match', 'cal'):
        a, b = f'dxor_TD_{ctl}', f'dxor_TI_{ctl}'
        if a in W and b in W:
            r = ST.paired(W, a, b, 'Δ XOR, −TD vs −TI', sign=-1)
            rows.append(dict(metric='XOR', removed='TD − TI', control=CONTROL_LABEL[ctl], column=f'{a} - {b}', **r, frac_below=r['frac_sessions']))
        if f'asym_{ctl}' in W:
            r = ST.one_sample(W, f'asym_{ctl}', 0.0, 'asymmetry [ΔXOR(−TD) − ΔXOR(−TI)] − [ΔCCGP(−TD) − ΔCCGP(−TI)]')
            rows.append(dict(metric='XOR vs CCGP', removed='asymmetry', control=CONTROL_LABEL[ctl], column=f'asym_{ctl}', **r,
                             frac_below=float((W[f'asym_{ctl}'].dropna() < 0).mean())))
    return pd.DataFrame(rows)


def match_quality(d):
    """Label-half tuning strength (mean |d'| over the two tasks) of each set and of its control: subsets by the strength of
    the neurons in the set, removals by the strength of the neurons taken out. smd = mean difference / pooled SD across sessions."""
    rows = []
    for col, pairs in (('strength', (('TI', 'matchTI'), ('TD', 'matchTD'), ('calTI', 'calmatchTI'), ('calTD', 'calmatchTD'), ('TI', 'random'), ('TD', 'random'))),
                       ('strength_removed', (('-TI', '-mTI'), ('-TD', '-mTD'), ('-calTI', '-calmTI'), ('-calTD', '-calmTD'), ('-TI', '-rTI'), ('-TD', '-rTD')))):
        W = ST.wide(d, col)
        for a, b in pairs:
            if a in W and b in W:
                w = W[[a, b]].dropna(); sd = np.sqrt((w[a].var() + w[b].var()) / 2)
                rows.append(dict(target=a, control=b, n=len(w), strength_target=w[a].mean(), strength_control=w[b].mean(),
                                 mean_diff=(w[a] - w[b]).mean(), smd=(w[a] - w[b]).mean() / sd if sd > 0 else np.nan))
    return pd.DataFrame(rows)


def by_group(S, fn, keys=('tag', 'trials')):
    """Apply fn to every (species, trial set) block and stack the results with the keys as leading columns."""
    out = []
    for k, d in S.groupby(list(keys), sort=False):
        T = fn(d)
        if T is not None and len(T):
            for name, v in reversed(list(zip(keys, k if isinstance(k, tuple) else (k,)))):
                T.insert(0, name, v)
            out.append(T)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def coupling(R):
    """Across sessions: Spearman correlation between Δ CCGP(choice) and Δ XOR (vs random removal), for each removed class
    and for the two classes together. A strong negative value means the two changes are one effect seen twice."""
    from scipy.stats import spearmanr
    rows = []
    for ctl in ('rand', 'match'):
        x = {c: R[f'dccgp_{c}_{ctl}'] for c in ('TI', 'TD')}; y = {c: R[f'dxor_{c}_{ctl}'] for c in ('TI', 'TD')}
        for lab, xx, yy in (('−TI', x['TI'], y['TI']), ('−TD', x['TD'], y['TD']), ('both', pd.concat([x['TI'], x['TD']]), pd.concat([y['TI'], y['TD']]))):
            k = xx.notna() & yy.notna(); r = spearmanr(xx[k], yy[k])
            rows.append(dict(control=CONTROL_LABEL[ctl], removed=lab, n=int(k.sum()), spearman_r=float(r[0]), p=float(r[1])))
    return pd.DataFrame(rows)
