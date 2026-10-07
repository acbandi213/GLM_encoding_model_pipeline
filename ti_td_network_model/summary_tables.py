"""Condition-level summary tables from results/tables/*.csv -> results/tables/summary_conditions.csv (one row per
(pair, condition)), summary_removal.csv, summary_threepoint.csv, summary_silencing.csv. Mean and SEM over networks."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import figures as F
from .figures import _tables, removal_deltas

KEY = ['pair', 'condition', 'composition', 'lam', 'masked_loss', 'n_units', 'constraint_window', 'context_on']


def ms(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def main():
    T = _tables()
    Fn, C, I, Dd, B, H = T['final'], T['check'], T['index'], T['decode'], T['behavior'], T['history']
    rows = []
    for k, f in Fn.groupby(KEY):
        meta = dict(zip(KEY, k)); sel = lambda X: X[np.all([X[c] == v for c, v in meta.items()], axis=0)]
        r = dict(meta, n_nets=len(f))
        for q in ('acc', 'acc_t1', 'acc_t2', 'offhead', 'task_loss', 'constraint', 'constraint_ti', 'constraint_td'):
            r[q], r[f'{q}_sem'] = ms(f[q])
        ttc = f.trials_to_criterion.to_numpy(float)
        r['frac_reached_criterion'] = float(np.isfinite(ttc).mean()); r['trials_to_criterion_median'] = float(np.nanmedian(ttc)) if np.isfinite(ttc).any() else np.nan
        c = sel(C)
        if len(c):
            r['check_n'] = len(c); r['check_passed'] = int(c.passed.fillna(False).astype(bool).sum()) if c.passed.notna().any() else np.nan
            for q in ('median_TI_pool', 'median_TD_pool', 'n_group', 'acc'):
                r[f'check_{q}'], _ = ms(c[q])
        i = sel(I); g = i[i.group & np.isfinite(i.snCCGP)]
        if len(g):
            r['n_group_mean'] = float(g.groupby('seed').size().mean())
            r['snccgp_mean'], r['snccgp_sem'] = ms(g.groupby('seed').snCCGP.mean())
            r['snccgp_frac_below_05'], _ = ms(g.groupby('seed').snCCGP.apply(lambda s: (s < 0.5).mean()))
            r['snccgp_frac_below_045'], _ = ms(g.groupby('seed').snCCGP.apply(lambda s: (s < 0.45).mean()))
            for p, nm in ((1, 'TIpool'), (0, 'TDpool')):
                gp = g[g.pool == p]
                if len(gp):
                    r[f'{nm}_snccgp'], r[f'{nm}_snccgp_sem'] = ms(gp.groupby('seed').snCCGP.mean())
                    r[f'{nm}_frac_below_045'], _ = ms(gp.groupby('seed').snCCGP.apply(lambda s: (s < 0.45).mean()))
                    weak = np.minimum(gp.sn_within_1, gp.sn_within_2) < 0.55
                    r[f'{nm}_frac_lost_tuning'], _ = ms(weak.groupby(gp.seed).mean())
                    r[f'{nm}_frac_of_group'] = float(len(gp) / len(g))
        d = sel(Dd)
        if len(d):
            full = d[d.set == 'full'].groupby('seed')[['within_cd', 'across_cd', 'acc_xor', 'acc_task', 'acc_choice', 'cos_cd']].mean()
            for q in full.columns:
                r[q], r[f'{q}_sem'] = ms(full[q])
            for s in ('TI', 'TD', 'random'):
                a = d[d.set == s].groupby('seed')[['across_cd', 'acc_xor']].mean()
                if len(a):
                    r[f'subset_{s}_across'], _ = ms(a.across_cd); r[f'subset_{s}_xor'], _ = ms(a.acc_xor)
        for by in ('label', 'pool'):
            R = removal_deltas(T, meta['pair'], by); R = R[R.condition == meta['condition']]
            for cls in ('TI', 'TD'):
                a = R[R.cls == cls]
                for q, nm in (('across_cd', 'across'), ('within_cd', 'within'), ('acc_xor', 'xor'), ('acc_task', 'task')):
                    r[f'd{nm}_{cls}_{by}'], r[f'd{nm}_{cls}_{by}_sem'] = ms(a[f'd_{q}']) if len(a) else (np.nan, np.nan)
        b = sel(B)
        if len(b):
            for lvl in ('2.0', '3.0'):
                r[f'acc_noise_x{lvl}'], _ = ms(b[(b.test == 'noise') & (b.level.astype(str) == lvl)].groupby('seed').acc.mean())
            for lvl in ('0.1', '0.3', '0.5'):
                r[f'acc_silence_{lvl}'], _ = ms(b[(b.test == 'silence_random') & (b.level.astype(str) == lvl)].groupby('seed').acc.mean())
            sg = b[b.test == 'silence_group']
            for grp in ('label_TI', 'label_TD', 'pool_TI', 'pool_TD'):
                gg = sg[sg.level == grp].groupby('seed').acc.mean(); rr = sg[sg.level == f'random_{grp}'].groupby('seed').acc.mean()
                if len(gg):
                    r[f'silence_{grp}_minus_random'], r[f'silence_{grp}_minus_random_sem'] = ms((gg - rr.reindex(gg.index)).to_numpy())
                    r[f'silence_{grp}_acc'], _ = ms(gg)
        rows.append(r)
    S = pd.DataFrame(rows).sort_values(['pair', 'condition'])
    os.makedirs(os.path.join(F.RES, 'tables'), exist_ok=True)
    S.to_csv(os.path.join(F.RES, 'tables', 'summary_conditions.csv'), index=False)
    print(S[['pair', 'condition', 'n_nets', 'acc', 'frac_reached_criterion', 'check_passed', 'within_cd', 'across_cd', 'acc_xor', 'acc_task',
             'dacross_TI_label', 'dxor_TI_label', 'dacross_TD_label', 'dxor_TD_label', 'snccgp_frac_below_05']].round(3).to_string())
    return S


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        F.set_root(results=sys.argv[1], figures=sys.argv[2] if len(sys.argv) > 2 else None, grid=sys.argv[3] if len(sys.argv) > 3 else None)
    main()
