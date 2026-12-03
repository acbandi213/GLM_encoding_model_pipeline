"""Q4 — per-neuron model terms along the snCCGP continuum (label-free).

    python -m analysis.reuse_separation.run_q4 [--smoke]

snCCGP is taken from the label half, the model terms from the decode half of the same split (lib/terms.py), so the two
axes of every plot come from disjoint trials. Statistics are computed within each (split, direction) and then averaged.

Outputs (results/): q4_spearman_sessions.csv, q4_tests.csv, q4_bins.csv (20 quantile bins of snCCGP, with hierarchical
bootstrap CIs), q4_lowess.csv, q4_knee.csv (slopes below the TD cut, between the cuts, above the TI cut), q4_cuts.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from analysis.reuse_separation.lib import cli, data, labels as LB, paths as P, stats as ST, terms as TM

YS = ['share_inter', 'share_task', 'share_choice', 'v_inter', 'v_task', 'v_choice', 'flip', 'r2']
N_BINS, MIN_NEURONS = 20, 10


def _partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    a, b = res(rx), res(ry)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan


def spearman_sessions(T, ys):
    """Per session: Spearman(snCCGP, y) within each (split, direction), averaged; and the partial correlation given r2."""
    rows = []
    for (tag, sid, animal), d in T.groupby(['tag', 'sid', 'animal'], sort=False):
        acc = {y: [] for y in ys}; par = {y: [] for y in ys}
        for _, g in d.groupby(['seed', 'dir']):
            g = g[np.isfinite(g.snCCGP)]
            for y in ys:
                h = g[np.isfinite(g[y])]
                if len(h) >= MIN_NEURONS and h[y].nunique() > 1:
                    acc[y].append(spearmanr(h.snCCGP, h[y]).correlation)
                    if y != 'r2':
                        par[y].append(_partial_spearman(h.snCCGP.to_numpy(), h[y].to_numpy(), h.r2.to_numpy()))
        r = dict(tag=tag, sid=sid, animal=animal, n_neurons=d.col.nunique())
        for y in ys:
            r[f'rho_{y}'] = float(np.nanmean(acc[y])) if acc[y] else np.nan
            r[f'prho_{y}'] = float(np.nanmean(par[y])) if par[y] else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def pooled_demeaned(T, y):
    """Spearman of session-demeaned snCCGP against session-demeaned y, per (split, direction), averaged."""
    out = []
    for _, g in T.groupby(['seed', 'dir']):
        g = g[np.isfinite(g.snCCGP) & np.isfinite(g[y])]
        x = g.snCCGP - g.groupby('sid').snCCGP.transform('mean'); v = g[y] - g.groupby('sid')[y].transform('mean')
        out.append(spearmanr(x, v).correlation)
    return float(np.mean(out))


def bin_table(T, edges):
    T = T[np.isfinite(T.snCCGP)]
    b = np.clip(np.searchsorted(edges, T.snCCGP.to_numpy(), side='right') - 1, 0, len(edges) - 2)
    g = T.assign(bin=b).groupby('bin')
    out = g.agg(snCCGP=('snCCGP', 'mean'), n=('snCCGP', 'size'), share_inter=('share_inter', 'mean'), share_task=('share_task', 'mean'),
                share_choice=('share_choice', 'mean'), flip=('flip', 'mean'), r2=('r2', 'mean'),
                v_inter=('v_inter', 'sum'), v_task=('v_task', 'sum'), v_choice=('v_choice', 'sum'))
    tot = out.v_inter + out.v_task + out.v_choice
    out['cshare_inter'], out['cshare_task'], out['cshare_choice'] = out.v_inter / tot, out.v_task / tot, out.v_choice / tot
    if 'pshare_inter' in T:
        out['pshare_inter'] = g.pshare_inter.mean(); out['pshare_task'] = g.pshare_task.mean()
    return out.drop(columns=['v_inter', 'v_task', 'v_choice']).reindex(range(len(edges) - 1))


def bins_with_ci(T, n_boot=500, seed=0):
    edges = np.quantile(T.snCCGP[np.isfinite(T.snCCGP)], np.linspace(0, 1, N_BINS + 1)); edges[-1] += 1e-9
    B = bin_table(T, edges)
    by_s = {s: g for s, g in T.groupby('sid')}; an = T.drop_duplicates('sid').set_index('sid').animal
    ids = an.unique(); sess = {a: an.index[an == a].to_numpy() for a in ids}
    rng = np.random.default_rng(seed); boots = []
    for _ in range(n_boot):
        pick = rng.choice(ids, len(ids)) if len(ids) >= 3 else ids
        ss = np.concatenate([rng.choice(sess[a], len(sess[a])) for a in pick])
        boots.append(bin_table(pd.concat([by_s[s] for s in ss], ignore_index=True), edges).to_numpy(float))
    boots = np.array(boots)
    lo, hi = np.nanpercentile(boots, 2.5, 0), np.nanpercentile(boots, 97.5, 0)
    for j, c in enumerate(B.columns):
        if c not in ('snCCGP', 'n'):
            B[f'{c}_lo'], B[f'{c}_hi'] = lo[:, j], hi[:, j]
    B['edge_lo'], B['edge_hi'] = edges[:-1], edges[1:]
    return B.reset_index()


def knee(N, cuts, y='share_inter', n_boot=2000, seed=0):
    """OLS slope of y on snCCGP (neuron means) below the TD cut, between the cuts and above the TI cut; bootstrap over sessions."""
    ti, td = cuts
    def slopes(d):
        out = []
        for m in (d.snCCGP <= td, (d.snCCGP > td) & (d.snCCGP < ti), d.snCCGP >= ti):
            h = d[m & np.isfinite(d[y])]
            out.append(np.polyfit(h.snCCGP, h[y], 1)[0] if len(h) >= 20 and h.snCCGP.std() > 0 else np.nan)
        return np.array(out + [out[0] - out[1]])
    obs = slopes(N)
    by_s = {s: g for s, g in N.groupby('sid')}; ss = list(by_s); rng = np.random.default_rng(seed)
    B = np.array([slopes(pd.concat([by_s[s] for s in rng.choice(ss, len(ss))])) for _ in range(n_boot)])
    lo, hi = np.nanpercentile(B, 2.5, 0), np.nanpercentile(B, 97.5, 0)
    return pd.DataFrame(dict(segment=['below TD cut', 'between cuts', 'above TI cut', 'TD tail − middle'], y=y, slope=obs, ci_lo=lo, ci_hi=hi))


def main():
    args = cli.parse(__doc__)
    from statsmodels.nonparametric.smoothers_lowess import lowess
    LB.build_all()
    T, wall = TM.run(sids=cli.sids(args), n_jobs=args.n_jobs, overwrite=args.overwrite)
    cli.log_timing(args, 'terms', wall, cli.job_seconds(T))
    tests, sess, bins, low, kn, cuts = [], [], [], [], [], []
    for tag, d in T.groupby('tag', sort=False):
        ys = YS + (['pshare_inter', 'pshare_task'] if 'pshare_inter' in d and d.pshare_inter.notna().any() else [])
        SS = spearman_sessions(d, ys); sess.append(SS)
        for y in ys:
            prim = y == 'share_inter'
            r = ST.one_sample(SS, f'rho_{y}', 0.0, f'Spearman(snCCGP, {y}) within session')
            tests.append(dict(tag=tag, y=y, primary=prim, kind='spearman', pooled_demeaned=pooled_demeaned(d, y), **r))
            if y != 'r2':
                tests.append(dict(tag=tag, y=y, primary=False, kind='partial spearman | r2', pooled_demeaned=np.nan,
                                  **ST.one_sample(SS, f'prho_{y}', 0.0, f'partial Spearman(snCCGP, {y} | r2) within session')))
        bins.append(bins_with_ci(d, n_boot=100 if args.smoke else 500).assign(tag=tag))
        N = d.groupby(['sid', 'animal', 'col'], as_index=False)[['snCCGP'] + ys].mean()            # neuron means over splits
        # cuts: the audited all-trial cuts (used for the knee, on neuron-mean snCCGP) and the mean per-split label-half cuts
        L = pd.concat([LB.label_table(tag, m, s).assign(seed=s) for m, s in P.SPLITS])
        c = tuple(data.meta()['cuts'][tag]['all'])                                                  # (TI >=, TD <=)
        cuts.append(dict(tag=tag, TI_cut_all_trials=c[0], TD_cut_all_trials=c[1],
                         TI_cut_label_half=float(L[L.cls == 'TI'].groupby(['seed', 'half']).snCCGP.min().mean()),
                         TD_cut_label_half=float(L[L.cls == 'TD'].groupby(['seed', 'half']).snCCGP.max().mean())))
        for y in ('share_inter', 'share_task'):
            h = N[np.isfinite(N.snCCGP) & np.isfinite(N[y])]
            lw = lowess(h[y], h.snCCGP, frac=0.3, xvals=np.linspace(h.snCCGP.quantile(.005), h.snCCGP.quantile(.995), 80))
            low.append(pd.DataFrame(dict(tag=tag, y=y, snCCGP=np.linspace(h.snCCGP.quantile(.005), h.snCCGP.quantile(.995), 80), value=lw)))
            kn.append(knee(N, c, y, n_boot=200 if args.smoke else 2000).assign(tag=tag))
    TT = pd.DataFrame(tests)
    cli.save(args, 'q4_spearman_sessions.csv', pd.concat(sess, ignore_index=True)); cli.save(args, 'q4_tests.csv', TT)
    cli.save(args, 'q4_bins.csv', pd.concat(bins, ignore_index=True)); cli.save(args, 'q4_lowess.csv', pd.concat(low, ignore_index=True))
    cli.save(args, 'q4_knee.csv', pd.concat(kn, ignore_index=True)); cli.save(args, 'q4_cuts.csv', pd.DataFrame(cuts))
    print(f'\nQ4 — terms wall {wall:.0f} s')
    cli.show(TT, ['tag', 'y', 'kind', 'primary', 'n', 'effect', 'ci_lo', 'ci_hi', 'p', 'pooled_demeaned'])
    cli.show(pd.concat(bins, ignore_index=True), ['tag', 'bin', 'snCCGP', 'n', 'share_inter', 'cshare_inter', 'share_task', 'cshare_task', 'flip', 'r2'])
    cli.show(pd.concat(kn, ignore_index=True)); cli.show(pd.DataFrame(cuts))


if __name__ == '__main__':
    main()
