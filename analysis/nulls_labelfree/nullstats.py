"""Comparison of the observed statistics with the nulls.  The session is the unit.

Random nulls (N3, N3b, N4 — 200 surrogates): per session the observed value's percentile within its 200 null values,
the fraction of sessions outside the null's central 95 %, a sign test of observed vs the null median, a per-animal
breakdown, and the null distribution of the SESSION-MEAN statistic (one mean per surrogate, same sessions as observed).
Deterministic nulls (N1, N2 — one surrogate: the null fixes every neuron's task-B tuning): observed − null per session,
Wilcoxon over sessions, sign counts, and a hierarchical bootstrap CI (animals, then sessions within animals).
Species-level snCCGP distribution shape (P4): pooled over sessions, one value per surrogate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from analysis.nulls_labelfree import nulls as NL

STATS = ['across_TD', 'across_random', 'across_TI', 'within_TD', 'within_random', 'within_TI', 'gap_TI_random',
         'gap_random_TD', 'aw_TI', 'aw_random', 'aw_TD', 'abl_across_TI', 'abl_within_TI', 'abl_across_TD', 'abl_within_TD',
         'abl_asym', 'pop_within', 'pop_across', 'pop_cos', 'sn_sd', 'sn_iqr', 'sn_skew', 'sn_frac_below_half',
         'sn_frac_ge_TIcut', 'sn_frac_le_TDcut', 'frac_reversed']
SPECIES_STATS = ['sn_sd', 'sn_iqr', 'sn_skew', 'sn_frac_below_half', 'sn_frac_ge_TIcut', 'sn_frac_le_TDcut', 'frac_reversed',
                 'cut_TI', 'cut_TD']


def hier_boot(df, col, n=2000, seed=0):
    """95 % CI of the mean of `col` resampling animals, then sessions within the drawn animals."""
    rng = np.random.default_rng(seed)
    groups = [g[col].dropna().to_numpy() for _, g in df.groupby('animal')]
    groups = [g for g in groups if len(g)]
    means = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        vals = np.concatenate([groups[i][rng.integers(0, len(groups[i]), len(groups[i]))] for i in pick])
        means.append(vals.mean())
    return np.percentile(means, [2.5, 97.5])


def compare_random(obs, null, stat):
    o = obs.set_index('sid')[stat].dropna()
    N = null.pivot_table(index='k', columns='sid', values=stat)
    sids = [s for s in o.index if s in N.columns]
    o, N = o.loc[sids], N[sids]
    pct = pd.Series({s: float((N[s].dropna() < o[s]).mean() + .5 * (N[s].dropna() == o[s]).mean()) for s in sids})
    lo, hi, med = N.quantile(.025), N.quantile(.975), N.median()
    beyond_hi, beyond_lo = (o > hi), (o < lo)
    nm = N.mean(1)                                          # session-mean statistic per surrogate
    om = o.mean()
    p2 = 2 * min((nm >= om).mean(), (nm <= om).mean())
    animal = obs.set_index('sid').animal.loc[sids]
    per_an = pd.DataFrame(dict(diff=o - med, above=o > med, animal=animal)).groupby('animal').agg(
        n=('diff', 'size'), mean_diff=('diff', 'mean'), frac_above=('above', 'mean'))
    sign = stats.binomtest(int((o > med).sum()), len(o)).pvalue if len(o) else np.nan
    return dict(stat=stat, n_sessions=len(o), observed_mean=float(om), null_mean=float(nm.mean()),
                null_lo=float(nm.quantile(.025)), null_hi=float(nm.quantile(.975)), p_session_mean=float(min(p2 + 1 / len(nm), 1)),
                frac_above_null95=float(beyond_hi.mean()), frac_below_null95=float(beyond_lo.mean()),
                frac_above_null_median=float((o > med).mean()), p_sign=float(sign), median_percentile=float(pct.median()),
                per_animal='; '.join(f'{a}: {r.frac_above:.0%} above (n={r.n}, Δ {r.mean_diff:+.3f})' for a, r in per_an.iterrows()))


def compare_fixed(obs, null, stat):
    o = obs.set_index('sid')[[stat, 'animal']].rename(columns={stat: 'obs'})
    n = null.set_index('sid')[stat].rename('null')
    d = o.join(n, how='inner').dropna()
    d['diff'] = d.obs - d.null
    ci = hier_boot(d.reset_index(), 'diff') if len(d) >= 3 else (np.nan, np.nan)
    p = stats.wilcoxon(d['diff']).pvalue if len(d) >= 5 and (d['diff'] != 0).any() else np.nan
    per_an = d.groupby('animal')['diff'].agg(['size', 'mean'])
    return dict(stat=stat, n_sessions=len(d), observed_mean=float(d.obs.mean()), null_mean=float(d.null.mean()),
                diff_mean=float(d['diff'].mean()), diff_ci_lo=float(ci[0]), diff_ci_hi=float(ci[1]), p_wilcoxon=float(p),
                frac_obs_gt_null=float((d['diff'] > 0).mean()),
                per_animal='; '.join(f'{a}: Δ {r["mean"]:+.3f} (n={int(r["size"])})' for a, r in per_an.iterrows()))


def comparison_table(tag, nulls=('N1', 'N2', 'N3', 'N3b', 'N4'), replace_ctx=2, stats_=STATS):
    obs = NL.load('observed', tag)
    rows = []
    for null in nulls:
        N = NL.load(null, tag, replace_ctx)
        if N.empty:
            continue
        f = compare_random if N.k.nunique() > 1 else compare_fixed
        for s in stats_:
            if s in N and s in obs:
                rows.append(dict(species=tag, null=null, replace_ctx=replace_ctx, **f(obs, N, s)))
    return pd.DataFrame(rows)


def species_level(tag, nulls=('N1', 'N2', 'N3', 'N3b', 'N4'), replace_ctx=2):
    """P4: pooled snCCGP distribution shape, observed vs each null (random nulls: 200 values; fixed: 1)."""
    obs = NL.species_stats(NL.load('observed', tag, what='neur'), tag)
    rows = []
    for null in nulls:
        N = NL.load(null, tag, replace_ctx, what='neur')
        if N.empty:
            continue
        per_k = pd.DataFrame([NL.species_stats(g, tag) for _, g in N.groupby('k')])
        for s in SPECIES_STATS:
            v = per_k[s].to_numpy()
            rows.append(dict(species=tag, null=null, replace_ctx=replace_ctx, stat=s, observed=obs[s], null_mean=float(v.mean()),
                             null_lo=float(np.quantile(v, .025)) if len(v) > 1 else np.nan,
                             null_hi=float(np.quantile(v, .975)) if len(v) > 1 else np.nan,
                             p_two_sided=float(min(2 * min((v >= obs[s]).mean(), (v <= obs[s]).mean()) + 1 / len(v), 1)) if len(v) > 1 else np.nan))
    return pd.DataFrame(rows)


def null_session_means(tag, null, stats_, replace_ctx=2):
    """Per surrogate k: the session-mean of each statistic (for plotting null bands)."""
    N = NL.load(null, tag, replace_ctx)
    obs = NL.load('observed', tag)
    out = {}
    for s in stats_:
        o = obs.set_index('sid')[s].dropna()
        P = N.pivot_table(index='k', columns='sid', values=s)
        cols = [c for c in o.index if c in P.columns]
        out[s] = P[cols].mean(1)
    return pd.DataFrame(out)
