"""Tables for the notebook (Phases 2–3), assembled from the cached runs in ~/scratch/ti_nulls and written to results/."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from analysis.nulls_labelfree import reuse, nulls as NL, nullstats as NS

RES = os.path.join(reuse.HERE, 'results')
KEY = ['across_TD', 'across_random', 'across_TI', 'within_TD', 'within_random', 'within_TI', 'gap_TI_random', 'gap_random_TD',
       'aw_TI', 'aw_TD', 'abl_across_TI', 'abl_within_TI', 'abl_across_TD', 'abl_within_TD', 'abl_asym', 'pop_within',
       'pop_across', 'pop_cos', 'frac_reversed', 'sn_sd', 'sn_frac_below_half']
LABEL = {'across_TD': 'three-point across, TD', 'across_random': 'three-point across, random', 'across_TI': 'three-point across, TI',
         'within_TD': 'three-point within, TD', 'within_random': 'three-point within, random', 'within_TI': 'three-point within, TI',
         'gap_TI_random': 'across gap TI − random', 'gap_random_TD': 'across gap random − TD', 'aw_TI': 'TI across − within',
         'aw_TD': 'TD across − within', 'abl_across_TI': 'ablation −TI, across', 'abl_within_TI': 'ablation −TI, within',
         'abl_across_TD': 'ablation −TD, across', 'abl_within_TD': 'ablation −TD, within',
         'abl_asym': 'ablation asymmetry (−Δ−TI − Δ−TD)', 'pop_within': 'population within', 'pop_across': 'population across',
         'pop_cos': 'population CD cosine', 'frac_reversed': 'fraction of neurons reversed', 'sn_sd': 'snCCGP SD (per session)',
         'sn_frac_below_half': 'fraction snCCGP < 0.5 (per session)'}


def _save(df, name):
    os.makedirs(RES, exist_ok=True); df.to_csv(os.path.join(RES, name), index=False); return df


# ═══ nulls ══════════════════════════════════════════════════════════════════════════════════════════════════════════
def calibration():
    C = NL.calibrate()
    s = C.groupby(['species', 'null', 'replace_ctx']).agg(n_sessions=('param', 'size'), median=('param', 'median'),
                                                           q25=('param', lambda v: v.quantile(.25)), q75=('param', lambda v: v.quantile(.75)),
                                                           n_at_grid_edge=('status', lambda v: int((v != 'ok').sum()))).reset_index()
    return C, _save(s, 'a2_calibration.csv')


def identity_check():
    rows = []
    for tag in ('mouse', 'fef'):
        O, I = NL.load('observed', tag).set_index('sid'), NL.load('identity_swap', tag).set_index('sid')
        num = [c for c in O.columns if O[c].dtype.kind == 'f' and c != 'seconds']
        rows.append(dict(species=tag, n_stats=len(num), max_abs_diff=float((O[num] - I.loc[O.index, num]).abs().max().max())))
    return pd.DataFrame(rows)


def null_tables():
    T = pd.concat([NS.comparison_table(tag, stats_=KEY) for tag in ('mouse', 'fef')], ignore_index=True)
    T['quantity'] = T.stat.map(LABEL)
    Tsw = pd.concat([NS.comparison_table(tag, nulls=('N1', 'N3'), replace_ctx=1, stats_=KEY) for tag in ('mouse', 'fef')], ignore_index=True)
    Tsw['quantity'] = Tsw.stat.map(LABEL)
    SP = pd.concat([NS.species_level(tag) for tag in ('mouse', 'fef')], ignore_index=True)
    return _save(T, 'a2_null_comparison.csv'), _save(Tsw, 'a2_null_comparison_roleswap.csv'), _save(SP, 'a2_snccgp_shape.csv')


def primary_tests(T, SP):
    """P1–P4 in one table (the pre-specified primary tests)."""
    def row(test, species, null, stat, src=T):
        r = src[(src.species == species) & (src['null'] == null) & (src.stat == stat)]
        if r.empty:
            return None
        r = r.iloc[0]
        if 'p_session_mean' in r and np.isfinite(r.get('p_session_mean', np.nan)):
            return dict(test=test, species=species, null=null, statistic=LABEL.get(stat, stat), observed=r.observed_mean,
                        null_value=r.null_mean, null_95=f'[{r.null_lo:.3f}, {r.null_hi:.3f}]', p=r.p_session_mean,
                        sessions_beyond_null95=f'{r.frac_above_null95:.0%} above / {r.frac_below_null95:.0%} below',
                        sign=f'{r.frac_above_null_median:.0%} of {int(r.n_sessions)} above null median (p={r.p_sign:.2g})')
        return dict(test=test, species=species, null=null, statistic=LABEL.get(stat, stat), observed=r.observed_mean,
                    null_value=r.null_mean, null_95=f'Δ CI [{r.diff_ci_lo:+.3f}, {r.diff_ci_hi:+.3f}]', p=r.p_wilcoxon,
                    sessions_beyond_null95='(deterministic null)', sign=f'{r.frac_obs_gt_null:.0%} of {int(r.n_sessions)} obs > null')
    rows = []
    for null in ('N2', 'N3', 'N4'):
        rows.append(row('P1 FEF below-chance TD transfer', 'fef', null, 'across_TD'))
    for sp in ('mouse', 'fef'):
        for st in ('gap_TI_random', 'gap_random_TD', 'abl_across_TI', 'abl_across_TD', 'abl_asym'):
            rows.append(row('P2 gaps and ablation asymmetry', sp, 'N3', st))
    for st in ('across_TD', 'frac_reversed', 'sn_frac_below_half'):
        rows.append(row('P3 mouse reversals', 'mouse', 'N3', st))
    for sp in ('mouse', 'fef'):
        for st in ('sn_sd', 'sn_iqr', 'sn_skew', 'sn_frac_ge_TIcut', 'sn_frac_le_TDcut', 'sn_frac_below_half'):
            r = SP[(SP.species == sp) & (SP['null'] == 'N3') & (SP.stat == st)]
            if len(r):
                r = r.iloc[0]
                rows.append(dict(test='P4 snCCGP distribution shape (pooled)', species=sp, null='N3', statistic=st, observed=r.observed,
                                 null_value=r.null_mean, null_95=f'[{r.null_lo:.3f}, {r.null_hi:.3f}]', p=r.p_two_sided,
                                 sessions_beyond_null95='(species level)', sign=''))
    return _save(pd.DataFrame([r for r in rows if r]), 'a2_primary_tests_P1_P4.csv')


def verdict_matrix(T):
    """For each null: does it reproduce each observation? yes = observed inside the null's 95 % band (random nulls) or
    |obs − null| not significant at p < 0.05 (deterministic nulls); partly = inside the band but >= 25 % of sessions outside."""
    obs_rows = ['across_TD', 'across_random', 'across_TI', 'within_TD', 'within_TI', 'gap_TI_random', 'gap_random_TD',
                'abl_across_TI', 'abl_across_TD', 'abl_asym', 'pop_within', 'pop_across', 'pop_cos', 'frac_reversed']
    rows = []
    for (sp, null), g in T.groupby(['species', 'null']):
        for st in obs_rows:
            r = g[g.stat == st]
            if r.empty:
                continue
            r = r.iloc[0]
            if np.isfinite(r.get('p_session_mean', np.nan)):
                inside = r.null_lo <= r.observed_mean <= r.null_hi
                out_frac = r.frac_above_null95 + r.frac_below_null95
                v = 'yes' if inside and out_frac < .25 else ('partly' if inside else 'no')
            else:
                v = 'yes' if not (r.p_wilcoxon < .05) else 'no'
            rows.append(dict(species=sp, null=null, observation=LABEL[st], reproduced=v))
    V = pd.DataFrame(rows).pivot_table(index=['species', 'observation'], columns='null', values='reproduced', aggfunc='first')
    return V


# ═══ A0 ═════════════════════════════════════════════════════════════════════════════════════════════════════════════
def a0_tables():
    from analysis.nulls_labelfree import a0_tuning as A0
    T3, TA, L = A0.run_relabelled()
    S3, AS = A0.relabelled_stats(T3, TA)
    M = A0.matched_sessions(A0.run_matched())
    rows = []
    for sp, g in M.groupby('species'):
        w = g.pivot(index='sid', columns='pop', values=['across_cd', 'within_cd', 'aw', 'strength'])
        for cls, ref in (('TI', 'matched_TI'), ('TD', 'matched_TD'), ('caliper_TI', 'caliper_matched_TI'), ('caliper_TD', 'caliper_matched_TD')):
            for y in ('across_cd', 'within_cd', 'aw'):
                a, b = w[y][cls], w[y][ref]; ok = a.notna() & b.notna()
                rows.append(dict(species=sp, group=cls, control=ref, measure=y, n=int(ok.sum()), group_mean=a[ok].mean(),
                                 control_mean=b[ok].mean(), diff=(a - b)[ok].mean(), p=float(stats.wilcoxon(a[ok], b[ok]).pvalue),
                                 strength_group=w['strength'][cls][ok].mean(), strength_control=w['strength'][ref][ok].mean()))
    return _save(S3, 'a0_relabelled_three_point.csv'), _save(AS, 'a0_relabelled_ablation.csv'), _save(pd.DataFrame(rows), 'a0_matched.csv'), M, L


# ═══ A3 / A4 ════════════════════════════════════════════════════════════════════════════════════════════════════════
def a3_tables():
    from analysis.nulls_labelfree import fef_dirs as FD
    d = pd.read_parquet(os.path.join(FD.OUT, 'a3_units.parquet'))
    D = pd.read_csv(os.path.join(FD.OUT, 'a3_descriptives.csv')); tests = pd.read_csv(os.path.join(FD.OUT, 'a3_tests.csv'))
    p = json.load(open(os.path.join(FD.OUT, 'n4_params.json')))
    return d, _save(D, 'a3_descriptives.csv'), _save(tests, 'a3_tests.csv'), p


def a4_tables():
    from analysis.nulls_labelfree import a4_structure as A4
    C = pd.read_pickle(os.path.join(A4.OUT, 'coupling.pkl')); CS = pd.read_pickle(os.path.join(A4.OUT, 'clustering_space.pkl'))
    rows = []
    for key, lab in (('fef_weights', 'FEF stored coupling weights'), ('fef_proxy', 'FEF residual-correlation proxy'),
                     ('mouse_proxy', 'mouse residual-correlation proxy')):
        o = C[key]
        for cls in ('TI', 'TD'):
            obs = o[f'obs_{cls}']; nul = o['null'][cls]
            om = float(obs.mean())
            rows.append(dict(measure=lab, targets=cls, n_sessions=len(obs), observed=om, null_mean=float(nul.mean()),
                             null_lo=float(nul.quantile(.025)), null_hi=float(nul.quantile(.975)),
                             p_one_sided=float(((nul >= om).sum() + 1) / (len(nul) + 1)),
                             frac_sessions_pos=float((obs > 0).mean())))
    coup = _save(pd.DataFrame(rows), 'a4_coupling_vs_label_null.csv')
    ep = _save(pd.DataFrame([dict(species=s, **{k: v for k, v in CS[f'epairs_{s}'].items() if k != 'obs_angles'}) for s in ('mouse', 'fef')]),
               'a4_epairs.csv')
    md = CS['mouse_distances']
    dist = dict(n_sessions=len(md), TI_TI=md.TI_TI.mean(), TI_TD=md.TI_TD.mean(), all_pairs=md.all_pairs.mean(),
                z_TI_TI=md.z_TI_TI.mean(), p_z_TI_TI=float(stats.wilcoxon(md.z_TI_TI.dropna()).pvalue),
                z_TI_TD=md.z_TI_TD.mean(), p_z_TI_TD=float(stats.wilcoxon(md.z_TI_TD.dropna()).pvalue))
    return C, coup, ep, CS, dist


# ═══ Part B ═════════════════════════════════════════════════════════════════════════════════════════════════════════
def partb_tables():
    from analysis.nulls_labelfree import partb as PB
    U = pd.read_parquet(os.path.join(PB.OUT, 'units_A_only.parquet'))
    uni = pd.read_csv(os.path.join(PB.OUT, 'b2_univariate.csv')); mods = pd.read_csv(os.path.join(PB.OUT, 'b2_models.csv'))
    mods_c = pd.read_csv(os.path.join(PB.OUT, 'b2_models_class.csv'))
    G, SS = pd.read_parquet(os.path.join(PB.OUT, 'b3_groups.parquet')), pd.read_parquet(os.path.join(PB.OUT, 'b3_soft_subspace.parquet'))
    rec = []
    G = G.assign(aw_AB=G.across_AB - G.within_A)      # generalisation-specific part: across advantage beyond within
    for rule in sorted({r for r in G.rule.unique() if r not in ('oracle', 'random')}):
        for meas in ('across_AB', 'within_A', 'aw_AB'):
            for ver in ('caliper', 'nn'):
                rec.append(PB.recovery(G, rule, meas, ver)[1])
    STRENGTH = G.groupby(['species', 'a', 'rule', 'grp']).strength.mean().unstack('grp')
    REC = pd.concat(rec, ignore_index=True)
    _, SOFT = PB.soft_summary(SS); SUB = PB.subspace_summary(SS)
    pool = U.groupby(['species', 'a']).agg(n_rows=('col', 'size'), sessions=('sid', 'nunique'), frac_in_class=('in_class', 'mean'),
                                          median_pool=('col', lambda c: U.loc[c.index].groupby(['sid', 'seed', 'lh']).size().median())).reset_index()
    return (U, _save(uni, 'b2_univariate.csv'), _save(mods, 'b2_models.csv'), _save(mods_c, 'b2_models_class_pool.csv'),
            G, _save(REC, 'b3_recovery.csv'), _save(SOFT, 'b3_soft_readout.csv'), _save(SUB, 'b3_shared_subspace.csv'), pool, STRENGTH)
