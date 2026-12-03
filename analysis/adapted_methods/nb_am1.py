"""Cells of the thin notebook of AM1 (analysis/notebooks/AM1_continuum_labelfree.ipynb).

The notebook computes nothing: it loads the tables that run_am1.py wrote to results/am1/, calls the figure functions of
lib/plots_am1.py inline and prints two tables. This module defines NAME and CELLS = [(kind, source), ...];
build_notebooks.py prepends the shared setup cell, builds and executes the notebook.

Every number in the text cells is read from those tables when this module is imported (the dictionary V below), so the
prose cannot drift from the tables; the wording itself was written for the full run of 2026-10-11 and must be reread
if a rerun changes a verdict. (A --smoke build takes the numbers from results/smoke/am1/ only when AM_SMOKE=1 is set
in the environment of the builder.)
"""
import json
import os

import pandas as pd

NAME = 'AM1_continuum_labelfree'

_RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', *(('smoke',) if os.environ.get('AM_SMOKE') == '1' else ()), 'am1')
_SPECIES = {'mouse': 'm', 'fef': 'f'}                                       # prefix of a species in V


def _numbers():
    """Every number the prose quotes, from the tables of the run: {name: value}, 'm_' = mouse, 'f_' = macaque."""
    csv = lambda name: pd.read_csv(os.path.join(_RES, name))
    T, E, C, K, PC, ST, G1, VD = (csv(f'{n}.csv') for n in ('tests', 'epairs', 'cluster_summary', 'clusters', 'power_curve', 'cluster_stability', 'gmm1d', 'verdicts'))
    S = json.load(open(os.path.join(_RES, 'summary.json')))
    V = {}
    for tag, a in _SPECIES.items():
        t = lambda tid: T[(T.species == tag) & (T.test_id == tid)].iloc[0]
        ix = S[tag]['index']
        c = C[(C.species == tag) & (C.reg == 0.35) & (C['shuffle'] == 'across neurons')].iloc[0]
        k = K[(K.species == tag) & (K.reg == 0.35)]
        an = E[(E.species == tag) & (E.scope == 'animal') & (E.feature_set == 'primary') & (E.variant == 'copula')].set_index('id')
        pc = PC[(PC.species == tag) & (PC.separation < ix['separation_compatible'])].iloc[-1]
        rf = ST[(ST.species == tag) & (ST.kind == 'refit')]
        p1, p2, pc2, p3a, p3b, rel, tails = t('P1'), t('P2'), t('P2.calibrated'), t('P3a'), t('P3b'), t('E1.reliability'), t('E1.tails')
        ctl, ctl_rl, beyond = t('E2.control.copula'), t('E2.control.rl'), t('E3.bic.beyond')
        v = dict(
            n=f'{S[tag]["n_neurons"]:,}', n_sess=S[tag]['n_sessions'], n_anim=S[tag]['n_animals'], n_prof=f'{int(p2.n):,}',
            dip_p=f'{p1.p:.3f}', dip_p2=f'{p1.p:.2f}', dip_sess=int(p1.sess_n), dip_rej=int(round(p1.frac_sessions * p1.sess_n)),
            k1d=int(ix['k_bic_1d']), peaks=int(ix['peaks_bic_1d']), skew=t('E1.gmm1d').note.split('skewness of the index ')[1].split(',')[0],
            r=f'{rel.mean_a:.2f}', rpct=f'{100 * rel.mean_a:.0f}', noise=f'{ix["noise_sd"]:.3f}', total=f'{ix["total_sd"]:.3f}',
            pow=f'{ix["power_compatible"]:.2f}', sep=f'{ix["separation_compatible"]:.3f}', pow_med=f'{ix["power"]:.2f}', sep_med=f'{ix["separation"]:.3f}',
            pow_lo=f'{pc.power:.2f}', sep_lo=f'{pc.separation:.3f}', cut_ti=f'{ix["cut_TI"]:.3f}', cut_td=f'{ix["cut_TD"]:.3f}',
            ti_same=f'{100 * tails.mean_a:.0f}', td_same=f'{100 * tails.mean_b:.0f}', opp=f'{100 * tails.effect:.0f}',
            src_null=f'{p2.mean_b:.1f}', src_eff=f'{-p2.effect:.1f}', src_cal=f'{-p2.calib_effect:.1f}',
            ang=f'{pc2.mean_a:.1f}', null=f'{pc2.mean_b:.1f}', eff=f'{-pc2.effect:.1f}', eff_pct=f'{-100 * pc2.effect / pc2.mean_b:.0f}',
            p_floor=f'{pc2.p:.3f}', other=f'{-t("E2.primary.copula_other").effect:.1f}',
            in_n=int(pc2.sess_n), in_eff=f'{pc2.sess_effect:+.1f}', in_lo=f'{pc2.sess_ci_lo:+.1f}', in_hi=f'{pc2.sess_ci_hi:+.1f}',
            in_p='p < 0.001' if pc2.p_wilcoxon < 1e-3 else f'p = {pc2.p_wilcoxon:.2f}', in_frac=f'{100 * pc2.frac_sessions:.0f}',
            an_below=int(((an.effect < 0) & (an.p_cal < .05)).sum()), an_n=len(an),
            ctl=f'{-ctl.effect:.1f}', ctl_null=f'{ctl.mean_b:.1f}', ctl_in=f'{ctl.sess_effect:+.1f}',
            ctl_rl=f'{ctl_rl.effect:+.1f}', ctl_rl_in=f'{ctl_rl.sess_effect:+.1f}',
            ctl_rl_in_p='p < 0.001' if ctl_rl.p_wilcoxon < 1e-3 else f'p = {ctl_rl.p_wilcoxon:.2f}', ctl_rl_other=f'{t("E2.control.rl_other").effect:+.1f}',
            ctl_rl_other_p=f'{t("E2.control.rl_other").p:.3f}',
            cvk=int(S[tag]['cv_k']['0.35']), k=int(p3a.mean_a), flat=p3a.note.split('of its minimum for k = ')[1].split(';')[0].replace('..', ' to '), k_beyond=int(beyond.mean_a),
            mi=f'{p3b.mean_a:.3f}', mi0=f'{p3b.mean_b:.3f}', mi_pct=f'{100 * c.mi_fraction_ceiling:.0f}', mi_p='p < 0.001' if p3b.p < 1e-3 else f'p = {p3b.p:.3f}',
            mi_in=f'{p3b.sess_effect:.3f}', mi_in_n=int(p3b.sess_n), mi_in_p='p < 0.001' if p3b.p_wilcoxon < 1e-3 else f'p = {p3b.p_wilcoxon:.2f}',
            sdr=f'{c.sd_ratio:.2f}', sdr_rel=f'{c.sd_ratio_reliable:.3f}', share=f'{100 * c.share_reliable:.0f}',
            rf_lo=f'{rf.sd_ratio_reliable.min():.3f}', rf_hi=f'{rf.sd_ratio_reliable.max():.3f}', rf_ok=int((rf.sd_ratio_reliable >= 0.9).sum()), rf_n=len(rf),
            rf_share_lo=f'{100 * rf.share_reliable.min():.0f}', rf_share_hi=f'{100 * rf.share_reliable.max():.0f}', ari=f'{rf.ari_run.mean():.2f}',
            ti_lo=f'{100 * k.frac_TI.min():.0f}', ti_hi=f'{100 * k.frac_TI.max():.0f}', td_lo=f'{100 * k.frac_TD.min():.0f}', td_hi=f'{100 * k.frac_TD.max():.0f}',
            cw=f'{c.corr_within:.2f}', ca=f'{c.corr_across:.2f}',
            v1=VD[VD.id == 'P1'][f'verdict_{tag}'].iloc[0], v2=VD[VD.id == 'P2'][f'verdict_{tag}'].iloc[0], v3=VD[VD.id == 'P3'][f'verdict_{tag}'].iloc[0])
        V.update({f'{a}_{key}': val for key, val in v.items()})
    y = E[(E.species == 'fef') & (E.scope == 'animal') & (E.feature_set == 'primary') & (E.variant == 'copula')].set_index('id')
    V.update(f_S=f'{-y.effect["S"]:.1f}', f_Y=f'{-y.effect["Y"]:.1f}', f_Y_p=f'{y.p_cal["Y"]:.2f}', f_Y_n=int(y.n['Y']),
             f_k14=int(S['fef']['bic_k_14_features']['0.35']),
             f_overlap='{:.0f} to {:.0f}'.format(*[S['fef']['pursuit_epochs_min_median_max']['S']['pur_overlap_ms'][i] for i in (0, 2)]))
    return V


V = _numbers()

SUMMARY = '''# AM1. Are TI and TD neurons two groups or the two ends of one continuum? (method adapted from Osako et al. 2026)

**Question.** Every choice neuron has a cross-task generalisation index (snCCGP): how well a threshold on that one neuron's activity that separates left from right choices in one task still separates them in the other task (0.5 = no carry-over, below 0.5 = the preferred side flips). TI (task-independent) neurons are the quarter of choice neurons with the highest index, TD (task-dependent) neurons the quarter with the lowest. Are these two quarters separate groups, or the tails of one continuous distribution? And do neurons share response profiles more than a population without structure would?

**What we did.** We pooled all choice neurons of each species (mouse parietal cortex: {m_n} neurons, {m_n_sess} sessions, {m_n_anim} mice; macaque frontal eye field: {f_n} neurons, {f_n_sess} sessions, {f_n_anim} monkeys). We tested whether the index has more than one peak. We described each neuron by a response profile of 16 numbers (mean activity in 2 tasks × 2 choice sides × 4 trial epochs). We asked whether profiles have closer neighbours than in a matched population without structure, and whether clusters of profiles line up with the index. The index came from one half of the trials and the profiles from the other half.

**Result.** The index has one peak in both species (dip test p = {m_dip_p2}, n = {m_n} neurons, mouse; p = {f_dip_p2}, n = {f_n}, macaque). Nearest neighbours in profile space are {m_eff}° closer than in the matched population in the mouse ({m_ang}° against {m_null}°) and {f_eff}° closer in the macaque ({f_ang}° against {f_null}°). Clusters of profiles hold {m_share}% (mouse) and {f_share}% (macaque) of the reliable variance of the index, and no cluster is mostly TI or mostly TD. The mouse has no preferred number of clusters: the fit still improves at {m_k}, the largest number tried.

**What it means for the paper.** The results are consistent with describing TI and TD as the tails of one continuous distribution. They give no evidence for types or classes. The population is organised (neurons share response profiles), but that organisation carries little of the index.

**Main caveat.** A single peak is weak evidence on its own. The index of one neuron is noisy (correlation between trial halves {m_r} and {f_r}), so two overlapping groups could hide inside one peak. The dip test could detect two groups only in the most extreme case in the mouse (power {m_pow}) and not at all in the macaque (power {f_pow}). The continuum reading therefore rests on the cluster results, and in the mouse the cluster result sits on its pre-set threshold.
'''.format(**V)

METHODS = '''## Methods

**Neurons and trials.** All choice neurons of a species were pooled across sessions; species were analysed separately. Tests were repeated per animal and per session (at least 12 neurons). Trials were split at random into two halves, balanced for task and choice side. The index and the TI and TD quarters came from one half ("label half" on the axes), the response profiles from the other, so they share no trial noise.

**Response profiles.** Mean activity in 2 tasks × 2 choice sides × 4 epochs gave 16 numbers per neuron, z-scored across the 16. Mouse epochs: the first second after cue onset and the three seconds before turn onset; the choice epoch is 2 to 1 s before turn onset. Turn onset is the frame at which the animal arrives at the end of the arm (the start of the inter-trial interval); it enters the turn about 1 s earlier. Macaque epochs: visual, delay, pre-saccadic and peri-saccadic (saccade task); early target motion, pre-pursuit, pursuit onset and early pursuit (pursuit task). Control profiles used activity before the cue or target.

**Tests.** (1) Hartigan's dip test asked whether the index has more than one peak; its power was simulated for two groups plus the measured noise of the index. (2) Each neuron's median angle to its 3 nearest neighbours in profile space was compared with 500 simulated populations that keep each feature's distribution and the correlations between features ("calibrated null"). (3) Gaussian mixture models with 1 to 15 clusters were compared by the Bayesian information criterion (BIC; lower is better). (4) Clusters were compared with the index by mutual information (10,000 shuffles) and by the spread of the index within clusters relative to its total spread.
'''

SETUP = '''# build_notebooks.py prepends the shared setup cell (repository root on sys.path, inline backend)
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from analysis.adapted_methods.lib import paths as P, plots_am1 as PL
table = lambda name: pd.read_csv(P.results('am1', name))
S = json.load(open(P.results('am1', 'summary.json')))
NAME = {'mouse': 'mouse', 'fef': 'macaque'}
show = lambda D: display(D.style.hide(axis='index').set_properties(**{'white-space': 'pre-wrap', 'text-align': 'left', 'vertical-align': 'top'})
                         .set_table_styles([dict(selector='th', props=[('text-align', 'left')])]))
for tag, s in S.items():
    print(f"{NAME[tag]}: {s['n_neurons']:,} choice neurons, {s['n_sessions']} sessions, {s['n_animals']} animals; neurons with a response profile: {s['n_in']['primary']:,}")
'''

FIG = {
    1: ('''## Figure 1. The index has one peak

**What is plotted.** One row per species. Left: the index of all choice neurons; black and blue are the TD and TI quarters; the red curves are one Gaussian (solid) and the mixture of Gaussians with the lowest BIC (dashed). Middle: the index of every neuron measured on the two trial halves. Right: the fraction of 1,000 simulated data sets in which the dip test detects two groups, against the distance between the groups.

**How to read it.** Two separate groups would give two humps on the left and a dip-test p below 0.05. In the middle panel, scatter around the diagonal is the measurement noise of one neuron. On the right, the dashed red line marks the largest distance two groups could have without making the distribution wider than the one observed. The test is informative only if the curve is above 0.8 at that line.

**What it shows.** There is one peak in both species: dip test p = {m_dip_p} (mouse, n = {m_n} neurons) and p = {f_dip_p} (macaque, n = {f_n}). The test rejects in {m_dip_rej} of {m_dip_sess} and {f_dip_rej} of {f_dip_sess} single sessions. The mixture with the lowest BIC has {m_k1d} Gaussians in the mouse and {f_k1d} in the macaque, but their sum has {m_peaks} peak in both. The distribution is skewed (skewness {m_skew} and {f_skew}), and overlapping Gaussians fit a skewed single peak better than one Gaussian does. That is not two groups. The index of one neuron is noisy: the correlation between trial halves is {m_r} and {f_r} (noise SD {m_noise} and {f_noise}; total SD {m_total} and {f_total}). The dip test is weak. In the mouse its power is {m_pow} for two groups {m_sep} apart, the largest distance the observed width allows, and {m_pow_lo} for groups {m_sep_lo} apart. In the macaque it is {f_pow}. The absence of a second peak therefore does not by itself establish a continuum. The quarters are only moderately stable. Of the neurons in a quarter on one trial half, {m_ti_same}% (TI) and {m_td_same}% (TD) are in the same quarter on the other half in the mouse, and {f_ti_same}% and {f_td_same}% in the macaque. {m_opp}% and {f_opp}% land in the opposite quarter (the second diagonal in the macaque panel). These are mostly neurons tuned in one task only: their index is far from 0.5, and its side is set by noise in the other task. In the macaque, task identity is confounded with time in session (one block per task in 24 of 26 sessions), so the index can include slow changes over the session.'''.format(**V),
        'fig = PL.fig1_index(); display(fig); plt.close(fig)'),
    2: ('''## Figure 2. Neurons share response profiles more than a matched population without structure

**What is plotted.** Columns 1 and 2: for every neuron, the median angle to its 3 nearest neighbours in profile space (grey), for the task-period profiles ("primary vectors") and for the control profiles from before the cue or target. Gold: the null of the source paper. Purple: the calibrated null. Column 3: data minus null for each animal (dots) and for all neurons (bars). Column 4: data minus null for variants of the test (circles: task period; squares: control); grey bars span 95% of the null; red ticks show what a simulated population without structure gives.

**How to read it.** Data to the left of a null (a negative difference) mean that neurons have closer neighbours than that null, so they share response profiles. This shows that the population is non-uniform. It does not show discrete groups: an uneven but continuous cloud gives the same result. The gold null is biased: a population without structure already falls {m_src_cal}° (mouse) and {f_src_cal}° (macaque) below it. Read the purple null, under which such a population gives 0°. A p of {m_p_floor} is the smallest value that 500 simulated populations allow.

**What it shows.** Against the calibrated null, neighbours are {m_eff}° closer in the mouse ({m_ang}° against {m_null}°, {m_eff_pct}% closer, p ≤ {m_p_floor}, n = {m_n_prof} neurons; below the null in {m_an_below} of {m_an_n} mice) and {f_eff}° closer in the macaque ({f_ang}° against {f_null}°, {f_eff_pct}% closer, p ≤ {f_p_floor}, n = {f_n_prof}; Monkey S {f_S}°, Monkey Y {f_Y}° with p = {f_Y_p}, n = {f_Y_n}). The difference stays when neighbours must come from other sessions ({m_other}° and {f_other}° closer). Inside single sessions, data minus null is {m_in_eff}° in the mouse (n = {m_in_n} sessions, 95% CI {m_in_lo} to {m_in_hi}, Wilcoxon {m_in_p}, {m_in_frac}% of sessions below the null) and {f_in_eff}° in the macaque (n = {f_in_n} sessions, 95% CI {f_in_lo} to {f_in_hi}, {f_in_p}). The control profiles are also closer than the calibrated null, by {m_ctl}° in the mouse and {f_ctl}° in the macaque. In the macaque the control therefore departs about as much as the task-period profiles, and the task-period result is not seen inside sessions. The choice part of the control (right minus left) is {m_ctl_rl_in}° from the null inside mouse sessions ({m_ctl_rl_in_p}) and {f_ctl_rl_other}° with other-session neighbours in the macaque (p = {f_ctl_rl_other_p}; inside macaque sessions it is {f_ctl_rl_in}°, farther than the null). In the mouse this is expected, because activity before the cue still carries the previous choice. The closer neighbours are therefore not specific to the task period, which is why this test is scored "partly".'''.format(**V),
        'fig = PL.fig2_epairs(); display(fig); plt.close(fig)'),
    3: ('''## Figure 3. How many clusters? The mixture model gives no sharp answer

**What is plotted.** Left: BIC of the mixture model against the number of clusters, relative to its minimum, for two settings of the model's regularisation (0.35, the value of the source paper, is the primary one). Second panel: log-likelihood of held-out neurons (higher is better). Right: a two-dimensional map of the response profiles (t-SNE, for display only), coloured by cluster and by index.

**How to read it.** A minimum inside the range would be a preferred number of groups. A curve that is still falling at 15 means the search stopped before it found one; "15" is then the edge of the search, not a count of groups. If the index followed the clusters, the map on the right would show the same patches as the cluster map.

**What it shows.** Mouse (n = {m_n_prof} neurons): BIC is still falling at {m_k}, the largest number tried, and the held-out likelihood is highest at {m_cvk} as well. There is no preferred number of clusters in the range. In an exploratory look beyond the range (18 to 30 clusters), BIC was lowest at {m_k_beyond}. Macaque (n = {f_n_prof}): BIC is lowest at {f_k}, with {f_flat} clusters fitting about equally well, and at {f_k14} when one of two overlapping pursuit epochs is left out (in Monkey S they share {f_overlap} of their 100 ms). The held-out likelihood is highest at {f_cvk}, so this number is not sharp either. In both species the colours of the index are mixed across the map and do not follow the cluster patches.'''.format(**V),
        'fig = PL.fig3_bic(); display(fig); plt.close(fig)'),
    4: ('''## Figure 4. The clusters do not separate TI from TD

**What is plotted.** Left: the index of the neurons in each cluster (dot = median; dashed lines = the TI and TD cuts). Middle: the share of TI and of TD neurons in each cluster, divided by their share among all neurons (1 = as expected; grey = 95% of shuffles). Right: mutual information between cluster and index quartile (red line; 0 bits = the cluster says nothing about the index) against 10,000 shuffles of the index (grey).

**How to read it.** If TI and TD were separate groups, some clusters would lie entirely above the TI line or below the TD line. The middle panel would show values near 0 and near 4. The spread of the index within a cluster would be far below its total spread. Because the index is noisy, the spread is also given after correction for its reliability ("reliable variance": the {m_rpct}% and {f_rpct}% of the index variance that repeats between trial halves).

**What it shows.** Every cluster spans both cuts. Mouse (n = {m_n_prof} neurons, {m_k} clusters): TI neurons are {m_ti_lo}% to {m_ti_hi}% of a cluster and TD neurons {m_td_lo}% to {m_td_hi}% (25% expected). Mutual information is {m_mi} bits against {m_mi0} for shuffles ({m_mi_p}), which is {m_mi_pct}% of what four groups identical to the index quartiles would give. The within-cluster SD of the index is {m_sdr} of the total SD, and {m_sdr_rel} after correction, so clusters hold {m_share}% of the reliable variance. The pre-set value for "clusters cut across the index" is 0.9, and the result sits on it: when the model was refitted from other starting points, the corrected ratio was {m_rf_lo} to {m_rf_hi}, at or above 0.9 in {m_rf_ok} of {m_rf_n} refits. Macaque (n = {f_n_prof}, {f_k} clusters): TI {f_ti_lo}% to {f_ti_hi}%, TD {f_td_lo}% to {f_td_hi}%; {f_mi} bits against {f_mi0} ({f_mi_p}), {f_mi_pct}% of the quartile value; SD ratio {f_sdr}, corrected {f_sdr_rel} (refits {f_rf_lo} to {f_rf_hi}); clusters hold {f_share}% of the reliable variance. Inside sessions the excess over shuffles is {m_mi_in} bits in the mouse (n = {m_mi_in_n} sessions, Wilcoxon {m_mi_in_p}) and {f_mi_in} bits in the macaque (n = {f_mi_in_n}, {f_mi_in_p}).'''.format(**V),
        'fig = PL.fig4_clusters(); display(fig); plt.close(fig)'),
    5: ('''## Figure 5. Response profiles sorted by cluster

**What is plotted.** Left: the response profiles of 1,000 neurons drawn at random (rows), sorted by cluster and, inside a cluster, by index. Columns are the 16 features, grouped by task and choice side. The colour strip on the left is the cluster; the bar on the right is the index (dark = low, blue = high). Right: the correlation between the profiles of all pairs of these neurons, in the same order.

**How to read it.** Red blocks on the diagonal of the right-hand matrix mean that neurons of one cluster have similar profiles. If the full range of the index occurs in every cluster, the index bar runs from dark to blue again inside each cluster.

**What it shows.** Clusters differ in the epoch, choice side and task in which their neurons are most active. Profiles correlate {m_cw} on average within a cluster and {m_ca} between clusters in the mouse ({f_cw} and {f_ca} in the macaque). The index bar runs from low to high inside every cluster. The clusters therefore describe when and for which side a neuron is active. They say little about whether its choice preference carries over to the other task. In the mouse the partition itself is not stable: refits agree with the clusters shown here at an adjusted Rand index of {m_ari} on average (1 = identical, 0 = chance; {f_ari} in the macaque).'''.format(**V),
        'fig = PL.fig5_profiles(); display(fig); plt.close(fig)'),
}

RESULTS = '''T, A, E = table('tests.csv'), table('per_animal.csv'), table('epairs.csv')
PLAIN = {  # plain description of a row of tests.csv; the id in parentheses finds the row in the table
    'P1': 'Index: one peak or several? Dip statistic; p < 0.05 would mean several',
    'P2': 'Median angle (deg) to the 3 nearest neighbours in profile space: data vs the null of the source paper (biased, see Figure 2)',
    'P2.calibrated': 'The same angle: data vs the calibrated null',
    'P3a': 'Number of clusters with the lowest BIC (1 to 15 tried)',
    'P3b': 'Mutual information (bits) between cluster and index quartile: data vs shuffled index',
    'E1.power_compatible': 'Power of the dip test for two groups as far apart as the observed width allows',
    'E1.power': 'Power of the dip test for two groups at the TI and TD medians (wider than the data allow)',
    'E1.reliability': 'Correlation of the index between the two trial halves (reference column: noise SD)',
    'E1.gmm1d': 'Number of Gaussians with the lowest BIC for the index (1 to 4 tried; reference: 1)',
    'E1.tails': 'Fraction of TI (observed) and TD (reference) neurons in the same quarter on the other trial half; effect: fraction in the opposite quarter',
    'E2.primary.copula_other': 'Nearest-neighbour angle with neighbours from other sessions only, vs calibrated null',
    'E2.control.copula': 'Control profiles (before the cue or target): nearest-neighbour angle vs calibrated null',
    'E2.control.rl': 'Control profiles, choice part (right minus left): angle vs calibrated null',
    'E2.control.rl_other': 'Control profiles, choice part, neighbours from other sessions only',
    'E4.refit': 'Corrected within-cluster SD / total SD of the index: mean of 16 refits (reference: the fit shown; brackets: smallest and largest refit)',
    'E3.bic.beyond': 'Number of clusters with the lowest BIC when 18 to 30 are also tried (reference: number chosen in 1 to 15)',
    'E3.bic.primary14.reg0.35': 'Macaque, without the early-target-motion features: number of clusters with the lowest BIC (reference: with all 16 features)'}
def num(v, sign=False, count=False):   # a number of a table cell: counts as integers, otherwise about three significant digits
    if pd.isna(v):
        return ''
    a = abs(v); d = 0 if count else (1 if a >= 10 else 2 if a >= 1 else 3 if a >= 0.01 else 4)
    return f'{v:+.{d}f}' if sign else f'{v:.{d}f}'
pv = lambda p: '' if pd.isna(p) else ('p < 0.001' if p < 1e-3 else f'p = {p:.3f}')
ANGLE = lambda tid: tid.startswith(('P2', 'E2'))                             # rows of the nearest-neighbour test (p from 500 simulated populations)
COUNT = ('P3a', 'E1.gmm1d', 'E3.bic.beyond', 'E3.bic.primary14.reg0.35')   # rows whose value is a number of clusters or Gaussians
NO_EFFECT = ('P1', 'E1.reliability') + COUNT                               # rows where observed - reference has no meaning
def animals(r):
    a = A[(A.test_id == r.test_id) & (A.species == r.species)]
    a = a[a.note.str.contains('reg_covar 0.35')] if r.test_id in ('P3a', 'P3b') else a
    one = {'P1': lambda q: f'p={q.p:.2f}', 'P2': lambda q: f'{q.effect:+.1f}', 'P2.calibrated': lambda q: f'{q.effect:+.1f}', 'P3a': lambda q: f'{q.stat:.0f}',
           'P3b': lambda q: f'{q.effect:+.3f}'}.get(r.test_id)
    return '' if one is None else ', '.join(f'{q.animal} {one(q)}' for q in a.itertuples())
rows = []
for tid in PLAIN:
    for r in T[T.test_id == tid].itertuples():
        inside = '' if pd.isna(r.sess_effect) else f'{num(r.sess_effect, True)} [{num(r.sess_ci_lo, True)}, {num(r.sess_ci_hi, True)}], n = {r.sess_n:.0f}, {pv(r.p_wilcoxon)}'
        obs, eff = num(r.mean_a, count=tid in COUNT), '' if tid in NO_EFFECT else num(r.effect, True)
        if ANGLE(tid):                                                      # 95% of the null as a difference from its mean, next to the effect
            eff += f' [{num(r.null_lo - r.mean_b, True)}, {num(r.null_hi - r.mean_b, True)}]'
        if tid == 'E4.refit':
            obs += f' [{num(r.null_lo)} to {num(r.null_hi)}]'
        p = '' if pd.isna(r.p) else (f'p <= {r.p:.3f}' if ANGLE(tid) and r.p <= 2 / 501 + 1e-9 else pv(r.p))
        rows.append({'test': f'{PLAIN[tid]} ({tid})', 'species': NAME[r.species], 'n neurons': f'{r.n:,.0f}', 'observed': obs, 'reference': num(r.mean_b, count=tid in COUNT),
                     'effect [95% of the null]': eff, 'p': p, 'inside sessions: mean [95% CI], n sessions, Wilcoxon p': inside, 'per animal': animals(r),
                     'primary': 'yes' if r.primary else ''})
print('Primary tests first. Pooled tests: the unit is the neuron. effect = observed - reference. For the nearest-neighbour rows the brackets give the 95% range of the')
print('simulated populations around their mean (deg), and p <= 0.004 is the smallest value 500 simulated populations allow. Mutual information: 10,000 shuffles.')
print('Inside sessions: the same quantity in every session with at least 12 neurons; CI = hierarchical bootstrap (animals, then sessions); Wilcoxon signed-rank test against 0.')
print('Per animal: dip-test p (first rows), data - null in deg (nearest-neighbour rows), number of clusters, mutual information above shuffle in bits.')
show(pd.DataFrame(rows))
K = table('skipped.csv')
print('Neurons left out (session count in brackets):', '; '.join(f"{NAME[s]}, {f}: {int(d.n_neurons.sum())} [{d.sid.nunique()}]" for (s, f), d in K.groupby(['species', 'feature_set'])) if len(K) else 'none')
print('primary = task-period profile, control = profile before the cue or target, dir8 = macaque profile over 8 directions (not shown above).')
print('A neuron with a constant profile cannot be z-scored; a session with fewer than 5 trials in a condition is left out of that profile.')
'''

VERDICTS = '''VD, C, R = table('verdicts.csv').set_index('id'), table('cluster_summary.csv'), table('cluster_stability.csv')
t = lambda tag, tid: T[(T.species == tag) & (T.test_id == tid)].iloc[0]
def below(tag):                      # power of the dip test at the last point of the power curve below the largest compatible distance
    c = table('power_curve.csv'); c = c[(c.species == tag) & (c.separation < S[tag]['index']['separation_compatible'])].iloc[-1]
    return f'{c.power:.2f} for groups {c.separation:.3f} apart'
def p1(tag):
    s = S[tag]['index']
    return (f"p = {s['p_dip']:.3f}, n = {s['n']:,} neurons; power {s['power_compatible']:.2f} for two groups {s['separation_compatible']:.3f} apart (the largest distance the "
            f"observed width allows), {below(tag)}")
def p2(tag):
    a, o, c, co = t(tag, 'P2.calibrated'), t(tag, 'E2.primary.copula_other'), t(tag, 'E2.control.rl'), t(tag, 'E2.control.rl_other')
    return (f'{a.mean_a:.1f} deg against {a.mean_b:.1f} deg expected ({a.effect:+.1f} deg, p <= {a.p:.3f}, n = {a.n:,.0f} neurons); neighbours from other sessions {o.effect:+.1f} deg; '
            f'inside sessions {a.sess_effect:+.1f} deg (n = {a.sess_n:.0f} sessions, {pv(a.p_wilcoxon)}); choice part of the control: {co.effect:+.1f} deg with other-session '
            f'neighbours ({pv(co.p)}), {c.sess_effect:+.1f} deg inside sessions ({pv(c.p_wilcoxon)})')
def p3(tag):
    a, b = t(tag, 'P3a'), t(tag, 'P3b'); c = C[(C.species == tag) & (C.reg == 0.35) & (C['shuffle'] == 'across neurons')].iloc[0]
    r = R[(R.species == tag) & (R.kind == 'refit')].sd_ratio_reliable
    edge = ' (the largest number tried: no preferred number)' if a.mean_a == 15 else ''
    return (f'BIC lowest at {a.mean_a:.0f} clusters{edge}; within-cluster SD / total SD of the index, corrected for its reliability: {c.sd_ratio_reliable:.3f} '
            f'(refits {r.min():.3f} to {r.max():.3f}, {int((r >= 0.9).sum())} of {len(r)} at or above 0.9); clusters hold {100 * c.share_reliable:.0f}% of the reliable index variance; '
            f'mutual information {b.mean_a:.3f} bits against {b.mean_b:.3f} shuffled ({pv(b.p)})')
def verdict(i, tag):                 # the verdict of the pre-set rule; for the third test, say when most refits fall on the other side of its threshold
    v = VD[f'verdict_{tag}'][i]
    r = R[(R.species == tag) & (R.kind == 'refit')].sd_ratio_reliable
    if i == 'P3' and v == 'supports' and len(r) and (r >= 0.9).mean() < 0.5:
        v += f' (on its threshold: "partly" in {int((r < 0.9).sum())} of {len(r)} refits)'
    return v
ROWS = [('P1', 'Does the index have more than one peak? (dip test and its power)',
         'One peak: the test does not reject (p >= 0.05) although it could detect two groups (power >= 0.8). With lower power: not testable', p1,
         'dip-test p, with its power at the largest group distance the observed width allows'),
        ('P2', 'Do neurons have closer neighbours in response-profile space than a matched population without structure?',
         'Closer than the calibrated null, also across or inside sessions, and no choice structure in the control. Closer, but one of the two conditions fails: partly', p2,
         'data minus calibrated null, median angle to the 3 nearest neighbours'),
        ('P3', 'Do clusters of response profiles separate the index into groups?',
         'No: one cluster, or clusters that cut across the index (corrected within-cluster SD >= 0.9 of the total). <= 0.7 would mean the clusters line up with TI and TD', p3,
         'within-cluster SD / total SD of the index, corrected for reliability')]
show(pd.DataFrame([{'what was tested': f'{q} ({i})', 'prediction': pred, 'observed in the mouse': f('mouse'), 'observed in the macaque': f('fef'),
                    'verdict': f"mouse: {verdict(i, 'mouse')}; macaque: {verdict(i, 'fef')}", 'deciding number': d} for i, q, pred, f, d in ROWS]))
print('Verdicts follow reading rules fixed before the full run (supports / partly / against / not decided / not testable).')
'''

INTERPRETATION = '''## Interpretation

- **The index has a single peak in both species.** Nothing in its distribution indicates two groups (dip test p = {m_dip_p2}, n = {m_n} neurons, mouse; p = {f_dip_p2}, n = {f_n}, macaque). The mixtures of {m_k1d} and {f_k1d} Gaussians that BIC prefers have one peak; they fit a skewed distribution, not two groups.
- **The dip test has low power, so the continuum claim rests on the BIC and cluster–index results, not on the dip test.** In the macaque the power is {f_pow}. In the mouse it is {m_pow} only for two groups without any spread of their own at the largest distance the data allow ({m_sep}), and {m_pow_lo} for groups {m_sep_lo} apart.
- **The pattern the data show is "organised but continuous".** Neurons have closer neighbours than a matched population ({m_eff}° of {m_null}° in the mouse, {f_eff}° of {f_null}° in the macaque). This is non-uniformity, not discreteness. Mixture models find clusters, but the clusters cut across the index.
- **The clusters do not line up with TI and TD, and they are not unrelated to the index either.** In the mouse they hold {m_share}% of its reliable variance ({m_rf_share_lo}% to {m_rf_share_hi}% over refits), and the TI share of a cluster ranges from {m_ti_lo}% to {m_ti_hi}%. The pre-set threshold reads this as "cut across" by a hair ({m_sdr_rel} against 0.9; {m_rf_ok} of {m_rf_n} refits at or above it). In the macaque they hold {f_share}%.
- **In the mouse there is no preferred number of clusters.** BIC still falls at {m_k}, the largest number tried, and refits give different partitions (agreement {m_ari}). The clusters are a convenient description of an uneven cloud, not cell types. Do not write "15 groups".
- **The organisation is less secure in the macaque.** It is seen in the pooled neurons and with other-session neighbours, but not inside sessions ({f_in_eff}°, n = {f_in_n} sessions, {f_in_p}) and not in Monkey Y alone ({f_Y}° closer, p = {f_Y_p}). The control from before the target departs about as much ({f_ctl}° against {f_eff}°). Task identity is also confounded with time in session there (one block per task in 24 of 26 sessions), so the index and the task part of the profiles can include slow drift.
- **What the data cannot decide.** Two strongly overlapping groups below the resolution set by the noise of the index (noise SD {m_noise} of a total SD {m_total} in the mouse, {f_noise} of {f_total} in the macaque) cannot be excluded. The quarter a single neuron falls in is itself unstable: {m_td_same}% (mouse) and {f_td_same}% (macaque) of TD neurons are TD again on the other trial half.
- **Wording for the paper.** TI and TD are the upper and lower quarters of a single-peaked, continuous distribution, and clusters of response profiles do not separate them. Avoid "types" and "classes". "Continuous" is supported by the absence of any grouping in three tests, not by a positive proof.
'''.format(**V)

CELLS = [('md', SUMMARY), ('md', METHODS), ('code', SETUP)]
for _k in sorted(FIG):
    CELLS += [('md', FIG[_k][0]), ('code', FIG[_k][1])]
CELLS += [('md', '## Results table'), ('code', RESULTS), ('md', '## Verdicts of the primary tests'), ('code', VERDICTS), ('md', INTERPRETATION)]
