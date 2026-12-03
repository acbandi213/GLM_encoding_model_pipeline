# Cells for Phases 2 (Part A) and 3 (Part B); exec'd by build_notebook.py with `cells`, `md`, `code` in scope.
# The interpretation cells (VERDICT_MD, CLAIMS_MD) are defined in build_notebook_text.py, written after the results.
_txt = os.path.join(HERE, 'build_notebook_text.py')
TXT = {}
if os.path.exists(_txt):
    exec(open(_txt).read(), TXT)
T = lambda k, default='*(filled in after the run)*': TXT.get(k, default)

# ═══ Part A ═════════════════════════════════════════════════════════════════════════════════════════════════════════
cells.append(md(r"""## 2 · Part A — null models

Everything below runs the Fig. 4 pipeline unchanged (`engine.run_split` → the notebook's `comp_labels`,
`three_point_job`, `ablation_job`) on the 10 interleaved splits. Task A is visual (mouse) / saccade (FEF); task B is
replaced unless stated (role swap). The session is the unit; per animal breakdowns are in the tables."""))
cells.append(code(r"""from analysis.nulls_labelfree import report as RP, nullstats as NS, nulls as NL
CLS_C = {'TI': '#1E86B5', 'random': '#D9B44A', 'TD': '#111111', 'Int': '#BBBBBB'}
SP_T = {'mouse': 'Mouse PPC (choice)', 'fef': 'Macaque FEF (direction)'}"""))

# ── A0 ──
cells.append(md(r"""### 2.0 · A0 — is TI / TD just strong / weak tuning?

**Methods.** On the label half of each split, every choice / direction neuron gets its task d′ (right − left, pooled
within-condition SD) in each task. (1) TI / TD are relabelled as the quartiles of two normalised transfer indices,
computed only for neurons with `sn_within ≥ 0.55`: the signed ratio sign(d′_A)·d′_B / |d′_A| and
(snCCGP − 0.5) / (sn_within − 0.5); three-point and ablation are rerun unchanged. (2) Each TI (TD) three-point draw
is paired with neurons from the rest of the group matched one-to-one on label-half tuning strength (mean |d′| over the
two tasks). Plain nearest-neighbour matching cannot reach the strength of mouse TI neurons (they are the most strongly
tuned in the group), so the primary comparison is caliper matching: only class neurons with a partner within 0.1 d′,
against those partners."""))
cells.append(code(r"""A0_S3, A0_AS, A0_M, A0_MS, A0_L = RP.a0_tables()
print('Relabelled three-point (session means; p = Wilcoxon over sessions):')
display(A0_S3[['index', 'dataset', 'y', 'n', 'TD', 'random', 'TI', 'p_TI_random', 'p_TD_random']].round(3))
print('Relabelled ablation:'); display(A0_AS[['index', 'dataset', 'cls', 'n', 'd_across', 'p_across', 'd_within', 'p_within']].round(3))
print('Tuning-matched controls (group vs matched partners; strength = mean |d′| on the label half):')
A0_M.round(3)"""))
cells.append(code(r"""# Figure A0 · caliper-matched three-point: TI and TD vs neurons of the same tuning strength
order = [('caliper_TD', 'TD'), ('caliper_matched_TD', 'matched\nto TD'), ('caliper_matched_TI', 'matched\nto TI'), ('caliper_TI', 'TI')]
col = {'caliper_TD': CLS_C['TD'], 'caliper_matched_TD': CLS_C['random'], 'caliper_matched_TI': CLS_C['random'], 'caliper_TI': CLS_C['TI']}
fig, axes = plt.subplots(1, 2, figsize=(3.8, 1.7), sharey=True)
for ax, sp in zip(axes, ('mouse', 'fef')):
    g = A0_MS[A0_MS.species == sp].pivot(index='sid', columns='pop', values=['across_cd', 'within_cd'])
    for j, (pop, lab) in enumerate(order):
        for y, dx, face in (('across_cd', -.13, col[pop]), ('within_cd', .13, 'white')):
            v = g[y][pop].dropna()
            ax.errorbar(j + dx, v.mean(), yerr=v.sem(), fmt='o', ms=3.2, mfc=face, mec=col[pop], color=col[pop], capsize=1.5, lw=.9)
    ax.axhline(.5, ls='--', lw=.6, color='k'); ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l in order], fontsize=5.5)
    ax.set_title(f'{SP_T[sp]}, n = {g.shape[0]}', fontsize=6.5); ax.set_ylim(.25, 1.0)
axes[0].set_ylabel('Decoding accuracy\n(filled: across, open: within)', fontsize=6.5)
plt.tight_layout()
plt.savefig(fig_dir + 'a0_tuning_matched_three_point.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()"""))
cells.append(md(r"""*How to read it.* Each point is the mean over sessions (± SEM) of a decoder built from TD neurons, from neurons
of exactly the same tuning strength that are not TD, from neurons matched to TI, and from TI neurons (caliper-matched,
same n). Filled = trained in one task, tested in the other; open = within-task. If TI / TD were only strong / weak
tuning, each class would sit on top of its matched control."""))

# ── A1–A2 ──
cells.append(md(r"""### 2.1 · A1 — surrogate engine and calibration

**Methods.** Mean swap: in the replaced task B each neuron keeps its trial residuals around the two condition means and
its midpoint; only the difference between the condition means is replaced, Δ*_B = d′*_B · s_B (s_B = pooled
within-condition SD). Written as an update, r*_t = r_t ± (Δ*_B − Δ_B)/2, so the identity null returns the recorded data
exactly. Trial counts, trial alignment across neurons, noise correlations and task offsets are kept. Conditions are
choice (mouse, error trials included) and hemifield (FEF). No decoder in the pipeline assumes counts (nearest-centroid
threshold and difference-of-means CD), so no condition resampling was needed. Calibration uses the Fig. 4 decoder on
the whole group, all trials of the session (`cd_decode` with per-task z-scoring): N1's gain g matches within-task
accuracy (task A is untouched, so this is within-B); N3's copula correlation ρ matches across-task accuracy (grid of 15
values, 5 surrogates each); N3b's ρ matches the cosine between the two tasks' coding directions.

**Nulls.** N1 — every neuron keeps its task-A tuning scaled by one gain per session. N2 — task-A sign, the neuron's own
task-B magnitude (nobody reverses). N3 — Gaussian copula: the observed task-B d′ values are re-assigned to neurons with
correlation ρ to their task-A d′ (one unstructured population, in the sense of Dubreuil et al. 2022). N1 and N2 are
deterministic (one surrogate, compared per session with Wilcoxon over sessions); N3, N3b and N4 have 200 surrogates."""))
cells.append(code(r"""print('identity null (mean swap with the observed d′) vs the recorded data, all per-session statistics:')
display(RP.identity_check())
CAL, CAL_S = RP.calibration(); CAL_S.round(3)"""))
cells.append(md(r"""Sessions at a grid edge: mouse sessions whose all-trial population transfer is already ≈ 1 take ρ = 1; one monkey-Y
FEF session with transfer at chance takes the lowest grid value. Sessions with no population value borrow the species
median."""))

cells.append(md(r"""### 2.2 · A2 — observed statistics vs the nulls

**Pre-specified primary tests.** P1 (FEF): is below-chance TD transfer reproduced by N2 / N3 / N4? P2: TI − random and
random − TD across gaps and the ablation asymmetry vs N3. P3 (mouse): does N3 predict reversals the data lack? P4: shape
of the pooled snCCGP distribution vs N3. For random nulls `p` is two-sided on the session-mean statistic (200
surrogates); for deterministic nulls it is the Wilcoxon of observed − null over sessions."""))
cells.append(code(r"""NT, NT_SW, NT_SP = RP.null_tables()
P = RP.primary_tests(NT, NT_SP)
P.round(4)"""))
cells.append(code(r"""# verdict per null: 'yes' = the observed session mean lies inside the null's 95 % band and < 25 % of sessions fall
# outside their own band (random nulls), or observed − null n.s. (deterministic nulls); 'partly' = inside the band but
# >= 25 % of sessions outside; 'no' otherwise
VERDICT = RP.verdict_matrix(NT); VERDICT"""))
cells.append(code(r"""# full comparison for the main nulls (every statistic): observed vs null session means, 95 % band, p, sessions outside
cols = ['species', 'null', 'quantity', 'n_sessions', 'observed_mean', 'null_mean', 'null_lo', 'null_hi', 'p_session_mean',
        'frac_above_null95', 'frac_below_null95', 'diff_mean', 'diff_ci_lo', 'diff_ci_hi', 'p_wilcoxon', 'per_animal']
NT[NT['null'].isin(['N1', 'N2', 'N3', 'N4'])][cols].round(3)"""))
cells.append(code(r"""print('Role swap (task A replaced, task B kept): N1 and N3')
NT_SW[['species', 'null', 'quantity', 'n_sessions', 'observed_mean', 'null_mean', 'null_lo', 'null_hi', 'p_session_mean', 'diff_mean', 'p_wilcoxon']].round(3)"""))
cells.append(code(r"""print('N3b (ρ calibrated to the coding-direction cosine instead of across-task accuracy):')
NT[NT['null'] == 'N3b'][['species', 'quantity', 'observed_mean', 'null_mean', 'null_lo', 'null_hi', 'p_session_mean']].round(3)"""))
cells.append(code(r"""# Figure A2 · observed vs nulls: snCCGP distribution, three-point across, ablation
bins = np.linspace(.1, 1.0, 37); mids = .5 * (bins[1:] + bins[:-1])
NULL_C = {'N1': '#8C6BB1', 'N2': '#E6550D', 'N3': '#969696', 'N4': '#31A354'}
fig, axes = plt.subplots(2, 3, figsize=(6.6, 3.6))
for r, sp in enumerate(('mouse', 'fef')):
    ax = axes[r, 0]
    obs = NL.load('observed', sp, what='neur').snCCGP.dropna()
    ax.hist(obs, bins=bins, density=True, histtype='step', color='k', lw=.9, label='observed', zorder=4)
    N3n = NL.load('N3', sp, 2, what='neur')
    H = np.array([np.histogram(g.snCCGP.dropna(), bins=bins, density=True)[0] for _, g in N3n.groupby('k')])
    ax.fill_between(mids, np.percentile(H, 2.5, 0), np.percentile(H, 97.5, 0), color=NULL_C['N3'], alpha=.45, lw=0, label='N3 95 %')
    for nl in ('N1', 'N2'):
        v = NL.load(nl, sp, 2, what='neur').snCCGP.dropna()
        ax.plot(mids, np.histogram(v, bins=bins, density=True)[0], color=NULL_C[nl], lw=.8, label=nl)
    ti, td = NL.OBS_CUTS[sp]
    for c in (ti, td): ax.axvline(c, color='k', lw=.5, ls=':')
    ax.set_xlabel('snCCGP (all trials)', fontsize=6.5); ax.set_ylabel(f'{SP_T[sp]}\ndensity', fontsize=6.5)
    if r == 0: ax.legend(fontsize=5, frameon=False)
    for j, (stats_, labels, ylab) in enumerate(((['across_TD', 'across_random', 'across_TI'], ['TD', 'random', 'TI'], 'Across-task accuracy'),
                                               (['abl_across_TI', 'abl_across_TD'], ['−TI', '−TD'], 'Δ across-task accuracy\n(vs matched random removal)'))):
        ax = axes[r, j + 1]
        obs_s = NL.load('observed', sp).set_index('sid')
        for i, s in enumerate(stats_):
            for off, nl in ((-.22, 'N3'), (.22, 'N4')):
                if sp == 'mouse' and nl == 'N4': continue
                nm = NS.null_session_means(sp, nl, [s])[s]
                if len(nm) > 1:
                    ax.add_patch(plt.Rectangle((i + off - .08, nm.quantile(.025)), .16, nm.quantile(.975) - nm.quantile(.025), color=NULL_C[nl], alpha=.6, lw=0))
            for off, nl in ((-.1, 'N1'), (.1, 'N2')):
                nv = NL.load(nl, sp, 2).set_index('sid')[s]; nv = nv.reindex(obs_s[s].dropna().index).mean()
                ax.plot(i + off, nv, marker='_', ms=7, mew=1.2, color=NULL_C[nl])
            c = CLS_C[labels[i].strip('−')] if labels[i].strip('−') in CLS_C else 'k'
            v = obs_s[s].dropna(); ax.errorbar(i, v.mean(), yerr=v.sem(), fmt='o', ms=3.5, color=c, capsize=1.5, lw=1, zorder=5)
        ax.set_xticks(range(len(stats_))); ax.set_xticklabels(labels, fontsize=6); ax.set_ylabel(ylab, fontsize=6.5)
        if j == 0: ax.axhline(.5, ls='--', lw=.6, color='k')
        else: ax.axhline(0, ls='--', lw=.6, color='k')
handles = [plt.Line2D([], [], color=NULL_C[n], lw=4 if n in ('N3', 'N4') else 1.2, label=n) for n in ('N1', 'N2', 'N3', 'N4')]
axes[0, 1].legend(handles=handles, fontsize=5, frameon=False, loc='lower right')
plt.tight_layout()
plt.savefig(fig_dir + 'a2_observed_vs_nulls.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()"""))
cells.append(md(r"""*How to read it.* Left: the snCCGP distribution of all choice / direction neurons (grey fill), the band that 95 % of
N3 surrogates fall in, and the N1 / N2 distributions (lines); dotted lines are the observed TI / TD cuts. Middle and
right: the session mean of the observed three-point accuracies and ablation effects (dots ± SEM), with the 95 % range
of the same session mean across N3 (grey) and N4 (green, FEF) surrogates, and the N1 / N2 predictions (ticks)."""))

# ── A3 ──
cells.append(md(r"""### 2.3 · A3 — FEF direction space: reversal or crossing the vertical meridian?

**Methods.** For every direction neuron and task, the mean count in the movement window (the pipeline's decode window)
for each of the 8 directions, including 90° and 270°; preferred direction (PD) = angle of the vector sum, modulation =
|vector sum| / Σ rate, PD 95 % half-width from 200 trial bootstraps within direction. ΔPD = PD_pursuit − PD_saccade.
A neuron's PDs count as reliable if both half-widths are ≤ 45°. The 180° test compares a von Mises centred at 0 with a
mixture that adds a component at 180° (likelihood ratio, 500 parametric bootstraps under the unimodal fit); the Rayleigh
test on 2·ΔPD is also given (it is significant for any concentration at 0 alone, so it is not specific to 180°).
**N4:** pursuit tuning = the neuron's saccade tuning curve rotated by δ drawn from a von Mises fitted to the observed
ΔPD (all reliable direction neurons), rescaled to its pursuit first-harmonic amplitude and mean; applied as a mean swap at
the 8-direction level and collapsed to hemifields by the unchanged pipeline (200 surrogates)."""))
cells.append(code(r"""A3_D, A3_DESC, A3_TESTS, N4P = RP.a3_tables()
print(f"N4 rotation distribution: von Mises μ = {np.rad2deg(N4P['mu']):.1f}°, κ = {N4P['kappa']:.2f} (fit to {N4P['n']} reliable direction neurons)")
display(A3_DESC.round(3)); A3_TESTS.round(4)"""))
cells.append(code(r"""# Figure A3 · preferred direction in the two tasks, and ΔPD for TI and TD neurons (reliable PDs)
d = A3_D[A3_D.reliable]
fig = plt.figure(figsize=(5.2, 1.9))
ax = fig.add_subplot(1, 3, 1)
for cls in ('Int', 'TI', 'TD'):
    g = d[d.cls == cls]; ax.scatter(g.pd_sac, g.pd_pur, s=3, color=CLS_C[cls], alpha=.7 if cls != 'Int' else .35, lw=0, label=f'{cls} (n={len(g)})')
for v in (90, 270): ax.axvline(v, color='k', lw=.4, ls=':')
ax.set_xlim(0, 360); ax.set_ylim(0, 360); ax.set_xticks([0, 90, 180, 270, 360]); ax.set_yticks([0, 90, 180, 270, 360])
ax.set_xlabel('PD saccade (°, 0 = right)', fontsize=6.5); ax.set_ylabel('PD pursuit (°)', fontsize=6.5)
ax.legend(fontsize=5, frameon=False, markerscale=2, loc='lower center', bbox_to_anchor=(.5, 1.0), ncol=3, handletextpad=.1, columnspacing=.6)
for i, cls in enumerate(('TI', 'TD')):
    ax = fig.add_subplot(1, 3, i + 2, projection='polar')
    x = np.deg2rad(d[d.cls == cls].dpd); h, e = np.histogram(x, bins=np.linspace(-np.pi, np.pi, 25))
    ax.bar(.5 * (e[1:] + e[:-1]), h, width=e[1] - e[0], color=CLS_C[cls], alpha=.8, lw=0)
    ax.set_title(f'ΔPD, {cls} (n={len(x)})', fontsize=6.5); ax.set_yticklabels([]); ax.tick_params(labelsize=5)
plt.tight_layout()
plt.savefig(fig_dir + 'a3_fef_preferred_direction.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()"""))
cells.append(code(r"""print('N4 (rotation null) vs observed, FEF:')
NT[NT['null'] == 'N4'][['quantity', 'observed_mean', 'null_mean', 'null_lo', 'null_hi', 'p_session_mean', 'frac_above_null95', 'frac_below_null95']].round(3)"""))

# ── A4 ──
cells.append(md(r"""### 2.4 · A4 — structure beyond an unstructured population

**Coupling vs a tuning-preserving label null.** Statistic: for TI targets, the coupling from same-side TI sources minus
that from same-side TD sources (per target, then session mean, then mean over sessions); the TD-target analogue is also
given. The fits are fixed; only the labels change, to the all-trial quartile labels of the N3 surrogates (200 draws; these
labels keep each neuron's real task-A tuning, which is what makes the null tuning-preserving). FEF uses the stored
task-split single-neuron coupling weights (side judged within each task, as in Fig. 5). The mouse per-block fits cannot be
relabelled, so the mouse uses a proxy — within-condition residual correlations of the trial features, within each task —
validated against the stored ΔFDE first; the same proxy is shown for FEF.
**Clustering (ePAIRS).** One vector per neuron spanning both tasks (mouse: choice d′ in ten 1-s bins per task from the
raw time courses; FEF: 8-direction movement tuning in each task and saccade-task visual tuning), PCA to 80 % of the
variance, mean angle to the 3 nearest neighbours vs 200 Gaussian reference populations with the same covariance.
**Space.** FEF: TI vs TD by depth within each probe (one probe = one penetration), mixed-effects logistic regression
with a session random intercept. Mouse: mean pairwise ROI distance TI–TI and TI–TD within each field of view vs a
label permutation (z)."""))
cells.append(code(r"""A4_C, A4_COUP, A4_EP, A4_CS, A4_DIST = RP.a4_tables()
print('mouse proxy vs stored ΔFDE (TI targets):', {k: round(v, 3) for k, v in A4_C['mouse_proxy_validation'].items()})
print('Fig S5 check — FEF TI targets, per-session mean weight by source category:', A4_C['fef_weights']['figS5_check'].mean().round(4).to_dict())
display(A4_COUP.round(4)); display(A4_EP.round(3))
print('FEF depth (TI = 1 vs TD = 0 ~ within-probe depth z):', A4_CS['fef_depth_models'], A4_CS['fef_depth_ks'])
print('mouse ROI distances (pixels):', {k: round(v, 3) if isinstance(v, float) else v for k, v in A4_DIST.items()})"""))
cells.append(code(r"""# Figure A4 · coupling statistic vs the label null, and FEF depth
fig, axes = plt.subplots(1, 4, figsize=(6.6, 1.5))
for ax, (key, title) in zip(axes[:3], (('fef_weights', 'FEF coupling weights'), ('fef_proxy', 'FEF residual corr.'), ('mouse_proxy', 'mouse residual corr.'))):
    o = A4_C[key]; nul = o['null'].TI
    ax.hist(nul, bins=25, color=CLS_C['random'], alpha=.8, lw=0); ax.axvline(o['obs_TI'].mean(), color=CLS_C['TI'], lw=1.2)
    ax.set_title(title, fontsize=6); ax.set_xlabel('TI targets: same-side TI − TD', fontsize=5.5); ax.tick_params(labelsize=5)
axes[0].set_ylabel('N3-label draws', fontsize=6)
ax = axes[3]; D = A4_CS['fef_depth_table']
for cls in ('TD', 'TI'):
    v = np.sort(D[D.cls == cls].depth_z.dropna()); ax.plot(v, np.linspace(0, 1, len(v)), color=CLS_C[cls], lw=1, label=cls)
ax.set_xlabel('depth within probe (z)', fontsize=6); ax.set_ylabel('cumulative fraction', fontsize=6); ax.legend(fontsize=5, frameon=False); ax.tick_params(labelsize=5)
plt.tight_layout()
plt.savefig(fig_dir + 'a4_coupling_null_and_depth.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()"""))

# ═══ Part B ═════════════════════════════════════════════════════════════════════════════════════════════════════════
cells.append(md(r"""## 3 · Part B — finding TI neurons from one task

**B0 · leakage audit.** Everything that touches task-B data in the paper's neuron-selection path: the GLM class
membership (both GLMs are fit on both tasks), the responsiveness gate (pooled held-out FDE of both tasks), the GLM design
z-scoring, snCCGP / `sn_within` and the quartile cuts. None of these is used to choose neurons here. The primary pool is
defined from task A alone: every candidate neuron (mouse: all ROIs; FEF: all spike-sorting-QC units — a
task-independent criterion) with a task-A selectivity test on the label half (Welch t, p < 0.01). Features come from the
task-A label-half trials (and, for FEF, the task-A 90° / 270° trials, which never enter a decoding half). The decode half
is z-scored per task with its own unlabelled trials, as in Fig. 4 (label-free, applied identically to every group).
The Choice / Direction class pool is a robustness check only. No GLM is refitted.

**Methods (B1–B3).** Features per neuron (task A only): f1 |d′_A| (control covariate); f2 same-side coupling = mean of
the k largest residual correlations with same-preference pool neurons minus the same for opposite-preference neurons
(k = 5, 10, 20); f3 (mouse) choice-d′ on task-A error trials signed by the correct-trial preference, empirical-Bayes
shrunk within session; f4 half-maximum selectivity onset and preference stability over time; f5 (FEF) visual-epoch and
premovement selectivity, tuning width (circular variance), |cos PD|; f6 fraction of residual variance in the top five
residual PCs. Targets: snCCGP on the decode half (independent trials). B2: within-session rank correlations, partial on
f1; ridge / logistic models trained on the other animals (mouse leave-one-animal-out; FEF leave-one-monkey-out and
leave-one-session-out). B3: in each held-out session, the top / bottom quartile of the predicted score (predicted TI / TD),
the oracle TI / TD (label-half snCCGP of the same pool, both tasks — for comparison only) and random groups of the same
size, each paired with |d′_A|-matched random neurons; decoded on the decode half, trained on task A and tested on task B.
Recovery fraction = (predicted-TI − its matched random) / (oracle-TI − its matched random), ratio of session sums with a
hierarchical bootstrap CI; computed for across-task accuracy, for within-task-A accuracy, and for their difference
(across − within, the generalisation-specific part of the advantage).

**Logged change.** Nearest-neighbour matching on |d′_A| (same n) could not reach the tuning strength of the predicted or
oracle TI groups (mouse: z-scored |d′_A| 1.16 vs 0.28 for predicted TI and its "match"), so every group is also compared
with a caliper-matched control, as in A0: only group neurons with a partner within 0.1 SD of |d′_A|, against those
partners. The caliper version is the primary one because only it holds tuning strength fixed; the nearest-neighbour
version is reported alongside. This was decided from the matching diagnostics, before any B3 result was interpreted."""))
cells.append(code(r"""(PB_U, PB_UNI, PB_MOD, PB_MODC, PB_G, PB_REC, PB_SOFT, PB_SUB, PB_POOL, PB_STR) = RP.partb_tables()
print('Pools (task-A-selective neurons per session and split):'); display(PB_POOL.round(3))
print('B2 · univariate, target = decode-half snCCGP:'); display(PB_UNI[PB_UNI.target == 'sn_dec'].round(3))"""))
cells.append(code(r"""print('B2 · models trained on the other animals (held-out Spearman with snCCGP; AUC TI vs TD):'); display(PB_MOD.round(3))
print('Robustness — same models on the Choice / Direction class pool:'); PB_MODC.round(3)"""))
cells.append(code(r"""print('Matching diagnostics — mean z-scored |d′_A| of each group (cal_ = caliper-matched pairs):')
display(PB_STR.round(2))
print('B3 · recovery fraction (across = train task A, test task B; within = task A); primary = caliper version:')
PB_REC.sort_values(['version', 'species', 'task_A', 'rule', 'measure'])[['version', 'species', 'task_A', 'rule', 'measure', 'n_sessions',
        'recovery', 'ci_lo', 'ci_hi', 'pred_TI', 'matched_pred_TI', 'oracle_TI', 'matched_oracle_TI', 'random', 'pred_TD', 'oracle_TD',
        'p_pred_adv']].round(3)"""))
cells.append(code(r"""# Figure B3 · predicted vs oracle vs random, across-task (train task A, test task B)
fig, axes = plt.subplots(1, 4, figsize=(6.8, 1.7), sharey=True)
panels = [(sp, a) for sp in ('mouse', 'fef') for a in ('visual', 'audio') if sp == 'mouse'] + [('fef', 'saccade'), ('fef', 'pursuit')]
TN = {'mouse': {'visual': 1, 'audio': 2}, 'fef': {'saccade': 1, 'pursuit': 2}}
for ax, (sp, ta) in zip(axes, panels):
    g = PB_G[(PB_G.species == sp) & (PB_G.a == TN[sp][ta])]
    m = g.groupby(['sid', 'rule', 'grp']).across_AB.mean().unstack(['rule', 'grp'])
    items = [(('random', 'random'), 'random', CLS_C['random'], CLS_C['random']),
             (('model', 'cal_matched_TI'), 'matched to\npred. TI', CLS_C['random'], 'white'), (('model', 'cal_TI'), 'pred. TI', CLS_C['TI'], 'white'),
             (('oracle', 'cal_matched_TI'), 'matched to\noracle TI', CLS_C['random'], CLS_C['random']), (('oracle', 'cal_TI'), 'oracle TI', CLS_C['TI'], CLS_C['TI'])]
    for i, (k, lab, c, face) in enumerate(items):
        if k not in m: continue
        v = m[k].dropna()
        ax.errorbar(i, v.mean(), yerr=v.sem(), fmt='o', ms=3.2, mfc=face, mec=c, color=c, capsize=1.5, lw=.9)
    r = PB_REC[(PB_REC.species == sp) & (PB_REC.task_A == ta) & (PB_REC.rule == 'model') & (PB_REC.measure == 'across_AB') & (PB_REC.version == 'caliper')]
    if len(r): ax.text(.02, .98, f"recovery {r.recovery.iloc[0]:.2f} [{r.ci_lo.iloc[0]:.2f}, {r.ci_hi.iloc[0]:.2f}]", transform=ax.transAxes, fontsize=5, va='top')
    ax.set_ylim(.35, 1.0)
    ax.set_xticks(range(len(items))); ax.set_xticklabels([it[1] for it in items], fontsize=5, rotation=45, ha='right')
    ax.axhline(.5, ls='--', lw=.6, color='k'); ax.set_title(f"{'Mouse' if sp == 'mouse' else 'FEF'}: {ta} → other", fontsize=6)
axes[0].set_ylabel('Across-task accuracy', fontsize=6.5)
plt.tight_layout()
plt.savefig(fig_dir + 'b3_blind_readout.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()"""))
cells.append(md(r"""*How to read it.* Caliper-matched version. Filled = oracle groups (labels that used both tasks) and plain random;
open = groups chosen from task A alone by the model trained on the other animals ('pred. TI') and the neurons of the
same task-A tuning strength that the model did not pick ('matched to pred. TI'). The recovery fraction is the part of
the oracle-TI advantage over its tuning-matched partners that the one-task prediction recovers."""))
cells.append(code(r"""print('Soft readout (per-neuron L2 penalty ∝ exp(−β·predicted score); β chosen in the other animals, C by within-A CV):')
display(PB_SOFT.round(3))
print('Decoders restricted to the top-k shared residual dimensions of task A vs random k-dimensional subspaces:'); PB_SUB.round(3)"""))

# ═══ interpretation ═════════════════════════════════════════════════════════════════════════════════════════════════
cells.append(md(T('RESULTS_MD')))
cells.append(md(T('VERDICT_MD')))
cells.append(md(T('CLAIMS_MD')))
cells.append(code(r"""# run log for Phases 2–3
import glob, sklearn, scipy, joblib
print(json.dumps(dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                      sklearn=sklearn.__version__, joblib=joblib.__version__), indent=None))
for f in ('nulls', 'partA_extra', 'a4', 'partb', 'a0', 'timecache'):
    p = os.path.expanduser(f'~/scratch/ti_nulls/logs/{f}.log')
    if os.path.exists(p):
        lines = [l.rstrip() for l in open(p) if l.startswith('[') and 's]' in l[:12]]
        print(f'{f}: ' + ' | '.join(lines[-4:]))
print('seeds: surrogate rng = SeedSequence([null, species, replaced task, k, session index, extra]); N3 calibration draws k = 10000 + r; '
      'Part B draws SeedSequence([55 | 66, species, split, half, task, crc32(session)]); A0 matched SeedSequence([77, species, split, session, direction])')"""))
