"""Builds analysis/notebooks/FigS6_random_population_nulls.ipynb — the paper-notebook version of the null-model analysis.

    python analysis/nulls_labelfree/build_figS6_notebook.py

Six panels (a–f), each with what was done / what it shows / how to frame it, reading the cached runs of
analysis/nulls_labelfree (Nulls_labelfree.ipynb; results/*.csv in the repo, per-surrogate tables in ~/scratch/ti_nulls).
Figures -> figures/paper/FigS6/ (SVG, content-based names). Execute with nbconvert in the runyan_lab_alignment env.
"""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
NB = os.path.join(ROOT, 'analysis', 'notebooks', 'FigS6_random_population_nulls.ipynb')
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md(r"""# Figure S6 — TI / TD against a random population

**The question.** Choice (mouse PPC) and direction (macaque FEF) neurons differ in how well their preference carries
from one task to the other (snCCGP); the top quartile (TI) helps across-task decoding and the bottom quartile (TD)
hurts it (Fig. 4). But any population in which each neuron's task-B tuning is only loosely related to its task-A tuning
will contain neurons that keep, lose or flip their preference by chance, and selecting the tails will then help or hurt
transfer almost by construction. This figure asks which of the paper's observations go beyond such a random population,
and whether TI neurons can be recognised from one task alone.

**How.** Fake datasets keep everything about the recorded data — trials, noise, correlations between neurons — and
replace only each neuron's tuning in one task (task B) under a null model; they then go through the unchanged Fig. 4
pipeline (labels, three-point, ablation). 200 fake datasets per random null. The null that matters most, N3, is a random
population whose overall transfer is calibrated to the real one. Full methods, all tables and the reproduction checks:
`analysis/nulls_labelfree/Nulls_labelfree.ipynb`; this notebook reads its cached results.

TI / TD are the quartile tails of a continuous distribution, not cell types. Task A = visual (mouse) / saccade (FEF)."""))

cells.append(code(r"""# ── FigS6: output folder and style; reads the cached runs of analysis/nulls_labelfree ──
import os, sys, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
FIG = 'FigS6'
ROOT = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
if ROOT not in sys.path: sys.path.insert(0, ROOT)
fig_dir = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/figures/paper/FigS6/'
os.makedirs(fig_dir, exist_ok=True)
rcParams['font.family']       = 'Arial'
rcParams['axes.spines.right'] = False
rcParams['axes.spines.top']   = False
rcParams['axes.labelsize']    = 7
rcParams['xtick.labelsize']   = 7
rcParams['ytick.labelsize']   = 7
rcParams['figure.dpi']        = 800
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
from analysis.nulls_labelfree import nulls as NL, nullstats as NS
RES = os.path.join(ROOT, 'analysis', 'nulls_labelfree', 'results') + '/'
SCR = os.path.expanduser('~/scratch/ti_nulls/')
CLS_C = {'TI': '#1E86B5', 'random': '#D9B44A', 'TD': '#111111', 'Int': '#BBBBBB'}
SP_T = {'mouse': 'Mouse PPC (choice)', 'fef': 'Macaque FEF (direction)'}"""))

# ── a ──
cells.append(md(r"""## FigS6 a · Real tuning vs a random population

`null_explainer_tuning_real_vs_random_population.svg`

**What was done.** Each dot is one choice (mouse) or direction (FEF) neuron: its tuning (d′, right − left, all trials)
in task A on the x-axis and in task B on the y-axis. Left: the real data. Right: one N3 fake dataset — the same neurons,
trials and noise, but each neuron's task-B tuning is re-assigned at random, constrained only by the real spread of
task-B tuning values and by one task-A / task-B correlation chosen so that the whole population transfers as well as the
real one. Colours are the usual TI / Int / TD quartiles of snCCGP.

**What it shows.** The two columns look almost the same: the same correlation (mouse r ≈ 0.72, FEF ≈ 0.25) and the same
share of neurons tuned in both tasks with opposite preference (mouse 6–7 %, FEF 28–29 %). In both, TI neurons lie along
the diagonal; TD neurons lie near the axes in the mouse (tuned in one task only, so they transfer at chance) and in the
flipped quadrants in FEF. (The thin diagonal streak of blue dots in the mouse fake data comes from three sessions whose
transfer is already near perfect, so their calibrated correlation is 1.)

**How to frame it.** This is the premise of the whole figure: once neurons are scattered around a partial correlation,
some will always keep their preference (TI) and some will lose or flip it (TD), and the quartiles pick those tails out
automatically."""))
cells.append(code(r"""fig, axes = plt.subplots(2, 2, figsize=(5.2, 5.0))
for r, (tag, (ta, tb)) in enumerate((('mouse', ('visual', 'audio')), ('fef', ('saccade', 'pursuit')))):
    for c, (name, N) in enumerate((('real data', NL.load('observed', tag, what='neur')),
                                   ('random population (N3), one fake dataset', NL.load('N3', tag, 2, what='neur').query('k == 0')))):
        ax = axes[r, c]
        v = N.snCCGP; hi, lo = v.quantile(.75), v.quantile(.25)
        cls = np.where(v >= hi, 'TI', np.where(v <= lo, 'TD', 'Int'))
        lim = 2.5 if tag == 'mouse' else 2.0
        for k in ('Int', 'TD', 'TI'):
            m = cls == k
            ax.scatter(N.d1[m].clip(-lim, lim), N.d2[m].clip(-lim, lim), s=1.5 if tag == 'mouse' else 4, color=CLS_C[k] if k != 'Int' else '#CCCCCC',
                       lw=0, alpha=.6 if k != 'Int' else .5, label=k)
        ax.axhline(0, color='k', lw=.4); ax.axvline(0, color='k', lw=.4); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        rr = np.corrcoef(N.d1, N.d2)[0, 1]
        tuned = (N.d1.abs() >= .3) & (N.d2.abs() >= .3); rev = (np.sign(N.d1[tuned]) != np.sign(N.d2[tuned])).mean()
        ax.text(.03, .97, f'r = {rr:.2f}\nopposite preference: {rev:.0%}', transform=ax.transAxes, va='top', fontsize=6)
        ax.set_xlabel(f'd′ in {ta} task (task A)', fontsize=7); ax.set_ylabel(f'd′ in {tb} task (task B)', fontsize=7)
        ax.set_title(f"{'Mouse PPC' if tag == 'mouse' else 'Macaque FEF'} — {name}", fontsize=6.5); ax.tick_params(labelsize=6)
axes[0, 0].legend(fontsize=6, markerscale=4, frameon=False, loc='lower right')
plt.tight_layout()
plt.savefig(fig_dir + 'null_explainer_tuning_real_vs_random_population.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()"""))

# ── b ──
cells.append(md(r"""## FigS6 b · Observed statistics vs the null models

`null_observed_vs_models.svg`

**What was done.** Four "nothing special" populations were run through the unchanged Fig. 4 pipeline: **N1** every
neuron loses tuning by the same fraction; **N2** no neuron reverses (each keeps its task-A preference at its own task-B
strength); **N3** the random population of panel a; **N4** (FEF only) each neuron's preferred direction is rotated by a
random amount drawn from the observed spread of rotations. Left: the snCCGP distribution (black = real, grey band = 95 %
of N3 fake datasets, lines = N1 / N2). Middle: three-point across-task accuracy (TD-only / random / TI-only decoders).
Right: change in across-task accuracy after removing all TI or all TD neurons, relative to removing the same number at
random. Dots = real data (session mean ± SEM); grey / green bars = 95 % range of the same session mean over N3 / N4 fake
datasets; purple / orange ticks = N1 / N2.

**What it shows.** N1 and N2 are far off almost everywhere: they predict much better TD transfer (mouse 0.69 / 0.74,
FEF 0.62 / 0.64 vs 0.55 and 0.32 observed) and no reversed neurons. N3 reproduces the mouse almost exactly (three-point
TD / random / TI 0.548 / 0.799 / 0.899 vs 0.548 / 0.808 / 0.908; removing TI −0.090 vs −0.096; removing TD +0.025 vs
+0.024). In FEF, N3 and N4 also produce below-chance TD transfer (0.356 and 0.317 vs 0.321), but removing TI hurts the
real data more (−0.203) than any null (−0.143 N3, −0.168 N4; p = 0.005), and the TI − random gap is larger (0.198 vs
0.166, p = 0.015). The real snCCGP distribution is narrower than N3's with a longer upper tail (skew mouse 0.39 vs 0.08,
FEF 0.20 vs 0.00) — but it is not heavier in the TI tail (slightly fewer neurons pass the TI cut than under N3).

**How to frame it.** "Neurons differ in how much they transfer" is strongly supported (uniform-loss and no-reversal
models fail). "Transfer depends on the TI / TD mix" (Fig. 4) is true, but it is what heterogeneous transfer predicts, so
present it as a consequence rather than as proof of organisation. The FEF TI result — TI carry more of the transfer
than any random population predicts — is genuine evidence of structure."""))
cells.append(code(r"""bins = np.linspace(.1, 1.0, 37); mids = .5 * (bins[1:] + bins[:-1])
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
    for c in NL.OBS_CUTS[sp]: ax.axvline(c, color='k', lw=.5, ls=':')
    ax.set_xlabel('snCCGP (all trials)', fontsize=6.5); ax.set_ylabel(f'{SP_T[sp]}\ndensity', fontsize=6.5)
    if r == 0: ax.legend(fontsize=5, frameon=False)
    for j, (stats_, labels, ylab) in enumerate(((['across_TD', 'across_random', 'across_TI'], ['TD', 'random', 'TI'], 'Across-task accuracy'),
                                               (['abl_across_TI', 'abl_across_TD'], ['−TI', '−TD'], 'Δ across-task accuracy\n(vs matched random removal)'))):
        ax = axes[r, j + 1]; obs_s = NL.load('observed', sp).set_index('sid')
        for i, s in enumerate(stats_):
            for off, nl in ((-.22, 'N3'), (.22, 'N4')):
                if sp == 'mouse' and nl == 'N4': continue
                nm = NS.null_session_means(sp, nl, [s])[s]
                ax.add_patch(plt.Rectangle((i + off - .08, nm.quantile(.025)), .16, nm.quantile(.975) - nm.quantile(.025), color=NULL_C[nl], alpha=.6, lw=0))
            for off, nl in ((-.1, 'N1'), (.1, 'N2')):
                nv = NL.load(nl, sp, 2).set_index('sid')[s].reindex(obs_s[s].dropna().index).mean()
                ax.plot(i + off, nv, marker='_', ms=7, mew=1.2, color=NULL_C[nl])
            key = labels[i].strip('−'); c = CLS_C.get(key, 'k')
            v = obs_s[s].dropna(); ax.errorbar(i, v.mean(), yerr=v.sem(), fmt='o', ms=3.5, color=c, capsize=1.5, lw=1, zorder=5)
        ax.set_xticks(range(len(stats_))); ax.set_xticklabels(labels, fontsize=6); ax.set_ylabel(ylab, fontsize=6.5)
        ax.axhline(.5 if j == 0 else 0, ls='--', lw=.6, color='k')
handles = [plt.Line2D([], [], color=NULL_C[n], lw=4 if n in ('N3', 'N4') else 1.2, label=n) for n in ('N1', 'N2', 'N3', 'N4')]
axes[0, 1].legend(handles=handles, fontsize=5, frameon=False, loc='lower right')
plt.tight_layout()
plt.savefig(fig_dir + 'null_observed_vs_models.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()"""))
cells.append(code(r"""# the pre-specified tests behind panel b (P1 FEF below-chance TD, P2 gaps and ablation asymmetry, P3 mouse reversals, P4 distribution shape)
pd.read_csv(RES + 'a2_primary_tests_P1_P4.csv').round(4)"""))

# ── c ──
cells.append(md(r"""## FigS6 c · Is TI / TD just strong vs weak tuning?

`null_tuning_matched_three_point.svg`

**What was done.** On the half of the trials used for labelling, each TI (or TD) neuron was paired with a neuron from the
rest of the group that is not TI (not TD) but has the same tuning strength (mean |d′| over the two tasks, within 0.1).
Decoders built from each set were then compared on the other half of the trials, as in Fig. 4. Filled = trained in one
task and tested in the other; open = within task.

**What it shows.** FEF: TI transfer 0.70 vs 0.43 for tuning-matched neurons, with identical within-task accuracy (0.796
vs 0.794); TD 0.35 vs 0.66, within 0.79 vs 0.78. Tuning strength explains none of the FEF effect. Mouse: TI 0.81 vs 0.72
across tasks, but also 0.84 vs 0.80 within — about half of the TI advantage is being a better decoder in general; TD lose
clearly more across tasks than their matched partners (0.55 vs 0.72; within 0.73 vs 0.78).

**How to frame it.** "TI / TD are not simply strongly vs weakly tuned neurons" — clean in FEF, true for about half the
effect in the mouse; state the mouse caveat."""))
cells.append(code(r"""from analysis.nulls_labelfree import a0_tuning as A0
MS = A0.matched_sessions(A0.run_matched())
order = [('caliper_TD', 'TD'), ('caliper_matched_TD', 'matched\nto TD'), ('caliper_matched_TI', 'matched\nto TI'), ('caliper_TI', 'TI')]
col = {'caliper_TD': CLS_C['TD'], 'caliper_matched_TD': CLS_C['random'], 'caliper_matched_TI': CLS_C['random'], 'caliper_TI': CLS_C['TI']}
fig, axes = plt.subplots(1, 2, figsize=(3.8, 1.7), sharey=True)
for ax, sp in zip(axes, ('mouse', 'fef')):
    g = MS[MS.species == sp].pivot(index='sid', columns='pop', values=['across_cd', 'within_cd'])
    for j, (pop, lab) in enumerate(order):
        for y, dx, face in (('across_cd', -.13, col[pop]), ('within_cd', .13, 'white')):
            v = g[y][pop].dropna()
            ax.errorbar(j + dx, v.mean(), yerr=v.sem(), fmt='o', ms=3.2, mfc=face, mec=col[pop], color=col[pop], capsize=1.5, lw=.9)
    ax.axhline(.5, ls='--', lw=.6, color='k'); ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l in order], fontsize=5.5)
    ax.set_title(f'{SP_T[sp]}, n = {g.shape[0]} sessions', fontsize=6.5); ax.set_ylim(.25, 1.0)
axes[0].set_ylabel('Decoding accuracy\n(filled: across, open: within)', fontsize=6.5)
plt.tight_layout()
plt.savefig(fig_dir + 'null_tuning_matched_three_point.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
T = pd.read_csv(RES + 'a0_matched.csv'); T[T.group.str.startswith('caliper')].round(3)"""))

# ── d ──
cells.append(md(r"""## FigS6 d · FEF: do TD neurons really reverse?

`fef_preferred_direction_TI_TD.svg`

**What was done.** For each direction neuron, the preferred direction (PD, vector sum over all 8 movement directions,
including 90° and 270°) in each task, from spike counts in the decode window; only neurons whose PD is reliable in both
tasks (bootstrap 95 % half-width ≤ 45°). Left: saccade PD vs pursuit PD. Right: the change in PD (pursuit − saccade) for
TI and TD neurons.

**What it shows.** TI keep their PD (median change 22°). TD mostly flip: median change 127°, 47 % rotate by more than
135°, and only 15 % are near-vertical neurons that merely crossed the midline with a modest rotation. Across all
direction neurons the distribution of PD changes has an extra component at 180° (likelihood ratio 74, p < 0.002).

**How to frame it.** Keep "task-dependent FEF neurons reverse their preferred direction". Do not argue that below-chance
TD transfer by itself proves a separate reversing population — the broad-rotation null (N4, panel b) already produces
below-chance transfer. Mouse TD are "at chance", not reversing."""))
cells.append(code(r"""d = pd.read_parquet(SCR + 'fef_dirs/a3_units.parquet'); d = d[d.reliable]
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
    ax.set_title(f'change in PD, {cls} (n={len(x)})', fontsize=6.5); ax.set_yticklabels([]); ax.tick_params(labelsize=5)
plt.tight_layout()
plt.savefig(fig_dir + 'fef_preferred_direction_TI_TD.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
display(pd.read_csv(RES + 'a3_descriptives.csv').round(3)); pd.read_csv(RES + 'a3_tests.csv').round(4)"""))

# ── e ──
cells.append(md(r"""## FigS6 e · Coupling beyond tuning, and anatomy

`null_coupling_label_null_and_depth.svg`

**What was done.** The stored coupling results were kept fixed and only the TI / TD labels were replaced — by the
labels of 200 N3 fake datasets, which keep each neuron's real task-A tuning (a label null that preserves tuning, stricter
than a label shuffle). The statistic is how much more TI neurons couple to same-side TI neurons than to same-side TD
neurons (per target, then per session, then the mean over sessions). FEF: the stored task-split single-neuron coupling
weights (Fig. 5), and within-condition residual correlations. Mouse: the stored per-block fits cannot be relabelled and
no GLM was refitted, so residual correlations serve as a proxy (they track the stored coupling gain moderately,
ρ = 0.21 across TI targets, same sign in 93 % of sessions). Histograms = null; blue line = real value. Right: FEF
position along the probe (within-probe z), TI vs TD.

**What it shows.** FEF coupling weights: 0.0124 vs null 0.0023 [−0.006, 0.012], at the edge (p = 0.03). Residual
correlations: clearly beyond the null in FEF (0.036 vs 0.007, p = 0.01) and mouse (0.044 vs 0.022, p = 0.005). Depth
differs only slightly (p ≈ 0.04), and the orientation of the probe coordinate relative to the cortical surface is not
stored.

**How to frame it.** This is the strongest species-general evidence for organisation: the same-side TI coupled core
(Fig. 5) is not explained by tuning alone. Note that the mouse part rests on a proxy, and leave the anatomy out."""))
cells.append(code(r"""C = pd.read_pickle(SCR + 'a4/coupling.pkl'); CS = pd.read_pickle(SCR + 'a4/clustering_space.pkl')
fig, axes = plt.subplots(1, 4, figsize=(6.6, 1.5))
for ax, (key, title) in zip(axes[:3], (('fef_weights', 'FEF coupling weights'), ('fef_proxy', 'FEF residual corr.'), ('mouse_proxy', 'mouse residual corr.'))):
    o = C[key]; ax.hist(o['null'].TI, bins=25, color=CLS_C['random'], alpha=.8, lw=0); ax.axvline(o['obs_TI'].mean(), color=CLS_C['TI'], lw=1.2)
    ax.set_title(title, fontsize=6); ax.set_xlabel('TI targets: same-side TI − TD', fontsize=5.5); ax.tick_params(labelsize=5)
axes[0].set_ylabel('label-null draws', fontsize=6)
ax = axes[3]; D = CS['fef_depth_table']
for cls in ('TD', 'TI'):
    v = np.sort(D[D.cls == cls].depth_z.dropna()); ax.plot(v, np.linspace(0, 1, len(v)), color=CLS_C[cls], lw=1, label=cls)
ax.set_xlabel('position along probe (z)', fontsize=6); ax.set_ylabel('cumulative fraction', fontsize=6); ax.legend(fontsize=5, frameon=False); ax.tick_params(labelsize=5)
plt.tight_layout()
plt.savefig(fig_dir + 'null_coupling_label_null_and_depth.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
pd.read_csv(RES + 'a4_coupling_vs_label_null.csv').round(4)"""))

# ── f ──
cells.append(md(r"""## FigS6 f · Can TI neurons be found from one task?

`single_task_blind_readout.svg`

**What was done.** Neurons were chosen using task A only (the task the decoder is trained on): a task-A selectivity test
defines the pool, and task-A features describe each neuron — tuning strength, same-side coupling, error-trial behaviour
(mouse), timing of selectivity, tuning shape (FEF). A model trained on the other animals scored every neuron in a
held-out session; its top quartile ("pred. TI") was decoded on held-out trials, trained on task A and tested on task B,
and compared with neurons of the same task-A tuning strength that the model did not pick ("matched") and with the true
TI group from both tasks ("oracle", for comparison only). Recovery = (pred. TI − matched) / (oracle TI − matched).

**What it shows.** Mouse: the predicted-TI group recovers about 60–70 % of the true TI advantage (0.68 visual → audio,
0.60 audio → visual), but it is just as much better within task A too, so the part specific to generalising is only
9–46 %. The most useful single-task clue is when selectivity appears in the trial — later onset goes with more
invariance. FEF: nothing is recovered across monkeys (−0.10, 0.00).

**How to frame it.** Report it as a limit: TI-ness is only weakly readable from one task. Suitable for the supplement or
the discussion, not as a main claim."""))
cells.append(code(r"""G = pd.read_parquet(SCR + 'partb/b3_groups.parquet'); REC = pd.read_csv(RES + 'b3_recovery.csv')
fig, axes = plt.subplots(1, 4, figsize=(6.8, 1.7), sharey=True)
panels = [('mouse', 'visual', 1), ('mouse', 'audio', 2), ('fef', 'saccade', 1), ('fef', 'pursuit', 2)]
for ax, (sp, ta, a) in zip(axes, panels):
    m = G[(G.species == sp) & (G.a == a)].groupby(['sid', 'rule', 'grp']).across_AB.mean().unstack(['rule', 'grp'])
    items = [(('random', 'random'), 'random', CLS_C['random'], CLS_C['random']),
             (('model', 'cal_matched_TI'), 'matched to\npred. TI', CLS_C['random'], 'white'), (('model', 'cal_TI'), 'pred. TI', CLS_C['TI'], 'white'),
             (('oracle', 'cal_matched_TI'), 'matched to\noracle TI', CLS_C['random'], CLS_C['random']), (('oracle', 'cal_TI'), 'oracle TI', CLS_C['TI'], CLS_C['TI'])]
    for i, (k, lab, c, face) in enumerate(items):
        if k not in m: continue
        v = m[k].dropna(); ax.errorbar(i, v.mean(), yerr=v.sem(), fmt='o', ms=3.2, mfc=face, mec=c, color=c, capsize=1.5, lw=.9)
    r = REC[(REC.species == sp) & (REC.task_A == ta) & (REC.rule == 'model') & (REC.measure == 'across_AB') & (REC.version == 'caliper')]
    if len(r): ax.text(.02, .98, f"recovery {r.recovery.iloc[0]:.2f} [{r.ci_lo.iloc[0]:.2f}, {r.ci_hi.iloc[0]:.2f}]", transform=ax.transAxes, fontsize=5, va='top')
    ax.set_ylim(.35, 1.0); ax.set_xticks(range(len(items))); ax.set_xticklabels([it[1] for it in items], fontsize=5, rotation=45, ha='right')
    ax.axhline(.5, ls='--', lw=.6, color='k'); ax.set_title(f"{'Mouse' if sp == 'mouse' else 'FEF'}: {ta} → other", fontsize=6)
axes[0].set_ylabel('Across-task accuracy', fontsize=6.5)
plt.tight_layout()
plt.savefig(fig_dir + 'single_task_blind_readout.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
REC[(REC.version == 'caliper') & (REC.rule == 'model')][['species', 'task_A', 'measure', 'n_sessions', 'recovery', 'ci_lo', 'ci_hi']].round(3)"""))

# ── framing ──
cells.append(md(r"""## Suggested overall framing

1. Single-neuron transfer is graded and heterogeneous; uniform-loss and no-reversal models fail (Figs. 3–4, S6 b).
2. Population transfer follows the TI / TD mix, as expected from that heterogeneity (Fig. 4; S6 a, b).
3. Beyond what heterogeneity predicts, TI neurons form a same-side coupled core in both species (Fig. 5, S6 e), and in
   FEF they carry more of the transfer than a random population would (S6 b, c).
4. FEF TD neurons genuinely reverse their preferred direction (S6 d); mouse TD neurons are at chance.

What not to claim: that the Fig. 4 composition result alone shows organisation; that there is an excess of TI neurons;
that below-chance FEF TD transfer by itself requires a separate reversing population; that TI neurons can be identified
from one task (mouse: mostly better decoders in general; FEF: no)."""))

nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'runyan_lab_alignment', 'language': 'python', 'name': 'python3'},
                  'language_info': {'name': 'python'}}
nbf.write(nb, NB)
print('wrote', NB, len(cells), 'cells')
