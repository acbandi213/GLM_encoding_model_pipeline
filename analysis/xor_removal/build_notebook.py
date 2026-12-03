"""Write analysis/notebooks/TI_TD_XOR_removal.ipynb (reads results/, redraws the figures).   python -m analysis.xor_removal.build_notebook"""
from __future__ import annotations

import os

import nbformat as nbf

SETUP = '''import os, sys, json, warnings
warnings.filterwarnings('ignore')
ROOT = os.path.abspath(os.path.join(os.getcwd(), '..', '..'))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
from analysis.xor_removal.lib import paths as P, plots as PL
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display
PL.style(); PL.SAVED.clear()
fig_dir = P.FIGURES + '/'          # analysis/xor_removal/figures/ (every figure is written there as PDF and PNG)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 140); pd.set_option('display.max_rows', 200); pd.set_option('display.float_format', lambda v: f'{v:.4g}')
R = PL.R
S, SUB, REM, RT = R('sessions'), R('subset_tests'), R('removal_sessions'), R('removal_tests')
TC = ['tag', 'metric', 'test', 'n', 'mean_a', 'mean_b', 'effect', 'ci_lo', 'ci_hi', 'p', 'frac_sessions', 'per_animal']
RC = ['tag', 'metric', 'removed', 'control', 'n', 'effect', 'ci_lo', 'ci_hi', 'p', 'frac_below', 'per_animal']
print('gate:'); display(R('gate_reproduction')); print(json.load(open(os.path.join(P.RESULTS, 'gate_summary.json')))['rowcheck'])
print('three-point across with this analysis\\' own 50 draws:'); display(R('three_point_own_draws'))'''

CELLS = [
('md', '''# Does removing TD neurons lower task separation (XOR)?

**Summary**

1. **Removing TD neurons lowers XOR and removing TI neurons does not, in both species.** Relative to removing the same number of random neurons, Δ XOR is −0.013 [−0.022, −0.002] for −TD and +0.002 for −TI in mouse PPC (37 sessions), and −0.043 [−0.058, −0.029] and +0.006 in FEF (21 sessions). Against tuning-matched removal the −TD effect is larger (−0.021 and −0.059). In the same sessions −TI lowers CCGP(choice) by 0.096 / 0.204 and −TD raises it by 0.024 / 0.113.
2. **The effect on XOR is small, and TI subsets are not at chance.** With every TD neuron removed, population XOR goes from 0.636 to 0.616 (mouse) and from 0.767 to 0.710 (FEF). TI subsets decode XOR at 0.591 / 0.701, the same as random subsets (0.597 / 0.708). TD subsets are above tuning-matched subsets (0.617 vs 0.571; 0.778 vs 0.687, 17 of 17 sessions). Most of the XOR signal sits outside the TD tail.
3. **In the mouse, XOR is cue identity.** A decoder trained on correct trials reads XOR at 0.33 on error trials against the turn-defined label (full group; 0.67 on held-out correct trials) in the 3 sessions with ≥ 10 error trials per cell, below 0.5 in each and for every subset. With ≥ 5 error trials per cell (10 sessions) the mean is 0.42 (p = 0.19).
4. **In FEF, XOR learned with backward-step trials is target position, but the removal result does not depend on it.** In Monkey S an XOR rule fitted on saccade + backward-step trials scores 0.31 on forward-step trials (below 0.5 in 15 of 15 sessions). With pursuit restricted to forward-step trials, where target side equals movement side, XOR is still 0.84, −TD lowers it by 0.041 and raises CCGP by 0.065. Monkey Y has backward steps only, so there XOR cannot be separated from target side.
5. **Limits of the double dissociation.** In FEF it is carried by Monkey S: in Monkey Y removing TI lowers XOR (−0.041, 6 of 6 sessions) at least as much as removing TD (−0.019). In FEF Δ XOR and Δ CCGP are one axis across sessions (Spearman −0.77 within each removal). In the mouse the −TD effect is −0.022 to −0.027 in three mice and between −0.006 and +0.007 in the other four. Overall separability (mean of the three dichotomies) falls more when TI are removed (−0.019 in both species) than when TD are removed (−0.004 / −0.008).'''),
('md', '''## Question

Fig. 4 shows that removing TI neurons lowers cross-task choice transfer and removing TD neurons raises it. Do TD neurons carry the choice × task interaction (XOR), so that removing them lowers XOR while removing TI does not?

## Methods

**Data.** Mouse PPC: 39 sessions, 7 mice; choice-class neurons (8,187); response = the pipeline's `fig3f` window; tasks = visual and audio blocks; label = turn. Macaque FEF: 26 sessions, 2 monkeys; direction-class neurons (1,123); spike count −50..+50 ms around movement onset; tasks = saccade and pursuit; label = movement hemifield. Loaders, trial lists, snCCGP, TI / TD labels, subset draws and the decoder are the paper's own code, reused by import (`analysis/reuse_separation`, `analysis/nulls_labelfree`); species are never pooled.

**Labels and halves.** TI and TD are the top and bottom quartiles of snCCGP. For each of the paper's 10 interleaved trial splits, in both directions, labels and tuning strength come from one half and every decoder is trained and tested on the other half.

**Conditions and dichotomies.** Four conditions per session, {Task 1, Task 2} × {L, R}, balanced by subsampling (50 balanced draws per neuron set, at least 8 trials per condition). **Choice**: {T1-L, T2-L} vs {T1-R, T2-R}. **Task**: {T1-L, T1-R} vs {T2-L, T2-R}. **XOR**: {T1-L, T2-R} vs {T1-R, T2-L}. Accuracy is the 5-fold cross-validated accuracy of the pipeline's linear decoder (difference of class means, midpoint threshold, no regularisation) with all four conditions in train and test, after a z-score over all trials. **CCGP(choice)** is the Fig. 4 number: the same decoder trained in one task and tested in the other, after the paper's per-task z-score.

**Subsets** (n = min(n_TI, n_TD) ≥ 6 neurons per session, 50 draws): TI, TD, random, tuning-matched to TI and to TD (nearest neighbour without replacement on label-half mean |d′|), and caliper pairs (|Δd′| ≤ 0.1).

**Removal** from the full group (≥ 12 neurons): every TI or every TD neuron removed, compared with removing (i) the same number of random group neurons and (ii) the same number of tuning-matched neurons outside the class; also caliper-matched class neurons against their partners. Δ = accuracy after removing the class − accuracy after the control removal.

**Statistics.** Session is the unit. Paired Wilcoxon signed-rank tests; hierarchical-bootstrap 95% CIs (animals, then sessions; with two monkeys, sessions within monkey); per-animal means in every table (`per_animal`).

**Where this differs from the prompt.**
- Mouse decode window is `fig3f` (first 4 s of the trial, the last 2 s before the turn and the first second of the ITI), the window that produced the labels and the gate, not −2..−1 s before the turn.
- Mouse trials are the pipeline's trials (errors included, as in Fig. 4); correct-only is a sensitivity analysis.
- Subset size is min(n_TI, n_TD), the paper's rule, not the TI count.
- Cuts are the per-split label-half quartile cuts (mean 0.646 / 0.490 mouse, 0.573 / 0.461 FEF); the all-trial cuts are 0.644 / 0.500 and 0.570 / 0.464.
- Nearest-neighbour matching cannot match TI neurons, which are the most strongly tuned (standardised difference 2.7 mouse, 1.5 FEF); the caliper pairs are the fair comparison for TI.

**Expected by construction.** TD are defined by poor cross-task transfer, so they have a larger interaction relative to their main effect, and TD > random on XOR is partly built in. The tuning-matched control equalises tuning strength, not interaction strength. The informative tests are TD against tuning-matched, TI against chance, and the removal asymmetry.

## Gate

Three-point across (TD / random / TI) must reproduce mouse 0.548 / 0.808 / 0.908 (n = 35) and FEF 0.321 / 0.580 / 0.778 (n = 17) within ±0.01. With the notebook's own draws this code path equals the Fig. 4 rows exactly. With 50 independent draws FEF random is 0.590: the audited 0.580 is one low realisation of the paper's 5-draw protocol.'''),
('code', SETUP),
('md', '''## The raw picture first

Left: choice (direction) d′ of every neuron in one task against the other task, on held-out trials, coloured by the class given on the other half. Points on the diagonal have the same tuning in both tasks (a choice main effect); points off the diagonal have a choice × task interaction, which is what XOR reads. TI neurons lie along the diagonal; TD neurons lie near the axes or in the off-diagonal quadrants. Middle and right: one TI and one TD neuron per species, picked by a rule on the label half (TI: largest same-sign tuning; TD: largest difference in d′ between tasks) and drawn on held-out trials. Parallel lines are a main effect; lines with different slopes are an interaction.'''),
('code', '''PL.fig_raw_tuning(); plt.show()'''),
('md', '''## (a) XOR, Task and Choice by subset

Each grey line is a session; points are means with hierarchical-bootstrap 95% CIs. Chance is 0.5 (dotted).'''),
('code', '''PL.fig_subsets(S, SUB); plt.show()
display(SUB[(SUB.trials == 'all') & (SUB.metric == 'XOR')][TC])
display(S[S.trials == 'all'].groupby(['tag', 'set'])[['n_units', 'acc_xor', 'acc_task', 'acc_choice', 'pipe_across']].mean().loc[lambda d: d.index.get_level_values(1).isin(['TI', 'matchTI', 'random', 'matchTD', 'TD', 'full'])])'''),
('md', '''## (b) Removal

Bars: mean over sessions of the accuracy after removing the class minus the accuracy after the control removal. Dark bars use random removal as the control, light bars tuning-matched removal. Points are sessions; red bars are 95% CIs; stars are Wilcoxon tests against 0.'''),
('code', '''PL.fig_removal(REM, RT); plt.show()'''),
('md', '''**Results table** (all pipeline trials; `sessions` = sessions with the stated sign).'''),
('code', '''display(R('results_table'))'''),
('md', '''## Paper-style removal panels (the style of the Fig. 4 removal panel)

One panel per species and decoded variable: choice (across and within task, as in Fig. 4), XOR and task. Each point is a session: accuracy with every TI (or TD) neuron removed minus accuracy with the same number of random neurons removed. Bars are mean ± SEM; stars are Wilcoxon signed-rank tests against 0. Filled markers: across task for choice, 5-fold accuracy for XOR and task. Open markers: within task.

The y-axis is set once, at the top of the cell (`YLIM`, `YTICKS`), and applies to every panel. The axes box has the size of the Fig. 4 panel. Files: `removal_<variable>_<species>` in `analysis/xor_removal/figures/` (SVG, PDF, PNG).'''),
('code', '''# ── settings: change here ─────────────────────────────────────────────────────────────────────────
YLIM    = (-0.36, 0.35)                        # y-axis of EVERY panel
YTICKS  = [-0.3, 0, 0.3]
FIGSIZE = (2.0, 1.6)                           # inches (the Fig. 4 panel)
AX_RECT = [0.344, 0.345, 0.581, 0.561]         # axes box as a fraction of the figure (measured on the Fig. 4 panel)
COL     = {'TI': '#1E86B5', 'TD': '#111111'}   # the Fig. 4 class colours
EXTS    = ('svg', 'pdf', 'png')
PANELS  = {                                    # variable -> [(x tick label, column of the session table, filled marker)]
    'choice': [('across', 'pipe_across', True), ('within', 'pipe_within', False)],
    'xor':    [('', 'acc_xor', True)],
    'task':   [('', 'acc_task', True)],
}
YLABEL  = {'choice': 'Δ {var} accuracy vs\\nmatched random removal', 'xor': 'Δ XOR accuracy vs\\nmatched random removal', 'task': 'Δ task accuracy vs\\nmatched random removal'}
PAPER_RC = {'font.family': 'Arial', 'font.size': 10, 'axes.spines.right': False, 'axes.spines.top': False, 'axes.labelsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
      'axes.linewidth': .8, 'xtick.major.width': .8, 'ytick.major.width': .8, 'xtick.major.size': 3.5, 'ytick.major.size': 3.5}   # the paper notebooks' settings
# ──────────────────────────────────────────────────────────────────────────────────────────────────
from scipy.stats import wilcoxon
pstr = lambda p: '***' if p < .001 else ('**' if p < .01 else ('*' if p < .05 else f'p={p:.2f}'))

def wsr(a):
    d = np.asarray(a, float); d = d[np.isfinite(d)]
    return float(wilcoxon(d).pvalue) if len(d) >= 5 and np.any(d != 0) else np.nan

def removal_delta(tag, col, trials='all'):
    # per session: accuracy with the class removed − accuracy with the same number of random neurons removed
    W = S[(S.tag == tag) & (S.trials == trials)].pivot(index='sid', columns='set', values=col)
    return pd.DataFrame({cls: W[f'-{cls}'] - W[f'-r{cls}'] for cls in ('TI', 'TD')}).dropna()

def removal_panel(tag, key, alpha=.6):
    fig = plt.figure(figsize=FIGSIZE); ax = fig.add_axes(AX_RECT); rng = np.random.default_rng(0)
    cols = PANELS[key]; star_y = YLIM[1] - 0.057 * (YLIM[1] - YLIM[0]); ticks, labels, rows = [], [], []
    for i, cls in enumerate(('TI', 'TD')):
        c = COL[cls]
        for j, (lab, col, filled) in enumerate(cols):
            x = 2.6 * i + (j - (len(cols) - 1) / 2) * 1.0; g = removal_delta(tag, col)[cls]
            ax.scatter(x + rng.normal(0, .06, len(g)), g, s=7, color=c, facecolor=c if filled else 'white', alpha=alpha, lw=.5, zorder=2)
            ax.errorbar(x, g.mean(), yerr=g.sem(), fmt='_', color='k', ms=10, capsize=2, lw=1.1, zorder=3)
            ax.text(x, star_y, pstr(wsr(g)), ha='center', fontsize=4.5)
            ticks.append(x); labels.append(lab)
            rows.append(dict(species=tag, variable=key, removed=cls, column=col, n=len(g), mean=g.mean(), sem=g.sem(), p=wsr(g),
                             off_axis=int(((g < YLIM[0]) | (g > YLIM[1])).sum())))
    ax.axhline(0, color='k', ls='--', lw=.6)
    ax.set_xticks(ticks); ax.set_xticklabels(labels, fontsize=5)
    ax.text(0, -.31, '− TI', ha='center', fontsize=6, color=COL['TI'], transform=ax.get_xaxis_transform())
    ax.text(2.6, -.31, '− TD', ha='center', fontsize=6, color=COL['TD'], transform=ax.get_xaxis_transform())
    ax.set_ylim(*YLIM); ax.set_yticks(YTICKS); ax.set_xlim(-1.0, 3.6)
    ax.set_ylabel(YLABEL[key].format(var=PL.VAR[tag]), fontsize=6)
    for ext in EXTS:
        plt.savefig(fig_dir + f'removal_{key}_{tag}.{ext}', bbox_inches='tight', facecolor='white', edgecolor='none'); PL.SAVED.append(fig_dir + f'removal_{key}_{tag}.{ext}')
    plt.show()
    return rows

with plt.rc_context(PAPER_RC):
    PANEL_STATS = pd.DataFrame([r for tag in ('mouse', 'fef') for key in PANELS for r in removal_panel(tag, key)])
display(PANEL_STATS)
if PANEL_STATS.off_axis.sum():
    print('points outside the y-axis:', ', '.join(f"{r.species} {r.variable} −{r.removed} ({r.column}): {r.off_axis}" for r in PANEL_STATS[PANEL_STATS.off_axis > 0].itertuples()))'''),
('md', '''## Supplement: raw accuracy for the full group and after each removal

The same sessions as the panels above, without the subtraction. Each point is a session: accuracy of the full choice (direction) group, of the group without every TI neuron, without every TD neuron, and without the same number of random neurons. One panel each for choice across task (the Fig. 4 number), choice within task and XOR. Bars are mean ± SEM; the dashed line is chance; thin grey lines join the conditions of one session. Stars above − TI and − TD are Wilcoxon signed-rank tests of that removal against its own size-matched random removal, the same tests as in the Δ panels.

The random removal is size-matched to each class, so there are two of them. They differ by at most 0.004 in the mean, and the single "− rand" column is their average; `SPLIT_RANDOM = True` draws one next to each class. The y-axis is set once at the top of the cell (`YLIM_RAW`, `YTICKS_RAW`). Files: `supp_removal_raw_<variable>_<species>`.'''),
('code', '''# ── settings: change here ─────────────────────────────────────────────────────────────────────────
YLIM_RAW      = (0.15, 1.12)                  # y-axis of EVERY panel in this cell
YTICKS_RAW    = [0.25, 0.5, 0.75, 1.0]
SPLIT_RANDOM  = False                         # False: one "− rand" column (mean of the two size-matched random removals); True: one per class
SESSION_LINES = True                          # thin grey line per session across the conditions
COL_RAW       = {'full': '#777777', 'random': '#D9B44A'}     # full group, random removal (TI / TD colours from the cell above)
PANELS_RAW    = {                             # file tag -> (column of the session table, y label, filled marker)
    'choice_across': ('pipe_across', '{var} accuracy,\\nacross task', True),
    'choice_within': ('pipe_within', '{var} accuracy,\\nwithin task', False),
    'xor':           ('acc_xor', 'XOR accuracy\\n({var} × task)', True),
}
# FIGSIZE, AX_RECT, COL, EXTS, PAPER_RC, pstr and wsr come from the cell above
# ──────────────────────────────────────────────────────────────────────────────────────────────────
def raw_table(tag, col, trials='all'):
    # per session: accuracy of the full group and after each removal; '-rand' = mean of the two size-matched random removals
    W = S[(S.tag == tag) & (S.trials == trials)].pivot(index='sid', columns='set', values=col)[['full', '-TI', '-TD', '-rTI', '-rTD']].dropna()
    W['-rand'] = W[['-rTI', '-rTD']].mean(1)
    return W

def raw_panel(tag, key, alpha=.6):
    col, ylab, filled = PANELS_RAW[key]; W = raw_table(tag, col); g = COL_RAW['random']
    conds = [('full', 'all', COL_RAW['full']), ('-TI', '− TI', COL['TI'])] + ([('-rTI', '− rand', g)] if SPLIT_RANDOM else []) + \\
            [('-TD', '− TD', COL['TD']), ('-rTD' if SPLIT_RANDOM else '-rand', '− rand', g)]
    names = [c for c, _, _ in conds]; x = np.arange(len(conds))
    fig = plt.figure(figsize=FIGSIZE); ax = fig.add_axes(AX_RECT); rng = np.random.default_rng(0)
    jit = rng.normal(0, .06, (len(W), len(conds))); star_y = YLIM_RAW[1] - 0.057 * (YLIM_RAW[1] - YLIM_RAW[0])
    if SESSION_LINES:
        ax.plot((x[None] + jit).T, W[names].to_numpy().T, color='#BBBBBB', lw=.25, alpha=.7, zorder=1)
    for k, (c, lab, colr) in enumerate(conds):
        ax.scatter(x[k] + jit[:, k], W[c], s=7, color=colr, facecolor=colr if filled else 'white', alpha=alpha, lw=.5, zorder=2)
        ax.errorbar(x[k], W[c].mean(), yerr=W[c].sem(), fmt='_', color='k', ms=10, capsize=2, lw=1.1, zorder=3)
    p = {cls: wsr(W[f'-{cls}'] - W[f'-r{cls}']) for cls in ('TI', 'TD')}      # each class against its own size-matched random removal
    for cls in ('TI', 'TD'):
        ax.text(x[names.index(f'-{cls}')], star_y, pstr(p[cls]), ha='center', fontsize=4.5)
    ax.axhline(.5, color='k', ls='--', lw=.6)
    ax.set_xticks(x); ax.set_xticklabels([lab for _, lab, _ in conds], fontsize=5)
    for t, (_, _, colr) in zip(ax.get_xticklabels(), conds):
        t.set_color(colr)
    ax.set_ylim(*YLIM_RAW); ax.set_yticks(YTICKS_RAW); ax.set_xlim(-.6, len(conds) - .4)
    ax.set_ylabel(ylab.format(var=PL.VAR[tag]), fontsize=6)
    for ext in EXTS:
        plt.savefig(fig_dir + f'supp_removal_raw_{key}_{tag}.{ext}', bbox_inches='tight', facecolor='white', edgecolor='none'); PL.SAVED.append(fig_dir + f'supp_removal_raw_{key}_{tag}.{ext}')
    plt.show()
    v = W[names].to_numpy()
    return dict(species=tag, variable=key, n=len(W), full=W['full'].mean(), minus_TI=W['-TI'].mean(), minus_TD=W['-TD'].mean(), minus_rand_TI=W['-rTI'].mean(),
                minus_rand_TD=W['-rTD'].mean(), p_TI_vs_rand=p['TI'], p_TD_vs_rand=p['TD'], off_axis=int(((v < YLIM_RAW[0]) | (v > YLIM_RAW[1])).sum()))

with plt.rc_context(PAPER_RC):
    RAW_STATS = pd.DataFrame([raw_panel(tag, key) for tag in ('mouse', 'fef') for key in PANELS_RAW])
display(RAW_STATS)
if RAW_STATS.off_axis.sum():
    print('points outside the y-axis:', ', '.join(f"{r.species} {r.variable}: {r.off_axis}" for r in RAW_STATS[RAW_STATS.off_axis > 0].itertuples()))'''),
('md', '''## (c) Double dissociation

x = Δ CCGP(choice), y = Δ XOR, one point per session for each removed class; squares are means with 95% CIs. Top row: against random removal. Bottom row: against tuning-matched removal. The prediction is −TI to the left on the horizontal axis with no vertical shift, and −TD below zero and to the right.'''),
('code', '''PL.fig_dissociation(REM); plt.show()
print('Spearman correlation across sessions between Δ CCGP(choice) and Δ XOR:'); display(R('removal_coupling').query("trials == 'all'"))
for tag in ('mouse', 'fef'):
    d = REM[(REM.tag == tag) & (REM.trials == 'all')]
    print(f"{tag}: −TD lowers XOR and raises CCGP in {int(((d.dxor_TD_rand < 0) & (d.dccgp_TD_rand > 0)).sum())} of {len(d)} sessions; −TI lowers CCGP in {int((d.dccgp_TI_rand < 0).sum())}")'''),
('md', '''## Sensitivity

- **FEF by monkey.** Monkey S and Monkey Y separately.
- **Mouse, correct trials only** in the decode half (labels unchanged).
- **Overall separability**: Δ of the mean accuracy over the three dichotomies.
- **Tuning match quality**: standardised difference in label-half mean |d′| between each set and its control (for removals, of the neurons taken out).
- **Agreement with the 2026-10-02 run** (same code path, different random draws).'''),
('code', '''BM = R('removal_tests_by_monkey'); print('FEF by monkey'); display(BM[BM.column.isin(['dxor_TD_rand', 'dxor_TI_rand', 'dxor_TD_match', 'dxor_TI_match', 'dccgp_TD_rand', 'dccgp_TI_rand', 'dxor_TD_rand - dxor_TI_rand'])][['animal'] + RC[1:-1]])
print('mouse, correct trials only'); display(RT[(RT.trials == 'correct') & RT.column.isin(['dxor_TD_rand', 'dxor_TD_match', 'dxor_TI_rand', 'dxor_TI_match', 'dtask_TD_rand', 'dccgp_TI_rand', 'dccgp_TD_rand', 'asym_rand'])][RC])
SD = R('removal_sd_tests'); print('overall separability (mean of XOR, Task, Choice)'); display(SD[(SD.trials == 'all') & SD.control.isin(['random removal', 'tuning-matched removal'])][RC[:-1]])
print('tuning match quality'); display(R('match_quality').query("trials == 'all'"))
CC = R('crosscheck_2026-10-02'); print('agreement with the 2026-10-02 run')
display(CC.groupby(['tag', 'caliper_set']).agg(sets=('set', 'nunique'), max_abs_diff_of_means=('diff_of_means', lambda v: v.abs().max()), max_abs_session_diff=('max_abs_session_diff', 'max')))'''),
('md', '''## (d) Confound check, FEF: is XOR the position of the target?

In the pursuit task the target steps and then moves. On backward-step trials it steps to the side opposite to its motion, so the target is on the left when the eye will move right. The XOR classes {saccade-L, pursuit-R} vs {saccade-R, pursuit-L} are then {target left} vs {target right}. Monkey Y has backward steps only: XOR equals target side on every trial (φ = 1.0) and the two cannot be separated. Monkey S has forward-step trials in every session (50% of pursuit trials in six sessions, 25% in ten), where target side equals movement side.

Panels: **top left**, XOR with the pursuit trials restricted to backward-step (open) or forward-step (filled) trials, same number of trials. A task-invariant target-position code gives chance on forward-step trials. **Top right**, an XOR rule fitted on saccade + backward-step trials, applied to forward-step pursuit trials and scored against the movement-defined label; below 0.5 means the readout follows target side. **Bottom left**, Δ XOR against random removal in the decode window, in its first half (before movement; pursuit trials with latency under 50 ms dropped so that the window lies after target onset) and second half, and with backward- or forward-step trials only. **Bottom right**, pursuit trials only: accuracy for movement hemifield (open) and for target side (filled).

Pursuit latency is a median of 95 ms after target onset in Monkey S, so the decode window covers about 45–145 ms after target onset and a window after target onset and before movement is at most 50 ms long.'''),
('code', '''display(R('fef_phi')[['sid', 'animal', 'n_group', 'n_saccade', 'n_pursuit', 'frac_forward', 'phi_xor_target', 'pursuit_latency_median_ms', 'pursuit_latency_p05_ms', 'frac_pursuit_latency_ge50']])
PL.fig_confound_fef(R('fef_confound_sessions'), R('fef_cross_sessions'), R('fef_confound_removal_sessions')); plt.show()
c = ['set', 'test', 'n', 'mean_a', 'mean_b', 'effect', 'ci_lo', 'ci_hi', 'p', 'frac_sessions']; K = ['TI', 'matchTI', 'random', 'matchTD', 'TD', 'full']
print('XOR, forward- vs backward-step trials (Monkey S)'); display(R('fef_step_tests').query('set in @K')[c])
print('XOR rule across step directions, movement-defined label'); display(R('fef_cross_tests').query('set in @K')[['test_trials', 'set', 'n', 'mean_a', 'ci_lo', 'ci_hi', 'p', 'frac_sessions']])
FR = R('fef_confound_removal_tests'); print('Δ XOR by window and by step direction')
display(FR[(FR.metric == 'XOR') & FR.control.isin(['random removal', 'tuning-matched removal'])][['variant', 'removed', 'control', 'n', 'effect', 'ci_lo', 'ci_hi', 'p', 'frac_below', 'per_animal']])
print('direction transfer across tasks (pooled z-score) by step direction'); display(R('fef_step_ccgp_tests')[['variant', 'test', 'n', 'mean_a', 'effect', 'ci_lo', 'ci_hi', 'p']])
print('pursuit trials only: target side vs movement hemifield'); display(R('fef_pursuit_tests').query('set in @K')[c])'''),
('md', '''## (d) Confound check, mouse: is XOR the identity of the cue?

On correct trials the turn equals the cue side, so the turn × task XOR is a split of the four cues: {visual-left, audio-right} vs {visual-right, audio-left}. On error trials the turn and the cue side differ, so the turn-defined and the cue-defined XOR labels are opposite. A decoder fitted on correct trials of the decode half is applied to its error trials and scored against the turn-defined label: above 0.5 the readout follows turn × task, below 0.5 it follows cue identity. Each error trial is predicted whenever it falls in a decode half; the session value is the mean over the four error cells (task × turn).

Only 3 sessions (3 mice) have ≥ 10 error trials in each cell (dark lines). Of the 11 sessions with ≥ 5, 10 enter (one has fewer than 8 correct trials per cell in a decode half). Open markers are held-out correct trials, filled markers error trials. The Choice and Task panels are controls: the turn decoder reproduces the 2026-10-04 error-trial result, and the task decoder shows that error trials are not simply noisier.'''),
('code', '''E = R('mouse_error_sessions'); PL.fig_confound_mouse(E); plt.show()
M = R('mouse_error_tests'); c = ['min_errors_per_cell', 'dichotomy', 'test', 'n', 'mean_a', 'heldout_correct', 'ci_lo', 'ci_hi', 'p', 'frac_sessions', 'sessions']
display(M[M.test.str.contains('vs 0.5') & (M.dichotomy == 'xor')][c])
print('XOR accuracy on error trials per session (>= 5 error trials per cell)')
display(E[(E.min_error_cell >= 5) & (E.dichotomy == 'xor')].pivot(index=['sid', 'min_error_cell'], columns='set', values='acc_error')[['TI', 'matchTI', 'random', 'matchTD', 'TD', 'full']])
display(M[M.test.str.contains('vs 0.5') & (M.dichotomy != 'xor') & (M.min_errors_per_cell == 5)][c[:-1]])'''),
('md', '''## Interpretation

**Is there a double dissociation?** In direction, yes, in both species. Removing TD lowers XOR (mouse −0.013 against random removal, −0.021 against tuning-matched removal; FEF −0.043 and −0.059) and raises CCGP(choice) (+0.024, +0.113). Removing TI lowers CCGP(choice) (−0.096, −0.204) and leaves XOR unchanged against random removal (+0.002, +0.006). The asymmetry contrast is below zero in 37 of 37 mouse sessions and 20 of 21 FEF sessions, and it holds on correct trials only in the mouse. This is consistent with TI neurons carrying the part of the choice code that is reused across tasks and TD neurons carrying more of the choice × task interaction than other neurons of equal tuning strength.

**How much of the separation do TD neurons carry?** Little. Removing every TD neuron (a quarter of the group) changes population XOR from 0.636 to 0.616 in the mouse and from 0.767 to 0.710 in FEF; removing a random quarter gives 0.629 and 0.753. In 11 of 37 mouse sessions XOR does not fall. TI subsets decode XOR well above chance (0.591, 0.701) and as well as random subsets, so the "TI at chance" prediction fails; TI are below their caliper-matched partners (0.569 vs 0.606; 0.691 vs 0.758), so they carry less XOR than their tuning strength would give. The interaction is spread across the middle of the snCCGP distribution. TD > random on XOR is in part built into the definition of TD.

**What XOR is in each species.**
- *Mouse.* On error trials the XOR readout follows the cue (0.33 against the turn-defined label in the 3 sessions with enough error trials, the mirror image of 0.67 on correct trials), for TI, TD and matched subsets alike. In this window (which includes the stimulus) XOR is cue identity, not a turn × task conjunction. The mouse result is therefore that TD neurons carry more cue-identity information than tuning-matched neurons; it rests on 3 sessions at the prompt's criterion and is not significant with the looser one (10 sessions, 0.42, p = 0.19).
- *FEF.* XOR may reflect target position, and with backward-step trials it largely does: the XOR rule learned there follows target side on forward-step trials (0.31), and direction transfer across tasks is at chance with backward-step trials (0.51) and 0.77 with forward-step trials. A second, target-independent component exists: XOR is 0.84 with forward-step trials only, and there removing TD still lowers XOR (−0.041) and raises transfer (+0.065). TD subsets are the only ones whose XOR rule does not follow target side across step directions (0.53; TI 0.26). This rests on Monkey S; Monkey Y cannot be tested.

**Where the dissociation is weak.**
- FEF is Monkey S. In Monkey Y (6 sessions, small groups) removing TI lowers XOR by 0.041 and removing TD by 0.019.
- In FEF Δ XOR and Δ CCGP are strongly anticorrelated across sessions within each removal (Spearman −0.77), so the two halves of the dissociation are largely one effect read out twice: a neuron whose direction tuning reverses between tasks adds to XOR and subtracts from transfer. In the mouse the two changes are uncorrelated within a removal.
- The mouse −TD effect is present in IS-2-1L, IS-3-1R and JP-2-1L (−0.022 to −0.027) and small or absent in KA-2-00, KO-5-1L, KO-6-00 and KA-1-00 (−0.006 to +0.007).
- Separability as a whole does not trade off against transfer: removing TI lowers the mean accuracy over the three dichotomies by 0.019 in both species, removing TD by 0.004 (mouse) and 0.008 (FEF), because TI neurons carry most of the choice signal.

**Wording that the data support.** "Removing TD neurons lowers the choice × task interaction and raises cross-task transfer; removing TI neurons lowers transfer and leaves the interaction unchanged." Not supported: "TD neurons carry task separation" as a population-level statement, since most XOR remains without them, and "XOR" as an abstract conjunction, since it is cue identity in the mouse and partly target position in FEF.'''),
('md', '''## Cosyne Fig 3: whole-population accuracy, then the change after each removal

Plotting only, from the saved session table (`results/sessions.csv`); no decoder is run. Two rows (mouse, macaque). **Left, "All neurons":** decoding accuracy of the whole choice population for choice within task (open), choice across task and XOR, one dot per session, mean ± SEM, dotted line = chance. **Right, "Change after removal":** one panel per variable (within, across, XOR), all on the same y-axis in both species (−0.25 to 0.25; sessions outside it are cut off and counted under the figure): accuracy after removing random (gold), TI (blue) or TD (black) neurons minus the accuracy of the whole population. Stars above − TI and − TD test that removal against its own size-matched random removal (paired Wilcoxon; ns = not significant). "− random" is the mean of the two size-matched random removals.

Settings (colours, y-ranges, panel widths and the space between panels) are at the top of the cell; the block width follows from them (3.2 in). The cell is `analysis/xor_removal/cosyne_fig3.py`. Files: `cosyne_fig3_choice_xor` (PDF, SVG with editable text, PNG) and `cosyne_fig3_numbers.csv` in `analysis/xor_removal/figures/`.'''),
('code', open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cosyne_fig3.py')).read().rstrip()),
('md', '## Cosyne Fig 3 with intermediate-snCCGP (Int) removals\n\nInt = choice (direction) neurons between the TD and TI quartile cuts of snCCGP, half of the group. The removals are computed by `analysis/xor_removal/run_int.py` (same splits, label halves, trials and decoders as the main run, own random draws; table `results/sessions_int.csv`). The random, TI and TD dots are those of the figure above, unchanged.\n\n**Size-matched Int (this cell).** A fourth column, − Int (grey): the group without as many random Int neurons as the session has TI neurons, and without as many as it has TD neurons (50 draws each), averaged, as "− random" is. Dots are the change from the whole population. Stars test the removal against its size-matched random removal (paired Wilcoxon). **A star on − Int means that removing Int neurons differs from removing random neurons; the sign is in the table (`vs_random_mean`). Where it is positive, removing Int costs less than removing random neurons, which include TI neurons.**\n\nSettings are at the top of the cell (`W_COL` = width per removal). The cell is `analysis/xor_removal/cosyne_fig3_int.py`. Files: `cosyne_fig3_int` (PDF, SVG, PNG) in `analysis/xor_removal/figures/`. The second table gives the number of neurons each Int removal takes out. One macaque session (0141a) has fewer Int than TD neurons in every split and enters − Int with the TI-matched removal only.'),
('code', open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cosyne_fig3_int.py')).read().rstrip()),
('md', '## Cosyne Fig 3, quartile ladder\n\nThe same figure with every neuron of each snCCGP quartile removed in turn: TD (lowest quartile), Int low, Int high (Int split at the median snCCGP of the pooled label half), TI (highest quartile). Each removal is tested against the same number of random neurons; "− random" is the mean of the four random removals. The last table asks whether the change is graded with snCCGP: per session, the Spearman rank correlation between quartile (1 = TD … 4 = TI) and the difference from random removal, tested against 0 across sessions (Wilcoxon).\n\nThe cell is `analysis/xor_removal/cosyne_fig3_ladder.py`. Files: `cosyne_fig3_ladder` (PDF, SVG, PNG), `cosyne_fig3_int_numbers.csv` (both versions) and `cosyne_fig3_ladder_graded.csv`.'),
('code', open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cosyne_fig3_ladder.py')).read().rstrip()),
('code', '''print('figures written by this notebook (PDF + PNG):'); [print('  ' + os.path.relpath(f, ROOT)) for f in PL.SAVED];'''),
]

if __name__ == '__main__':
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(s) if k == 'md' else nbf.v4.new_code_cell(s) for k, s in CELLS]
    nb.metadata['kernelspec'] = dict(display_name='Python 3 (ipykernel)', language='python', name='python3')
    f = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'notebooks', 'TI_TD_XOR_removal.ipynb'))
    nbf.write(nb, f); print(f)
