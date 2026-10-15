"""
Build analysis/notebooks/scratch_FigS_behavior.ipynb — prototype panels for the
supplementary behaviour figure (beyond percent correct), both species, plus the
%TI-vs-behaviour screen.

    python analysis/behavior_supp/build_notebook.py
"""

import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, '..', 'notebooks', 'scratch_FigS_behavior.ipynb'))

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Supplementary figure — behaviour beyond percent correct (PROTOTYPE)

**Question.** Percent correct (Fig. 1e, f) says how often each animal succeeds. What else about the behaviour differs, or stays
the same, across the contexts we compare neurons across?

* **Macaque** — percent correct in both tasks only means "kept fixation / kept tracking", so it is a compliance score. The
  comparable quantities are about the *movement*: why trials fail, how fast the eye starts moving, how accurately the
  launched movement points at the target, and whether the same target directions are easy in both tasks.
* **Mouse** — separate *sensitivity* (can it tell the cues apart) from *side bias*, measure how much the previous trial
  steers the choice, and find *where in the maze* the choice shows up in the running.

Data: per-trial tables cached locally by `analysis/behavior_supp/extract_monkey.py` (26 sessions, all outcomes) and
`extract_mouse.py` (39 imaging sessions). Metrics in `analysis/behavior_supp/metrics.py`; all plotting is in this notebook.
Monkeys are shown separately (different protocols), as everywhere in the FEF analyses.
""")

code(r"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy import stats

GLM_DIR = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
sys.path.insert(0, os.path.join(GLM_DIR, 'analysis', 'behavior_supp'))
import metrics as M

fig_dir = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/figures/scratch/FigS_behavior/'
os.makedirs(fig_dir, exist_ok=True)

rcParams['font.family']       = 'Arial'
rcParams['font.size']         = 7
rcParams['axes.spines.right'] = False
rcParams['axes.spines.top']   = False
rcParams['axes.labelsize']    = 7
rcParams['xtick.labelsize']   = 7
rcParams['ytick.labelsize']   = 7
rcParams['figure.dpi']        = 800
rcParams['savefig.dpi']       = 800
rcParams['svg.fonttype']      = 'none'

SAC_COL, PUR_COL = '#EC008C', '#006838'                       # Fig. 1 / Fig. 2 context colours
TASK_COL = {'Saccade': SAC_COL, 'Pursuit': PUR_COL}
CTX_COL = {'Visual': '#EC008C', 'Audio': '#006838', 'Congruent': 'purple'}
CTX_ORDER = ['Visual', 'Audio', 'Congruent']
MONKEYS = ['S', 'Y']


def pstr(p):
    return 'n.s.' if p >= .05 else ('*' if p >= .01 else ('**' if p >= .001 else '***'))


def paired_circles(ax, W, cols, colors, x0=0, labels=None, ms_mean=5, ms_sess=3):
    # Paired-session panel: grey session lines, small open circles per session, filled mean +- SEM.
    W = W[cols].dropna()
    xs = x0 + np.arange(len(cols))
    for _, r in W.iterrows():
        ax.plot(xs, r.values, color='0.8', lw=.4, zorder=1)
    for x, c in zip(xs, cols):
        ax.plot(np.full(len(W), x), W[c], 'o', ms=ms_sess, mfc='white', mec=colors[c], mew=.5, zorder=2)
        ax.errorbar(x, W[c].mean(), yerr=W[c].sem(), fmt='o', color='k', ms=ms_mean, capsize=0, lw=1, zorder=3)
    old = [t for t in ax.get_xticks() if t < x0 - .5] if x0 > 0 else []
    old_lab = [t.get_text() for t in ax.get_xticklabels()][:len(old)]
    ax.set_xticks(list(old) + list(xs))
    ax.set_xticklabels(old_lab + list(labels or cols))
    return W


def bracket(ax, x1, x2, y, text, h=None):
    h = h if h is not None else 0.02 * np.diff(ax.get_ylim())[0]
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color='k', lw=.6)
    ax.text((x1 + x2) / 2, y + h, text, ha='center', va='bottom', fontsize=6)
""")

code(r"""
# ---- load both species (local caches only) ----
MK = M.load_monkey()
MK_TR = M.monkey_analysis_trials(MK)
MK_SESS = M.monkey_session_summary(MK)
MK_DIR = M.monkey_by_direction(MK)
MK_FAIL = M.monkey_failures(MK)

MS, KIN = M.load_mouse()
MS_SESS = M.mouse_session_summary(MS)
MS_HIST = M.mouse_history_weights(MS)
MS_DP, MS_AUC = M.mouse_decision_point(MS, KIN)
MS_RUN = M.mouse_running(MS, KIN)

print('monkey:', MK.session.nunique(), 'sessions,', len(MK), 'trials;',
      MK.groupby('monkey').session.nunique().to_dict())
print('mouse :', MS.sid.nunique(), 'sessions,', MS.animal.nunique(), 'mice,', len(MS), 'trials')
""")

# ----------------------------------------------------------------- MONKEY
md(r"""
## Macaque M1 · Why do trials fail?

**What it shows.** Each bar is one task; its height is the % of trials that ended in an error, split by error type (mean
over sessions). Percent correct (Fig. 1f) is 100 minus the bar height.

**How to read it.** In the saccade task the monkey must hold fixation through a 0.5–0.9 s memory delay, so errors there are
mostly *broke fixation* (an impulse-control failure). In pursuit an error can also mean *lost pursuit* (a tracking failure).
If the two tasks fail for different reasons, the % correct difference is not a difference in "difficulty" of one thing.
""")
code(r"""
ERR_ORDER = ['Broke fixation', 'Lost target', 'Lost pursuit', 'No movement', 'Ignored']
ERR_COL = {'Broke fixation': '#3B3B3B', 'Lost target': '#8C8C8C', 'Lost pursuit': '#C2A35A',
           'No movement': '#6A9FD4', 'Ignored': '#D9D9D9'}

F = (MK_FAIL.pivot_table(index=['session', 'monkey', 'task'], columns='outcome', values='frac', fill_value=0)
       .reset_index())
mean_err = F.groupby(['monkey', 'task'])[[c for c in ERR_ORDER if c in F]].mean() * 100

fig, ax = plt.subplots(figsize=(1.9, 1.7))
xpos, xlab = [], []
for i, mk in enumerate(MONKEYS):
    for j, task in enumerate(['Saccade', 'Pursuit']):
        x = i * 2.6 + j
        bottom = 0
        for e in ERR_ORDER:
            v = mean_err.loc[(mk, task)].get(e, 0) if (mk, task) in mean_err.index else 0
            ax.bar(x, v, bottom=bottom, width=.75, color=ERR_COL[e], edgecolor='none')
            bottom += v
        xpos.append(x); xlab.append(task[:3])
ax.set_xticks(xpos); ax.set_xticklabels(xlab, fontsize=6)
for i, mk in enumerate(MONKEYS):
    ax.text(i * 2.6 + .5, -0.2, f'Monkey {mk}', transform=ax.get_xaxis_transform(), ha='center', fontsize=6)
ax.set_ylabel('Error trials (% of all trials)')
from matplotlib.patches import Patch
ax.legend([Patch(color=ERR_COL[e]) for e in ERR_ORDER], ERR_ORDER, fontsize=5, frameon=False,
          loc='upper left', bbox_to_anchor=(1, 1))
plt.savefig(fig_dir + 'monkey_failure_types.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()

print((mean_err.round(1)))
""")

md(r"""
## Macaque M2 · How fast does the eye start moving?

**What it shows.** Left: one example session, the distribution of movement latencies in each task (saccade: go cue →
saccade onset; pursuit: target motion onset → pursuit onset). Right: the median latency of every session, saccade vs
pursuit, joined by a grey line; black = mean ± SEM over sessions.

**How to read it.** Pursuit starts about twice as fast as a memory-guided saccade *by design* (a moving target vs a
remembered location), so the absolute difference is expected. The comparable number is the **spread**: the right panel's
second row is latency variability (interquartile range / median), a scale-free measure of how consistent the timing is.
""")
code(r"""
EX_MK = '0136a'
ex = MK_TR[MK_TR.session == EX_MK]
fig, axs = plt.subplots(1, 3, figsize=(5.2, 1.6), gridspec_kw=dict(width_ratios=[1.2, 1, 1], wspace=.6))
bins = np.arange(0, 400, 10)
for task in ['Saccade', 'Pursuit']:
    axs[0].hist(ex[ex.task == task].latency_ms.dropna(), bins=bins, color=TASK_COL[task], alpha=.6,
                density=True, label=task, edgecolor='none')
axs[0].set_xlabel('Latency (ms)'); axs[0].set_ylabel('Density'); axs[0].set_yticks([])
axs[0].legend(fontsize=5, frameon=False); axs[0].set_title(f'Example session {EX_MK}', fontsize=6)

for ax, metric, ylab in ((axs[1], 'latency', 'Median latency (ms)'), (axs[2], 'latency_cv', 'Latency variability\n(IQR / median)')):
    for i, mk in enumerate(MONKEYS):
        W = MK_SESS[MK_SESS.monkey == mk].pivot(index='session', columns='task', values=metric)
        W = paired_circles(ax, W, ['Saccade', 'Pursuit'], TASK_COL, x0=i * 2.5, labels=['Sac', 'Pur'])
        p = stats.wilcoxon(W.Saccade, W.Pursuit).pvalue
        top = np.nanmax(W.values)
        ax.text(i * 2.5 + .5, top * 1.05, pstr(p), ha='center', fontsize=6)
        ax.text(i * 2.5 + .5, -0.25, f'Monkey {mk}', transform=ax.get_xaxis_transform(), ha='center', fontsize=6)
        print(f'{metric:11s} monkey {mk}: sac {W.Saccade.mean():.1f}, pur {W.Pursuit.mean():.1f}, '
              f'Wilcoxon p = {p:.2g}, n = {len(W)}')
    ax.set_ylabel(ylab); ax.set_ylim(bottom=0)
plt.savefig(fig_dir + 'monkey_latency.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

md(r"""
## Macaque M3 · How accurately does the launched movement point at the target?

**What it shows.** The same quantity, in degrees, in both tasks: the angle between the direction the eye actually moved
and the target direction. Saccade = direction of the primary saccade (onset → eye-speed end). Pursuit = direction of
eye velocity in the first 100 ms after pursuit onset (the "open-loop" period, before visual feedback can correct it;
catch-up saccades cut out). Left: example-session histograms of the signed error. Right: each session's median
absolute error.

**How to read it.** 0° = perfectly aimed. This is the cleanest cross-task comparison we have: same units, same meaning
("where did the motor system send the eye"), and direction is exactly the variable FEF neurons are asked to generalise.
Pursuit uses backward-step trials only (as in the neural analyses); trials whose open-loop eye speed is under 2 °/s are
excluded because their direction is undefined.
""")
code(r"""
fig, axs = plt.subplots(1, 2, figsize=(3.6, 1.6), gridspec_kw=dict(width_ratios=[1.2, 1], wspace=.55))
bins = np.arange(-45, 46, 2.5)
for task in ['Saccade', 'Pursuit']:
    axs[0].hist(ex[ex.task == task].dir_err.dropna(), bins=bins, color=TASK_COL[task], alpha=.6,
                density=True, label=task, edgecolor='none')
axs[0].axvline(0, color='k', lw=.5, ls='--')
axs[0].set_xlabel('Direction error (deg)'); axs[0].set_ylabel('Density'); axs[0].set_yticks([])
axs[0].legend(fontsize=5, frameon=False); axs[0].set_title(f'Example session {EX_MK}', fontsize=6)

ax = axs[1]
for i, mk in enumerate(MONKEYS):
    W = MK_SESS[MK_SESS.monkey == mk].pivot(index='session', columns='task', values='abs_dir_err')
    W = paired_circles(ax, W, ['Saccade', 'Pursuit'], TASK_COL, x0=i * 2.5, labels=['Sac', 'Pur'])
    p = stats.wilcoxon(W.Saccade, W.Pursuit).pvalue
    ax.text(i * 2.5 + .5, np.nanmax(W.values) * 1.05, pstr(p), ha='center', fontsize=6)
    ax.text(i * 2.5 + .5, -0.25, f'Monkey {mk}', transform=ax.get_xaxis_transform(), ha='center', fontsize=6)
    print(f'|direction error| monkey {mk}: sac {W.Saccade.mean():.1f} deg, pur {W.Pursuit.mean():.1f} deg, '
          f'p = {p:.2g}, n = {len(W)}')
ax.set_ylabel('Median |direction error| (deg)'); ax.set_ylim(bottom=0)
plt.savefig(fig_dir + 'monkey_direction_error.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()

# gain, same layout, printed only (candidate extra panel)
for mk in MONKEYS:
    W = MK_SESS[MK_SESS.monkey == mk].pivot(index='session', columns='task', values='gain')
    print(f'gain monkey {mk}: sac {W.Saccade.mean():.2f}, pur {W.Pursuit.mean():.2f}')
""")

md(r"""
## Macaque M5 · Are the same directions easy in both tasks?

**What it shows.** Left: latency as a function of target direction (polar plot), z-scored within each session and task so
only the *shape* across the 8 directions remains, averaged over sessions (pursuit = direction the target MOVES). Middle:
every session × direction as one dot, saccade (x) vs pursuit (y) z-scored latency. Right: for each session, the rank
correlation across the 8 directions between the two tasks' latency profiles (0 = unrelated, 1 = identical ordering), under
three ways of matching directions:
1. *motion* — pursuit direction = where the target moves (backward-step trials, the analysis set);
2. *appear* — the same trials re-labelled by where the target first APPEARS (opposite side on a backward step);
3. *fwd* — forward-step trials, where the target appears on the side it moves to (Monkey S only).

**How to read it.** This is the behavioural version of the question the paper asks of neurons: does the *direction
structure* carry over from one task to the other? If latency followed the movement direction, (1) would be positive. If it
followed where the target appears, (2) and (3) would both be positive.
""")
code(r"""
D = MK_DIR.copy()
D['z_lat'] = D.groupby(['session', 'task']).latency.transform(lambda s: (s - s.mean()) / s.std())
D['z_err'] = D.groupby(['session', 'task']).abs_dir_err.transform(lambda s: (s - s.mean()) / s.std())

fig = plt.figure(figsize=(5.6, 1.7))
axp = fig.add_axes([0.05, 0.2, 0.22, 0.7])
for task in ['Saccade', 'Pursuit']:
    for mk, ls in (('S', '-'), ('Y', '--')):
        g = D[(D.task == task) & (D.monkey == mk)].groupby('angle').z_lat
        axp.errorbar(g.mean().index, g.mean(), yerr=g.sem(), color=TASK_COL[task], ls=ls, lw=.9, capsize=0,
                     label=f'{task[:3]} {mk}')
axp.axhline(0, color='k', lw=.4, ls=':')
axp.set_xticks(range(0, 360, 90)); axp.set_xlabel('Direction (deg; pursuit = motion)')
axp.set_ylabel('Latency (z within session)')
axp.legend(fontsize=4.5, frameon=False, ncol=2, loc='upper left', columnspacing=.6, handlelength=1.4)

ax = fig.add_axes([0.40, 0.2, 0.22, 0.7])
W = D.pivot_table(index=['session', 'monkey', 'angle'], columns='task', values='z_lat').dropna().reset_index()
for mk, mkr in (('S', 'o'), ('Y', '^')):
    w = W[W.monkey == mk]
    ax.plot(w.Saccade, w.Pursuit, mkr, ms=2, mfc='none', mec='0.4', mew=.4, label=f'Monkey {mk}')
r_all = stats.spearmanr(W.Saccade, W.Pursuit)[0]
ax.set_xlabel('Saccade latency (z)'); ax.set_ylabel('Pursuit latency (z)')
ax.set_title(f'session x direction, r = {r_all:.2f}', fontsize=6)
ax.legend(fontsize=5, frameon=False, handletextpad=.1)

ax = fig.add_axes([0.75, 0.2, 0.24, 0.7])
MK_DIR_FWD = M.monkey_by_direction(MK, jump=1)
VARIANTS = [('motion', M.cross_task_profile_r(MK_DIR, 'latency')),
            ('appear', M.cross_task_profile_r(MK_DIR, 'latency', pursuit_shift=180)),
            ('fwd', M.cross_task_profile_r(MK_DIR_FWD[MK_DIR_FWD.monkey == 'S'], 'latency'))]
for k, (lab, R) in enumerate(VARIANTS):
    for mk, dx, mkr in (('S', -.12, 'o'), ('Y', .12, '^')):
        r = R[R.monkey == mk].r
        ax.plot(np.full(len(r), k + dx) + np.random.default_rng(k).normal(0, .03, len(r)), r, mkr, ms=2.5,
                mfc='white', mec='0.3', mew=.5)
    ax.errorbar(k, R.r.mean(), yerr=R.r.sem(), fmt='o', color='k', ms=4, lw=1)
    p = stats.wilcoxon(R.r).pvalue
    ax.text(k, 1.02, pstr(p), ha='center', fontsize=6)
    print(f'latency profile r, {lab:6s}: mean {R.r.mean():+.2f} (S {R[R.monkey=="S"].r.mean():+.2f}, '
          f'Y {R[R.monkey=="Y"].r.mean():+.2f}), Wilcoxon vs 0 p = {p:.2g}, n = {len(R)}')
R = M.cross_task_profile_r(MK_DIR, 'abs_dir_err')
print(f'|dir error| profile r, motion: mean {R.r.mean():+.2f}, p = {stats.wilcoxon(R.r).pvalue:.2g}, n = {len(R)}')
ax.axhline(0, color='k', lw=.5, ls='--')
ax.set_xticks(range(3)); ax.set_xticklabels([v[0] for v in VARIANTS], fontsize=6)
ax.set_ylim(-1.05, 1.15); ax.set_ylabel('Sac-vs-Pur latency\nprofile r (per session)')
plt.savefig(fig_dir + 'monkey_direction_profiles.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

# ----------------------------------------------------------------- MOUSE
md(r"""
## Mouse m1 · Sensitivity vs side bias

**What it shows.** For every session and context, signal-detection d′ (how well the choice follows the cue; 0 = chance)
and the absolute criterion |c| (how strongly the mouse favours one arm regardless of the cue; 0 = no bias).

**How to read it.** Two contexts can have the same % correct for different reasons: a mouse that cannot hear the tone
and one that always turns left both score ~50 %. d′ and |c| tell these apart. Lines join the three contexts of one session.
""")
code(r"""
fig, axs = plt.subplots(1, 2, figsize=(3.6, 1.6), gridspec_kw=dict(wspace=.6))
for ax, metric, ylab in ((axs[0], 'dprime', "d′ (sensitivity)"), (axs[1], 'criterion', '|criterion| (side bias)')):
    W = MS_SESS.pivot(index='sid', columns='ctx', values=metric)
    if metric == 'criterion':
        W = W.abs()
    W = paired_circles(ax, W, CTX_ORDER, CTX_COL, labels=['Vis', 'Aud', 'Cong'])
    ax.set_ylabel(ylab); ax.set_ylim(bottom=0)
    p_va = stats.wilcoxon(W.Visual, W.Audio).pvalue
    p_cu = stats.wilcoxon(W.Congruent, W[['Visual', 'Audio']].mean(1)).pvalue
    print(f'{metric}: vis {W.Visual.mean():.2f}, aud {W.Audio.mean():.2f}, cong {W.Congruent.mean():.2f}; '
          f'vis vs aud p = {p_va:.2g}; cong vs mean(uni) p = {p_cu:.2g}; n = {len(W)}')
    y = np.nanmax(W.values)
    bracket(ax, 0, 1, y * 1.04, pstr(p_va))
plt.savefig(fig_dir + 'mouse_dprime_bias.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

md(r"""
## Mouse m2 · How much does the previous trial steer the choice?

**What it shows.** A logistic regression per session and context predicts the choice from three things, all coded ±1 so
the weights are comparable: the cue (*stimulus*), the previous choice (*repeat*), and previous choice × previous outcome
(*win-stay*; negative = the mouse repeats more after an error than after a reward). Only trials whose previous trial was in
the same context are used.

**How to read it.** A large stimulus weight and a small history weight = the mouse is following the cue. If lower
performance in one context comes with a larger repeat weight, the mouse falls back on its own history when the cue is
harder to use.
""")
code(r"""
fig, axs = plt.subplots(1, 3, figsize=(5.2, 1.6), gridspec_kw=dict(wspace=.7))
for ax, metric, ylab in ((axs[0], 'w_stim', 'Stimulus weight'), (axs[1], 'w_prev_choice', 'Repeat weight'),
                         (axs[2], 'w_win_stay', 'Win-stay weight')):
    W = MS_HIST.pivot(index='sid', columns='ctx', values=metric)
    W = paired_circles(ax, W, CTX_ORDER, CTX_COL, labels=['Vis', 'Aud', 'Cong'])
    ax.axhline(0, color='k', lw=.5, ls='--')
    ax.set_ylabel(ylab)
    p_va = stats.wilcoxon(W.Visual, W.Audio).pvalue
    p0 = {c: stats.wilcoxon(W[c]).pvalue for c in CTX_ORDER}
    print(f'{metric:13s}: ' + ', '.join(f'{c[:3]} {W[c].mean():+.2f} (vs 0 p={p0[c]:.1g})' for c in CTX_ORDER)
          + f'; vis vs aud p = {p_va:.2g}; n = {len(W)}')
plt.savefig(fig_dir + 'mouse_history_weights.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

md(r"""
## Mouse m3 · Where in the maze does the choice become visible?

**What it shows.** Left: one example session, the mouse's sideways running (lateral ball velocity) at each position along
the maze stem, split by the arm it eventually chose. Middle: how well sideways running predicts the eventual choice at
each position (AUC; 0.5 = not at all, 1 = perfectly), mean over sessions, per context. The cue starts at position 50.
Right: each session's *decision point* — the first position from which the AUC stays ≥ 0.75 until the end of the stem.

**How to read it.** An earlier decision point = the mouse commits sooner. Lateral velocity is used rather than view angle
because view angle is locked in 15 of the 39 sessions; lateral ball velocity carries the choice in all of them. Values
above 0.5 *before* the cue are a pre-cue lean (often the previous choice), not a cue-driven decision.
""")
code(r"""
EX_MS = 'IS-2-1L_2025-04-08'
xb = (M.Y_BINS[:-1] + M.Y_BINS[1:]) / 2
fig, axs = plt.subplots(1, 3, figsize=(5.4, 1.6), gridspec_kw=dict(width_ratios=[1, 1, .8], wspace=.6))

g = MS[MS.sid == EX_MS]
lat = M.kinematic_by_position(KIN[EX_MS])
for ch, col, lab in ((1, '#1E86B5', 'Right choice'), (0, '#C0504D', 'Left choice')):
    v = lat[(g.choice == ch).values]
    mu, se = np.nanmean(v, 0), stats.sem(v, axis=0, nan_policy='omit')
    axs[0].plot(xb, mu, color=col, lw=1, label=lab)
    axs[0].fill_between(xb, mu - se, mu + se, color=col, alpha=.25, lw=0)
axs[0].axvline(50, color='k', lw=.5, ls=':')
axs[0].set_xlabel('Maze position'); axs[0].set_ylabel('Lateral velocity (a.u.)')
axs[0].legend(fontsize=5, frameon=False); axs[0].set_title(f'Example {EX_MS}', fontsize=6)

A = pd.DataFrame(MS_AUC)
for ctx in CTX_ORDER:
    a = np.vstack(A[A.ctx == ctx].auc.values)
    mu, se = np.nanmean(a, 0), stats.sem(a, axis=0, nan_policy='omit')
    axs[1].plot(xb, mu, color=CTX_COL[ctx], lw=1, label=ctx)
    axs[1].fill_between(xb, mu - se, mu + se, color=CTX_COL[ctx], alpha=.2, lw=0)
axs[1].axhline(.5, color='k', lw=.5, ls='--'); axs[1].axhline(M.DP_AUC, color='0.6', lw=.5, ls=':')
axs[1].axvline(50, color='k', lw=.5, ls=':')
axs[1].set_xlabel('Maze position'); axs[1].set_ylabel('Choice AUC'); axs[1].set_ylim(.45, 1.02)
axs[1].legend(fontsize=5, frameon=False, loc='upper left', bbox_to_anchor=(.42, .42))

W = MS_DP.pivot(index='sid', columns='ctx', values='decision_point')
W = paired_circles(axs[2], W, CTX_ORDER, CTX_COL, labels=['Vis', 'Aud', 'Cong'])
p_va = stats.wilcoxon(W.Visual, W.Audio).pvalue
bracket(axs[2], 0, 1, 490, pstr(p_va))
axs[2].set_ylabel('Decision point (maze position)'); axs[2].set_ylim(0, 530)
print(f'decision point: vis {W.Visual.mean():.0f}, aud {W.Audio.mean():.0f}, cong {W.Congruent.mean():.0f}; '
      f'vis vs aud p = {p_va:.2g}; n = {len(W)}')
plt.savefig(fig_dir + 'mouse_decision_point.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

md(r"""
## Mouse m4 · Running pace (engagement control)

**What it shows.** Forward running speed along the stem and the time from trial start to the end of the run, per context,
on correct (filled) and error (open) trials — session medians.

**How to read it.** If mice ran slower or took longer in the context they perform worse in, part of the accuracy gap could
be engagement rather than cue use. Similar pace across contexts means the contexts differ in decision, not in effort.
""")
code(r"""
R = MS_RUN.groupby(['sid', 'ctx', 'outcome'])[['stem_speed', 'duration_s']].median().reset_index()
fig, axs = plt.subplots(1, 2, figsize=(3.6, 1.6), gridspec_kw=dict(wspace=.6))
for ax, metric, ylab in ((axs[0], 'stem_speed', 'Stem running speed (a.u.)'), (axs[1], 'duration_s', 'Run duration (s)')):
    for k, ctx in enumerate(CTX_ORDER):
        for oc, dx, face in ((1, -.15, CTX_COL[ctx]), (0, .15, 'white')):
            v = R[(R.ctx == ctx) & (R.outcome == oc)][metric]
            ax.plot(np.full(len(v), k + dx), v, 'o', ms=2.5, mfc=face, mec=CTX_COL[ctx], mew=.5, alpha=.7)
            ax.errorbar(k + dx, v.mean(), yerr=v.sem(), fmt='o', color='k', ms=3.5, lw=1,
                        mfc='k' if oc else 'white')
    ax.set_xticks(range(3)); ax.set_xticklabels(['Vis', 'Aud', 'Cong']); ax.set_ylabel(ylab)
    W = R[R.outcome == 1].pivot(index='sid', columns='ctx', values=metric)
    print(f'{metric} (correct): ' + ', '.join(f'{c[:3]} {W[c].mean():.2f}' for c in CTX_ORDER)
          + f'; vis vs aud p = {stats.wilcoxon(W.Visual, W.Audio, nan_policy="omit").pvalue:.2g}')
    E = R.pivot_table(index=['sid', 'ctx'], columns='outcome', values=metric).dropna()
    print(f'{metric} correct vs error (all contexts): {E[1].mean():.2f} vs {E[0].mean():.2f}, '
          f'p = {stats.wilcoxon(E[1], E[0]).pvalue:.2g}')
plt.savefig(fig_dir + 'mouse_running_pace.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

# ----------------------------------------------------------------- TI vs behaviour
md(r"""
## Does the share of TI choice neurons track behaviour? (screen)

**Question.** Across sessions, is a larger fraction of task-invariant (TI) choice neurons associated with a measurable
behavioural difference?

**How.** Per session: %TI = share of choice-class neurons in the pooled top snCCGP quartile (the Fig. 4 labels, from
`analysis/ti_td_profile/results/item1_neurons_*.csv`), and the continuous version, the mean snCCGP of the session's choice
neurons (no cut). Each behavioural metric is correlated with these *within animal* (each animal's mean removed from both
variables, then Spearman), so a correlation cannot come from one mouse having both more TI neurons and better behaviour.
Sessions with < 10 choice neurons are dropped (TI share is too noisy). Benjamini–Hochberg FDR across the screened metrics.

**Hypotheses fixed before looking.** (1) *Mouse*: more TI ↔ a smaller accuracy gap between the visual and audio contexts
(behaviour that is less context-dependent). (2) *Macaque*: more TI ↔ a more similar direction profile across the two tasks
(the M5 cross-task correlation). Everything else is exploratory.
""")
code(r"""
from statsmodels.stats.multitest import multipletests
MIN_CHOICE = 10

# ---- mouse: one row per session ----
def wide(T, metric, idx='sid'):
    return T.pivot(index=idx, columns='ctx', values=metric)
acc, dp, crit = wide(MS_SESS, 'pct_correct'), wide(MS_SESS, 'dprime'), wide(MS_SESS, 'criterion').abs()
dec = wide(MS_DP, 'decision_point')
hist = wide(MS_HIST, 'w_prev_choice')
run = MS_RUN[MS_RUN.outcome == 1].groupby(['sid', 'ctx']).stem_speed.median().unstack()
uni = ['Visual', 'Audio']
MB = pd.DataFrame({
    'accuracy (vis+aud mean)':          acc[uni].mean(1),
    'accuracy gap |vis - aud|':         (acc.Visual - acc.Audio).abs(),
    'worst-context accuracy':           acc[uni].min(1),
    "d' (vis+aud mean)":                dp[uni].mean(1),
    "d' gap |vis - aud|":               (dp.Visual - dp.Audio).abs(),
    'congruent benefit (cong - uni)':   acc.Congruent - acc[uni].mean(1),
    '|side bias| (vis+aud mean)':       crit[uni].mean(1),
    'repeat weight (vis+aud mean)':     hist[uni].mean(1),
    'decision point (vis+aud mean)':    dec[uni].mean(1),
    'decision point gap |vis - aud|':   (dec.Visual - dec.Audio).abs(),
    'stem speed (vis+aud mean)':        run[uni].mean(1),
})
TI_MS = M.ti_share('mouse').set_index('sid')
MB = MB.join(TI_MS, how='inner')
MB = MB[MB.n_choice >= MIN_CHOICE]

# ---- monkey: one row per session ----
S = MK_SESS.pivot(index='session', columns='task')
r_lat = M.cross_task_profile_r(MK_DIR, 'latency').set_index('session').r
r_err = M.cross_task_profile_r(MK_DIR, 'abs_dir_err').set_index('session').r
KB = pd.DataFrame({
    '% correct saccade':                       S['pct_correct'].Saccade,
    '% correct pursuit':                       S['pct_correct'].Pursuit,
    '% correct gap |sac - pur|':               (S['pct_correct'].Saccade - S['pct_correct'].Pursuit).abs(),
    'saccade latency':                         S['latency'].Saccade,
    'pursuit latency':                         S['latency'].Pursuit,
    '|dir error| saccade':                     S['abs_dir_err'].Saccade,
    '|dir error| pursuit':                     S['abs_dir_err'].Pursuit,
    'latency variability saccade':             S['latency_cv'].Saccade,
    'latency variability pursuit':             S['latency_cv'].Pursuit,
    'cross-task latency profile r':            r_lat,
    'cross-task |dir error| profile r':        r_err,
    'cross-task latency r (target-appear side)': M.cross_task_profile_r(MK_DIR, 'latency', pursuit_shift=180).set_index('session').r,
    'pursuit gain':                            S['gain'].Pursuit,
})
TI_MK = M.ti_share('fef').set_index('sid')
KB = KB.join(TI_MK, how='inner')
KB = KB[KB.n_choice >= MIN_CHOICE]

def screen(B, metrics, primary):
    rows = []
    for m in metrics:
        for y in ('pct_TI', 'mean_snccgp'):
            r, p, n = M.within_animal_spearman(B[m], B[y], B.animal)
            rows.append(dict(metric=m, vs=y, r=r, p=p, n=n, primary=m in primary))
    T = pd.DataFrame(rows)
    for y in ('pct_TI', 'mean_snccgp'):
        k = T.vs == y
        T.loc[k, 'p_FDR'] = multipletests(T.loc[k, 'p'], method='fdr_bh')[1]
    return T

MOUSE_METRICS = [c for c in MB.columns if c not in TI_MS.columns]
MONKEY_METRICS = [c for c in KB.columns if c not in TI_MK.columns]
T_MS = screen(MB, MOUSE_METRICS, ['accuracy gap |vis - aud|'])
T_MK = screen(KB, MONKEY_METRICS, ['cross-task latency profile r', 'cross-task |dir error| profile r'])
pd.set_option('display.width', 200)
print(f'MOUSE  ({len(MB)} sessions, {MB.animal.nunique()} mice)')
print(T_MS.pivot(index='metric', columns='vs', values=['r', 'p', 'p_FDR']).round(3).sort_values(('p', 'pct_TI')))
print(f'\nMACAQUE ({len(KB)} sessions; S {int((KB.animal=="S").sum())}, Y {int((KB.animal=="Y").sum())})')
print(T_MK.pivot(index='metric', columns='vs', values=['r', 'p', 'p_FDR']).round(3).sort_values(('p', 'pct_TI')))
""")

md(r"""
**Scatter of the pre-registered pair and the strongest exploratory metric per species** (animal-demeaned values; each
dot is a session, marker = animal).
""")
code(r"""
def demeaned_scatter(ax, B, xcol, ycol, xlabel, ylabel):
    d = B[[xcol, ycol, 'animal']].dropna().copy()
    for c in (xcol, ycol):
        d[c] = d[c] - d.groupby('animal')[c].transform('mean')
    marks = dict(zip(sorted(d.animal.unique()), 'os^vD<>ph'))
    for a, g in d.groupby('animal'):
        ax.plot(g[xcol], g[ycol], marks[a], ms=2.5, mfc='white', mec='0.25', mew=.5)
    b = np.polyfit(d[xcol], d[ycol], 1)
    xx = np.linspace(d[xcol].min(), d[xcol].max(), 10)
    ax.plot(xx, np.polyval(b, xx), color='k', lw=.8)
    r, p, n = M.within_animal_spearman(B[xcol], B[ycol], B.animal)
    ax.set_title(f'r = {r:.2f}, p = {p:.2g}, n = {n}', fontsize=6)
    ax.set_xlabel(xlabel + '\n(within-animal)'); ax.set_ylabel(ylabel + ' (within-animal)')

best_ms = T_MS[(T_MS.vs == 'pct_TI') & ~T_MS.primary].sort_values('p').metric.iloc[0]
best_mk = T_MK[(T_MK.vs == 'pct_TI') & ~T_MK.primary].sort_values('p').metric.iloc[0]
fig, axs = plt.subplots(1, 4, figsize=(7.2, 1.7), gridspec_kw=dict(wspace=.75))
demeaned_scatter(axs[0], MB, 'accuracy gap |vis - aud|', 'pct_TI', 'Mouse: accuracy gap (pts)', '% TI')
demeaned_scatter(axs[1], MB, best_ms, 'pct_TI', 'Mouse:\n' + best_ms, '% TI')
demeaned_scatter(axs[2], KB, 'cross-task latency profile r', 'pct_TI', 'Macaque: cross-task latency r', '% TI')
demeaned_scatter(axs[3], KB, best_mk, 'pct_TI', 'Macaque:\n' + best_mk, '% TI')
plt.savefig(fig_dir + 'ti_share_vs_behaviour.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

md(r"""
**Robustness of the strongest mouse trend.** 19 of the 39 sessions have one context near chance (< 58 % correct). Does the
%TI ↔ context-gap trend survive (a) keeping only sessions where the mouse performs both contexts, and (b) dropping each
mouse in turn? Also shown: the raw correlation without removing animal means (open to between-animal confounds).
""")
code(r"""
LEARNED = acc[uni].min(1) >= 58
rows = []
for m in ['accuracy gap |vis - aud|', 'worst-context accuracy', "d' gap |vis - aud|", 'accuracy (vis+aud mean)']:
    r, p, n = M.within_animal_spearman(MB[m], MB.pct_TI, MB.animal)
    k = MB[LEARNED.reindex(MB.index).fillna(False)]
    r2, p2, n2 = M.within_animal_spearman(k[m], k.pct_TI, k.animal)
    loao = [M.within_animal_spearman(MB[MB.animal != a][m], MB[MB.animal != a].pct_TI, MB[MB.animal != a].animal)[0]
            for a in MB.animal.unique()]
    rr, pr = stats.spearmanr(MB[m], MB.pct_TI, nan_policy='omit')
    rows.append(dict(metric=m, r_within=r, p_within=p, n=n, r_both_learned=r2, p_both_learned=p2, n_both_learned=n2,
                     r_drop1animal_min=min(loao), r_drop1animal_max=max(loao), r_raw=rr, p_raw=pr))
print(pd.DataFrame(rows).set_index('metric').round(2).T)
z = np.arctanh(.27)
print(f'sessions needed for 80 % power at r = 0.27: {int(((1.96 + 0.84) / z) ** 2 + 3)}')
""")

md(r"""
## Summary (prototype run, 2026-10-15)

**Macaque.** Movement-quality metrics separate the tasks cleanly in both monkeys: pursuit starts ~2× faster than a
memory-guided saccade (by design) but is *less* precise (direction error 5.5° vs 2.3° in S; 14° vs 9° in Y) and, in S,
less consistent in timing. The two tasks also fail for different reasons (pursuit adds "lost pursuit"; Monkey Y ignores a
third of pursuit trials). The direction structure of latency does **not** carry over in movement coordinates (profile
r = −0.32); it lines up with where the target *appears* on backward-step trials (r = +0.37) but forward-step trials do
not confirm that reading, so the honest description is "task-specific direction anisotropies".

**Mouse.** Visual and audio contexts do not differ in d′, side bias, history weights or running pace. They do differ in
*when* the choice appears in the running: later in audio (decision point 251 vs 187, p = 0.009). Congruent trials raise d′
and the stimulus weight and remove the history effects. Much of the choice signal in lateral running is present before
the cue (AUC ≈ 0.65 at the cue) — a pre-cue lean consistent with the positive repeat weight.

**%TI vs behaviour.** Nothing survives FDR in either species. The only consistent mouse trend (more TI ↔ smaller
visual/audio accuracy gap, r ≈ −0.27) is carried entirely by sessions where one context is near chance and reverses
when those are removed; the macaque screen has 21 sessions and almost no between-session behavioural variance in
Monkey S. Session-level correlation is underpowered (~105 sessions needed for r = 0.27).
""")

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}}
nbf.write(nb, OUT)
print('wrote', OUT)
