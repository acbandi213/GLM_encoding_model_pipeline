"""
Build analysis/notebooks/FigS_behavior.ipynb — the supplementary behaviour figure:
4 macaque panels (saccade vs pursuit, per monkey) and 4 mouse panels (visual vs audio),
drawn in the Fig. 1e/f style (context-coloured bars, mean +- SEM, session dots joined by
grey lines, paired t-test bracket). Exploration lives in scratch_FigS_behavior.ipynb.

    python analysis/behavior_supp/build_figure_notebook.py
"""

import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, '..', 'notebooks', 'FigS_behavior.ipynb'))

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Supplementary figure — behaviour beyond percent correct

Panels a and f repeat the accuracy of Fig. 1e/f (same data, same style) so the figure stands on its own; the rest shows the behavioural quantities a reader needs to
interpret the neural comparisons across contexts: *how* the animals succeed and fail, *how fast and how precisely* they act,
and whether their *strategy* differs between the contexts we compare neurons across.

* **Macaque (a–e)** — saccade vs pursuit, each monkey separately (different protocols).
* **Mouse (f–j)** — visual vs audio context, one dot per imaging session (39 sessions, 7 mice), as in Fig. 1e.

Per-trial tables: `analysis/behavior_supp/extract_monkey.py`, `extract_mouse.py` (local cache); metrics:
`analysis/behavior_supp/metrics.py`. Exploration and the %TI screen: `scratch_FigS_behavior.ipynb`.
""")

code(r"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import Patch
from scipy.stats import ttest_rel, ttest_1samp, wilcoxon

GLM_DIR = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
sys.path.insert(0, os.path.join(GLM_DIR, 'analysis', 'behavior_supp'))
import metrics as M

fig_dir = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/figures/paper/FigS_behavior/'
os.makedirs(fig_dir, exist_ok=True)

# ---- Figure_2_analysis_plots.ipynb / Fig1 style ----
rcParams['font.family']       = 'Arial'
rcParams['font.size']         = 7
rcParams['axes.spines.right'] = False
rcParams['axes.spines.top']   = False
rcParams['axes.labelsize']    = 7
rcParams['xtick.labelsize']   = 7
rcParams['ytick.labelsize']   = 7
rcParams['figure.dpi']        = 800
rcParams['savefig.dpi']       = 800

SAC_COL, PUR_COL = '#EC008C', '#006838'          # context colors, as in Fig 1 / Fig 2
MONKEY_CONTEXT_COLORS = {'Saccade': SAC_COL, 'Pursuit': PUR_COL}
CONTEXT_COLORS = {'Visual': '#EC008C', 'Audio': '#006838'}
MONKEYS = (('S', 'Monkey S', 1000), ('Y', 'Monkey Y', 2000))


def plot_paired_on_ax(ax, W, contexts, context_colors, ylim, yticks, ylabel=None, fontsize=7,
                      jitter_seed=1000, dot_size=5, p_y=None, p_step=None, ref=None):
    # Fig. 1 plot_accuracy geometry: bar = mean (alpha .7), black SEM whisker, one dot per session
    # joined by a grey line, paired t-test bracket. W: rows = sessions, columns = contexts.
    W = W[contexts].dropna()
    x_positions, jitter_amount = np.arange(len(contexts)), 0.1
    for i, ctx in enumerate(contexts):
        vals = W[ctx].values
        mean, sem = vals.mean(), vals.std(ddof=1) / np.sqrt(len(vals))
        ax.bar(i, mean, color=context_colors.get(ctx, 'grey'), alpha=0.7)
        ax.errorbar(i, mean, yerr=sem, fmt='none', color='black', capsize=3)
    for k, (_, row) in enumerate(W.iterrows()):
        rng = np.random.default_rng(jitter_seed + k * 100)
        jitter = rng.uniform(-jitter_amount, jitter_amount)
        xs = x_positions + jitter
        ax.plot(xs, row.values, color='gray', alpha=0.3, lw=.4, zorder=1)
        for x, y, ctx in zip(xs, row.values, contexts):
            ax.scatter(x, y, color=context_colors.get(ctx, 'grey'), s=dot_size, alpha=0.6,
                       edgecolor='white', lw=0.3, zorder=2)
    if ref is not None:
        ax.axhline(ref, color='gray', ls=':', alpha=0.5)
    _, p = ttest_rel(W[contexts[0]], W[contexts[1]])
    span = ylim[1] - ylim[0]
    y_pos = p_y if p_y is not None else ylim[1] - 0.06 * span
    h = 0.015 * span
    ax.plot([0, 1], [y_pos, y_pos], 'k-', lw=1, clip_on=False)
    ax.plot([0, 0], [y_pos - h, y_pos], 'k-', lw=1, clip_on=False)
    ax.plot([1, 1], [y_pos - h, y_pos], 'k-', lw=1, clip_on=False)
    ax.text(.5, y_pos + h * .7, 'p<0.001' if p < 0.001 else f'p={p:.3f}', ha='center', va='bottom',
            fontsize=fontsize - 2, clip_on=False)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(contexts, fontsize=fontsize)
    ax.set_ylim(*ylim); ax.set_yticks(yticks)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=fontsize)
    ax.tick_params(axis='both', labelsize=fontsize)
    return W, p


def report(name, W, contexts, p):
    a, b = contexts
    print(f'{name}: {a} {W[a].mean():.2f} ± {W[a].sem():.2f}, {b} {W[b].mean():.2f} ± {W[b].sem():.2f}; '
          f'paired t p = {p:.3g}, Wilcoxon p = {wilcoxon(W[a], W[b]).pvalue:.3g}, n = {len(W)}')
""")

code(r"""
MK = M.load_monkey()
MK_SESS = M.monkey_session_summary(MK)
MK_FAIL = M.monkey_failures(MK)
MK_DIR = M.monkey_by_direction(MK)

MS, KIN = M.load_mouse()
MS = MS[MS.ctx.isin(['Visual', 'Audio'])]
MS_SESS = M.mouse_session_summary(MS)
MS_HIST = M.mouse_history_weights(MS)
MS_DP, MS_AUC = M.mouse_decision_point(MS, KIN)
MS_RUN = M.mouse_running(MS, KIN)
print('monkey sessions', MK.groupby('monkey').session.nunique().to_dict(),
      '| mouse sessions', MS.sid.nunique(), 'mice', MS.animal.nunique())
""")

# ----------------------------------------------------------------- a
md(r"""
## a · Macaque: percent correct

`monkey_accuracy.svg` — % of all trials completed correctly in each task, per session (as Fig. 1f; same values).

**What it means.** Both monkeys perform both tasks; Monkey S is near 90 % in both, Monkey Y is lower, most of all in pursuit.
**Contribution.** The reference point for the rest of the macaque row: panels b–e show *why* trials fail and *how* the
successful movements differ between the tasks.
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(2.5, 1.4), dpi=800, sharey=True)
for ax, (mk, title, seed) in zip(axes, MONKEYS):
    W = MK_SESS[MK_SESS.monkey == mk].pivot(index='session', columns='task', values='pct_correct')
    W, p = plot_paired_on_ax(ax, W, ['Saccade', 'Pursuit'], MONKEY_CONTEXT_COLORS, ylim=(0, 100),
                             yticks=np.arange(0, 101, 20), jitter_seed=seed, p_y=95)
    ax.set_title(title, fontsize=7, pad=8)
    report(f'% correct monkey {mk}', W, ['Saccade', 'Pursuit'], p)
axes[0].set_ylabel('Accuracy (%)', fontsize=7)
fig.tight_layout()
plt.savefig(fig_dir + 'monkey_accuracy.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

# ----------------------------------------------------------------- b
md(r"""
## b · Macaque: why trials fail

`monkey_failure_types.svg` — % of all trials ending in each error type, mean over sessions; 100 minus the bar height is the
accuracy in Fig. 1f.

**What it means.** In both tasks most errors are *broken fixation* — the monkey looks away before it is allowed to — not
failures to execute the movement. Monkey Y's low pursuit accuracy is mostly trials it *ignored* (never engaged).
**Contribution.** Fig. 1f's accuracy difference between tasks reflects task compliance and engagement, not an inability
to make the movement; on the correct trials we analyse, both movements are made.
""")
code(r"""
ERR_ORDER = ['Broke fixation', 'Lost target', 'Lost pursuit', 'No movement', 'Ignored']
ERR_COL = {'Broke fixation': '#3B3B3B', 'Lost target': '#8C8C8C', 'Lost pursuit': '#C2A35A',
           'No movement': '#6A9FD4', 'Ignored': '#D9D9D9'}
F = MK_FAIL.pivot_table(index=['session', 'monkey', 'task'], columns='outcome', values='frac', fill_value=0).reset_index()
mean_err = F.groupby(['monkey', 'task'])[[c for c in ERR_ORDER if c in F]].mean() * 100

fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.4), dpi=800, sharey=True,
                         gridspec_kw=dict(right=.72, wspace=.25))
for ax, (mk, title, _) in zip(axes, MONKEYS):
    for i, task in enumerate(['Saccade', 'Pursuit']):
        bottom = 0
        for e in ERR_ORDER:
            v = mean_err.loc[(mk, task)].get(e, 0)
            ax.bar(i, v, bottom=bottom, color=ERR_COL[e], width=.8)
            bottom += v
    ax.set_xticks([0, 1]); ax.set_xticklabels(['Saccade', 'Pursuit'], fontsize=7)
    ax.set_title(title, fontsize=7)
axes[0].set_ylabel('Error trials (%)', fontsize=7)
axes[0].set_ylim(0, 60); axes[0].set_yticks(np.arange(0, 61, 20))
axes[1].legend([Patch(color=ERR_COL[e]) for e in ERR_ORDER], ERR_ORDER, fontsize=5, frameon=False,
               loc='upper left', bbox_to_anchor=(1, 1), handlelength=1, handleheight=.8)
plt.savefig(fig_dir + 'monkey_failure_types.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
print(mean_err.round(1))
""")

# ----------------------------------------------------------------- c
md(r"""
## c · Macaque: movement latency

`monkey_latency.svg` — median latency per session (saccade: go cue → saccade onset; pursuit: target motion onset → pursuit
onset).

**What it means.** Pursuit starts about twice as fast as a memory-guided saccade (S ≈ 96 vs 200 ms; Y ≈ 134 vs 215 ms).
This is expected from the tasks: a moving target drives pursuit directly, whereas the saccade waits for a go cue and is aimed
at a remembered location.
**Contribution.** The two contexts engage the oculomotor system on different time scales — the timing difference the
neural analyses align to (movement onset) and that the GLM's task-specific event kernels absorb.
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(2.5, 1.4), dpi=800, sharey=True)
for ax, (mk, title, seed) in zip(axes, MONKEYS):
    W = MK_SESS[MK_SESS.monkey == mk].pivot(index='session', columns='task', values='latency')
    W, p = plot_paired_on_ax(ax, W, ['Saccade', 'Pursuit'], MONKEY_CONTEXT_COLORS, ylim=(0, 280),
                             yticks=np.arange(0, 281, 70), jitter_seed=seed, p_y=255)
    ax.set_title(title, fontsize=7, pad=8)
    report(f'latency (ms) monkey {mk}', W, ['Saccade', 'Pursuit'], p)
axes[0].set_ylabel('Latency (ms)', fontsize=7)
fig.tight_layout()
plt.savefig(fig_dir + 'monkey_latency.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

# ----------------------------------------------------------------- d
md(r"""
## d · Macaque: direction error of the launched movement

`monkey_direction_error.svg` — median absolute angle between where the eye moved and where the target was (saccade:
primary-saccade vector; pursuit: eye velocity in the first 100 ms after onset, before visual feedback can correct it,
catch-up saccades removed; backward-step trials, as in the neural analyses).

**What it means.** The same quantity in the same units in both tasks. Both movements point at the target (errors of a few
degrees against 45° between neighbouring targets), but pursuit is launched about twice as imprecisely (S 5.5° vs 2.3°;
Y 14° vs 9°).
**Contribution.** Movement direction — the variable FEF neurons must generalise across tasks — is behaviourally well
defined in both tasks, so a failure of direction coding to transfer is not because one task lacks a direction.
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(2.5, 1.4), dpi=800, sharey=True)
for ax, (mk, title, seed) in zip(axes, MONKEYS):
    W = MK_SESS[MK_SESS.monkey == mk].pivot(index='session', columns='task', values='abs_dir_err')
    W, p = plot_paired_on_ax(ax, W, ['Saccade', 'Pursuit'], MONKEY_CONTEXT_COLORS, ylim=(0, 24),
                             yticks=np.arange(0, 25, 8), jitter_seed=seed, p_y=21.5)
    ax.set_title(title, fontsize=7, pad=8)
    report(f'|direction error| (deg) monkey {mk}', W, ['Saccade', 'Pursuit'], p)
axes[0].set_ylabel('Direction error (°)', fontsize=7)
fig.tight_layout()
plt.savefig(fig_dir + 'monkey_direction_error.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

# ----------------------------------------------------------------- e
md(r"""
## e · Macaque: is the direction structure shared across tasks?

`monkey_direction_profile_r.svg` — for each session, the rank correlation across the 8 target directions between the
saccade and the pursuit latency profiles (which directions are launched fast or slow). *Motion*: pursuit directions labelled
by where the target moves. *Target*: the same backward-step trials labelled by where the target first appears (opposite
side). Bracket = paired t-test between the two labelings; each bar is also tested against 0 (one-sample t, printed).

**What it means.** Matched by movement direction, the profiles are anti-correlated: directions that are fast for saccades
are slow for pursuit. Matched by where the target appears, they are positively correlated. On forward-step trials (target
appears on the side it moves to; Monkey S only) the correlation is not different from zero (printed below), so the
behavioural direction structure is best described as task-specific.
**Contribution.** The behavioural counterpart of the neural question: direction-specific behaviour does not carry over
between tasks in movement coordinates, matching the limited transfer of direction coding in FEF and its dependence on
where the target appears.
""")
code(r"""
R = (M.cross_task_profile_r(MK_DIR, 'latency').rename(columns={'r': 'Motion'})
       .merge(M.cross_task_profile_r(MK_DIR, 'latency', pursuit_shift=180).rename(columns={'r': 'Target'}),
              on=['session', 'monkey']))
PROFILE_COLORS = {'Motion': '#7F7F7F', 'Target': '#3B3B3B'}
fig, axes = plt.subplots(1, 2, figsize=(2.5, 1.4), dpi=800, sharey=True)
for ax, (mk, title, seed) in zip(axes, MONKEYS):
    W = R[R.monkey == mk].set_index('session')
    W, p = plot_paired_on_ax(ax, W, ['Motion', 'Target'], PROFILE_COLORS, ylim=(-1, 1.15),
                             yticks=[-1, -0.5, 0, 0.5, 1], jitter_seed=seed, p_y=1.0, ref=0)
    ax.set_title(title, fontsize=7, pad=8)
    report(f'sac-vs-pur latency profile r monkey {mk}', W, ['Motion', 'Target'], p)
    for c in ('Motion', 'Target'):
        print(f'   {c}: vs 0 one-sample t p = {ttest_1samp(W[c], 0).pvalue:.3g}')
axes[0].set_ylabel('Sac–pur latency profile r', fontsize=7)
fig.tight_layout()
plt.savefig(fig_dir + 'monkey_direction_profile_r.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()

FWD = M.cross_task_profile_r(M.monkey_by_direction(MK, jump=1).query("monkey == 'S'"), 'latency')
print(f'forward-step control (Monkey S): r = {FWD.r.mean():+.2f} ± {FWD.r.sem():.2f}, '
      f'vs 0 p = {ttest_1samp(FWD.r, 0).pvalue:.3g}, n = {len(FWD)}')
""")

# ----------------------------------------------------------------- f
md(r"""
## f · Mouse: percent correct

`mouse_accuracy.svg` — % correct per imaging session in the visual and audio contexts (as Fig. 1e; same trials). `FLOOR`
reproduces Fig. 1e's display convention (sessions below 55 % are shown at 55 %); set it to `None` to plot raw values. Raw
means are printed either way.

**What it means.** Mice perform both contexts above chance at similar levels (n.s.).
**Contribution.** The reference point for the mouse row: panels g–j split this accuracy into sensitivity and strategy, and
show when and how actively the mice make their choices.
""")
code(r"""
FLOOR = 55.0          # Fig. 1e convention; None = raw values
W_raw = MS_SESS.pivot(index='sid', columns='ctx', values='pct_correct')[['Visual', 'Audio']]
W = W_raw.clip(lower=FLOOR) if FLOOR is not None else W_raw
fig, ax = plt.subplots(1, 1, figsize=(1.5, 1.5), dpi=800)
W, p = plot_paired_on_ax(ax, W, ['Visual', 'Audio'], CONTEXT_COLORS, ylim=(0, 100), yticks=np.arange(0, 101, 20),
                         ylabel='Accuracy (%)', dot_size=8, p_y=104, ref=50)
plt.tight_layout()
plt.savefig(fig_dir + 'mouse_accuracy.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
report('% correct (as plotted)', W, ['Visual', 'Audio'], p)
print(f'   raw: visual {W_raw.Visual.mean():.1f}, audio {W_raw.Audio.mean():.1f}, paired t p = '
      f'{ttest_rel(W_raw.Visual, W_raw.Audio).pvalue:.3g}; '
      f'{int((W_raw < 55).sum().sum())} session x context values below 55 %')
""")

# ----------------------------------------------------------------- g
md(r"""
## g · Mouse: sensitivity (d′)

`mouse_dprime.svg` — signal-detection d′ per session: how well the choice follows the cue, independent of any preference for
one arm (0 = chance).

**What it means.** Sensitivity is the same in the visual and audio contexts (≈ 1.5 vs 1.3, n.s.); the small accuracy
difference in Fig. 1e is not a difference in how well the mice can use the two cues.
**Contribution.** The two contexts whose neural choice codes we compare are behaviourally matched in difficulty, so lower
transfer of choice coding cannot be blamed on one context being performed worse.
""")
code(r"""
W = MS_SESS.pivot(index='sid', columns='ctx', values='dprime')
fig, ax = plt.subplots(1, 1, figsize=(1.5, 1.5), dpi=800)
W, p = plot_paired_on_ax(ax, W, ['Visual', 'Audio'], CONTEXT_COLORS, ylim=(0, 5), yticks=np.arange(0, 6, 1),
                         ylabel="d′ (sensitivity)", dot_size=8, p_y=4.75)
plt.tight_layout()
plt.savefig(fig_dir + 'mouse_dprime.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
report("d'", W, ['Visual', 'Audio'], p)
C = MS_SESS.pivot(index='sid', columns='ctx', values='criterion').abs()
print(f"   |criterion| (side bias): visual {C.Visual.mean():.2f}, audio {C.Audio.mean():.2f}, "
      f"paired t p = {ttest_rel(C.Visual, C.Audio).pvalue:.3g}")
""")

# ----------------------------------------------------------------- h
md(r"""
## h · Mouse: reliance on the previous choice

`mouse_repeat_weight.svg` — weight of the previous choice in a logistic regression that predicts the current choice from the
cue, the previous choice and previous choice × previous outcome (all ±1; trials whose previous trial was in the same
context). 0 = the previous trial has no influence.

**What it means.** In both contexts mice partly repeat their last choice (weight > 0, printed), to the same extent in visual
and audio (n.s.), and the cue weight is also matched (printed).
**Contribution.** The strategy — how much the choice is driven by the cue versus the animal's own history — is the same
in the two contexts, so context differences in neural choice coding are not explained by a switch to a history-based
strategy in one context.
""")
code(r"""
W = MS_HIST.pivot(index='sid', columns='ctx', values='w_prev_choice')
fig, ax = plt.subplots(1, 1, figsize=(1.5, 1.5), dpi=800)
W, p = plot_paired_on_ax(ax, W, ['Visual', 'Audio'], CONTEXT_COLORS, ylim=(-0.8, 2), yticks=[-0.5, 0, 0.5, 1, 1.5],
                         ylabel='Previous-choice weight', dot_size=8, p_y=1.85, ref=0)
plt.tight_layout()
plt.savefig(fig_dir + 'mouse_repeat_weight.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
report('previous-choice weight', W, ['Visual', 'Audio'], p)
for c in ('Visual', 'Audio'):
    print(f'   {c}: vs 0 one-sample t p = {ttest_1samp(W[c], 0).pvalue:.3g}')
S_ = MS_HIST.pivot(index='sid', columns='ctx', values='w_stim').dropna()
print(f'   cue weight: visual {S_.Visual.mean():.2f}, audio {S_.Audio.mean():.2f}, '
      f'paired t p = {ttest_rel(S_.Visual, S_.Audio).pvalue:.3g}')
""")

# ----------------------------------------------------------------- i
md(r"""
## i · Mouse: where in the maze the choice appears

`mouse_decision_point_curve.svg` (inset-style) and `mouse_decision_point.svg` — how well the mouse's sideways running predicts
the arm it will choose, at each position along the maze stem (AUC; 0.5 = not at all), and each session's *decision point*:
the first position from which this AUC stays ≥ 0.75 to the end of the stem. The cue starts at position 50. Lateral ball
velocity is used because view angle is locked in 15 of the 39 sessions.

**What it means.** The one behavioural difference between the contexts: with the same sensitivity, mice commit to their
choice later in the maze in the audio context (≈ 250 vs 190).
**Contribution.** Choice information emerges on a different schedule in the two contexts, a reason to compare neural choice
coding in matched epochs (as the decoding windows do) and a behavioural signature of the auditory cue being integrated
for longer.
""")
code(r"""
xb = (M.Y_BINS[:-1] + M.Y_BINS[1:]) / 2
A = pd.DataFrame(MS_AUC)
fig, ax = plt.subplots(1, 1, figsize=(1.8, 1.5), dpi=800)
for ctx in ['Visual', 'Audio']:
    a = np.vstack(A[A.ctx == ctx].auc.values)
    mu, se = np.nanmean(a, 0), np.nanstd(a, 0, ddof=1) / np.sqrt(np.isfinite(a).sum(0))
    ax.plot(xb, mu, color=CONTEXT_COLORS[ctx], lw=1, label=ctx)
    ax.fill_between(xb, mu - se, mu + se, color=CONTEXT_COLORS[ctx], alpha=.25, lw=0)
ax.axhline(.5, color='gray', ls=':', alpha=.5); ax.axhline(M.DP_AUC, color='gray', ls='--', lw=.6, alpha=.6)
ax.axvline(50, color='k', lw=.5, ls=':')
ax.set_xlabel('Maze position'); ax.set_ylabel('Choice AUC (running)')
ax.set_ylim(.45, 1.0); ax.set_yticks([.5, .75, 1]); ax.set_xticks([0, 250, 500])
ax.legend(fontsize=6, frameon=False, loc='lower right')
plt.tight_layout()
plt.savefig(fig_dir + 'mouse_decision_point_curve.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()

W = MS_DP.pivot(index='sid', columns='ctx', values='decision_point')
fig, ax = plt.subplots(1, 1, figsize=(1.5, 1.5), dpi=800)
W, p = plot_paired_on_ax(ax, W, ['Visual', 'Audio'], CONTEXT_COLORS, ylim=(0, 560), yticks=np.arange(0, 501, 100),
                         ylabel='Decision point (maze position)', dot_size=8, p_y=530)
plt.tight_layout()
plt.savefig(fig_dir + 'mouse_decision_point.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
report('decision point', W, ['Visual', 'Audio'], p)
""")

# ----------------------------------------------------------------- j
md(r"""
## j · Mouse: trials per minute

`mouse_trials_per_min.svg` — trials completed per minute in each context, per session (trials divided by the time they
occupied, trial start through the end of the inter-trial interval; the interval is fixed at 5 s).

**What it means.** Mice complete trials at the same pace in both contexts (printed); forward running speed in the stem is
within 3 % (printed).
**Contribution.** Engagement and locomotion are matched across contexts, so differences in neural choice coding between
contexts are not differences in how actively the mice run the task — relevant because PPC activity is strongly modulated by
running.
""")
code(r"""
TR = M.mouse_trial_rate(MS)
W = TR.pivot(index='sid', columns='ctx', values='trials_per_min')
fig, ax = plt.subplots(1, 1, figsize=(1.5, 1.5), dpi=800)
W, p = plot_paired_on_ax(ax, W, ['Visual', 'Audio'], CONTEXT_COLORS, ylim=(0, 6.5), yticks=np.arange(0, 7, 2),
                         ylabel='Trials per minute', dot_size=8, p_y=6.1)
plt.tight_layout()
plt.savefig(fig_dir + 'mouse_trials_per_min.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
report('trials per minute', W, ['Visual', 'Audio'], p)
V = MS_RUN.groupby(['sid', 'ctx']).stem_speed.median().unstack()
print(f'   stem running speed: visual {V.Visual.mean():.1f}, audio {V.Audio.mean():.1f} '
      f'({100 * (V.Audio.mean() / V.Visual.mean() - 1):+.1f} %), paired t p = {ttest_rel(V.Visual, V.Audio).pvalue:.3g}')
D_ = MS_RUN.groupby(['sid', 'ctx']).duration_s.median().unstack()
print(f'   run duration (start -> arm): visual {D_.Visual.mean():.2f} s, audio {D_.Audio.mean():.2f} s, '
      f'paired t p = {ttest_rel(D_.Visual, D_.Audio).pvalue:.3g}')
""")

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}}
nbf.write(nb, OUT)
print('wrote', OUT)
