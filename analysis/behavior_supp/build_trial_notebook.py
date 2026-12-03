"""
Build analysis/notebooks/scratch_TI_TD_trial_behaviour.ipynb — do TI / TD choice-neuron readouts relate to behaviour
on single trials? Engine: analysis/behavior_supp/ti_td_trial.py; all plotting is in the notebook.

    python analysis/behavior_supp/build_trial_notebook.py
"""

import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, '..', 'notebooks', 'scratch_TI_TD_trial_behaviour.ipynb'))

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Do TI and TD choice neurons relate to behaviour on single trials? (SCRATCH)

**Question.** Across sessions, the share of task-invariant (TI) choice neurons does not track any behavioural measure
(`scratch_FigS_behavior.ipynb`), but that test has 39 mouse / 15 usable macaque sessions and would need ~105 to see
r = 0.27. Single trials give hundreds of observations per session. So: **when the TI neurons' choice signal is strong or
weak on a given trial, does the animal behave differently — and is that more true of TI neurons than of TD neurons or of
random choice neurons with the same tuning strength?**

**How (plain language).**
1. In each session, take a small group of TI neurons, an equally large group of TD neurons, and three controls of the
   same size: random choice neurons, and random choice neurons picked to have the *same tuning strength* as the TI
   (or TD) group ("matched to TI", "matched to TD"). Tuning strength = how differently a neuron fires for left vs right
   choices, averaged over the two tasks.
2. Train a simple left / right readout from each group *within one task / context* (the paper's coding-direction
   decoder), always tested on trials it was not trained on.
3. On every trial read out **s = how strongly the group points toward the side the animal actually chose** (in standard
   deviations; s > 0 = toward the chosen side, s < 0 = toward the other side).
4. Ask whether s goes with the animal's behaviour on that trial.

**Labels never see the trials they are tested on (as in Fig. 4).** TI / TD labels come from one half of the trials and
everything else is computed on the other half; 10 splits × both directions × 5 neuron draws = 100 readouts per group,
averaged. This matters most for errors: the snCCGP index decodes the *choice* on all trials, errors included, so labels
computed on all trials (`item1_neurons_*.csv`) have already "seen" the error trials and favour neurons that follow the
choice on them. Those all-trial labels are shown once, at the end, as a comparison.

**Mouse.** The readout is trained on *correct* trials only (where choice = cue), then applied to error trials, which it
never saw. On an error the cue says one side and the mouse went the other, so the readout must "pick a side":
* points to where the mouse **went** → the group carries the **choice**;
* points to the **cued** side → the group carries the **cue**.
We also ask whether s predicts *whether* the trial is an error, and whether it goes with how hard / how early the
mouse commits sideways on the ball (lateral velocity, `movement_windows.npz` feature 3). Visual and audio are separate.

**Macaque.** All recorded trials are correct, so we ask whether s at movement onset goes with how soon the eye starts
(latency) and how accurately the movement is aimed (|direction error|), within each target direction × step type.

Neural windows: mouse = the paper's decode window (fig3f; most of the trial, cue and turn included); FEF = −50..+50 ms
around movement onset. Engine: `analysis/behavior_supp/ti_td_trial.py`.
""")

code(r"""
import os, sys, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy import stats
warnings.filterwarnings('ignore')

GLM_DIR = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
sys.path.insert(0, os.path.join(GLM_DIR, 'analysis', 'behavior_supp'))
import ti_td_trial as T

fig_dir = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/figures/scratch/TI_TD_trial_behaviour/'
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

SETS = list(T.SETS)                                                        # TI, matchTI, random, matchTD, TD
SET_LAB = {'TI': 'TI', 'matchTI': 'match\nTI', 'random': 'rand', 'matchTD': 'match\nTD', 'TD': 'TD'}
SET_COL = {'TI': '#1E86B5', 'matchTI': '#9CC4E0', 'random': '#D9B44A', 'matchTD': '#8A8A8A', 'TD': '#111111'}
CTX_COL = {'Visual': '#EC008C', 'Audio': '#006838', 'Saccade': '#EC008C', 'Pursuit': '#006838'}


def pstr(p):
    return 'n.s.' if not p < .05 else ('*' if p >= .01 else ('**' if p >= .001 else '***'))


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


def compare(D, metric, ctx, null=None):
    # Paired Wilcoxon tests across sessions for one metric x context; returns the wide table and a tidy test table.
    W = D[D.ctx == ctx].pivot(index='sid', columns='set', values=metric)[SETS].dropna()
    an = D[D.ctx == ctx].drop_duplicates('sid').set_index('sid').animal.reindex(W.index)
    rows = []
    for a, b in (('TI', 'matchTI'), ('TD', 'matchTD'), ('TI', 'TD'), ('TI', 'random'), ('TD', 'random')):
        d = W[a] - W[b]
        per_an = d.groupby(an).mean()
        rows.append(dict(metric=metric, ctx=ctx, comparison=f'{a} - {b}', mean_diff=d.mean(),
                         p=stats.wilcoxon(W[a], W[b]).pvalue, n_sessions=len(W),
                         animals_same_sign=f'{int((np.sign(per_an) == np.sign(d.mean())).sum())}/{len(per_an)}'))
    if null is not None:
        for s in ('TI', 'random', 'TD'):
            rows.append(dict(metric=metric, ctx=ctx, comparison=f'{s} vs {null}', mean_diff=W[s].mean() - null,
                             p=stats.wilcoxon(W[s] - null).pvalue, n_sessions=len(W), animals_same_sign=''))
    return W, pd.DataFrame(rows)


def set_panel(ax, D, metric, ctx, null, ylab, title=None):
    W, tst = compare(D, metric, ctx, null)
    paired_circles(ax, W, SETS, SET_COL, labels=[SET_LAB[s] for s in SETS])
    if null is not None:
        ax.axhline(null, color='k', lw=.5, ls='--')
    ax.set_ylabel(ylab)
    ax.set_title(title or ctx, fontsize=7, color=CTX_COL.get(ctx, 'k'))
    lo, hi = np.nanmin(W.values), np.nanmax(W.values)
    span = hi - lo
    p = dict(zip(tst.comparison, tst.p))
    bracket(ax, 0, 1, hi + .04 * span, pstr(p['TI - matchTI']))
    bracket(ax, 3, 4, hi + .04 * span, pstr(p['TD - matchTD']))
    bracket(ax, 0, 4, hi + .17 * span, pstr(p['TI - TD']))
    ax.set_ylim(lo - .05 * span, hi + .32 * span)
    return tst
""")

code(r"""
# ---- readouts + per-session metrics (cached; first run ~10 min, then seconds) ----
MS = T.run_species('mouse', 'crossfit', verbose=False)
FE = T.run_species('fef', 'crossfit', verbose=False)
MS_ALL = T.run_species('mouse', 'all', verbose=False)
FE_ALL = T.run_species('fef', 'all', verbose=False)
FE['monkey'] = FE.animal

print(f"mouse: {MS.sid.nunique()} of {len(T.sessions('mouse'))} sessions, {MS.animal.nunique()} mice "
      f"(sessions dropped: fewer than {T.MIN_N} TI or TD neurons in a label half)")
print(f"   neurons per group: median {MS.groupby('sid').n.first().median():.0f} "
      f"(range {MS.groupby('sid').n.first().min():.0f}-{MS.groupby('sid').n.first().max():.0f}); "
      f"error trials per context per readout: median {MS[MS.set == 'TI'].n_err.median():.0f}")
print(f"FEF  : {FE.sid.nunique()} of {len(T.sessions('fef'))} sessions; by monkey "
      f"{FE.drop_duplicates('sid').monkey.value_counts().to_dict()}; neurons per group: median "
      f"{FE.groupby('sid').n.first().median():.0f}")

# tuning strength actually achieved by each group (label half); matching is imperfect when the class holds the strongest neurons
print('\nmean tuning strength (|choice d\'|) of the drawn neurons:')
print(pd.concat({'mouse': MS.groupby('set').strength.mean(), 'FEF': FE.groupby('set').strength.mean()}, axis=1)
        .reindex(SETS).round(2).T)
print('\nheld-out choice accuracy of each readout (correct trials):')
print(pd.concat({'mouse': MS.groupby(['ctx', 'set']).acc.mean().unstack(), 'FEF': FE.groupby(['ctx', 'set']).acc.mean().unstack()})
        [SETS].round(3))
""")

md(r"""
**Reading the controls.** The TI neurons are, on average, the most strongly tuned choice neurons, and the "matched to
TI" group can only partly catch up (there are not enough equally strong neurons outside the class). So every TI result
is compared with **both** matched and random groups, and a TI effect is only called "TI-specific" if it beats the
matched group. TD neurons are weakly tuned and their matched group matches them well.
""")

md(r"""
## Mouse 1 · Example session — on error trials, which side does each group point to?

**What it shows.** One session. Each dot is one trial's readout s (averaged over the readouts in which that trial was
held out — for display only; all statistics use single readouts). Filled = correct trials, open = error trials; left
pair = visual context, right pair = audio context. Above the dashed line = the group pointed to the side the mouse
chose; below = to the other side, which on an error trial is the **cued** side.

**How to read it.** On correct trials every group should sit above zero (it was trained to). The interesting dots are
the open ones: if a group follows the mouse's choice, its error dots stay above zero; if it follows the cue, they drop
below zero.
""")

code(r"""
EX_MS = 'KO-5-1L_2026-03-24'                  # many errors in both contexts; error-trial values closest to the session mean
e = T.load_session('mouse', EX_MS)
R = T.cached_readouts('mouse', EX_MS)
Bh = T.mouse_behaviour(e)
S = T.trial_mean_readout(R)
rng = np.random.default_rng(0)

fig, axs = plt.subplots(1, 3, figsize=(4.6, 1.6), sharey=True, gridspec_kw=dict(wspace=.25))
for ax, name in zip(axs, ['TI', 'random', 'TD']):
    for k, ctx in enumerate(['Visual', 'Audio']):
        for j, (ok, face) in enumerate(((True, CTX_COL[ctx]), (False, 'white'))):
            m = ((Bh.ctx == ctx) & (Bh.correct == ok)).values
            x = 2 * k + j + rng.uniform(-.18, .18, m.sum())
            ax.plot(x, S[name][m], 'o', ms=1.6, mfc=face, mec=CTX_COL[ctx], mew=.3, alpha=.8)
            ax.plot([2 * k + j - .25, 2 * k + j + .25], [np.median(S[name][m])] * 2, color='k', lw=1)
    ax.axhline(0, color='k', lw=.5, ls='--')
    ax.set_xticks([0, 1, 2, 3]); ax.set_xticklabels(['cor', 'err', 'cor', 'err'], fontsize=6)
    ax.set_title(name, fontsize=7, color=SET_COL[name])
    ax.text(.5, -.25, 'Visual', transform=ax.get_xaxis_transform(), ha='center', fontsize=6, color=CTX_COL['Visual'])
    ax.text(2.5, -.25, 'Audio', transform=ax.get_xaxis_transform(), ha='center', fontsize=6, color=CTX_COL['Audio'])
axs[0].set_ylabel('Readout toward chosen side (SD)')
fig.suptitle(f'Example session {EX_MS} (n = {int(np.mean(R["n"]))} neurons per group)', fontsize=6, y=1.04)
plt.savefig(fig_dir + 'mouse_example_error_trials.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()

for name in ['TI', 'random', 'TD']:
    for ctx in ['Visual', 'Audio']:
        m = ((Bh.ctx == ctx) & ~Bh.correct).values
        print(f'{name:6s} {ctx:6s}: error trials where the group points to the chosen side: {(S[name][m] > 0).mean():.2f} (n = {m.sum()})')
""")

md(r"""
## Mouse 2 · Across sessions — errors: choice or cue? And does a weak readout flag an error?

**What it shows.** Top row: on error trials, the fraction on which each group's readout points to the side the mouse
chose (0.5 dashed = no preference; above = follows the choice; below = follows the cue). Bottom row: how well the
readout's strength separates correct from error trials (AUC; 0.5 = not at all; above = the readout is weaker toward the
chosen side on errors). One open circle per session, lines join a session's groups; black = mean ± SEM. Brackets:
paired Wilcoxon, TI vs matched-to-TI, TD vs matched-to-TD, and TI vs TD (top).

**How to read it.** The two rows answer different questions. The top row asks *what* the neurons carry on an error (the
decision the mouse made, or the cue it was given). The bottom row asks whether the neurons' *confidence* predicts the
outcome. A group that simply follows the choice will score high on top and close to 0.5 on the bottom, because on an
error it is as confident about the wrong choice as about a right one.
""")

code(r"""
fig, axs = plt.subplots(2, 2, figsize=(3.8, 3.6), gridspec_kw=dict(wspace=.45, hspace=.75))
TESTS = []
for j, ctx in enumerate(['Visual', 'Audio']):
    TESTS.append(set_panel(axs[0, j], MS, 'err_follow_choice', ctx, .5, 'Error trials: readout\npoints to chosen side'))
    TESTS.append(set_panel(axs[1, j], MS, 'auc_correct_vs_error', ctx, .5, 'Correct vs error\n(AUC of readout)'))
plt.savefig(fig_dir + 'mouse_error_trials_sessions.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
TST_MS_ERR = pd.concat(TESTS, ignore_index=True)
print(TST_MS_ERR.assign(mean_diff=TST_MS_ERR.mean_diff.round(3), p=TST_MS_ERR.p.map(lambda p: f'{p:.2g}')).to_string(index=False))
""")

md(r"""
**Is the TI–TD difference on errors just a difference in how well the groups decode?** A group that decodes the choice
poorly on correct trials will also look "random" on errors. The left panel plots, per session and context, the error-trial
"follows choice" fraction against held-out accuracy on correct trials, for all five groups; the right panel asks the same
question within accuracy: TI minus matched-to-TI, as a function of their accuracy difference. If the TI advantage
were only accuracy, the right-hand points would lie on a line through the origin.
""")

code(r"""
fig, axs = plt.subplots(1, 2, figsize=(3.8, 1.7), gridspec_kw=dict(wspace=.55))
for s in SETS:
    d = MS[MS.set == s]
    axs[0].plot(d.acc, d.err_follow_choice, 'o', ms=1.8, mfc='white' if s.startswith('match') else SET_COL[s],
                mec=SET_COL[s], mew=.4, alpha=.8, label=SET_LAB[s].replace('\n', ' '))
axs[0].axhline(.5, color='k', lw=.5, ls='--')
axs[0].set_xlabel('Accuracy on correct trials'); axs[0].set_ylabel('Errors: points to chosen side')
axs[0].legend(fontsize=5, frameon=False, handletextpad=.1, loc='upper left')

W = MS.pivot_table(index=['sid', 'ctx'], columns='set', values=['acc', 'err_follow_choice'])
for ctx in ['Visual', 'Audio']:
    w = W.xs(ctx, level='ctx')
    dx = w['acc']['TI'] - w['acc']['matchTI']; dy = w['err_follow_choice']['TI'] - w['err_follow_choice']['matchTI']
    axs[1].plot(dx, dy, 'o', ms=2, mfc='white', mec=CTX_COL[ctx], mew=.5, label=ctx)
    ok = dx.notna() & dy.notna()
    b = stats.linregress(dx[ok], dy[ok])
    print(f'{ctx}: TI - matchTI follows-choice difference at zero accuracy difference = {b.intercept:+.3f} '
          f'(slope {b.slope:.2f}, intercept SE {b.intercept_stderr:.3f}, n = {ok.sum()})')
axs[1].axhline(0, color='k', lw=.5, ls='--'); axs[1].axvline(0, color='k', lw=.5, ls='--')
axs[1].set_xlabel('Accuracy, TI - matched'); axs[1].set_ylabel('Follows choice, TI - matched')
axs[1].legend(fontsize=5, frameon=False, handletextpad=.1)
plt.savefig(fig_dir + 'mouse_error_vs_accuracy.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

md(r"""
## Mouse 3 · Example session — readout strength vs sideways running

**What it shows.** Left: one example trial-by-trial picture. Each dot is a correct trial; x = how strongly the TI group
(top) or TD group (bottom) points toward the chosen arm, y = how fast the mouse runs sideways toward that arm in the late
stem (maze positions 250–500; ball lateral velocity, the kinematic that carries the choice in every session). Colour =
context. Rank correlations are computed within each choice side, so a side bias in running cannot create them.

**How to read it.** A positive slope means "on trials where these neurons point harder toward the chosen arm, the mouse
also turns harder toward it" — the neurons' signal goes with the movement on that very trial.
""")

code(r"""
fig, axs = plt.subplots(1, 2, figsize=(3.6, 1.6), sharey=True, gridspec_kw=dict(wspace=.2))
for ax, name in zip(axs, ['TI', 'TD']):
    for ctx in ['Visual', 'Audio']:
        m = ((Bh.ctx == ctx) & Bh.correct).values
        r = T.cell_spearman(S[name][m], Bh.commit_strength.values[m], Bh.choice.values[m])
        ax.plot(S[name][m], Bh.commit_strength.values[m], 'o', ms=1.6, mfc='white', mec=CTX_COL[ctx], mew=.4,
                label=f'{ctx}: r = {r:+.2f}')
    ax.set_xlabel(f'{name} readout toward chosen side (SD)')
    ax.legend(fontsize=5, frameon=False, handletextpad=.1)
    ax.set_title(name, fontsize=7, color=SET_COL[name])
axs[0].set_ylabel('Lateral running toward\nchosen arm (a.u.)')
plt.savefig(fig_dir + 'mouse_example_commitment.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

md(r"""
## Mouse 4 · Across sessions — does readout strength go with how hard / how early the mouse commits?

**What it shows.** Per session, the within-choice rank correlation between readout strength and (top) lateral running
toward the chosen arm in the late stem, (bottom) the commitment position — the first maze position from which the mouse
runs sideways toward the chosen arm all the way to the end of the stem (negative r = stronger readout, earlier
commitment). Correct trials only.

**How to read it.** 0 = no trial-by-trial link. A link that is larger for TI than for matched neurons would say that TI
neurons are more tightly tied to the turning movement itself.
""")

code(r"""
fig, axs = plt.subplots(2, 2, figsize=(3.8, 3.6), gridspec_kw=dict(wspace=.45, hspace=.75))
TESTS = []
for j, ctx in enumerate(['Visual', 'Audio']):
    TESTS.append(set_panel(axs[0, j], MS, 'r_commit_strength', ctx, 0, 'r (readout, lateral\nrunning toward choice)'))
    TESTS.append(set_panel(axs[1, j], MS, 'r_commit_pos', ctx, 0, 'r (readout,\ncommitment position)'))
plt.savefig(fig_dir + 'mouse_commitment_sessions.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
TST_MS_KIN = pd.concat(TESTS, ignore_index=True)
print(TST_MS_KIN.assign(mean_diff=TST_MS_KIN.mean_diff.round(3), p=TST_MS_KIN.p.map(lambda p: f'{p:.2g}')).to_string(index=False))
""")

md(r"""
## Macaque 1 · Example session — readout strength vs latency

**What it shows.** One Monkey S session. Each dot is a trial; x = how strongly the TI (left) or TD (right) group points
toward the hemifield the eye moved to, measured −50..+50 ms around movement onset; y = latency (saccade: go cue → onset;
pursuit: target motion → onset), z-scored within each target direction × step type so direction differences are removed.

**How to read it.** A positive slope = trials with a stronger directional signal at movement onset are trials on which
the eye left later. That is expected for any choice signal measured at onset if activity keeps building while the
monkey waits, so the question is whether TI and TD differ from their matched controls.
""")

code(r"""
EX_MK = '0144a'
ek = T.load_session('fef', EX_MK)
Rk = T.cached_readouts('fef', EX_MK)
Bk = T.fef_behaviour(ek)
Sk = T.trial_mean_readout(Rk)
cell = Bk.dir8.astype(str) + '_' + Bk.jump.astype(str) + '_' + Bk.ctx
zlat = Bk.groupby(cell).latency.transform(lambda s: (s - s.mean()) / s.std())

fig, axs = plt.subplots(1, 2, figsize=(3.6, 1.6), sharey=True, gridspec_kw=dict(wspace=.2))
for ax, name in zip(axs, ['TI', 'TD']):
    for ctx in ['Saccade', 'Pursuit']:
        m = (Bk.ctx == ctx).values
        r = T.cell_spearman(Sk[name][m], Bk.latency.values[m], cell.values[m])
        ax.plot(Sk[name][m], zlat[m], 'o', ms=1.2, mfc='white', mec=CTX_COL[ctx], mew=.3, alpha=.7,
                label=f'{ctx}: r = {r:+.2f}')
    ax.set_xlabel(f'{name} readout toward\nmovement side (SD)')
    ax.legend(fontsize=5, frameon=False, handletextpad=.1)
    ax.set_title(name, fontsize=7, color=SET_COL[name])
axs[0].set_ylabel('Latency (z within direction)')
fig.suptitle(f'Example session {EX_MK} (n = {int(np.mean(Rk["n"]))} neurons per group)', fontsize=6, y=1.04)
plt.savefig(fig_dir + 'fef_example_latency.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

md(r"""
## Macaque 2 · Across sessions — latency and direction error

**What it shows.** Per session (Monkey S; Monkey Y has too few TI / TD direction neurons — at most one session with
five of each), the within-direction rank correlation between readout strength and latency (top) or |direction error|
(bottom; saccade = primary saccade vs target, pursuit = first 100 ms of eye velocity vs target motion).

**How to read it.** Same layout as the mouse panels. A negative |direction error| correlation would mean a stronger
directional signal goes with a better-aimed movement.
""")

code(r"""
FS = FE[FE.monkey == 'S']
fig, axs = plt.subplots(2, 2, figsize=(3.8, 3.6), gridspec_kw=dict(wspace=.45, hspace=.75))
TESTS = []
for j, ctx in enumerate(['Saccade', 'Pursuit']):
    TESTS.append(set_panel(axs[0, j], FS, 'r_latency', ctx, 0, 'r (readout, latency)'))
    TESTS.append(set_panel(axs[1, j], FS, 'r_dir_err', ctx, 0, 'r (readout,\n|direction error|)'))
plt.savefig(fig_dir + 'fef_latency_direrr_sessions.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
TST_FE = pd.concat(TESTS, ignore_index=True)
print(TST_FE.assign(mean_diff=TST_FE.mean_diff.round(3), p=TST_FE.p.map(lambda p: f'{p:.2g}')).to_string(index=False))
print('\nMonkey Y sessions with a result:', FE[FE.monkey == 'Y'].sid.unique().tolist())
""")

md(r"""
## Check · What changes with all-trial labels (`item1_neurons_*.csv`)?

**What it shows.** The main error-trial measure (mouse) and the latency link (FEF), with the TI / TD labels computed on
all trials instead of on the other half. Paired circles: cross-fit (as above) vs all-trial labels, per group.

**How to read it.** The all-trial labels were chosen using the error trials themselves (snCCGP decodes the choice on
every trial). Any rise for TI from left to right is selection, not biology — which is why the cross-fit version is the
one to read.
""")

code(r"""
fig, axs = plt.subplots(1, 3, figsize=(5.4, 1.7), gridspec_kw=dict(wspace=.5))
for ax, (D1, D2, metric, ctx, ylab) in zip(axs, (
        (MS, MS_ALL, 'err_follow_choice', 'Visual', 'Errors: points to chosen side'),
        (MS, MS_ALL, 'err_follow_choice', 'Audio', 'Errors: points to chosen side'),
        (FE[FE.monkey == 'S'], FE_ALL[FE_ALL.animal == 'S'], 'r_latency', 'Saccade', 'r (readout, latency)'))):
    for k, s in enumerate(['TI', 'random', 'TD']):
        a = D1[(D1.ctx == ctx) & (D1.set == s)].set_index('sid')[metric]
        b = D2[(D2.ctx == ctx) & (D2.set == s)].set_index('sid')[metric]
        W = pd.concat({'cross-fit': a, 'all-trial': b}, axis=1).dropna()
        paired_circles(ax, W, ['cross-fit', 'all-trial'], {'cross-fit': SET_COL[s], 'all-trial': SET_COL[s]}, x0=2.6 * k,
                       labels=['cf', 'all'])
        ax.text(2.6 * k + .5, -.28, s, transform=ax.get_xaxis_transform(), ha='center', fontsize=6, color=SET_COL[s])
        print(f'{metric} {ctx:7s} {s:6s}: cross-fit {W["cross-fit"].mean():.3f}, all-trial {W["all-trial"].mean():.3f}, '
              f'p = {stats.wilcoxon(W["cross-fit"], W["all-trial"]).pvalue:.2g}, n = {len(W)}')
    ax.axhline(.5 if metric == 'err_follow_choice' else 0, color='k', lw=.5, ls='--')
    ax.set_ylabel(ylab); ax.set_title(ctx, fontsize=7, color=CTX_COL[ctx])
plt.savefig(fig_dir + 'label_mode_check.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

md(r"""
## Check · Is "TI follows the choice on errors" built into the definition of TI?

**Why ask.** snCCGP decodes the *choice* on every trial of the label half, errors included. A neuron that follows the cue
loses accuracy on the label half's error trials, so even cross-fit labels could favour choice-followers by construction.

**How.** Recompute snCCGP and tuning strength from the **correct trials only** of each label half (where choice = cue, so
the index cannot tell a choice-follower from a cue-follower), cut at the pooled top / bottom quartile per split × half as in
the paper, and rerun the error-trial test. These labels agree with the paper's half labels for most neurons (snCCGP r ≈ 0.8).

**How to read it.** If TI groups still point to the chosen side on errors more than matched groups, the result is a
property of the neurons, not of the index.
""")

code(r"""
MS_COR = T.run_species('mouse', 'crossfit_correct', verbose=False)
fig, axs = plt.subplots(1, 2, figsize=(3.8, 1.8), gridspec_kw=dict(wspace=.45))
TESTS = []
for ax, ctx in zip(axs, ['Visual', 'Audio']):
    TESTS.append(set_panel(ax, MS_COR, 'err_follow_choice', ctx, .5, 'Error trials: readout\npoints to chosen side',
                           title=f'{ctx} (correct-trial labels)'))
plt.savefig(fig_dir + 'mouse_error_trials_correct_labels.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
TST_COR = pd.concat(TESTS, ignore_index=True)
print(TST_COR.assign(mean_diff=TST_COR.mean_diff.round(3), p=TST_COR.p.map(lambda p: f'{p:.2g}')).to_string(index=False))
print('\nmean tuning strength of drawn neurons:', MS_COR.groupby('set').strength.mean().reindex(SETS).round(2).to_dict())
W = MS_COR.pivot_table(index=['sid', 'ctx'], columns='set', values=['acc', 'err_follow_choice'])
for ctx in ['Visual', 'Audio']:
    w = W.xs(ctx, level='ctx')
    dx = w['acc']['TI'] - w['acc']['matchTI']; dy = w['err_follow_choice']['TI'] - w['err_follow_choice']['matchTI']
    ok = dx.notna() & dy.notna(); b = stats.linregress(dx[ok], dy[ok])
    print(f'{ctx}: TI - matchTI at equal accuracy = {b.intercept:+.3f} (SE {b.intercept_stderr:.3f})')
""")

md(r"""
## Check · Does the error-trial result hold in sessions where the mouse knows both contexts?

19 of the 39 sessions have one context near chance (< 58 % correct); there, "errors" are largely guesses. Same test, only
contexts the mouse performed at ≥ 58 % correct.
""")

code(r"""
sys.path.insert(0, os.path.join(GLM_DIR, 'analysis', 'behavior_supp'))
import metrics as BM
BEH, _ = BM.load_mouse()
pc = BEH.groupby(['sid', 'ctx']).outcome.mean().mul(100).rename('pct_correct').reset_index()
MSg = MS.merge(pc, on=['sid', 'ctx'])
rows = []
for ctx in ['Visual', 'Audio']:
    for lab, D in (('all contexts', MSg), ('>= 58 % correct', MSg[MSg.pct_correct >= 58]), ('< 58 % correct', MSg[MSg.pct_correct < 58])):
        W, tst = compare(D, 'err_follow_choice', ctx, .5)
        t = tst.set_index('comparison')
        rows.append(dict(ctx=ctx, sessions=lab, n=len(W), TI=W.TI.mean(), matchTI=W.matchTI.mean(), random=W.random.mean(),
                         matchTD=W.matchTD.mean(), TD=W.TD.mean(), p_TI_vs_matchTI=t.loc['TI - matchTI', 'p'],
                         p_TD_vs_matchTD=t.loc['TD - matchTD', 'p'], p_TD_vs_half=t.loc['TD vs 0.5', 'p']))
print(pd.DataFrame(rows).round(3).to_string(index=False))
""")

md(r"""
## Mouse 5 · Before the turn — does TI still follow the choice on errors?

**Why ask.** The readout above used the paper's decode window (fig3f), which runs through the turn into the arm and into
the first second of the ITI. On an error the mouse turns into the wrong arm, so a readout that "follows the choice" there
could simply be reporting the turn itself. Here the **same test** (same cross-fit labels from the fig3f index, same five
groups and draws, readout trained on correct trials within each context) is run on neural activity from windows that
**end before the turn**, plus one window on the turn itself for comparison. The turn = sideways movement into an arm,
which starts when the mouse reaches maze position ~500 (the stem ends at ~510), about 1 s before ITI start.

| window | what it covers | before the turn? |
|---|---|---|
| **pre-cue** | trial start to cue onset (~0.7 s) — before the mouse is told anything | yes |
| **early stem** | 1–4 s after trial start, only moments with maze position < 300 | yes, every trial |
| **stimulus epoch** | 1–4 s after trial start, all frames (the paper's stimulus epoch) | mostly: fast mice pass position 450 inside it on a median 6 % of trials per session (up to 90 %) |
| **late stem** | every moment with maze position 300–480, up to ITI start — the last stretch before the turn | yes (9 % of trials have no frame there and are left out) |
| **turn** | maze position ≥ 480 up to ITI start: the turn itself | no — comparison |

**A second catch: the mice steer early.** Sideways running on the ball already points to the arm a mouse will choose long
before the turn (on 70–86 % of error trials, depending on the window — even before the cue on 70 %). So "before the turn"
does not mean "before any movement". As a control, error trials are split by whether, in the same window, the mouse was
already running sideways toward the arm it later chose ("not yet steering" = it was not).

**How to read it.** Same measures as Mouse 2. If TI neurons point to the chosen arm on errors more than matched neurons
in the pre-turn windows, the TI result is not a turn signal. If the TI advantage appears only in the turn window, it is
(at least) carried by the turn period.
""")

code(r"""
# ---- same readouts in other windows (labels, groups, draws unchanged; first run ~1 min per window, then seconds) ----
WINS = ['pre', 'stem', 'stim', 'late', 'turn']                            # time order; 'turn' is the comparison
WIN_LAB = {'pre': 'pre-cue', 'stem': 'early stem', 'stim': 'stimulus epoch', 'late': 'late stem', 'turn': 'turn',
           'fig3f': 'decode window'}
MSW = {w: T.run_species('mouse', 'crossfit', verbose=False, window=w) for w in WINS} | {'fig3f': MS}
MSW_COR = {w: T.run_species('mouse', 'crossfit_correct', verbose=False, window=w) for w in WINS} | {'fig3f': MS_COR}
ORDER = WINS + ['fig3f']

print('mean over sessions (cross-fit labels): held-out accuracy on correct trials | errors: readout points to chosen side')
for m in ['acc', 'err_follow_choice']:
    print(f'\n{m}')
    print(pd.concat({WIN_LAB[w]: MSW[w].groupby(['ctx', 'set'])[m].mean().unstack()[SETS] for w in ORDER}).round(3))
print('\nerror trials on which the mouse was already running sideways toward the arm it chose (same frames):')
print(pd.DataFrame({WIN_LAB[w]: MSW[w][MSW[w].set == 'TI'].groupby('ctx').run_err_follow_choice.mean() for w in WINS}).round(2))
""")

md(r"""
**What it shows.** The TI advantage window by window. For each context, x = neural window in trial order (pre-cue →
early stem → stimulus epoch → late stem → turn → the paper's decode window). Top: on error trials, the fraction on which
the readout points to the chosen arm, mean ± SEM over sessions, for TI, matched-to-TI and TD (0.5 dashed = no
preference; below = toward the cued arm). Bottom: TI minus matched-to-TI per session (open circles) and mean ± SEM
(filled); stars = paired Wilcoxon against 0. The shaded windows end before the turn.
""")

code(r"""
fig, axs = plt.subplots(2, 2, figsize=(4.6, 3.4), sharex=True, gridspec_kw=dict(wspace=.45, hspace=.25, height_ratios=[1.2, 1]))
xs = np.arange(len(ORDER))
rows = []
for j, ctx in enumerate(['Visual', 'Audio']):
    ax = axs[0, j]
    for s in ['TI', 'matchTI', 'TD']:
        W = [MSW[w][(MSW[w].ctx == ctx) & (MSW[w].set == s)].err_follow_choice for w in ORDER]
        ax.errorbar(xs, [v.mean() for v in W], yerr=[v.sem() for v in W], fmt='o-', color=SET_COL[s], ms=3, lw=.8,
                    mfc=SET_COL[s] if s != 'matchTI' else 'white', capsize=0, label=SET_LAB[s].replace('\n', ' '))
    ax.axhline(.5, color='k', lw=.5, ls='--'); ax.axvspan(-.5, 3.5, color='0.93', zorder=0)
    ax.set_title(ctx, fontsize=7, color=CTX_COL[ctx]); ax.set_ylim(.2, 1)
    ax.set_ylabel('Errors: points\nto chosen side' if j == 0 else '')
    ax = axs[1, j]
    for k, w in enumerate(ORDER):
        P = MSW[w][MSW[w].ctx == ctx].pivot(index='sid', columns='set', values='err_follow_choice')[['TI', 'matchTI']].dropna()
        d = P.TI - P.matchTI
        ax.plot(np.full(len(d), k) + np.random.default_rng(k).uniform(-.12, .12, len(d)), d, 'o', ms=2, mfc='white',
                mec=SET_COL['TI'], mew=.4, zorder=2)
        ax.errorbar(k, d.mean(), yerr=d.sem(), fmt='o', color='k', ms=4, capsize=0, lw=1, zorder=3)
        p = stats.wilcoxon(d).pvalue
        ax.text(k, .62, pstr(p), ha='center', fontsize=6)
        rows.append(dict(ctx=ctx, window=WIN_LAB[w], TI=P.TI.mean(), matchTI=P.matchTI.mean(), TI_minus_matched=d.mean(), p=p, n=len(d)))
    ax.axhline(0, color='k', lw=.5, ls='--'); ax.axvspan(-.5, 3.5, color='0.93', zorder=0)
    ax.set_ylim(-.5, .7); ax.set_ylabel('TI - matched' if j == 0 else '')
    ax.set_xticks(xs); ax.set_xticklabels([WIN_LAB[w] for w in ORDER], rotation=45, ha='right')
axs[0, 1].legend(fontsize=5, frameon=False, loc='lower right', handletextpad=.2)
plt.savefig(fig_dir + 'mouse_error_trials_by_window.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
print(pd.DataFrame(rows).assign(p=lambda d: d.p.map(lambda p: f'{p:.2g}')).round(3).to_string(index=False))
""")

md(r"""
**What it shows.** The four pre-turn windows in full (rows, in trial order), as in Mouse 2. Left two columns: on error
trials, the fraction on which each group's readout points to the arm the mouse chose. Right two columns: how well the
readout separates correct from error trials (AUC). One open circle per session; black = mean ± SEM; brackets = paired
Wilcoxon (TI vs matched-to-TI, TD vs matched-to-TD, TI vs TD on top).
""")

code(r"""
PRE = ['late', 'stem', 'stim', 'pre']
fig, axs = plt.subplots(4, 4, figsize=(7.6, 7.2), gridspec_kw=dict(wspace=.65, hspace=.9))
TESTS = []
for i, w in enumerate(PRE):
    for j, ctx in enumerate(['Visual', 'Audio']):
        t = set_panel(axs[i, j], MSW[w], 'err_follow_choice', ctx, .5, 'Errors: points\nto chosen side' if j == 0 else '',
                      title=f'{ctx} · {WIN_LAB[w]}')
        TESTS.append(t.assign(window=w))
        t = set_panel(axs[i, j + 2], MSW[w], 'auc_correct_vs_error', ctx, .5, 'Correct vs error\n(AUC)' if j == 0 else '',
                      title=f'{ctx} · {WIN_LAB[w]}')
        TESTS.append(t.assign(window=w))
plt.savefig(fig_dir + 'mouse_error_trials_preturn_windows.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
TST_WIN = pd.concat(TESTS, ignore_index=True)
print(TST_WIN.assign(mean_diff=TST_WIN.mean_diff.round(3), p=TST_WIN.p.map(lambda p: f'{p:.2g}'))
      [['window', 'metric', 'ctx', 'comparison', 'mean_diff', 'p', 'n_sessions', 'animals_same_sign']].to_string(index=False))
""")

md(r"""
**Checks.** Top row: the late and early stem with labels recomputed from correct trials only (as in "built into the
definition"). Printout: (1) the TI − matched difference at equal decoding accuracy (regression intercept, as in Mouse 2)
per window; (2) the "not yet steering" control — the error-trial measure on only those errors on which the mouse was not
yet running sideways toward the arm it chose. That control is thin: such errors are rare (14–30 % of errors), so only
sessions with at least 5 of them in a context count.
""")

code(r"""
fig, axs = plt.subplots(1, 4, figsize=(7.4, 1.8), gridspec_kw=dict(wspace=.5))
TESTS = []
for k, w in enumerate(['late', 'stem']):
    for j, ctx in enumerate(['Visual', 'Audio']):
        t = set_panel(axs[2 * k + j], MSW_COR[w], 'err_follow_choice', ctx, .5,
                      'Errors: points\nto chosen side' if k + j == 0 else '', title=f'{ctx} · {WIN_LAB[w]}\ncorrect-trial labels')
        TESTS.append(t.assign(window=w))
plt.savefig(fig_dir + 'mouse_error_trials_preturn_correct_labels.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
TST_COR_W = pd.concat(TESTS, ignore_index=True)
print(TST_COR_W.assign(mean_diff=TST_COR_W.mean_diff.round(3), p=TST_COR_W.p.map(lambda p: f'{p:.2g}'))
      [['window', 'ctx', 'comparison', 'mean_diff', 'p', 'n_sessions', 'animals_same_sign']].to_string(index=False))

rows = []
for lab_mode, DD in (('cross-fit', MSW), ('correct-trial', MSW_COR)):
    for w in ORDER:
        for ctx in ['Visual', 'Audio']:
            W = DD[w][DD[w].ctx == ctx].pivot_table(index='sid', columns='set', values=['acc', 'err_follow_choice'])
            dx = W['acc']['TI'] - W['acc']['matchTI']; dy = W['err_follow_choice']['TI'] - W['err_follow_choice']['matchTI']
            ok = dx.notna() & dy.notna(); b = stats.linregress(dx[ok], dy[ok])
            rows.append(dict(labels=lab_mode, window=WIN_LAB[w], ctx=ctx, TI_minus_matched=dy.mean(),
                             at_equal_accuracy=b.intercept, SE=b.intercept_stderr))
print('\n(1) TI - matched on errors, raw and at equal accuracy')
print(pd.DataFrame(rows).round(3).to_string(index=False))

rows = []
for w in WINS:
    for ctx in ['Visual', 'Audio']:
        P = MSW[w][MSW[w].ctx == ctx].pivot(index='sid', columns='set', values='err_follow_choice_still')[SETS].dropna()
        r = dict(window=WIN_LAB[w], ctx=ctx, n_sessions=len(P)) | P.mean().round(3).to_dict()
        r['p_TI_vs_matchTI'] = stats.wilcoxon(P.TI, P.matchTI).pvalue if len(P) >= 6 else np.nan
        rows.append(r)
print('\n(2) errors on which the mouse was NOT yet steering toward the chosen arm: readout points to chosen side')
print(pd.DataFrame(rows).round(3).to_string(index=False))
""")

md(r"""
**Result (run 2026-10-15). No: before the turn, TI neurons do not follow the choice on errors any more than
tuning-matched neurons do.**

1. **The TI advantage is gone in every pre-turn window.** On errors, TI minus matched is +0.01 to +0.04 in the pre-cue,
   early-stem, stimulus-epoch and late-stem windows (n.s. in every window and both contexts; ≤ +0.05 at equal decoding
   accuracy). In the paper's decode window it is +0.18 (visual) / +0.12 (audio). It appears only in the **turn** window
   (+0.08 / +0.09, p = 6e-4 / 8e-6). The decode window, which also contains the first second after the turn, shows the
   biggest difference.
2. **Before the turn, every group reads out the cue in the visual context.** On visual errors, all five groups point to
   the *cued* arm (early stem: 29–35 % toward the chosen arm; stimulus epoch: 32–37 %). Their strength separates correct
   from error trials well (AUC ≈ 0.79), which is what a cue readout does. By the late stem they are at chance (43–49 %). In audio, all
   groups lean a little toward the chosen arm (56–66 %), with no group differences. Before the cue, all groups sit at
   53–59 %, which is a small carried-over bias and the same for every group.
3. **TD neurons still lean slightly toward the cue before the turn** (TD below matched by 0.02–0.05 in the stimulus
   epoch and late stem; −0.06 to −0.09 with correct-trial labels). This part of the original result does not need the turn,
   but it is small.
4. **The checks agree.** Correct-trial labels: TI − matched = −0.00 / +0.03 (late stem) and +0.01 / +0.01 (early
   stem). "Not yet steering" errors (only 9–23 sessions have enough of them): no TI advantage, and readouts point even
   more to the cued arm.
5. **Sensitivity.** Before the turn, every group decodes the choice less well (correct-trial accuracy 0.58–0.86, against
   0.95 in the decode window), so these windows are a weaker test. But TI and matched neurons decode *equally* well before
   the turn (difference ≤ 0.02), and TI pulls ahead only at the turn (0.95 vs 0.91). The extra choice information of the
   TI neurons is concentrated in the turn period.

**Story.** "TI neurons report what the mouse did, even against the cue" is a property of the **turn and the moments
after it**, not of an earlier decision signal. Before the turn, TI neurons behave like any equally tuned choice neuron,
and in the visual context they lean toward the cue like everyone else. This task cannot tell apart "the turn as a
movement" and "the decision expressed at the turn". The mice already steer sideways toward the chosen arm in the stem
(on 70–86 % of errors), yet the neurons do not follow that early steering. So the safe wording is: TI neurons carry the
**executed** choice at the turn better than matched neurons, not a pre-movement decision.
""")

md(r"""
## Summary (run 2026-10-15; cross-fit labels unless stated)

**Data.** Mouse: 37 of 39 sessions, 7 mice, median 31 neurons per group, ~14 error trials per context per readout.
Macaque: Monkey S, 15 sessions, median 11 neurons per group (Monkey Y: 3 sessions with ≥ 5 TI and TD neurons — not
plotted). Tests: paired Wilcoxon across sessions; "k/7" = mice whose session mean has the same sign.

**1. On error trials, TI neurons report what the mouse did; TD neurons lean toward what it was told.**
On errors, the TI readout points to the arm the mouse chose on 81 % (visual) / 87 % (audio) of trials, against 63 % / 74 %
for neurons matched to TI in tuning strength and 65 % / 75 % for random choice neurons (TI − matched +0.18, p = 1e-7, 7/7
mice; +0.12, p = 1e-6, 6/7). TD neurons are at 42 % / 57 %, below their matched neurons in both contexts (7/7 mice); in
the visual context they point to the **cued** side more often than the chosen one (p = 0.02). The difference survives
every check: equal decoding accuracy (TI still +0.20 / +0.14 above matched), labels computed from correct trials only
(TI − matched +0.20 / +0.12, TD − matched −0.17 / −0.09, all p < 1e-6), and contexts the mouse performs at ≥ 58 %.
All-trial labels inflate the TI value by only ~0.02.

**2. The strength of the readout predicts errors equally for every group.** Readouts are weaker toward the chosen side on
error trials (AUC ≈ 0.70 visual, 0.60 audio, all groups above 0.5) but TI, TD, matched and random do not differ
(TI vs TD p = 0.26 / 0.74). Put with (1): on an error TI neurons are not "unsure" — they confidently carry the wrong choice.

**3. Readout strength goes with sideways running only in audio, and only as much as tuning strength predicts.** In audio,
trials with a stronger readout have stronger lateral running toward the chosen arm (TI r = +0.17, TD +0.07; TI > TD
p = 0.035), but matched-to-TI neurons do the same (+0.16, TI vs matched p = 0.93). In visual there is no link for any
group (r ≈ 0). Commitment position shows no consistent link.

**4. Macaque: a stronger directional signal at movement onset goes with a later onset, a little more for TI in
pursuit only.** r = +0.07–0.09 (saccade) and +0.15–0.25 (pursuit) for every group; in pursuit TI exceeds matched (+0.075,
p = 2e-4) and TD (+0.10, p = 1e-4), in saccade nothing differs. Links with |direction error| are near zero (|r| ≤ 0.05)
for every group. FEF has no recorded error trials, so the test that worked in the mouse cannot be run there.

**Story.** The trial-level test finds what the session-level screen could not: TI choice neurons carry the mouse's
*decision* — they follow it even when it contradicts the cue — beyond what their tuning strength explains, while TD
neurons stay closer to the *cue*. This fits TI = abstract choice, TD = context-bound sensory evidence. TI neurons do not
carry extra information about whether the choice will be right, and their link to the running movement is that of any
equally well-tuned choice neuron.

**Caveats.** (a) The mouse decode window (fig3f) spans the cue *and* the turn. **Mouse 5 tested pre-turn windows: the
TI advantage on errors disappears before the turn and appears only from the turn on.** Result 1 therefore describes the
executed choice at the turn, not a pre-movement decision. TD's small lean toward the cue does survive before the turn. (b) Matched-to-TI
neurons are less tuned than TI (0.69 vs 1.00 |d′|) because TI holds the strongest neurons; the equal-accuracy regression
addresses this but does not remove it. (c) Session-level Wilcoxon, no mixed model; per-mouse signs are given instead.
""")

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                  'language_info': {'name': 'python'}}
nbf.write(nb, OUT)
print('wrote', OUT)
