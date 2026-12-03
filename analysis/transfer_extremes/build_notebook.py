"""Builds analysis/notebooks/FigS_transfer_extremes.ipynb.

    python analysis/transfer_extremes/build_notebook.py

Figure code lives in the notebook cells (Akhil's rule); analysis/transfer_extremes/*.py hold data, gate, index, decoders.
The heavy numbers come from `python -m analysis.transfer_extremes.run all` (cached in analysis/transfer_extremes/cache/).
Figures -> figures/paper/FigS_transfer_extremes/ (SVG). Rename to its S-number once the figure has one.
The result paragraphs live in RESULTS below (written from the executed numbers).
"""
import os
import nbformat as nbf

from analysis.transfer_extremes.report_text import RESULTS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
NB = os.path.join(ROOT, 'analysis', 'notebooks', 'FigS_transfer_extremes.ipynb')
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

# ═══ 0 · intro + setup ═══════════════════════════════════════════════════════════════════════════════════════════════
cells.append(md(r"""# Supplementary figure — the two ends of the transfer range

**The question.** In mouse PPC and macaque FEF the choice code carries over only partly from one task context to the
other, and single choice neurons sit on a continuum, from those that keep their preference (task-invariant, TI) to
those that do not (task-dependent, TD). This figure asks what the two ends of the range look like:

* **(a) mouse secondary motor cortex (M2)**, where the choice code should carry over fully, so its choice neurons
  should keep their preference.
* **(b) human medial frontal cortex (Minxha et al. 2020; categorisation vs memory task, yes / no answer)**, where the
  choice code carries over between tasks barely or not at all (it does carry over between button and eye answers), so
  its choice neurons should not keep their preference across tasks.

**How (the same steps for every dataset).**
1. **Pick choice neurons with one rule.** A cell counts if its weight on the choice decoder in either task beats a
   label-shuffle null. There is no encoding model.
2. **Score each choice neuron's snCCGP**, the paper's single-cell carry-over index, and plot where the histogram sits.
3. **Score the share that survives.** The raw snCCGP cannot exceed a cell's own within-task accuracy, so weakly tuned
   populations (human cells decode choice at ≈ 0.56) can never look strongly shifted. The comparable number is the
   share of a cell's within-task accuracy above chance that survives the switch:
   (snCCGP − 0.5) / (within-task accuracy − 0.5). It is 1 when every cell keeps its preference as well as it codes it,
   and 0 when none carries over.
4. **Decode the whole population** within vs across task with the paper's coding-direction decoder.
5. **Put every population on one plot**: the single-cell share against the population share.

**Data.**
* **M2:** IS-2-1L 2025-04-10 and JP-2-1L 2025-08-25 (two-photon; Akhil's selection, 2026-10-15). Three more recorded M2
  sessions are excluded, with their numbers shown in §6:
  * JP-2-1L 08-20: almost no choice code.
  * IS-3-1R 12-27: choice coded in the visual context only.
  * IS-3-1R 12-28: weak.
* **PPC:** the paper's 39 sessions, every ROI. The same two mice's PPC sessions (IS-2-1L 04-08 / 04-09, JP-2-1L
  08-19 / 08-26) are the direct comparison for M2.
* **FEF:** 26 sessions, every QC-passed unit. Choice = saccade hemifield; the two tasks are saccade vs pursuit.
* **Human:** 27 sessions, 13 participants; dACC and preSMA are kept separate. Reply-aligned window (−1, 0.5] s.

Code: `analysis/transfer_extremes/` (data loaders, gate, index, decoders, runner). This notebook only plots."""))

cells.append(code(r"""# ── setup: output folder, style, cached tables ──
import os, sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
%matplotlib inline
ROOT = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
if ROOT not in sys.path: sys.path.insert(0, ROOT)
fig_dir = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/figures/paper/FigS_transfer_extremes/'
os.makedirs(fig_dir, exist_ok=True)
rcParams['font.family']       = 'Arial'
rcParams['axes.spines.right'] = False
rcParams['axes.spines.top']   = False
rcParams['axes.labelsize']    = 7
rcParams['xtick.labelsize']   = 7
rcParams['ytick.labelsize']   = 7
rcParams['legend.fontsize']   = 6
rcParams['figure.dpi']        = 300
rcParams['svg.fonttype']      = 'none'
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)

from analysis.transfer_extremes import run, index, data_m2, data_human, decode
T, NULLS = run.build_index()              # per-cell gate + snCCGP on all trials; shuffle-null centres
HELD, SURV = run.build_heldout()          # gate on one half, score on the other; share that survives (+ 95 % CI)
POPA, POPH, POPHN = run.build_population()  # population within / across: animals per session; human pseudopopulation
CHECK = run.regression_checks(T)          # the paper's GLM-group snCCGP, reproduced cell for cell
SURV = SURV.set_index('set')

DS = {'M2': T[T.dataset == 'M2'], 'PPC': T[T.dataset == 'PPC'], 'FEF': T[T.dataset == 'FEF'],
      'dACC': T[(T.dataset == 'Human task') & (T.region == 'dACC')],
      'preSMA': T[(T.dataset == 'Human task') & (T.region == 'preSMA')],
      'dACC · effector': T[(T.dataset == 'Human effector') & (T.region == 'dACC')],
      'preSMA · effector': T[(T.dataset == 'Human effector') & (T.region == 'preSMA')]}
SURV_OF = {'M2': 'M2', 'PPC': 'PPC', 'FEF': 'FEF', 'dACC': 'dACC task', 'preSMA': 'preSMA task',
           'dACC · effector': 'dACC effector', 'preSMA · effector': 'preSMA effector'}
NULL_OF = {'M2': 'M2', 'PPC': 'PPC', 'FEF': 'FEF', 'dACC': 'Human task', 'preSMA': 'Human task',
           'dACC · effector': 'Human effector', 'preSMA · effector': 'Human effector'}
COL = {'M2': '#6A3D9A', 'PPC': '#333333', 'PPC same mice': '#888888', 'FEF': '#1E86B5', 'dACC': '#D95F02',
       'preSMA': '#E6AB02', 'MFC': '#A6611A', 'dACC · effector': '#1B9E77', 'preSMA · effector': '#66A61E',
       'MFC · effector': '#2D7D4F'}
CH_COL = {0: '#2166AC', 1: '#B2182B'}            # left / no  vs  right / yes
SAME_MICE_PPC = [f'{m}/{d}' for m, ds in data_m2.PPC_SAME_MICE.items() for d in ds]
def null_c(name, within='ctx'):
    r = NULLS[(NULLS.dataset == NULL_OF[name]) & (NULLS.within == within) & NULLS.weighted.astype(bool)]
    return float(r.centre.iloc[0])
def save(name):
    plt.savefig(fig_dir + name + '.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
print(CHECK.to_string(index=False))
print('M2 sessions:', sorted(DS['M2'].sid.unique()))"""))

# ═══ 1 · example neurons ═════════════════════════════════════════════════════════════════════════════════════════════
cells.append(md(r"""## 1 · What single choice neurons look like

Raw activity of a few cells, before any index.

* **M2:** mean activity for left vs right choices, in the visual context (left) and the audio context (right). Grey
  shading marks the frames the decoders use (the paper's `fig3f` window).
* **Human:** reply-aligned firing rate for yes vs no answers, in the categorisation task (left) and the memory task
  (right). Shaded bands are ± SEM over trials.

In each dataset, the top cell is the strongly tuned choice neuron (top 10 % by within-task accuracy) that keeps its
preference best (highest snCCGP), and the bottom cell is the one that keeps it worst (lowest snCCGP)."""))

cells.append(code(r"""# ── 1a: example M2 neurons (PSTH per context x choice) ──
M2C = data_m2.build_m2_cache()
FR, CUE = 15.6, 15                                       # imaging rate; cue onset frame
def pick_examples(d, top=0.10):
    d = d[d.choice & np.isfinite(d.snCCGP)]
    strong = d[d.sn_within >= d.sn_within.quantile(1 - top)]
    return strong.loc[strong.snCCGP.idxmax()], strong.loc[strong.snCCGP.idxmin()]
ex_m2 = pick_examples(DS['M2'])
fig, axs = plt.subplots(2, 2, figsize=(3.2, 2.8), sharex=True)
tt = (np.arange(179) - CUE) / FR
for row, r in zip(axs, ex_m2):
    P = M2C[r.sid]['psth'][:, :, :, int(r.col)]           # (ctx, choice, frames)
    lo = min(np.nanmin(P), 0); hi = np.nanmax(P)
    for ax, ci, title in zip(row, (0, 1), ('visual', 'audio')):
        ax.axvspan(tt[0], tt[59], color='#EEEEEE', lw=0); ax.axvspan(tt[75], tt[119], color='#EEEEEE', lw=0)
        for k, lab in zip((0, 1), ('left', 'right')):
            ax.plot(tt, P[ci, k], color=CH_COL[k], lw=1, label=lab)
        ax.axvline(0, color='k', lw=.5, ls=':'); ax.set_ylim(lo, hi * 1.05); ax.set_title(title, fontsize=7)
    row[0].set_ylabel(f'ΔF/F (%)\nsnCCGP {r.snCCGP:.2f}', fontsize=7)
    row[1].text(1, 1, f'{r.sid} #{int(r.col)}', transform=row[1].transAxes, fontsize=5, ha='right', va='top')
axs[0, 0].legend(frameon=False, loc='upper left')
for ax in axs[1]: ax.set_xlabel('time from cue (s)')
fig.tight_layout(); save('example_neurons_m2'); plt.show()"""))

cells.append(code(r"""# ── 1b: example human MFC neurons (reply-aligned PSTH per task x answer) ──
mfc = pd.concat([DS['dACC'], DS['preSMA']])
ex_h = pick_examples(mfc)
PS = data_human.reply_psth([r.neuron_key for r in ex_h])
HS, _, _, _ = data_human.load_human()
fig, axs = plt.subplots(2, 2, figsize=(3.2, 2.8), sharex=True)
for row, r in zip(axs, ex_h):
    R, cen = PS[r.neuron_key]; e = HS[r.sid]; top = 0
    for ax, c, title in zip(row, (1, 2), ('categorisation', 'memory')):
        for k, lab in zip((0, 1), ('no', 'yes')):
            m = (e['ctx'] == c) & (e['y'] == k)
            mu, se = R[m].mean(0), R[m].std(0) / np.sqrt(max(m.sum(), 1))
            ax.plot(cen, mu, color=CH_COL[k], lw=1, label=lab); ax.fill_between(cen, mu - se, mu + se, color=CH_COL[k], alpha=.2, lw=0)
            top = max(top, (mu + se).max())
        ax.axvspan(-1.0, 0.5, color='#EEEEEE', lw=0, zorder=-1); ax.axvline(0, color='k', lw=.5, ls=':'); ax.set_title(title, fontsize=7)
    for ax in row: ax.set_ylim(0, top * 1.05)
    row[0].set_ylabel(f'rate (Hz)\nsnCCGP {r.snCCGP:.2f}', fontsize=7)
    row[1].text(1, 1, f'{r.region} {r.sid}', transform=row[1].transAxes, fontsize=5, ha='right', va='top')
axs[0, 0].legend(frameon=False, loc='upper left')
for ax in axs[1]: ax.set_xlabel('time from answer (s)')
fig.tight_layout(); save('example_neurons_human_mfc'); plt.show()"""))

# ═══ 2 · gate ════════════════════════════════════════════════════════════════════════════════════════════════════════
cells.append(md(r"""## 2 · Who counts as a choice neuron

**Rule (one for every dataset).**
1. In each task, z-score the cell's activity and take its weight on the choice decoder: the difference between the two
   choices' mean activity. This is the paper's coding direction before it is normalised.
2. Shuffle the choice labels within the task 1,000 times.
3. The cell counts if its real weight is larger than the shuffled ones at p < 0.0253 in **either** task (0.05 split
   over the two tests).

Cells coding the choice in only one task therefore count. Whether their preference carries over is exactly what the
next sections measure.

The plot shows the share of cells passing, per session (open circles) and averaged over sessions (filled, ± SEM). For
PPC and FEF the table also compares this rule with the paper's encoding-model groups (GLM choice / direction class)."""))

cells.append(code(r"""# ── 2: gate pass rates ──
rows = []
for name, d in DS.items():
    r = dict(dataset=name, sessions=d.sid.nunique(), cells=len(d), choice=int(d.choice.sum()), share=d.choice.mean())
    if name in ('PPC', 'FEF'):
        r['GLM group passing'] = d[d.glm].choice.mean(); r['passing in GLM group'] = d[d.choice].glm.mean()
    rows.append(r)
GATE = pd.DataFrame(rows); print(GATE.round(3).to_string(index=False))
order = ['M2', 'PPC', 'FEF', 'dACC', 'preSMA']
fig, ax = plt.subplots(figsize=(2.2, 1.6))
for i, name in enumerate(order):
    s = DS[name].groupby('sid').choice.mean() * 100
    ax.plot(i + np.random.default_rng(0).uniform(-.15, .15, len(s)), s, 'o', mfc='none', mec=COL[name], ms=3, mew=.6)
    ax.errorbar(i + .3, s.mean(), s.sem() if len(s) > 1 else 0, fmt='o', color='k', ms=5, capsize=0, lw=1)
ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=30)
ax.set_ylabel('cells passing\nthe choice gate (%)')
fig.tight_layout(); save('gate_pass_rate'); plt.show()"""))

# ═══ 3 · single neurons ══════════════════════════════════════════════════════════════════════════════════════════════
cells.append(md(r"""## 3 · Single choice neurons: do they keep their preference?

**snCCGP**, per choice neuron: train a one-cell threshold decoder of the choice in one task, test it on the other, in
both directions, and average. It is scored as balanced accuracy, because some sessions have very unequal left / right
or yes / no counts.
* ≈ chance: the preference does not carry over.
* > chance: it is kept.
* < chance: it is reversed.

**3a. Histograms** (all trials, as in the paper's Fig. 3).
* Bars are density, so their area is the fraction of a dataset's choice neurons; every panel shares one y axis.
* The dashed line is the shuffle-null centre: choice labels shuffled within each task and the whole pipeline re-run,
  200 times. It is 0.500 in every dataset.
* The triangle and line show the mean with its 95 % CI (two-stage bootstrap: sessions or participants, then cells).
* Outlines: the paper's GLM group in the PPC / FEF panels; the same mice's PPC in the M2 panel.
* Each panel also prints the **share that survives** (3b).

**3b. Share that survives**, with 95 % CI. A cell's snCCGP cannot exceed its own within-task accuracy, so raw
histograms of weakly tuned populations stay near chance even when every cell keeps its preference. The share divides
that out: (mean snCCGP − 0.5) / (mean within-task accuracy − 0.5). It is 1 when cells keep their preference as well as
they code it, and 0 when nothing carries over.

The cells are picked on one half of the trials and scored on the other (10 random halvings, both directions).
Otherwise cells that pass the gate by chance would look tuned within a task but not across, and drag the share down
most where few cells pass. The CIs come from a two-stage bootstrap: sessions (animals) or participants (human), then
cells.

**3c.** The same human neurons scored across task vs across effector (button vs eye)."""))

cells.append(code(r"""# ── 3a: snCCGP density histograms, shared x and y ──
BINS = np.linspace(0.15, 1.0, 35)
HIST = {}
panels = ['M2', 'PPC', 'FEF', 'dACC', 'preSMA', 'dACC · effector', 'preSMA · effector']
fig, axs = plt.subplots(len(panels), 1, figsize=(2.0, 0.85 * len(panels)), sharex=True, sharey=True)
for ax, name in zip(axs, panels):
    d = DS[name]; g = d[d.choice & np.isfinite(d.snCCGP)]
    cl = 'participant' if name not in ('M2', 'PPC', 'FEF') else 'sid'
    if 'effector' in name:                                   # the same neurons as the task panel (task gate)
        g = d[d.choice_task.astype(bool) & np.isfinite(d.snCCGP)]
    m, lo, hi = index.boot_mean(g.snCCGP, g[cl], n_boot=2000); nc = null_c(name); sv = SURV.loc[SURV_OF[name]]
    HIST[name] = dict(n=len(g), mean=m, lo=lo, hi=hi, null=nc, within=g.sn_within.mean(), survives=sv.survives, s_lo=sv.lo, s_hi=sv.hi)
    ax.hist(g.snCCGP, BINS, density=True, color=COL[name], alpha=.55, lw=0)
    if name in ('PPC', 'FEF'):
        ax.hist(d[d.glm & np.isfinite(d.snCCGP_raw)].snCCGP_raw, BINS, density=True, histtype='step', color='k', lw=.6)
    if name == 'M2':
        ax.hist(DS['PPC'][DS['PPC'].sid.isin(SAME_MICE_PPC) & DS['PPC'].choice].snCCGP, BINS, density=True, histtype='step', color='k', lw=.6)
    ax.axvline(nc, color='#888888', ls='--', lw=.8)
    yt = ax.get_ylim()[1]
    ax.plot([lo, hi], [yt] * 2, color=COL[name], lw=1.2, clip_on=False); ax.plot(m, yt, 'v', color=COL[name], ms=4, clip_on=False)
    ax.text(0.99, 0.95, f'{name}\nn = {len(g):,}\nmean {m:.3f}\nsurvives {sv.survives:.2f}', transform=ax.transAxes, ha='right', va='top', fontsize=5.5)
    ax.set_ylabel('density', fontsize=6)
axs[-1].set_xlabel('snCCGP')
fig.tight_layout(h_pad=.3); save('snccgp_density_all_datasets'); plt.show()
HIST = pd.DataFrame(HIST).T; HIST['mean − null'] = HIST['mean'] - HIST['null']
print(HIST.round(3).to_string())"""))

cells.append(code(r"""# ── 3b: share of single-cell choice accuracy that survives the switch (held-out, 95 % CI) ──
order = [('M2', 'M2'), ('PPC same mice', 'PPC same mice'), ('PPC', 'PPC'), ('FEF', 'FEF'),
         ('dACC task', 'dACC'), ('preSMA task', 'preSMA'), ('dACC effector', 'dACC · effector'), ('preSMA effector', 'preSMA · effector')]
fig, ax = plt.subplots(figsize=(2.6, 1.9))
YL = (-0.8, 1.8)
for i, (k, c) in enumerate(order):
    r = SURV.loc[k]
    ax.errorbar(i, r.survives, [[r.survives - r.lo], [r.hi - r.survives]], fmt='o', color=COL[c], ms=4, capsize=0, lw=1)
    for lim, mk in ((YL[0], 'v'), (YL[1], '^')):        # CI cut off by the axis: arrowhead at the edge
        if (mk == 'v' and r.lo < lim) or (mk == '^' and r.hi > lim): ax.plot(i, lim, mk, color=COL[c], ms=3, clip_on=False)
ax.set_ylim(YL)
ax.axhline(0, color='#888888', ls='--', lw=.6); ax.axhline(1, color='#BBBBBB', ls=':', lw=.6)
ax.set_xticks(range(len(order))); ax.set_xticklabels([k.replace(' task', '').replace(' effector', '\neffector') for k, _ in order], rotation=45, ha='right', fontsize=6)
ax.set_ylabel('share that survives\n(single cells)')
fig.tight_layout(); save('single_cell_share_survives'); plt.show()
print(SURV.loc[[k for k, _ in order]].round(3).to_string())"""))

cells.append(code(r"""# ── 3c: the same human neurons, scored across task vs across effector ──
ht = T[T.dataset == 'Human task'].set_index(['sid', 'col'])
he = T[T.dataset == 'Human effector'].set_index(['sid', 'col'])
J = ht[['region', 'choice', 'snCCGP']].join(he[['snCCGP']], rsuffix='_eff')
J = J[J.choice & J.region.isin(data_human.MFC) & np.isfinite(J.snCCGP) & np.isfinite(J.snCCGP_eff)]
fig, ax = plt.subplots(figsize=(1.8, 1.7))
for reg in data_human.MFC:
    j = J[J.region == reg]; ax.plot(j.snCCGP, j.snCCGP_eff, 'o', ms=2.5, mfc='none', mew=.5, mec=COL[reg], label=reg)
lim = (0.3, 0.8); ax.plot(lim, lim, color='#BBBBBB', lw=.6, zorder=-1)
ax.axvline(.5, color='#888888', ls='--', lw=.6); ax.axhline(.5, color='#888888', ls='--', lw=.6)
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel('snCCGP across task'); ax.set_ylabel('snCCGP across effector')
ax.legend(frameon=False, loc='upper left', handletextpad=.1)
fig.tight_layout(); save('human_task_vs_effector_snccgp'); plt.show()
print(J.groupby('region')[['snCCGP', 'snCCGP_eff']].agg(['mean', 'count']).round(3))
print('cells above chance across task: %.2f, across effector: %.2f' % ((J.snCCGP > .5).mean(), (J.snCCGP_eff > .5).mean()))"""))

cells.append(md(RESULTS['single']))

# ═══ 4 · population ══════════════════════════════════════════════════════════════════════════════════════════════════
cells.append(md(r"""## 4 · The whole population: within vs across task

The paper's coding-direction decoder runs on **all** cells, with no neuron selection. It z-scores each task
separately, uses the difference of the two choices' mean activity as the axis with a midpoint threshold, and is scored
as balanced accuracy.

* **Animals:** per session.
  * Within = 5-fold cross-validated inside each task.
  * Across = train in one task, test in the other, in both directions.
* **Human:** NB2's pseudopopulation. Training uses trial blocks S + T, evaluation uses held-out block E, over 12
  rotations of which block plays which role.
  * Within = train and test in the same task.
  * Across = train in one task, test in the other.
  * The grey band is a null in which the training labels are shuffled within each task (200 per rotation).

Matched size: every population is also decoded from random draws of 100 cells, because accuracy grows with the number
of cells. The matched draws feed the summary in §5. For human MFC, NB2's own decoder is run alongside as a
reproduction check (§6)."""))

cells.append(code(r"""# ── 4a: animals — within vs across per session (all cells) ──
groups = [('M2', POPA[POPA.dataset == 'M2']), ('PPC same mice', POPA[(POPA.dataset == 'PPC') & POPA.sid.isin(SAME_MICE_PPC)]),
          ('PPC', POPA[POPA.dataset == 'PPC']), ('FEF', POPA[POPA.dataset == 'FEF'])]
fig, axs = plt.subplots(1, len(groups), figsize=(4.4, 1.6), sharey=True)
for ax, (name, p) in zip(axs, groups):
    for _, r in p.iterrows(): ax.plot([0, 1], [r.within, r.across], color='#BBBBBB', lw=.5, zorder=-1)
    for i, col in enumerate(('within', 'across')):
        ax.plot(np.full(len(p), i), p[col], 'o', mfc='none', mec=COL[name], ms=3, mew=.6)
        ax.errorbar(i + .2, p[col].mean(), p[col].sem() if len(p) > 1 else 0, fmt='o', color='k', ms=5, capsize=0, lw=1)
    ax.axhline(.5, color='#888888', ls='--', lw=.6)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['within', 'across']); ax.set_xlim(-.4, 1.5)
    ax.set_title(f'{name} ({len(p)})', fontsize=7)
axs[0].set_ylabel('choice decoding\n(balanced accuracy)'); axs[0].set_ylim(.4, 1.02)
fig.tight_layout(); save('population_within_across_animals'); plt.show()
A = pd.DataFrame({name: dict(sessions=len(p), within=p.within.mean(), across=p.across.mean(),
                             share=(p.across.mean() - .5) / (p.within.mean() - .5),
                             within_N100=p.within_N.mean(), across_N100=p.across_N.mean(),
                             share_N100=(p.across_N.mean() - .5) / (p.within_N.mean() - .5)) for name, p in groups}).T
print(A.round(3).to_string())"""))

cells.append(code(r"""# ── 4b: human — within vs across task and across effector (pseudopopulation, all cells) ──
fig, axs = plt.subplots(1, 2, figsize=(3.0, 1.6), sharey=True)
for ax, factor in zip(axs, ('task', 'effector')):
    for j, reg in enumerate(('dACC', 'preSMA', 'MFC')):
        p = POPH[(POPH.region == reg) & (POPH.factor == factor)]; n = POPHN[(POPHN.region == reg) & (POPHN.factor == factor)]
        nm = n.groupby('perm').across.mean()
        x0 = j * 2.6
        ax.fill_between([x0 + .7, x0 + 1.3], nm.quantile(.025), nm.quantile(.975), color='#DDDDDD', lw=0)
        for i, col in enumerate(('within', 'across')):
            ax.errorbar(x0 + i, p[col].mean(), p[col].std(), fmt='o', color=COL[reg], ms=4, capsize=0, lw=1)
        ax.plot([x0, x0 + 1], [p.within.mean(), p.across.mean()], color=COL[reg], lw=.6)
    ax.axhline(.5, color='#888888', ls='--', lw=.6)
    ax.set_xticks([0, 1, 2.6, 3.6, 5.2, 6.2]); ax.set_xticklabels(['w', 'a'] * 3, fontsize=6)
    ax.set_title('across ' + factor, fontsize=7)
    for j, reg in enumerate(('dACC', 'preSMA', 'MFC')): ax.text(j * 2.6 + .5, .42, reg, ha='center', fontsize=5.5)
axs[0].set_ylabel('choice decoding\n(balanced accuracy)'); axs[0].set_ylim(.4, .9)
fig.tight_layout(); save('population_within_across_human'); plt.show()
def null_p(reg, factor):
    obs = POPH[(POPH.region == reg) & (POPH.factor == factor)].across.mean()
    nm = POPHN[(POPHN.region == reg) & (POPHN.factor == factor)].groupby('perm').across.mean()
    return (1 + (nm >= obs).sum()) / (1 + len(nm))
Hsum = POPH.groupby(['region', 'factor']).agg(cells=('cells', 'mean'), within=('within', 'mean'), across=('across', 'mean'),
                                             across_auc=('across_auc', 'mean'), within_N100=('within_N', 'mean'), across_N100=('across_N', 'mean'))
Hsum['share'] = (Hsum.across - .5) / (Hsum.within - .5); Hsum['share_N100'] = (Hsum.across_N100 - .5) / (Hsum.within_N100 - .5)
Hsum['p_across_vs_null'] = [null_p(r, f) for r, f in Hsum.index]
print(Hsum.round(3).to_string())"""))

cells.append(md(RESULTS['population']))

# ═══ 5 · summary ═════════════════════════════════════════════════════════════════════════════════════════════════════
cells.append(md(r"""## 5 · One plot for every population

* **x:** the single-cell share that survives (§3b, held-out, 95 % CI).
* **y:** the population share that survives, (across − 0.5) / (within − 0.5), from random draws of 100 cells.
  * Animals: the CI is a bootstrap over sessions. M2 has only two sessions, so its two sessions are drawn as small
    points instead.
  * Human: the bar is the 2.5–97.5 % range over rotations. It shows how the result depends on which trial blocks train
    and test, not participant-level uncertainty.

The diagonal marks equal shares. If the framework holds, populations whose single cells keep more of their preference
should also transfer more as a whole, so points should rise from left to right."""))

cells.append(code(r"""# ── 5: summary — single-cell share (x) vs population share (y) ──
def pop_share_animals(p, n_boot=2000, seed=0):
    est = (p.across_N.mean() - .5) / (p.within_N.mean() - .5)
    if len(p) < 3: return est, np.nan, np.nan
    rng = np.random.default_rng(seed); bs = []
    for _ in range(n_boot):
        q = p.iloc[rng.integers(0, len(p), len(p))]; bs.append((q.across_N.mean() - .5) / (q.within_N.mean() - .5))
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)
def pop_share_human(reg, factor):
    p = POPH[(POPH.region == reg) & (POPH.factor == factor)]
    s = (p.across_N - .5) / (p.within_N - .5)
    return (p.across_N.mean() - .5) / (p.within_N.mean() - .5), s.quantile(.025), s.quantile(.975)
pts = []
for name, key, p in (('M2', 'M2', POPA[POPA.dataset == 'M2']), ('PPC same mice', 'PPC same mice', POPA[(POPA.dataset == 'PPC') & POPA.sid.isin(SAME_MICE_PPC)]),
                     ('PPC', 'PPC', POPA[POPA.dataset == 'PPC']), ('FEF', 'FEF', POPA[POPA.dataset == 'FEF'])):
    y, ylo, yhi = pop_share_animals(p); pts.append(dict(name=name, col=name, x=SURV.loc[key], y=y, ylo=ylo, yhi=yhi, p=p))
for reg in ('dACC', 'preSMA'):
    for factor, key, col in (('task', f'{reg} task', reg), ('effector', f'{reg} effector', f'{reg} · effector')):
        y, ylo, yhi = pop_share_human(reg, factor); pts.append(dict(name=f'{reg} {factor}', col=col, x=SURV.loc[key], y=y, ylo=ylo, yhi=yhi))
fig, ax = plt.subplots(figsize=(2.3, 2.2))
ax.plot([-.2, 1.3], [-.2, 1.3], color='#DDDDDD', lw=.6, zorder=-2)
for q in pts:
    x = q['x']
    ax.errorbar(x.survives, q['y'], xerr=[[x.survives - x.lo], [x.hi - x.survives]],
                yerr=None if not np.isfinite(q['ylo']) else [[q['y'] - q['ylo']], [q['yhi'] - q['y']]],
                fmt='o', color=COL[q['col']], ms=4, capsize=0, lw=.8)
    if q['name'] == 'M2':
        ps = q['p']; ax.plot([x.survives] * len(ps), (ps.across_N - .5) / (ps.within_N - .5), '.', color=COL['M2'], ms=3)
    off = {'PPC': (-14, 5), 'PPC same mice': (-36, -9), 'M2': (4, 2)}.get(q['name'], (3, 3))
    ax.annotate(q['name'], (x.survives, q['y']), textcoords='offset points', xytext=off, fontsize=5, color=COL[q['col']])
ax.axhline(0, color='#888888', ls='--', lw=.5); ax.axvline(0, color='#888888', ls='--', lw=.5)
ax.set_xlabel('single cells: share of accuracy\nthat survives the switch'); ax.set_ylabel('population (100 cells): share\nthat survives the switch')
ax.set_xlim(-.1, 1.25); ax.set_ylim(-.1, 1.25)
fig.tight_layout(); save('summary_single_cell_vs_population'); plt.show()
SUMMARY = pd.DataFrame([dict(population=q['name'], single_cell=q['x'].survives, sc_lo=q['x'].lo, sc_hi=q['x'].hi,
                             population_share=q['y'], pop_lo=q['ylo'], pop_hi=q['yhi']) for q in pts])
from scipy.stats import spearmanr
print(SUMMARY.round(3).to_string(index=False))
print('rank correlation over the %d points: rho = %.2f' % (len(SUMMARY), spearmanr(SUMMARY.single_cell, SUMMARY.population_share)[0]))"""))

cells.append(md(RESULTS['summary']))

# ═══ 6 · checks ══════════════════════════════════════════════════════════════════════════════════════════════════════
cells.append(md(r"""## 6 · Checks

1. **The paper's index is reproduced.** The unweighted snCCGP of the paper's GLM-group cells is identical cell by cell
   to the cached paper values (setup cell).
2. **The M2 loader is exact.** `data_m2.regression_test()` rebuilds PPC IS-3-1R 2024-12-23 through the M2 loader and
   compares it with `gate0_epoch_cache.pkl`.
3. **NB2 is reproduced.** With NB2's own decoder, human MFC within / across task matches the September analysis
   (0.740 / 0.547).
4. **Shuffle-null centres** for every dataset. The mouse stimulus-preserving shuffle (choice shuffled within task ×
   correct side) is listed but not drawn. On mouse trials choice ≈ correct side, so it keeps most of each choice
   neuron's real signal.
5. **All five recorded M2 sessions**, including the three excluded ones."""))

cells.append(code(r"""print(data_m2.regression_test())
nb2 = POPH[POPH.region == 'MFC'].groupby('factor')[['within', 'across', 'nb2_within', 'nb2_across', 'nb2_across_auc']].mean()
print('NB2 reproduction (MFC; paper decoder vs NB2 decoder):'); print(nb2.round(3).to_string())
print(); print(NULLS.round(4).to_string(index=False))"""))

cells.append(code(r"""# ── all five recorded M2 sessions (three excluded from the figure) ──
M2ALL = data_m2.m2_sessions(all_sessions=True)
TALL = index.neuron_table(M2ALL, 'M2 all', n_perm=1000)
PALL = decode.animal_population(M2ALL, 'M2 all', N=100, n_draws=20)
g = TALL[TALL.choice].groupby('sid').agg(choice_neurons=('col', 'size'), snCCGP=('snCCGP', 'mean'), within_task=('sn_within', 'mean'))
X = PALL.set_index('sid')[['cells', 'within', 'across', 'within_1', 'within_2']].rename(columns={'within_1': 'within_visual', 'within_2': 'within_audio'})
X = X.join(g); X['used'] = X.index.isin(list(data_m2.m2_sessions()))
X['population_share'] = (X.across - .5) / (X.within - .5)
print(X.round(3).to_string())"""))

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                  'language_info': {'name': 'python'}}
nbf.write(nb, NB)
print('wrote', NB, len(cells), 'cells')
