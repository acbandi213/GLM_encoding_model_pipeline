"""Schematic of the single-neuron cross-context generalization index (snCCGP):
how it is computed for one neuron and what it is used for. Cartoon data.

    python analysis/plot_snccgp_schematic.py
→ figures/ti_td_snccgp_dial/schematic_snCCGP.svg
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ── Plot style (as in Figure_3_analysis_plots.ipynb) ───────────────────────
rcParams['font.family']       = 'Arial'
rcParams['axes.spines.right'] = False
rcParams['axes.spines.top']   = False
rcParams['axes.labelsize']    = 7
rcParams['xtick.labelsize']   = 7
rcParams['ytick.labelsize']   = 7
rcParams['figure.dpi']        = 800
fig_dir = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/figures/ti_td_snccgp_dial/'
os.makedirs(fig_dir, exist_ok=True)

LEFT, RIGHT = '#2C6FBB', '#D7301F'          # label colours (left / right, as in the CD-projection panels)
CTX1, CTX2 = '#EC008C', '#27AAE1'           # context colours (visual / saccade pink; audio / pursuit blue)
TI_COL, TD_COL, GREY = '#333333', '#A0A0A0', '#777777'
rng = np.random.default_rng(3)
n = 18
c1L, c1R = rng.normal(2.0, .75, n), rng.normal(5.0, .75, n)              # context 1: the training context
thr, sgn = .5 * (c1L.mean() + c1R.mean()), np.sign(c1R.mean() - c1L.mean())
cases = {                                                                # context 2, three kinds of neuron
    'transfers':  (rng.normal(2.2, .85, n), rng.normal(4.8, .85, n)),
    'no signal':  (rng.normal(3.5, 1.0, n), rng.normal(3.5, 1.0, n)),
    'reversed':   (rng.normal(5.0, .8, n), rng.normal(2.0, .8, n)),
}
def acc(L, R):
    predL = ((L - thr) * sgn) <= 0; predR = ((R - thr) * sgn) > 0
    return (predL.sum() + predR.sum()) / (len(L) + len(R))

fig = plt.figure(figsize=(7.2, 4.1))
gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1.0], hspace=.75, wspace=.45, left=.05, right=.99, top=.9, bottom=.06)

# ── a. one neuron, one number per trial, in each context ───────────────────
ax = fig.add_subplot(gs[0, 0])
for row, (lab, vals, col) in enumerate((('right', c1R, RIGHT), ('left', c1L, LEFT))):
    ax.scatter(vals, 3.0 + row * .55 + rng.uniform(-.15, .15, n), s=9, color=col, alpha=.85, lw=0)
ax.text(-0.35, 3.3, 'context 1', color=CTX1, fontsize=7, ha='right', va='center', fontweight='bold')
L2, R2 = cases['transfers']
for row, (lab, vals, col) in enumerate((('right', R2, RIGHT), ('left', L2, LEFT))):
    ax.scatter(vals, 1.0 + row * .55 + rng.uniform(-.15, .15, n), s=9, color=col, alpha=.85, lw=0)
ax.text(-0.35, 1.3, 'context 2', color=CTX2, fontsize=7, ha='right', va='center', fontweight='bold')
ax.set_xlim(-.3, 7.5); ax.set_ylim(.4, 5.2); ax.set_yticks([]); ax.spines['left'].set_visible(False)
ax.set_xlabel('one neuron: its response on each trial\n(mouse: choice-window activity; monkey: spikes ±50 ms at movement)', fontsize=6)
ax.scatter([], [], s=9, color=RIGHT, label='right choice / right hemifield'); ax.scatter([], [], s=9, color=LEFT, label='left')
ax.legend(frameon=False, fontsize=5.5, loc='upper left', ncol=2, handletextpad=.3, columnspacing=.8)
ax.set_title('a  One neuron, one number per trial', fontsize=7, loc='left', fontweight='bold')

# ── b. within context: the threshold decoder ──────────────────────────────
ax = fig.add_subplot(gs[0, 1])
for row, (vals, col) in enumerate(((c1R, RIGHT), (c1L, LEFT))):
    ax.scatter(vals, 1.0 + row * .55 + rng.uniform(-.15, .15, n), s=9, color=col, alpha=.85, lw=0)
    ax.plot([vals.mean()] * 2, [.75 + row * .55, 1.25 + row * .55], color=col, lw=1.6)
ax.axvline(thr, color='k', ls='--', lw=1)
ax.annotate('', xy=(thr + 1.6, 2.15), xytext=(thr, 2.15), arrowprops=dict(arrowstyle='-|>', color='k', lw=1))
ax.text(thr + .1, 2.28, '"right" side', fontsize=6, ha='left')
ax.text(thr, .45, 'threshold = midpoint\nof the two class means', fontsize=6, ha='center', va='top')
ax.text(c1L.mean(), 1.72, 'mean L', fontsize=5.5, ha='center', color=LEFT); ax.text(c1R.mean(), 1.72, 'mean R', fontsize=5.5, ha='center', color=RIGHT)
ax.set_xlim(-.3, 7.5); ax.set_ylim(-.35, 2.6); ax.set_yticks([]); ax.spines['left'].set_visible(False)
ax.set_xlabel('5-fold cross-validation on context-1 trials\n→ within-context accuracy (this neuron\'s ceiling)', fontsize=6)
ax.set_title('b  Within context: learn the readout', fontsize=7, loc='left', fontweight='bold')
ax.text(.0, 2.55, 'context 1', color=CTX1, fontsize=7, ha='left', va='center', fontweight='bold')

# ── c. across context: apply the same threshold, three kinds of neuron ─────
ax = fig.add_subplot(gs[0, 2])
labels = {'transfers': 'preference kept → transfers', 'no signal': 'no signal in context 2 → chance', 'reversed': 'preference reversed → below chance'}
y0 = {'transfers': 4.4, 'no signal': 2.6, 'reversed': .8}
for k, (L2, R2) in cases.items():
    for row, (vals, col) in enumerate(((R2, RIGHT), (L2, LEFT))):
        ax.scatter(vals, y0[k] + row * .5 + rng.uniform(-.12, .12, n), s=8, color=col, alpha=.85, lw=0)
    a = acc(L2, R2)
    ax.text(7.45, y0[k] + .25, f'{a:.2f}', fontsize=7, ha='right', va='center', fontweight='bold', color=(TI_COL if a > .6 else (GREY if a > .4 else RIGHT)))
    ax.text(-.2, y0[k] + .95, labels[k], fontsize=6, ha='left', va='center')
ax.axvline(thr, color='k', ls='--', lw=1); ax.text(thr + .12, 6.05, 'context-1\nthreshold', fontsize=5.5, ha='left', va='center')
ax.text(7.45, 6.05, 'accuracy', fontsize=6, ha='right', va='center')
ax.set_xlim(-.3, 7.6); ax.set_ylim(.4, 6.6); ax.set_yticks([]); ax.spines['left'].set_visible(False)
ax.set_xlabel('context-2 trials scored with the context-1 readout;\nboth directions averaged = snCCGP (signed, never folded)', fontsize=6)
ax.set_title('c  Across context: apply it unchanged', fontsize=7, loc='left', fontweight='bold')
ax.text(.0, 6.35, 'context 2', color=CTX2, fontsize=7, ha='left', va='center', fontweight='bold')

# ── d. what the values mean → classes ──────────────────────────────────────
ax = fig.add_subplot(gs[1, 0])
x = np.linspace(.2, 1.0, 400); dens = np.exp(-.5 * ((x - .57) / .09) ** 2) + .25 * np.exp(-.5 * ((x - .42) / .07) ** 2)
ax.plot(x, dens, color=GREY, lw=1.2); ax.fill_between(x, 0, dens, where=x <= .47, color=TD_COL, alpha=.6); ax.fill_between(x, 0, dens, where=x >= .66, color=TI_COL, alpha=.75)
ax.axvline(.5, color='k', lw=.6, ls=':'); ax.text(.505, 1.36, 'chance', fontsize=5.5, ha='left')
ax.text(.40, .12, 'TD\nbottom quartile', fontsize=6, ha='center', va='bottom', color='#444444'); ax.text(.72, .95, 'TI\ntop quartile', fontsize=6, ha='center', va='bottom', color=TI_COL, fontweight='bold')
ax.text(.21, 1.05, '< 0.5:\npreference\nreversed', fontsize=5.5, ha='left', va='top', color=RIGHT)
ax.set_xlim(.2, 1.0); ax.set_ylim(0, 1.45); ax.set_yticks([]); ax.spines['left'].set_visible(False); ax.set_xticks([.25, .5, .75, 1.0])
ax.set_xlabel('snCCGP of every variable-encoding neuron\n(mouse: choice neurons; monkey: direction neurons)', fontsize=6)
ax.set_title('d  Its values, and the TI / TD classes', fontsize=7, loc='left', fontweight='bold')

# ── e. the goal: % TI per session is the dial ──────────────────────────────
ax = fig.add_subplot(gs[1, 1])
pct = rng.uniform(8, 42, 24); accs = .6 + .0055 * pct + rng.normal(0, .035, 24)
ax.scatter(pct, accs, s=11, color=TI_COL, alpha=.85, lw=0); m, b = np.polyfit(pct, accs, 1); xl = np.array([6, 44]); ax.plot(xl, m * xl + b, color='k', lw=1.2)
ax.axhline(.5, color='k', ls='--', lw=.6); ax.text(43, m * 43 + b + .035, 'slope = the dial', fontsize=6, ha='right')
ax.set_xlabel('% TI of the session\'s variable-encoding neurons', fontsize=6); ax.set_ylabel('across-context accuracy\n(population, fixed N neurons)', fontsize=6)
ax.set_ylim(.45, .95); ax.set_xlim(4, 46)
ax.set_title('e  The goal: is the share of TI neurons the dial?', fontsize=7, loc='left', fontweight='bold')

# ── f. the disjoint-trial recipe ───────────────────────────────────────────
ax = fig.add_subplot(gs[1, 2]); ax.axis('off')
def box(x, y, w, h, text, fc='#F3F4F6', ec='#B0B6BD', fs=5.8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.03', fc=fc, ec=ec, lw=.8))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, fontweight=('bold' if bold else 'normal'))
def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=7, color='k', lw=.8))
box(.02, .84, .96, .13, "a session's trials → two random halves\n(stratified by context × label)", fc='white', bold=True, fs=5.6)
box(.02, .56, .96, .22, 'half A:  index for every neuron; quartile cuts pooled\nover sessions → TI / TD labels; session % TI, % TD', fc='#FCE4F0', ec=CTX1, fs=5.6)
box(.02, .28, .96, .22, 'half B:  decode within & across context from TI,\nfrom TD (matched n) and from N = 15 random neurons', fc='#E3F3FA', ec=CTX2, fs=5.6)
box(.02, .02, .96, .20, 'swap the halves, average. Neurons are chosen on\ntrials the decoders never see → nothing circular', fc='white', fs=5.6)
arrow(.5, .84, .5, .785); arrow(.5, .56, .5, .505); arrow(.5, .28, .5, .225)
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_title('f  Why the trials are split', fontsize=7, loc='left', fontweight='bold')

fig.suptitle('snCCGP — single-neuron cross-context generalization: does a readout of the variable learned in one context still work in the other, for this one neuron?', fontsize=7.5, y=.985)
plt.savefig(fig_dir + 'schematic_snCCGP.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
print('wrote', fig_dir + 'schematic_snCCGP.svg')
