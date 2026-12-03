"""One-panel schematic (5.2 x 3.0 in) of how the single-neuron cross-context
generalization index (snCCGP) is calculated, drawn as a stage diagram in the
style of the GLM schematic (Fig 3a): stages left to right, smooth response
distributions, one threshold carried across, the accuracies as the output.

    python analysis/plot_snccgp_schematic_single.py
→ figures/ti_td_snccgp_dial/schematic_snCCGP_single.svg
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

rcParams['font.family'] = 'Arial'
rcParams['figure.dpi'] = 800
fig_dir = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/figures/ti_td_snccgp_dial/'
os.makedirs(fig_dir, exist_ok=True)

LEFT, RIGHT = '#2C6FBB', '#D7301F'          # left / right choice (mouse), left / right hemifield (monkey)
CTX1, CTX2 = '#EC008C', '#27AAE1'           # context 1 (visual / saccade), context 2 (audio / pursuit)
INK, MUTED, PANEL = '#222222', '#6B6B6B', '#F3F3F3'

fig, ax = plt.subplots(figsize=(5.2, 3.0)); ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
T = ax.transAxes
def bumps(x0, x1, y0, h, cL, cR, s=.10, thr=None, thr_top=None):
    """two response distributions (left blue, right red) over a baseline; cL, cR = centres as fraction of the width"""
    xs = np.linspace(x0, x1, 160); w = x1 - x0
    for c, col in ((cL, LEFT), (cR, RIGHT)):
        y = y0 + h * np.exp(-.5 * ((xs - (x0 + c * w)) / (s * w)) ** 2)
        ax.fill_between(xs, y0, y, color=col, alpha=.28, lw=0, transform=T); ax.plot(xs, y, color=col, lw=1.0, transform=T)
    ax.plot([x0, x1], [y0, y0], color='#555555', lw=.7, transform=T)
    if thr is not None: ax.plot([x0 + thr * w] * 2, [y0, thr_top if thr_top else y0 + h * 1.25], color=INK, ls='--', lw=.9, transform=T)
def arrow(x0, y0, x1, y1, lw=.9):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=8, color=INK, lw=lw, transform=T))
def head(x, y, text, color=INK, ha='left', fs=7, bold=True): ax.text(x, y, text, color=color, fontsize=fs, ha=ha, va='center', fontweight=('bold' if bold else 'normal'), transform=T)

# ── panel ──────────────────────────────────────────────────────────────────
ax.add_patch(FancyBboxPatch((.005, .05), .855, .85, boxstyle='round,pad=0,rounding_size=0.015', fc=PANEL, ec='none', transform=T))
head(.02, .945, 'One neuron\'s responses'); head(.335, .945, 'Readout learned in context 1'); head(.635, .945, 'Same readout, context 2'); head(.985, .945, 'snCCGP', ha='right')

# ── stage 1: one neuron, two contexts, response distributions by label ──────
X0, X1 = .025, .285
head(.03, .82, 'context 1', CTX1, fs=6.5); bumps(X0, X1, .60, .17, .30, .70)
head(.03, .43, 'context 2', CTX2, fs=6.5); bumps(X0, X1, .21, .17, .30, .70)
ax.text(.155, .13, 'response on each trial  →', fontsize=5.5, color=MUTED, ha='center', va='center', transform=T)
ax.plot([.195, .215], [.855, .855], color=LEFT, lw=2.2, transform=T); ax.text(.222, .855, 'left', fontsize=5.5, va='center', transform=T)
ax.plot([.195, .215], [.815, .815], color=RIGHT, lw=2.2, transform=T); ax.text(.222, .815, 'right', fontsize=5.5, va='center', transform=T)
ax.scatter([], [], label='choice (mouse) / hemifield (monkey)')
arrow(.295, .50, .33, .50)

# ── stage 2: learn a threshold in context 1 ─────────────────────────────────
X0, X1 = .345, .59
head(.35, .82, 'context 1', CTX1, fs=6.5); bumps(X0, X1, .50, .22, .30, .70, thr=.50, thr_top=.84)
arrow(.4675, .80, .535, .80); ax.text(.542, .80, '"right"', fontsize=5.8, va='center', transform=T)
ax.text(.4675, .43, 'threshold = midpoint\nof the two class means', fontsize=5.8, ha='center', va='top', color=INK, transform=T)
ax.text(.4675, .27, '5-fold cross-validation\n→ within-context accuracy\n(the neuron\'s ceiling)', fontsize=5.5, ha='center', va='top', color=MUTED, transform=T)
arrow(.60, .50, .635, .50)

# ── stage 3: the same threshold in context 2, three kinds of neuron ─────────
X0, X1 = .655, .845
head(.66, .885, 'context 2', CTX2, fs=6.5)
rows = ((.62, 'preference kept', .30, .70), (.39, 'no signal', .46, .54), (.16, 'preference reversed', .70, .30))
for y0, lab, cL, cR in rows:
    bumps(X0, X1, y0, .115, cL, cR, thr=.50, thr_top=y0 + .165); ax.text(.66, y0 + .195, lab, fontsize=5.6, color=INK, va='center', transform=T)
ax.text(.75, .085, 'same threshold, unchanged', fontsize=5.5, color=MUTED, ha='center', va='center', transform=T)

# ── output: the accuracies ──────────────────────────────────────────────────
for (y0, *_), val, col, note in zip(rows, ('0.9', '0.5', '0.1'), (INK, MUTED, RIGHT), ('transfers', 'no transferable\nsignal', 'reversed')):
    arrow(.85, y0 + .065, .875, y0 + .065, lw=.7)
    ax.text(.905, y0 + .075, val, fontsize=9, fontweight='bold', color=col, ha='center', va='center', transform=T)
    ax.text(.905, y0 + .035, note, fontsize=5.3, color=col, ha='center', va='top', transform=T)
ax.text(.905, .885, 'accuracy', fontsize=6, color=MUTED, ha='center', va='center', transform=T)
ax.text(.86, .015, 'snCCGP = mean of the two directions (1 → 2 and 2 → 1); signed, never folded around 0.5', fontsize=5.5, color=MUTED, ha='right', va='bottom', transform=T)

fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
plt.savefig(fig_dir + 'schematic_snCCGP_single.svg', bbox_inches=None, facecolor='white', edgecolor='none')
print('wrote', fig_dir + 'schematic_snCCGP_single.svg')
