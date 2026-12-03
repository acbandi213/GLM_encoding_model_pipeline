"""Scratch mock-up of the reorganised Figure S4: three-point panels redrawn in slots c / i, new preferred vs non-preferred TD panels in
slots d / j, every other panel copied unchanged; full page assembled in a scratch folder. figure_s4.ipynb and its outputs are untouched."""
import os, sys, glob, shutil
ROOT = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
sys.path.insert(0, ROOT + '/paper_figures')
import matplotlib; matplotlib.use('Agg')
from paper_style import *
apply_style()
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from figure_layout import assemble
PREF_DEF, MIN_N = (sys.argv[1] if len(sys.argv) > 1 else 'acc'), int(sys.argv[2]) if len(sys.argv) > 2 else 2
fig_dir = ROOT + f'/figures/scratch/Fig4_td_preferred_task/v6_preview_{PREF_DEF}/'; os.makedirs(fig_dir, exist_ok=True)
SRC = ROOT + '/paper_figures/figures/figure_s4/'
for f in glob.glob(fig_dir + '*.svg'): os.remove(f)
for l in 'abefghkl':
    for f in glob.glob(SRC + f'figs4_{l}_*.svg'): shutil.copy(f, fig_dir)
wsr = lambda a, b: wilcoxon(np.asarray(a) - np.asarray(b)).pvalue
pstr = lambda p: '***' if p < .001 else ('**' if p < .01 else ('*' if p < .05 else f'p={p:.2f}'))
SHORT = {'Mouse PPC — choice': 'Mouse PPC', 'Macaque FEF — hemifield': 'Monkey FEF'}; tag_of = lambda name: 'mouse' if 'Mouse' in name else 'fef'

# ── c, i (were d, j): TD-only / random / TI-only within task, unchanged content, drawn in the new slot ──
C5 = pd.read_csv('td_pref_v6_three_point.csv')
def plot_three_point(C, name, letter, ycol='within_cd', order=('TD', 'random', 'TI'), alpha=.5):
    d = C[C.dataset == name]; W = d.pivot(index='sid', columns='pop', values=ycol).dropna()[list(order)]
    fig, ax = plt.subplots(figsize=(2.0, 1.6)); x = np.arange(len(order))
    for _, r in W.iterrows(): ax.plot(x, r.values, color='#BBBBBB', lw=.5, alpha=alpha, zorder=1)
    for i, p in enumerate(order): ax.errorbar(i, W[p].mean(), yerr=W[p].sem(), fmt='o', ms=4.5, color=POP_C[p], capsize=2, lw=1.2, zorder=3)
    ax.axhline(.5, color='k', ls='--', lw=.6)
    ax.text(.03, .97, '\n'.join(f'{p} vs rand {pstr(wsr(W[p], W["random"]))}' for p in order if p != 'random'), transform=ax.transAxes, fontsize=FS_ANNOT, va='top')
    ax.set_xticks(x); ax.set_xticklabels([f'{p} only' if p != 'random' else p for p in order], fontsize=FS_TICK); ax.set_xlim(-.4, len(order) - .6); ax.set_ylim(.2, 1.02)
    ax.set_ylabel('Within-task decoding acc.', fontsize=FS_LABEL); ax.set_xlabel('choice neurons used in decoder', fontsize=FS_LABEL)
    fit_panel(plt.gcf(), 'figure_s4', letter)
    plt.savefig(fig_dir + f'figs4_{letter}_three_point_{ycol}_{tag_of(name)}.svg', dpi=800, facecolor='white', edgecolor='none'); plt.close()

# ── new d, j: TD-only populations, within-task accuracy in the preferred vs the non-preferred task ──
T = pd.read_csv('td_pref_v6.csv'); T = T[(T.pref_def == PREF_DEF) & (T.n_units >= MIN_N) & (T[['n_ti', 'n_td']].min(1) >= 6)]      # the split-halves that enter the three-point panel (>= 6 TI and >= 6 TD neurons)
def plot_pref(T, name, letter, alpha=.5):
    W = T[T.dataset == name].groupby('sid')[['w_pref', 'w_non']].mean(); c = POP_C['TD']
    S3 = set(C5[(C5.dataset == name)].pivot(index='sid', columns='pop', values='within_cd').dropna().index); print('  same sessions as three-point:', set(W.index) == S3, len(S3), '| missing', S3 - set(W.index), '| extra', set(W.index) - S3)
    fig, ax = plt.subplots(figsize=(2.0, 1.6))
    for _, r in W.iterrows(): ax.plot([0, 1], r.values, color='#BBBBBB', lw=.5, alpha=alpha, zorder=1)
    for i, k in enumerate(('w_pref', 'w_non')): ax.errorbar(i, W[k].mean(), yerr=W[k].sem(), fmt='o', ms=4.5, color=c, capsize=2, lw=1.2, zorder=3)
    ax.axhline(.5, color='k', ls='--', lw=.6)
    ax.text(.03, .97, f'pref. vs non-pref. {pstr(wsr(W.w_pref, W.w_non))}', transform=ax.transAxes, fontsize=FS_ANNOT, va='top')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['preferred', 'non-preferred'], fontsize=FS_TICK); ax.set_xlim(-.5, 1.5); ax.set_ylim(.2, 1.02)
    ax.set_ylabel('Within-task decoding acc.', fontsize=FS_LABEL); ax.set_xlabel('task (TD-only decoder)', fontsize=FS_LABEL)
    fit_panel(plt.gcf(), 'figure_s4', letter)
    plt.savefig(fig_dir + f'figs4_{letter}_td_pref_task_within_cd_{tag_of(name)}.svg', dpi=800, facecolor='white', edgecolor='none'); plt.close()
    print(f'  {letter} {SHORT[name]} [{PREF_DEF}, >= {MIN_N} neurons]: n = {len(W)} sessions; preferred {W.w_pref.mean():.3f} ± {W.w_pref.sem():.3f}, non-preferred {W.w_non.mean():.3f} ± {W.w_non.sem():.3f}, p = {wsr(W.w_pref, W.w_non):.2g}')

for name, (l3, lp) in {'Mouse PPC — choice': ('c', 'd'), 'Macaque FEF — hemifield': ('i', 'j')}.items():
    plot_three_point(C5, name, l3); plot_pref(T, name, lp)
out = assemble('figure_s4', panel_dir=fig_dir, out=fig_dir + 'figure_s4_PREVIEW_full.svg', verbose=False); print(out)
