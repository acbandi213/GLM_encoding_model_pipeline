#!/usr/bin/env python
"""Builds analysis/notebooks/old/TI_TD_side_coupling_mouse.ipynb (reads the finished GLM_ti_td_side_coupling runs).

    python analysis/build_ti_td_side_coupling_notebook.py
    jupyter nbconvert --to notebook --execute --inplace analysis/notebooks/old/TI_TD_side_coupling_mouse.ipynb
"""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'notebooks', 'old', 'TI_TD_side_coupling_mouse.ipynb')   # working notebooks live in notebooks/old/
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))

md(r"""
# Mouse PPC — side-matched single-neuron coupling between TI and TD neurons

**Question.** Is a TI neuron explained better by other TI neurons that prefer the **same choice side** than by TI neurons
preferring the other side, by TD neurons, or by equally well-driven neurons outside the Choice class? Do TD neurons show
the same for TD sources?

**Model (`GLM_ti_td_side_coupling`).** Neurons = the Choice class used for snCCGP (base-GLM FDE > 0.10, lesion class
Choice), labelled TI / Int / TD by the snCCGP quartiles; side = sign of the choice d′. TI-left, TI-right, TD-left and
TD-right are each split in half: one half are **sources**, the other half **targets**, then swapped — a neuron never
predicts itself. Five source blocks of the **same size** (3–10 neurons; median 8): the four side × class groups and a
**control** block of non-Choice neurons matched to the TI sources on base FDE. Predictors are single neurons (activity ×
4 causal lag bases). Per fold, six fits on identical held-out trials: `base` (task only, same target batch) and one per
block. **Coupling gain = FDE(task + block) − FDE(task).** For a target, *same-side TI* is the TI block of its own
preferred side, and so on. Targets: held-out TI and TD neurons, all Int neurons, and FDE-matched control neurons.

**Controls run.** (i) *Residual sources* (10 sessions): predictors built from the sources' residuals (activity − task
model), so they carry no task signal. (ii) *Label shuffle* (10 sessions): TI/TD labels permuted within each side.
""")

code(r"""
import os, sys, pickle, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.stats import wilcoxon
warnings.filterwarnings('ignore')
ROOT = os.path.abspath('.')
while not os.path.isdir(os.path.join(ROOT, 'core')): ROOT = os.path.dirname(ROOT)   # repo root, wherever this notebook sits
if ROOT not in sys.path: sys.path.insert(0, ROOT)
from core.session_pipeline import BASE_DATA_PATH
from config.session_registry import PPC_AVC
# ── Plot style (as in Figure_3_analysis_plots.ipynb) ───────────────────────
rcParams['font.family']       = 'Arial'
rcParams['axes.spines.right'] = False
rcParams['axes.spines.top']   = False
rcParams['axes.labelsize']    = 7
rcParams['xtick.labelsize']   = 7
rcParams['ytick.labelsize']   = 7
rcParams['figure.dpi']        = 800
TI_COLOR, TD_COLOR, CTL_COLOR = '#333333', '#A0A0A0', '#D9B44A'
BLK = [('sTI', 'TI\nsame', TI_COLOR, .9), ('oTI', 'TI\nopp.', TI_COLOR, .4), ('sTD', 'TD\nsame', TD_COLOR, .9), ('oTD', 'TD\nopp.', TD_COLOR, .4), ('CTL', 'control', CTL_COLOR, .9)]
fig_dir = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/figures/ti_td_coupling/'
os.makedirs(fig_dir, exist_ok=True)
pstr = lambda p: '***' if p < .001 else ('**' if p < .01 else ('*' if p < .05 else f'p={p:.2f}'))

def load(model_dir):
    rows = []
    for m, ds in PPC_AVC.items():
        for d in ds:
            p = os.path.join(BASE_DATA_PATH, m, d, model_dir, 'side_session.pkl')
            if not os.path.exists(p): continue
            with open(p, 'rb') as f: S = pickle.load(f)
            n = len(S['target_idx']); r = pd.DataFrame({k: v for k, v in S.items() if isinstance(v, np.ndarray) and v.ndim == 1 and len(v) == n})
            r['unit'], r['animal'] = f'{m}_{d}', m; rows.append(r)
    if not rows: return None
    T = pd.concat(rows, ignore_index=True)
    for k, _, _, _ in BLK: T['g_' + k] = T['fde_' + k] - T['fde_base']
    T['near'] = T[[c for c in T.columns if c.startswith('near_')]].any(axis=1)
    num = [c for c in T.columns if c.startswith(('g_', 'fde_'))] + ['n_block', 'snCCGP', 'sn_within', 'dprime', 'near']
    return T.groupby(['unit', 'animal', 'target_idx', 'target_cls'], as_index=False)[num].mean()      # Int / control targets: mean of the two folds

MAIN, RESID, NULL = load('GLM_ti_td_side_results'), load('GLM_ti_td_side_resid_results'), load('GLM_ti_td_side_null_results')
for name, T in (('main', MAIN), ('residual sources', RESID), ('label shuffle', NULL)):
    if T is not None: print(f'{name}: {T.unit.nunique()} sessions, {T.animal.nunique()} mice | targets ' + ', '.join(f'{c} {int((T.target_cls == c).sum()):,}' for c in ('TI', 'Int', 'TD', 'CTL')) +
                            f' | block size median {T.groupby("unit").n_block.first().median():.0f} ({T.n_block.min():.0f}–{T.n_block.max():.0f})')
print('every target passed the FDE > 0.10 gate in the production base model' if MAIN.fde_uni.min() > 0.1 else f'min production base FDE {MAIN.fde_uni.min():.3f}')
""")

md(r"""
## 1. Every neuron: explained with same-side TI coupling vs with same-side TD coupling
One dot = one target neuron; axes are **total FDE** of the two coupling models (every neuron is above the 0.10 gate).
Below the diagonal = better explained by same-side TI neurons.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(4.4, 2))
for ax, cls, color in ((axes[0], 'TI', TI_COLOR), (axes[1], 'TD', TD_COLOR)):
    sub = MAIN.loc[MAIN.target_cls == cls, ['fde_sTI', 'fde_sTD']].dropna()
    ax.scatter(sub.fde_sTI, sub.fde_sTD, color=color, s=1.5, alpha=0.3, rasterized=True)
    ax.plot([0, 1], [0, 1], 'k--', lw=0.8); ax.set_xlim(0.1, 0.8); ax.set_ylim(0.1, 0.8); ax.set_aspect('equal')
    ax.set_xlabel('FDE$_{TI}$ (base + same-side TI coupling)', fontsize=6.5); ax.set_ylabel('FDE$_{TD}$ (base + same-side TD coupling)', fontsize=6.5)
    ax.set_title(f'{cls} neurons  (n={len(sub):,})', fontsize=7)
    frac, p = (sub.fde_sTI > sub.fde_sTD).mean(), wilcoxon(sub.fde_sTI, sub.fde_sTD)[1]
    ax.text(0.97, 0.03, f'{frac*100:.0f}% below diag' + ('' if p < 0.001 else f'\np={p:.2e}'), ha='right', va='bottom', transform=ax.transAxes, fontsize=6)
    print(f'{cls} neurons: {frac*100:.1f}% better explained by same-side TI than same-side TD coupling (n={len(sub):,}, Wilcoxon p={p:.1e})')
fig.tight_layout()
plt.savefig(fig_dir + 'mouse_side_fde_sTI_vs_sTD.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

md(r"""
## 2. Coupling gain per session, by source block
One dot = one session. Dark = same side as the target, light = opposite side, ochre = FDE-matched control neurons.
""")

code(r"""
def sess(T, cls, min_block=0, drop_near=False):
    t = T[(T.target_cls == cls) & (T.n_block >= min_block)]
    if drop_near: t = t[~t.near.astype(bool)]
    return t.groupby(['unit', 'animal'])[['g_' + k for k, _, _, _ in BLK]].mean().dropna()

def bars(T, classes, fname, title=''):
    fig, axes = plt.subplots(1, len(classes), figsize=(1.9 * len(classes), 1.8), sharey=True); rng = np.random.default_rng(42)
    for ax, cls in zip(np.atleast_1d(axes), classes):
        s = sess(T, cls)
        for xi, (k, lab, color, a) in enumerate(BLK):
            v = s['g_' + k].values
            ax.bar(xi, v.mean(), yerr=v.std() / np.sqrt(len(v)), width=.62, color=color, alpha=a, error_kw=dict(elinewidth=1, capsize=2.5, ecolor='#333333'), zorder=2)
            ax.scatter(xi + rng.uniform(-.14, .14, len(v)), v, color='#222222', s=4, alpha=.4, zorder=3, linewidths=0)
        ax.axhline(0, color='#555555', lw=.6, ls='--'); ax.set_xticks(range(5)); ax.set_xticklabels([b[1] for b in BLK], fontsize=5.5)
        ax.set_title(f'{cls if cls != "CTL" else "Control"} targets (n={len(s)}){title}', fontsize=6.5)
    np.atleast_1d(axes)[0].set_ylabel('Coupling gain (ΔFDE)', fontsize=7)
    fig.tight_layout(); plt.savefig(fig_dir + fname + '.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.show()

def report(T, tag, **kw):
    for cls, tests in (('TI', (('sTI', 'oTI'), ('sTI', 'sTD'), ('sTI', 'CTL'))), ('TD', (('sTD', 'oTD'), ('sTD', 'sTI'), ('sTD', 'CTL'))),
                       ('Int', (('sTI', 'sTD'),)), ('CTL', (('sTI', 'CTL'), ('sTI', 'sTD')))):
        s = sess(T, cls, **kw)
        if len(s) < 6: continue
        print(f'[{tag}] {cls} targets (n={len(s)} sessions): ' + '  '.join(f'{k} {s["g_" + k].mean():+.4f}' for k, _, _, _ in BLK))
        for a, b in tests:
            print(f'       {a} vs {b}: {a} larger in {np.mean(s["g_" + a] > s["g_" + b])*100:.0f}% of sessions, p={wilcoxon(s["g_" + a], s["g_" + b])[1]:.1e}')

bars(MAIN, ['TI', 'TD'], 'mouse_side_gain_bars_TI_TD')
bars(MAIN, ['Int', 'CTL'], 'mouse_side_gain_bars_Int_CTL')
report(MAIN, 'main')
d = sess(MAIN, 'TI'); print('\nper mouse, TI targets, same-side TI − same-side TD: ' + ', '.join(f'{a} {v:+.4f} (n={n})' for a, (v, n) in (d.g_sTI - d.g_sTD).groupby('animal').agg(['mean', 'count']).iterrows()))
""")

md(r"""
## 3. Robustness of the main run
(a) only sessions with at least 4 neurons per block; (b) targets with any source neuron within 20 px removed (shared
neuropil); (c) graded version — the same-side TI minus same-side TD gain against the neuron's snCCGP.
""")

code(r"""
report(MAIN, 'block size >= 4', min_block=4)
report(MAIN, 'no source within 20 px', drop_near=True)
print(f'targets with a source within 20 px: {MAIN.near.astype(bool).mean()*100:.1f}%')
fig, ax = plt.subplots(figsize=(2.2, 1.8)); d = MAIN[MAIN.target_cls.isin(['TI', 'Int', 'TD'])].dropna(subset=['snCCGP']); pref = d.g_sTI - d.g_sTD
ax.scatter(d.snCCGP, pref, s=1, alpha=.15, color='#888888', rasterized=True); q = pd.qcut(d.snCCGP, 10); g = pref.groupby(q)
ax.errorbar(d.snCCGP.groupby(q).mean(), g.mean(), yerr=g.sem(), color='k', lw=1, marker='o', ms=2.5)
ax.axhline(0, color='#555555', lw=.7, ls='--'); ax.axvline(.5, color='#555555', lw=.7, ls=':'); ax.set_ylim(*np.percentile(pref, [1, 99]))
ax.set_xlabel('snCCGP'); ax.set_ylabel('Same-side TI gain −\nsame-side TD gain (ΔFDE)', fontsize=6.5)
print(f'Spearman(snCCGP, same-side TI − same-side TD gain) = {d.snCCGP.corr(pref, method="spearman"):+.3f} (n={len(d):,})')
fig.tight_layout(); plt.savefig(fig_dir + 'mouse_side_preference_vs_snCCGP.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.show()
""")

md(r"""
## 4. Control: sources stripped of all task signal
Same blocks, but each source neuron's predictor is its **residual** (activity minus the task model's prediction). If the
main result were only shared choice signal leaking through an imperfect task model, it would vanish here.
Left = main run restricted to the same sessions, right = residual sources.
""")

code(r"""
if RESID is not None:
    same = MAIN[MAIN.unit.isin(RESID.unit.unique())]
    for T, tag, fname in ((same, '  main', 'mouse_side_gain_bars_main_subset'), (RESID, '  residual sources', 'mouse_side_gain_bars_residual_sources')):
        bars(T, ['TI', 'TD'], fname, title=tag)
    report(same, 'main, same sessions'); report(RESID, 'residual sources')
""")

md(r"""
## 5. Control: shuffled labels
TI / TD labels permuted among the neurons of each side, then the identical pipeline. Same-side > opposite-side should
survive (side is kept); the TI-vs-TD difference should not.
""")

code(r"""
if NULL is not None:
    bars(NULL, ['TI', 'TD'], 'mouse_side_gain_bars_label_shuffle', title='  shuffled')
    report(NULL, 'label shuffle')
    a, b = sess(MAIN[MAIN.unit.isin(NULL.unit.unique())], 'TI'), sess(NULL, 'TI')
    print(f'\nsame-side TI − same-side TD on TI targets: real {np.mean(a.g_sTI - a.g_sTD):+.4f} vs shuffled "TI" {np.mean(b.g_sTI - b.g_sTD):+.4f}  ({len(b)} sessions)')
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
nbf.write(nb, OUT)
print('wrote', OUT)
