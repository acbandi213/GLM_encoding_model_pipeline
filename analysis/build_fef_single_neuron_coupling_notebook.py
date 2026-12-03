#!/usr/bin/env python
"""Builds analysis/notebooks/old/FEF_single_neuron_coupling.ipynb (reads the finished GLM_single_neuron_coupling run).

    python analysis/build_fef_single_neuron_coupling_notebook.py
    jupyter nbconvert --to notebook --execute --inplace analysis/notebooks/old/FEF_single_neuron_coupling.ipynb
"""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'notebooks', 'old', 'FEF_single_neuron_coupling.ipynb')   # working notebooks live in notebooks/old/
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))

md(r"""
# Macaque FEF — single-neuron coupling between TI and TD units

**Question.** Which individual units help predict a FEF unit beyond the task — other units of its own snCCGP class, and does
it matter whether they prefer the same movement hemifield?

**Model (`GLM_single_neuron_coupling`).** Units = the Direction-class group used for snCCGP (base-GLM FDE > 0.05, lesion
class Direction, QC pass): 1,122 units on 46 probes, labelled TI / Int / TD by the snCCGP quartiles. Each unit is fitted
**alone** (Poisson, 40-ms bins) twice on the same held-out trials: `base` = task design; `full` = task design + **every other
labelled unit on the probe as its own predictor** (spike train × 4 causal lag bases over ~480 ms, one group-lasso group per
source unit). A unit never predicts itself, and units closer than 100 µm are not used as sources (shared mis-sorted spikes).

**Readout.** The fitted **coupling weight** of every target ← source pair = sum of the four lag weights (signed: positive =
the source's spikes raise the target's rate beyond what the task explains). *Same side* = the two units prefer the same
movement hemifield in **both** tasks (movement-locked d′, the data snCCGP was computed on); *opposite side* = opposite in
both. Every TI–TD pair is same-side in one task and opposite in the other, because TD units reverse their preference.
""")

code(r"""
import os, sys, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.stats import wilcoxon
warnings.filterwarnings('ignore')
ROOT = os.path.abspath('.')
while not os.path.isdir(os.path.join(ROOT, 'core')): ROOT = os.path.dirname(ROOT)   # repo root, wherever this notebook sits
if ROOT not in sys.path: sys.path.insert(0, ROOT)
import analysis.ti_td_noise_corr as NC
RES = '/Volumes/Akhil Data/Akhil/FEF_Data/model_results_v2/single_neuron_coupling'
# ── Plot style (as in Figure_3_analysis_plots.ipynb) ───────────────────────
rcParams['font.family']       = 'Arial'
rcParams['axes.spines.right'] = False
rcParams['axes.spines.top']   = False
rcParams['axes.labelsize']    = 7
rcParams['xtick.labelsize']   = 7
rcParams['ytick.labelsize']   = 7
rcParams['figure.dpi']        = 800
TI_COLOR, TD_COLOR, X_COLOR = '#333333', '#A0A0A0', '#D9B44A'
MK = {'S': 'o', 'Y': 's'}
fig_dir = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/figures/ti_td_coupling/'
os.makedirs(fig_dir, exist_ok=True)
pstr = lambda p: '***' if p < .001 else ('**' if p < .01 else ('*' if p < .05 else f'p={p:.2f}'))

E, T = pd.read_pickle(os.path.join(RES, 'edges.pkl')), pd.read_pickle(os.path.join(RES, 'targets.pkl'))
S = pd.read_csv(os.path.join(NC.CACHE, 'fef_side_movement_locked.csv'))[['probe', 'neuron_idx', 'd_sac', 'd_pur']]
for s in ('target', 'source'):
    E = E.merge(S.rename(columns={'neuron_idx': s, 'd_sac': f'ds_{s[0]}', 'd_pur': f'dp_{s[0]}'}), on=['probe', s], how='left')
same_sac, same_pur = np.sign(E.ds_t) == np.sign(E.ds_s), np.sign(E.dp_t) == np.sign(E.dp_s)
E['cong'] = np.where(same_sac & same_pur, 'same', np.where(~same_sac & ~same_pur, 'opposite', 'mixed'))
T['gain'] = T.fde_full - T.fde_base
print(f'{len(T):,} target units on {T.probe.nunique()} probes (monkey S {T[T.monkey == "S"].probe.nunique()}, Y {T[T.monkey == "Y"].probe.nunique()}) | '
      f'{len(E):,} target ← source weights | sources per target: median {T.n_src.median():.0f}')
print('every unit passed the FDE > 0.05 gate in the production base model (min %.3f)' % T.fde_base_bigbatch.min())
""")

md(r"""
## 1. What the fitted coupling looks like: one probe's weight matrix
Rows = target units, columns = source units, sorted TI → Int → TD and, inside each class, by preferred hemifield (left
then right). Red = the source's spikes raise the target's rate, blue = lower it. Same-class, same-side coupling appears as
warm squares on the diagonal; opposite-side coupling as the cooler squares next to them.
""")

code(r"""
probe = E.groupby('probe').size().idxmax(); e = E[E.probe == probe]
u = pd.concat([e[['target', 'cls_t', 'ds_t']].set_axis(['u', 'cls', 'd'], axis=1), e[['source', 'cls_s', 'ds_s']].set_axis(['u', 'cls', 'd'], axis=1)]).drop_duplicates('u')
u['c'] = pd.Categorical(u.cls, ['TI', 'Int', 'TD']).codes; u['right'] = u.d > 0
u = u.sort_values(['c', 'right', 'd']).reset_index(drop=True); pos = pd.Series(u.index, index=u.u)
M = np.full((len(u), len(u)), np.nan); M[pos[e.target].values, pos[e.source].values] = e.w_sum.values
fig, ax = plt.subplots(figsize=(2.6, 2.3)); v = np.nanpercentile(np.abs(M), 97)
im = ax.imshow(M, cmap='RdBu_r', vmin=-v, vmax=v, interpolation='nearest')
edges = np.cumsum([(u.cls == c).sum() for c in ('TI', 'Int', 'TD')])
for k in edges[:-1]: ax.axhline(k - .5, color='k', lw=.6); ax.axvline(k - .5, color='k', lw=.6)
for c, lo in zip(('TI', 'Int', 'TD'), np.r_[0, edges[:-1]]):
    k = lo + ((u.cls == c) & ~u.right).sum()
    ax.plot([k - .5, k - .5], [lo - .5, lo + (u.cls == c).sum() - .5], color='k', lw=.4, ls=':'); ax.plot([lo - .5, lo + (u.cls == c).sum() - .5], [k - .5, k - .5], color='k', lw=.4, ls=':')
mids = np.r_[0, edges[:-1]] + np.diff(np.r_[0, edges]) / 2
ax.set_xticks(mids); ax.set_xticklabels(['TI', 'Int', 'TD']); ax.set_yticks(mids); ax.set_yticklabels(['TI', 'Int', 'TD'])
ax.set_xlabel('Source unit'); ax.set_ylabel('Target unit'); ax.set_title(f'{probe}  (dotted = left | right preference)', fontsize=6)
cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.ax.tick_params(labelsize=5); cb.set_label('coupling weight', fontsize=6)
fig.tight_layout()
plt.savefig(fig_dir + 'fef_single_neuron_example_matrix.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

md(r"""
## 2. Every unit: coupling from its own class (same side) vs from the other class
One dot = one target unit. x = its mean coupling weight from **same-side units of its own class**, y = its mean weight from
units of the **other class**. Below the diagonal = coupled more strongly to its own kind.
(These axes are coupling weights, not FDE — every unit shown passed the FDE gate.)
""")

code(r"""
def per_target(E):
    rows = {}
    for cls, other in (('TI', 'TD'), ('TD', 'TI')):
        e = E[E.cls_t == cls]
        rows[cls] = pd.DataFrame({'own_same': e[(e.cls_s == cls) & (e.cong == 'same')].groupby(['probe', 'monkey', 'target']).w_sum.mean(),
                                  'own_opp': e[(e.cls_s == cls) & (e.cong == 'opposite')].groupby(['probe', 'monkey', 'target']).w_sum.mean(),
                                  'other': e[e.cls_s == other].groupby(['probe', 'monkey', 'target']).w_sum.mean()})
    return rows
PT = per_target(E)
fig, axes = plt.subplots(1, 2, figsize=(4.4, 2))
for ax, cls, color in ((axes[0], 'TI', TI_COLOR), (axes[1], 'TD', TD_COLOR)):
    other = 'TD' if cls == 'TI' else 'TI'; d = PT[cls][['own_same', 'other']].dropna()
    lo, hi = np.percentile(d.values, 1), np.percentile(d.values, 99)
    ax.scatter(d.own_same, d.other, color=color, s=2.5, alpha=0.45, rasterized=True)
    ax.plot([lo, hi], [lo, hi], 'k--', lw=0.8); ax.axhline(0, color='#999999', lw=.5); ax.axvline(0, color='#999999', lw=.5)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
    ax.set_xlabel(f'Coupling from same-side {cls} units', fontsize=7); ax.set_ylabel(f'Coupling from {other} units', fontsize=7)
    ax.set_title(f'{cls} units  (n={len(d):,})', fontsize=7)
    frac, p = (d.own_same > d.other).mean(), wilcoxon(d.own_same, d.other)[1]
    ax.text(0.97, 0.03, f'{frac*100:.0f}% below diag' + ('' if p < 0.001 else f'\np={p:.2e}'), ha='right', va='bottom', transform=ax.transAxes, fontsize=6)
    print(f'{cls} units: same-side own class {d.own_same.mean():+.4f} vs other class {d.other.mean():+.4f} | own larger in {frac*100:.0f}% of {len(d)} units | Wilcoxon p={p:.1e}')
fig.tight_layout()
plt.savefig(fig_dir + 'fef_single_neuron_own_vs_other_scatter.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

md(r"""
## 3. Per probe: coupling by source type
Bars = mean over probes (one dot per probe; circles monkey S, squares monkey Y) of the per-target mean coupling weight from
same-side units of the own class, opposite-side units of the own class, and units of the other class.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(3.6, 1.8), sharey=True); rng = np.random.default_rng(3)
for ax, cls in ((axes[0], 'TI'), (axes[1], 'TD')):
    other = 'TD' if cls == 'TI' else 'TI'
    q = PT[cls].groupby(level=['probe', 'monkey']).mean().dropna()
    cols = [('own_same', TI_COLOR if cls == 'TI' else TD_COLOR, .9), ('own_opp', TI_COLOR if cls == 'TI' else TD_COLOR, .4), ('other', X_COLOR, .9)]
    for xi, (c, color, a) in enumerate(cols):
        v = q[c].values
        ax.bar(xi, v.mean(), yerr=v.std() / np.sqrt(len(v)), width=.6, color=color, alpha=a, error_kw=dict(elinewidth=1, capsize=3, ecolor='#333333'), zorder=2)
        for mk in ('S', 'Y'):
            k = q.index.get_level_values('monkey') == mk
            ax.scatter(xi + rng.uniform(-.15, .15, k.sum()), v[k], color='#222222', s=6, alpha=.45, marker=MK[mk], zorder=3, linewidths=0)
    top = np.percentile(q.values, 97)
    for (a, b), h in (((0, 1), 1.0), ((0, 2), 1.18)):
        p = wilcoxon(q[cols[a][0]], q[cols[b][0]])[1]
        ax.plot([a, a, b, b], [top * h, top * (h + .03), top * (h + .03), top * h], lw=.7, color='k'); ax.text((a + b) / 2, top * (h + .03), pstr(p), ha='center', va='bottom', fontsize=5)
    ax.axhline(0, color='#555555', lw=.6, ls='--'); ax.set_ylim(np.percentile(q.values, 1) * 1.3, top * 1.4)
    ax.set_xticks(range(3)); ax.set_xticklabels([f'{cls}\nsame side', f'{cls}\nopp. side', f'{other}'], fontsize=6); ax.set_title(f'{cls} targets  (n={len(q)} probes)', fontsize=7)
    print(f'{cls} targets, per probe (n={len(q)}; S {sum(q.index.get_level_values("monkey") == "S")}, Y {sum(q.index.get_level_values("monkey") == "Y")}): ' +
          '  '.join(f'{c} {q[c].mean():+.4f}' for c, _, _ in cols) +
          f' | same > opposite in {np.mean(q.own_same > q.own_opp)*100:.0f}% (p={wilcoxon(q.own_same, q.own_opp)[1]:.1e}) | same > other class in {np.mean(q.own_same > q.other)*100:.0f}% (p={wilcoxon(q.own_same, q.other)[1]:.1e})')
axes[0].set_ylabel('Coupling weight', fontsize=7)
fig.tight_layout()
plt.savefig(fig_dir + 'fef_single_neuron_bars.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

md(r"""
## 4. How much does coupling add overall?
Total coupling gain = FDE(task + all other units) − FDE(task), both fitted for that unit alone on the same held-out trials.
""")

code(r"""
fig, ax = plt.subplots(figsize=(1.9, 1.7)); rng = np.random.default_rng(0)
for xi, (c, color) in enumerate((('TI', TI_COLOR), ('Int', '#BBBBBB'), ('TD', TD_COLOR))):
    v = T[T.cls == c].groupby('probe').gain.mean().values
    ax.bar(xi, v.mean(), yerr=v.std() / np.sqrt(len(v)), width=.6, color=color, alpha=.85, error_kw=dict(elinewidth=1, capsize=3, ecolor='#333333'), zorder=2)
    ax.scatter(xi + rng.uniform(-.15, .15, len(v)), v, color='#222222', s=5, alpha=.4, zorder=3)
    g = T[T.cls == c]; print(f'{c}: n={len(g)} units | base FDE {g.fde_base.mean():.3f} | coupling gain {g.gain.mean():+.4f} (median {g.gain.median():+.4f}, > 0 in {np.mean(g.gain > 0)*100:.0f}% of units)')
ax.set_xticks(range(3)); ax.set_xticklabels(['TI', 'Int', 'TD']); ax.set_ylabel('Coupling gain (ΔFDE)', fontsize=7); ax.set_ylim(0, np.percentile(T.groupby('probe').gain.mean(), 97) * 1.2)
fig.tight_layout()
plt.savefig(fig_dir + 'fef_single_neuron_total_gain.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

md(r"""
## 5. Caveat that belongs with this figure
TD units in FEF reverse their preferred hemifield between saccades and pursuit, so **every TI–TD pair is same-side in one
task and opposite-side in the other**. This model has one set of weights for both tasks, so "other class" is also
"congruent half the time". A unit's mean of its same-side and opposite-side own-class weights is the fair yardstick for
that; it is printed below next to the other-class weight. The class effect that survives this is small in this pooled-task
model — the clean cross-class evidence is the per-task noise-correlation analysis (`TI_TD_noise_correlations.ipynb` §8),
and a task-specific coupling fit is the way to get it from the GLM.
""")

code(r"""
for cls in ('TI', 'TD'):
    d = PT[cls].dropna(); half = (d.own_same + d.own_opp) / 2
    print(f'{cls} units (n={len(d)}): mean of same- and opposite-side own-class weights {half.mean():+.4f} vs other-class weight {d.other.mean():+.4f} | '
          f'own larger in {np.mean(half > d.other)*100:.0f}% | p={wilcoxon(half, d.other)[1]:.2f}')
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
nbf.write(nb, OUT)
print('wrote', OUT)
