#!/usr/bin/env python
"""Builds analysis/notebooks/old/TI_TD_coupling.ipynb (TI/TD subpopulation coupling, mouse PPC + macaque FEF).

    python analysis/build_ti_td_coupling_notebook.py
    jupyter nbconvert --to notebook --execute --inplace analysis/notebooks/old/TI_TD_coupling.ipynb
"""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'notebooks', 'old', 'TI_TD_coupling.ipynb')   # working notebooks live in notebooks/old/
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))

md(r"""
# TI / TD subpopulation coupling — mouse PPC and macaque FEF

**Question.** Are task-invariant (TI) and task-dependent (TD) neurons separate ensembles — does a TI neuron's activity get
explained better by *other TI neurons* than by TD neurons, and a TD neuron's better by *other TD neurons*?

**Method.** TI / TD = top / bottom quartile of single-neuron CCGP within the Choice (mouse) or Direction (FEF) class, as in
`Updated_Figure_4`. For every target neuron we compare three encoding models scored on the same held-out trials:
the behaviour-only base model, base + 5 PCs of a **TI source** population, and base + 5 PCs of a **TD source** population.
A neuron is never part of the population that predicts it (mouse: split-half of each class, sources = one half, targets =
the other; FEF: per-target leave-one-out within a hemisphere), and the two source populations always contain the same
number of neurons. Coupling gain = FDE(base + source) − FDE(base).

**How to read the plots.** In the scatters each dot is one neuron: x = how well it is explained with TI coupling, y = with
TD coupling. Dots *below* the diagonal are better explained by TI neurons. The ensemble prediction is TI neurons below the
diagonal and TD neurons above it. In the bars each dot is one session (mouse) or probe (FEF).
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
FEF_FITS = '/Volumes/Akhil Data/Akhil/FEF_Data/model_results_v2/fits'
# ── Plot style (as in Figure_3_analysis_plots.ipynb) ───────────────────────
rcParams['font.family']       = 'Arial'
rcParams['axes.spines.right'] = False
rcParams['axes.spines.top']   = False
rcParams['axes.labelsize']    = 7
rcParams['xtick.labelsize']   = 7
rcParams['ytick.labelsize']   = 7
rcParams['figure.dpi']        = 800
TI_COLOR, TD_COLOR = '#333333', '#A0A0A0'
fig_dir = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/figures/ti_td_coupling/'
os.makedirs(fig_dir, exist_ok=True)
pstr = lambda p: '***' if p < .001 else ('**' if p < .01 else ('*' if p < .05 else f'p={p:.2f}'))
""")

md("## Load the fits\nWhatever is on disk is loaded, so the notebook can be re-run while the batch is still going.")

code(r"""
def load_mouse(model_dir='GLM_ti_td_split_results', prefix='titd_s0'):
    rows = []
    for mouse, dates in PPC_AVC.items():
        for date in dates:
            p = os.path.join(BASE_DATA_PATH, mouse, date, model_dir, f'{prefix}_session.pkl')
            if not os.path.exists(p): continue
            with open(p, 'rb') as f: S = pickle.load(f)
            n = len(S['target_idx'])
            r = pd.DataFrame({k: v for k, v in S.items() if isinstance(v, np.ndarray) and v.ndim == 1 and len(v) == n})
            r['animal'], r['unit'] = mouse, f'{mouse}_{date}'
            rows.append(r)
    if not rows: return None
    df = pd.concat(rows, ignore_index=True)
    num = [c for c in df.columns if c.startswith('fde_')] + ['snCCGP', 'sn_within', 'cpi', 'n_src']
    # Int neurons are targets in both folds -> one row per neuron (mean of the two folds)
    return df.groupby(['animal', 'unit', 'target_idx', 'target_cls'], as_index=False)[num].mean()

def load_fef():
    rows = []
    for key in sorted(os.listdir(FEF_FITS)) if os.path.isdir(FEF_FITS) else []:
        p = os.path.join(FEF_FITS, key, 'GLM_ti_td_loo_results', 'ti_td_loo_probe.pkl')
        if not os.path.exists(p): continue
        with open(p, 'rb') as f: t = pickle.load(f)['table']
        rows.append(t.rename(columns={'probe': 'unit', 'neuron_idx': 'target_idx', 'monkey': 'animal'}))
    return pd.concat(rows, ignore_index=True) if rows else None

DATA = {'Mouse PPC': load_mouse(), 'Macaque FEF': load_fef()}
NULL = load_mouse('GLM_ti_td_split_null_results', 'titd_null_s0')
for sp_, d in DATA.items():
    if d is None: print(f'{sp_}: nothing on disk yet'); continue
    d['gain_ti'], d['gain_td'] = d.fde_ti - d.fde_base, d.fde_td - d.fde_base
    print(f'{sp_}: {d.unit.nunique()} sessions/probes, {d.animal.nunique()} animals | targets ' +
          ', '.join(f'{c} {int((d.target_cls == c).sum()):,}' for c in ('TI', 'TD', 'Int')))
if NULL is not None: NULL['gain_ti'], NULL['gain_td'] = NULL.fde_ti - NULL.fde_base, NULL.fde_td - NULL.fde_base
""")

md(r"""
## 1. Every neuron: explained with TI coupling vs with TD coupling
Left = TI neurons, right = TD neurons. Below the diagonal = better explained by the TI population.
""")

for sp_, tag, lim in (('Mouse PPC', 'mouse', (0.1, 0.8)), ('Macaque FEF', 'fef', (0.05, 0.6))):
    code(rf"""
df = DATA['{sp_}']
if df is not None:
    fig, axes = plt.subplots(1, 2, figsize=(4.4, 2))
    for ax, cls, color in ((axes[0], 'TI', TI_COLOR), (axes[1], 'TD', TD_COLOR)):
        sub = df.loc[df.target_cls == cls, ['fde_ti', 'fde_td']].dropna()
        ax.scatter(sub.fde_ti, sub.fde_td, color=color, s=1.5, alpha=0.3, rasterized=True)
        ax.plot([0, 1], [0, 1], 'k--', lw=0.8)
        ax.set_xlim{lim}; ax.set_ylim{lim}; ax.set_aspect('equal')
        ax.set_xlabel('FDE$_{{TI}}$ (base + TI coupling)', fontsize=7)
        ax.set_ylabel('FDE$_{{TD}}$ (base + TD coupling)', fontsize=7)
        ax.set_title(f'{{cls}} neurons  (n={{len(sub):,}})', fontsize=7)
        frac = (sub.fde_ti > sub.fde_td).mean(); p = wilcoxon(sub.fde_ti.values, sub.fde_td.values)[1]
        ax.text(0.97, 0.03, f'{{frac*100:.0f}}% below diag' + ('' if p < 0.001 else f'\np={{p:.2e}}'),
                ha='right', va='bottom', transform=ax.transAxes, fontsize=6)
        print(f'{sp_} {{cls}} neurons: {{frac*100:.1f}}% below the diagonal (better explained by TI), Wilcoxon p={{p:.2e}}, n={{len(sub):,}}')
    fig.tight_layout()
    plt.savefig(fig_dir + 'fde_TI_vs_TD_both_{tag}.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.show()
""")

md(r"""
### Same scatter on the coupling gain itself
When the coupling gain is small next to a neuron's total FDE (FEF: ~0.01 vs 0.05–0.6) every dot hugs the diagonal above.
Subtracting each neuron's base FDE leaves only what the coupling added: x = gain from TI sources, y = gain from TD sources.
""")

for sp_, tag in (('Mouse PPC', 'mouse'), ('Macaque FEF', 'fef')):
    code(rf"""
df = DATA['{sp_}']
if df is not None:
    fig, axes = plt.subplots(1, 2, figsize=(4.4, 2))
    sub_all = df.loc[df.target_cls.isin(['TI', 'TD']), ['gain_ti', 'gain_td']].dropna()
    lo, hi = np.percentile(sub_all.values, 1), np.percentile(sub_all.values, 99)
    for ax, cls, color in ((axes[0], 'TI', TI_COLOR), (axes[1], 'TD', TD_COLOR)):
        sub = df.loc[df.target_cls == cls, ['gain_ti', 'gain_td']].dropna()
        ax.scatter(sub.gain_ti, sub.gain_td, color=color, s=2.5, alpha=0.4, rasterized=True)
        ax.plot([lo, hi], [lo, hi], 'k--', lw=0.8); ax.axhline(0, color='#999999', lw=0.5); ax.axvline(0, color='#999999', lw=0.5)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
        ax.set_xlabel('ΔFDE from TI coupling', fontsize=7); ax.set_ylabel('ΔFDE from TD coupling', fontsize=7)
        ax.set_title(f'{{cls}} neurons  (n={{len(sub):,}})', fontsize=7)
        ax.text(0.97, 0.03, f'{{(sub.gain_ti > sub.gain_td).mean()*100:.0f}}% below diag', ha='right', va='bottom', transform=ax.transAxes, fontsize=6)
    fig.tight_layout()
    plt.savefig(fig_dir + 'gain_TI_vs_TD_both_{tag}.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.show()
""")

md(r"""
## 2. Coupling gain per session: TI source vs TD source
Bars = mean over sessions (mouse) or probes (FEF) of the per-neuron gain ΔFDE; one dot per session / probe; Wilcoxon across them.
""")

for sp_, tag in (('Mouse PPC', 'mouse'), ('Macaque FEF', 'fef')):
    code(rf"""
df = DATA['{sp_}']
if df is not None:
    fig, axes = plt.subplots(1, 2, figsize=(3.0, 1.5), sharey=True)
    rng = np.random.default_rng(42)
    for ax, cls in ((axes[0], 'TI'), (axes[1], 'TD')):
        sess = df[df.target_cls == cls].groupby('unit')[['gain_ti', 'gain_td']].mean().dropna()
        for xi, (col, color) in enumerate((('gain_ti', TI_COLOR), ('gain_td', TD_COLOR))):
            vals = sess[col].values
            ax.bar(xi, vals.mean(), yerr=vals.std() / np.sqrt(len(vals)), width=0.55, color=color, alpha=0.85,
                   error_kw=dict(elinewidth=1.2, capsize=4, ecolor='#333333'), zorder=2)
            ax.scatter(xi + rng.uniform(-0.12, 0.12, len(vals)), vals, color='#222222', s=8, alpha=0.5, zorder=3)
        ax.axhline(0, color='#555555', lw=1, ls='--', alpha=0.8)
        ax.set_xticks([0, 1]); ax.set_xticklabels(['TI − base', 'TD − base'], fontsize=7)
        ax.set_title(f'{{cls}} neurons', fontsize=7)
        p = wilcoxon(sess.gain_ti, sess.gain_td)[1] if len(sess) >= 6 else np.nan
        y_top = np.nanmax(sess.values) * 1.08
        ax.plot([0, 0, 1, 1], [y_top, y_top * 1.02, y_top * 1.02, y_top], lw=0.8, color='k')
        ax.text(0.5, y_top * 1.02, pstr(p) if np.isfinite(p) else f'n={{len(sess)}}', ha='center', va='bottom', fontsize=5.5)
        print(f'{sp_} {{cls}} neurons: ΔFDE(TI−base)={{sess.gain_ti.mean():.4f}}±{{sess.gain_ti.sem():.4f}}  '
              f'ΔFDE(TD−base)={{sess.gain_td.mean():.4f}}±{{sess.gain_td.sem():.4f}}  n={{len(sess)}}  p={{p:.3e}}')
    axes[0].set_ylabel('Mean ΔFDE', fontsize=7)
    fig.tight_layout()
    plt.savefig(fig_dir + 'coupling_gain_bars_{tag}.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.show()
""")

md(r"""
## 3. The ensemble statistic: own-class minus other-class coupling
For every session / probe: **interaction** = (TI←TI − TI←TD) + (TD←TD − TD←TI). Positive = each class is better explained by
its own kind. This cancels anything that makes one source population a better predictor of *everyone* (signal strength, size).
The label-shuffle control re-partitions the same neurons at random and should sit at zero.
""")

code(r"""
def block(d):
    g = d[d.target_cls.isin(['TI', 'TD'])].groupby(['unit', 'animal', 'target_cls'])[['gain_ti', 'gain_td']].mean().unstack('target_cls').dropna()
    out = pd.DataFrame({'TI_own': g[('gain_ti', 'TI')], 'TI_other': g[('gain_td', 'TI')],
                        'TD_own': g[('gain_td', 'TD')], 'TD_other': g[('gain_ti', 'TD')]})
    out['interaction'] = (out.TI_own - out.TI_other) + (out.TD_own - out.TD_other)
    out['self_asym'] = out.TI_own - out.TD_own
    return out.reset_index()

BLOCKS = {k: block(d) for k, d in DATA.items() if d is not None}
if NULL is not None: BLOCKS['Mouse PPC — label shuffle'] = block(NULL)
for k, b in BLOCKS.items():
    print(f'\n{k}  ({len(b)} sessions/probes)')
    print(b[['TI_own', 'TI_other', 'TD_own', 'TD_other', 'interaction', 'self_asym']].mean().round(4).to_string())
    if len(b) >= 6:
        for c, lab in (('interaction', 'own > other (interaction)'), ('self_asym', 'TI-self > TD-self')):
            print(f'  {lab}: {np.mean(b[c] > 0)*100:.0f}% of sessions, Wilcoxon p={wilcoxon(b[c])[1]:.2e}')
        print('  per animal (interaction):', b.groupby('animal').interaction.agg(['mean', 'count']).round(4).to_dict('index'))

keys = list(BLOCKS)
fig, ax = plt.subplots(figsize=(0.9 + 0.8 * len(keys), 1.6)); rng = np.random.default_rng(0)
for xi, k in enumerate(keys):
    v = BLOCKS[k].interaction.values; c = '#D9B44A' if 'shuffle' in k else ('#1E86B5' if 'FEF' in k else '#333333')
    ax.bar(xi, v.mean(), yerr=v.std() / np.sqrt(len(v)) if len(v) > 1 else 0, width=0.55, color=c, alpha=0.85,
           error_kw=dict(elinewidth=1.2, capsize=4, ecolor='#333333'), zorder=2)
    ax.scatter(xi + rng.uniform(-0.12, 0.12, len(v)), v, color='#222222', s=8, alpha=0.5, zorder=3)
ax.axhline(0, color='#555555', lw=1, ls='--'); ax.set_xticks(range(len(keys)))
ax.set_xticklabels([k.replace(' — ', '\n') for k in keys], fontsize=6); ax.set_ylabel('Own − other coupling\n(interaction, ΔFDE)', fontsize=7)
fig.tight_layout()
plt.savefig(fig_dir + 'interaction_by_species.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

md(r"""
## 4. Graded version: coupling preference against the generalization index
x = a neuron's snCCGP (how well its choice/direction code transfers across contexts); y = TI-source gain minus TD-source gain.
If the classes are ends of one continuum of ensemble membership, the preference should rise smoothly with snCCGP
(Intermediate neurons, which are never sources, fill in the middle in the mouse).
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(4.4, 1.8))
for ax, (k, d) in zip(axes, DATA.items()):
    ax.set_title(k, fontsize=7)
    if d is None: continue
    d = d.dropna(subset=['snCCGP', 'gain_ti', 'gain_td']); pref = d.gain_ti - d.gain_td
    ax.scatter(d.snCCGP, pref, s=1.2, alpha=0.2, color='#888888', rasterized=True)
    q = pd.qcut(d.snCCGP, min(10, max(3, len(d) // 30)), duplicates='drop'); g = pref.groupby(q)
    ax.errorbar(d.snCCGP.groupby(q).mean(), g.mean(), yerr=g.sem(), color='k', lw=1, marker='o', ms=2.5)
    ax.axhline(0, color='#555555', lw=0.8, ls='--'); ax.axvline(0.5, color='#555555', lw=0.8, ls=':')
    lo, hi = np.percentile(pref, [1, 99]); ax.set_ylim(lo, hi)
    ax.set_xlabel('snCCGP', fontsize=7)
    print(f'{k}: Spearman(snCCGP, TI−TD coupling preference) = {d.snCCGP.corr(pref, method="spearman"):+.3f}  (n={len(d):,})')
axes[0].set_ylabel('TI gain − TD gain (ΔFDE)', fontsize=7)
fig.tight_layout()
plt.savefig(fig_dir + 'coupling_preference_vs_snCCGP.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

md(r"""
## 5. Control: is it just signal strength?
TI neurons are better-driven neurons on average, and better-driven neurons are both better predictors and more predictable.
Here targets of the two classes are matched on base FDE (within session/probe, nearest neighbour, caliper 0.02) and the
own-vs-other contrast is recomputed on the matched neurons only.
""")

code(r"""
def fde_matched(d, caliper=0.02):
    keep = []
    for _, g in d[d.target_cls.isin(['TI', 'TD'])].groupby('unit'):
        ti, td = g[g.target_cls == 'TI'], g[g.target_cls == 'TD']; used = set()
        for i, r in ti.iterrows():
            c = td[~td.index.isin(used)]
            if len(c) == 0: break
            j = (c.fde_base - r.fde_base).abs().idxmin()
            if abs(c.fde_base[j] - r.fde_base) <= caliper: keep += [i, j]; used.add(j)
    return d.loc[keep]

for k, d in DATA.items():
    if d is None: continue
    m = fde_matched(d); b = block(m)
    print(f'{k}: {len(m)//2} matched TI/TD pairs | base FDE TI {m[m.target_cls=="TI"].fde_base.mean():.3f} vs TD {m[m.target_cls=="TD"].fde_base.mean():.3f}')
    print('   ', b[['TI_own', 'TI_other', 'TD_own', 'TD_other', 'interaction']].mean().round(4).to_dict(),
          f'| interaction p={wilcoxon(b.interaction)[1]:.2e}' if len(b) >= 6 else '')
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
nbf.write(nb, OUT)
print('wrote', OUT)
