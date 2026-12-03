#!/usr/bin/env python
"""Fig-4 notebook cell-25 scatter (FDE_CI vs FDE_CD, both from the pooled-CD network
model, base-free) with the CD TARGETS split by CPI sign: CDvis and CDaud panels,
plus the original CI / pooled-CD panels for reference."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from matplotlib import rcParams
from scipy.stats import wilcoxon
GLM_DIR = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
fig_dir = GLM_DIR + '/figures/figure_4_cd_split/step0/'
rcParams['font.family'] = 'Arial'; rcParams['axes.spines.right'] = False; rcParams['axes.spines.top'] = False
rcParams['axes.labelsize'] = 7; rcParams['xtick.labelsize'] = 7; rcParams['ytick.labelsize'] = 7; rcParams['figure.dpi'] = 800
COLORS = {'CI': '#333333', 'CD': '#999999', 'CDvis': '#EC008C', 'CDaud': '#27AAE1'}

df = pd.read_csv(GLM_DIR + '/analysis/reports/cd_split_step0/step0_neurons.csv')
df['cls_pooled'] = np.where(df.cls.isin(['CDvis', 'CDaud']), 'CD', df.cls)

def panel(ax, sub, name, color):
    ax.scatter(sub.fde_CI, sub.fde_CD, color=color, s=1.5, alpha=0.3, rasterized=True)
    ax.plot([0, 0.8], [0, 0.8], 'k--', lw=0.8)
    ax.set_xlim(0.1, 0.8); ax.set_ylim(0.1, 0.8); ax.set_aspect('equal')
    ax.set_xlabel('FDE$_{CI}$ (base + CI coupling)', fontsize=7)
    ax.set_ylabel('FDE$_{CD}$ (base + CD coupling)', fontsize=7)
    ax.set_title(f'{name} neurons  (n={len(sub):,})', fontsize=7, color=color if name != 'CD' else 'k')
    frac = (sub.fde_CI > sub.fde_CD).mean(); p = wilcoxon(sub.fde_CI, sub.fde_CD).pvalue
    ax.text(0.97, 0.03, f'{frac*100:.0f}% below diag' + ('' if p < 1e-3 else f'\np={p:.2e}'),
            ha='right', va='bottom', transform=ax.transAxes, fontsize=6)
    med = np.median(sub.fde_CD - sub.fde_CI)
    print(f'{name:6s} n={len(sub):5d}  {frac*100:.0f}% below diag  median(FDE_CD - FDE_CI)={med:+.4f}  p={p:.1e}')

# the two new panels
fig, axes = plt.subplots(1, 2, figsize=(4.4, 2))
for ax, c in zip(axes, ['CDvis', 'CDaud']):
    panel(ax, df[df.cls == c], c, COLORS[c])
fig.tight_layout()
plt.savefig(fig_dir + 'fde_CI_vs_CD_cdvis_cdaud.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.savefig(fig_dir + 'png/fde_CI_vs_CD_cdvis_cdaud.png', dpi=200, bbox_inches='tight', facecolor='white'); plt.close()

# four-panel reference: CI | CD pooled | CDvis | CDaud
fig, axes = plt.subplots(1, 4, figsize=(8.8, 2))
for ax, c in zip(axes, ['CI', 'CD', 'CDvis', 'CDaud']):
    panel(ax, df[df.cls_pooled == c] if c in ('CI', 'CD') else df[df.cls == c], c, COLORS[c])
fig.tight_layout()
plt.savefig(fig_dir + 'fde_CI_vs_CD_four_panel.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.savefig(fig_dir + 'png/fde_CI_vs_CD_four_panel.png', dpi=200, bbox_inches='tight', facecolor='white'); plt.close()

# session-level version of the same comparison
r = df[df.cls.isin(['CDvis', 'CDaud'])].copy(); r['d'] = r.fde_CD - r.fde_CI
s = r.groupby(['mouse_ID', 'date', 'cls'])['d'].agg(['mean', 'size']); s = s[s['size'] >= 5]['mean'].unstack('cls').dropna()
print(f'\nsession-level median(FDE_CD - FDE_CI): CDvis {s.CDvis.mean():+.4f}  CDaud {s.CDaud.mean():+.4f}  '
      f'paired p={wilcoxon(s.CDvis, s.CDaud).pvalue:.2e}  n={len(s)}  CDaud>CDvis in {(s.CDaud > s.CDvis).mean()*100:.0f}% of sessions')
