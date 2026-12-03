#!/usr/bin/env python
"""Head-to-head scatter for the no-CI split-source model on whatever sessions have finished:
x = FDE([behaviour | CDvis block]), y = FDE([behaviour | CDaud block]), per CD target."""
import os, sys, pickle, numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.stats import wilcoxon
GLM_DIR = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
sys.path.insert(0, GLM_DIR)
from core.session_pipeline import BASE_DATA_PATH
from config.session_registry import PPC_AVC
rcParams['font.family'] = 'Arial'; rcParams['axes.spines.right'] = False; rcParams['axes.spines.top'] = False
rcParams['axes.labelsize'] = 7; rcParams['xtick.labelsize'] = 7; rcParams['ytick.labelsize'] = 7; rcParams['figure.dpi'] = 800
fig_dir = GLM_DIR + '/figures/figure_4_cd_split/'

rows = []
for m, ds in PPC_AVC.items():
    for d in ds:
        p = os.path.join(BASE_DATA_PATH, m, d, 'GLM_cd_split_noci_results', 'cdsplit_noci_session.pkl')
        if os.path.exists(p):
            s = pickle.load(open(p, 'rb'))
            df = pd.DataFrame({k: v for k, v in s.items() if isinstance(v, np.ndarray)}); df['session'] = f'{m}/{d}'; rows.append(df)
df = pd.concat(rows, ignore_index=True)
COL = {'CDvis': '#EC008C', 'CDaud': '#27AAE1'}

fig, axes = plt.subplots(1, 2, figsize=(4.4, 2))
for ax, cls in zip(axes, ['CDvis', 'CDaud']):
    sub = df[df.target_cls == cls]
    ax.scatter(sub.fde_cdvis, sub.fde_cdaud, color=COL[cls], s=1.5, alpha=0.3, rasterized=True)
    ax.plot([0, 0.8], [0, 0.8], 'k--', lw=0.8); ax.set_xlim(0.1, 0.8); ax.set_ylim(0.1, 0.8); ax.set_aspect('equal')
    ax.set_xlabel('FDE$_{CDvis}$ (base + CDvis coupling)', fontsize=7)
    ax.set_ylabel('FDE$_{CDaud}$ (base + CDaud coupling)', fontsize=7)
    ax.set_title(f'{cls} neurons  (n={len(sub):,})', fontsize=7, color=COL[cls])
    frac = (sub.fde_cdvis > sub.fde_cdaud).mean(); p = wilcoxon(sub.fde_cdvis, sub.fde_cdaud).pvalue
    ax.text(0.97, 0.03, f'{frac*100:.0f}% below diag' + ('' if p < 1e-3 else f'\np={p:.2e}'),
            ha='right', va='bottom', transform=ax.transAxes, fontsize=6)
    print(f'{cls}: n={len(sub)}  {frac*100:.0f}% below diagonal  median(FDE_CDaud − FDE_CDvis)={np.median(sub.fde_cdaud - sub.fde_cdvis):+.4f}  p={p:.1e}  '
          f'| mean gain CDvis-block {np.mean(sub.fde_cdvis - sub.fde_base):+.4f}, CDaud-block {np.mean(sub.fde_cdaud - sub.fde_base):+.4f}')
fig.tight_layout()
plt.savefig(fig_dir + 'noci_fde_cdvis_vs_cdaud_scatter_partial.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.savefig(fig_dir + 'noci_fde_cdvis_vs_cdaud_scatter_partial.png', dpi=200, bbox_inches='tight', facecolor='white')
print(df.session.nunique(), 'sessions')
