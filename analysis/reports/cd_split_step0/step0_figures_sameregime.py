#!/usr/bin/env python
"""Same-regime versions of the Step-0 figures: gains measured against the
GLM_all_context base (contexts 0/1/2 — the regime the subpop network model was
trained in) instead of the notebook's GLM_uni base (contexts 1/2 only).
Reads step0_neurons.csv written by step0_cd_split.py (+ same-regime columns)."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from matplotlib import rcParams
from scipy.stats import wilcoxon
GLM_DIR = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
fig_dir = GLM_DIR + '/figures/figure_4_cd_split/step0/'
out_dir = GLM_DIR + '/analysis/reports/cd_split_step0/'
rcParams['font.family'] = 'Arial'; rcParams['axes.spines.right'] = False; rcParams['axes.spines.top'] = False
rcParams['axes.labelsize'] = 7; rcParams['xtick.labelsize'] = 7; rcParams['ytick.labelsize'] = 7; rcParams['figure.dpi'] = 800
CLASS_ORDER = ['CI', 'CDvis', 'CDaud']
CLASS_COLORS = {'CI': '#333333', 'CDvis': '#EC008C', 'CDaud': '#27AAE1'}
CI_COLOR, CD_COLOR = '#333333', '#999999'
def savefig(name):
    plt.savefig(fig_dir + name, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(fig_dir + 'png/' + name.replace('.svg', '.png'), dpi=200, bbox_inches='tight', facecolor='white')  # preview copy
    plt.close()

df = pd.read_csv(out_dir + 'step0_neurons.csv')
r = df[df.is_resp & df.cls.isin(CLASS_ORDER)].copy()
cols = ['gainAC_ci', 'gainAC_cd', 'gainAC_net', 'gainAC_net_vis', 'gainAC_net_aud', 'gainAC_cpl']
sess = r.groupby(['mouse_ID', 'date', 'cls'])[cols].mean()
nn = r.groupby(['mouse_ID', 'date', 'cls']).size()
sess = sess[nn >= 5].reset_index()
rng = np.random.default_rng(42)

# 1. gain bars by target class
fig, axes = plt.subplots(1, 3, figsize=(4.5, 1.6), sharey=True)
for ax, c in zip(axes, CLASS_ORDER):
    s = sess[sess.cls == c]
    for xi, (col, color) in enumerate([('gainAC_ci', CI_COLOR), ('gainAC_cd', CD_COLOR)]):
        v = s[col].values
        ax.bar(xi, v.mean(), yerr=v.std() / np.sqrt(len(v)), width=0.55, color=color, alpha=0.85,
               error_kw=dict(elinewidth=1.0, capsize=3, ecolor='#333333'), zorder=2)
        ax.scatter(xi + rng.uniform(-0.12, 0.12, len(v)), v, color='#222222', s=6, alpha=0.5, zorder=3)
    p = wilcoxon(s.gainAC_ci, s.gainAC_cd).pvalue
    ax.plot([0, 0, 1, 1], [0.165, 0.168, 0.168, 0.165], lw=0.8, color='k')
    ax.text(0.5, 0.17, '***' if p < 1e-3 else f'p={p:.3f}', ha='center', va='bottom', fontsize=5.5)
    ax.axhline(0, color='#555555', lw=0.8, ls='--')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['CI − base', 'CD − base'], fontsize=7)
    ax.set_title(f'{c} targets ({len(s)} sess.)', fontsize=7, color=CLASS_COLORS[c])
    ax.set_ylim(-0.02, 0.2); ax.set_yticks([0, 0.1, 0.2])
axes[0].set_ylabel('Mean ΔFDE (same-regime base)')
sns.despine(); plt.tight_layout(); savefig('step0_gain_bars_by_target_sameregime.svg')

# 2. paired CDvis vs CDaud per session, each source block + both + all-neuron coupling
mouse_colors = dict(zip(sorted(df.mouse_ID.unique()), sns.color_palette('tab10', df.mouse_ID.nunique())))
panels = [('gainAC_ci', 'CI block\n(CI − base)'), ('gainAC_cd', 'CD block\n(CD − base)'),
          ('gainAC_net', 'CI + CD blocks'), ('gainAC_cpl', 'all-neuron coupling')]
fig, axes = plt.subplots(1, 4, figsize=(6.0, 1.7), sharey=True)
for ax, (col, title) in zip(axes, panels):
    w = sess.pivot(index=['mouse_ID', 'date'], columns='cls', values=col)[['CDvis', 'CDaud']].dropna()
    p = wilcoxon(w.CDvis, w.CDaud).pvalue
    for (m, d), row in w.iterrows():
        ax.plot([0, 1], [row.CDvis, row.CDaud], '-o', color=mouse_colors[m], lw=0.6, ms=2.5, alpha=0.7)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['CDvis\ntargets', 'CDaud\ntargets'], fontsize=6.5)
    ax.set_title(f'{title}\np={p:.2g}', fontsize=7); ax.set_xlim(-0.4, 1.4)
    ax.axhline(0, color='#555555', lw=0.6, ls='--')
axes[0].set_ylabel('Mean ΔFDE (session)')
sns.despine(); plt.tight_layout(); savefig('step0_gain_cdvis_vs_cdaud_paired_sameregime.svg')

# 3. network gain by evaluation context
fig, axes = plt.subplots(1, 3, figsize=(4.5, 1.6), sharey=True)
for ax, c in zip(axes, CLASS_ORDER):
    s = sess[sess.cls == c]
    for xi, (col, color) in enumerate([('gainAC_net_vis', '#EC008C'), ('gainAC_net_aud', '#27AAE1')]):
        v = s[col].values
        ax.bar(xi, v.mean(), yerr=v.std() / np.sqrt(len(v)), width=0.55, color=color, alpha=0.85,
               error_kw=dict(elinewidth=1.0, capsize=3, ecolor='#333333'), zorder=2)
        ax.scatter(xi + rng.uniform(-0.12, 0.12, len(v)), v, color='#222222', s=6, alpha=0.5, zorder=3)
    p = wilcoxon(s.gainAC_net_vis, s.gainAC_net_aud).pvalue
    ax.set_title(f'{c} targets\nvis vs aud p={p:.2g}', fontsize=7, color=CLASS_COLORS[c])
    ax.axhline(0, color='#555555', lw=0.8, ls='--')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['visual ctx\nframes', 'audio ctx\nframes'], fontsize=6.5)
axes[0].set_ylabel('ΔFDE, CI+CD blocks\n(same-regime base)')
sns.despine(); plt.tight_layout(); savefig('step0_gain_by_eval_context_sameregime.svg')

# 4. signed-CPI curves
sub = r[['cpi', 'gainAC_ci', 'gainAC_cd']].copy(); sub = df[df.is_resp][['cpi', 'gainAC_ci', 'gainAC_cd']].copy()
sub['bin'] = pd.cut(sub.cpi, bins=21)
fig, ax = plt.subplots(figsize=(2.6, 1.6))
for col, color, label in [('gainAC_ci', CI_COLOR, 'CI − base'), ('gainAC_cd', CD_COLOR, 'CD − base')]:
    b = sub.groupby('bin', observed=True)[col].agg(['mean', 'sem']); x = np.array([iv.mid for iv in b.index])
    ax.fill_between(x, b['mean'] - b['sem'], b['mean'] + b['sem'], alpha=0.2, color=color)
    ax.plot(x, b['mean'], color=color, lw=1.4, marker='o', ms=2.5, label=label)
ax.axvspan(0.8, 1, color=CLASS_COLORS['CDvis'], alpha=0.12, lw=0); ax.axvspan(-1, -0.8, color=CLASS_COLORS['CDaud'], alpha=0.12, lw=0)
ax.axvspan(-0.1, 0.1, color='#999999', alpha=0.15, lw=0)
ax.axhline(0, color='#555555', lw=0.7, ls='--'); ax.set_xlim(-1, 1); ax.set_ylim(bottom=0)
ax.set_xlabel('CPI of target  (←audio | visual→)'); ax.set_ylabel('ΔFDE (same-regime base)')
ax.legend(fontsize=6, frameon=False); sns.despine(); plt.tight_layout(); savefig('step0_signed_cpi_curves_sameregime.svg')

# 5. the regime artefact itself: uni-base vs all-context-base FDE by class
fig, ax = plt.subplots(figsize=(2.4, 1.6))
bs = r.groupby(['mouse_ID', 'date', 'cls'])[['fde_base', 'fde_ac']].mean(); bs = bs[nn >= 5].reset_index()
for xi, c in enumerate(CLASS_ORDER):
    s = bs[bs.cls == c]; d = (s.fde_ac - s.fde_base).values
    ax.bar(xi, d.mean(), yerr=d.std() / np.sqrt(len(d)), width=0.55, color=CLASS_COLORS[c], alpha=0.85,
           error_kw=dict(elinewidth=1.0, capsize=3, ecolor='#333333'), zorder=2)
    ax.scatter(xi + rng.uniform(-0.12, 0.12, len(d)), d, color='#222222', s=6, alpha=0.5, zorder=3)
    ax.text(xi, 0.05, f'p={wilcoxon(d).pvalue:.1g}', ha='center', fontsize=5.5)
ax.axhline(0, color='#555555', lw=0.8, ls='--'); ax.set_xticks(range(3)); ax.set_xticklabels(CLASS_ORDER)
ax.set_ylabel('base FDE shift\n(all-ctx base − uni base)'); ax.set_ylim(-0.06, 0.06)
sns.despine(); plt.tight_layout(); savefig('step0_base_regime_shift.svg')

# per-mouse consistency of the surviving same-regime effects
w = sess.pivot(index=['mouse_ID', 'date'], columns='cls', values='gainAC_cd')[['CDvis', 'CDaud']].dropna()
pm = (w.CDaud - w.CDvis).groupby(level='mouse_ID').agg(['mean', 'size']); pm.columns = ['CDblock_gain_CDaud_minus_CDvis', 'n_sess']
off = sess.copy(); off['off_minus_on'] = np.where(off.cls == 'CDvis', off.gainAC_net_aud - off.gainAC_net_vis,
                                                  np.where(off.cls == 'CDaud', off.gainAC_net_vis - off.gainAC_net_aud, np.nan))
pm2 = off[off.cls.isin(['CDvis', 'CDaud'])].groupby(['mouse_ID', 'cls'])['off_minus_on'].mean().unstack('cls')
pm2.columns = [f'offctx_minus_onctx_gain_{c}' for c in pm2.columns]
pm = pm.join(pm2); pm.to_csv(out_dir + 'step0_per_mouse_sameregime.csv'); print(pm.round(4))
sess.to_csv(out_dir + 'step0_session_class_means_sameregime.csv', index=False)
print('done')
