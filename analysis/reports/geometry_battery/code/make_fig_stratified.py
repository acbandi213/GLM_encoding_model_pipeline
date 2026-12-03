"""Figure 9: stratified CCGP and the Fig-3f reconciliation."""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/figures/geometry'
rcParams['font.family'] = 'Arial'
rcParams['axes.spines.right'] = False
rcParams['axes.spines.top'] = False
for k in ['axes.labelsize', 'xtick.labelsize', 'ytick.labelsize']:
    rcParams[k] = 7
rcParams['legend.fontsize'] = 6.5
rcParams['axes.titlesize'] = 7.5
CI_C, CD_C = '#2E86C1', '#C0392B'

st = pd.read_csv(os.path.join(HERE, 'stratified_ccgp.csv'))
rec = pd.read_csv(os.path.join(HERE, 'fig3f_reconcile.csv'))
bat = pd.read_csv(os.path.join(HERE, 'battery_summary_bysession.csv'))

meas = [c for c in st.columns if c.startswith('ccgp_')]
m = st[(~st.shuffled) & (st.design == 'D8b') & (st.epoch == 'choice')].groupby(
    ['sid', 'subpop'])[meas].mean().reset_index()
msh = st[(st.shuffled) & (st.design == 'D8b') & (st.epoch == 'choice')].groupby(
    ['sid', 'subpop'])[meas].mean().reset_index()

fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.15))

# ── A: pooled vs stratified for the choice dichotomy ─────────────────────
ax = axes[0]
def pooled(sub, k):
    s = bat[(bat.design == 'D8b') & (bat.subpop == sub) & (bat.epoch == 'choice') & (~bat.shuffled)]
    return s.set_index('sid')[k]
items = [
    ('CCGP(choice)\npooled over all splits',
     pooled('CI_fm', 'ccgp_choice'), pooled('CD_fm', 'ccgp_choice')),
    ('CCGP(choice)\n| across prev_choice',
     m[m.subpop == 'CI_fm'].set_index('sid')['ccgp_choice__across_prev_choice'],
     m[m.subpop == 'CD_fm'].set_index('sid')['ccgp_choice__across_prev_choice']),
    ('CCGP(choice)\n| across CONTEXT',
     m[m.subpop == 'CI_fm'].set_index('sid')['ccgp_choice__across_context'],
     m[m.subpop == 'CD_fm'].set_index('sid')['ccgp_choice__across_context']),
]
for i, (lab, a, b) in enumerate(items):
    j = pd.concat([a, b], axis=1, keys=['CI', 'CD']).dropna()
    for k, (nm, c) in enumerate([('CI', CI_C), ('CD', CD_C)]):
        ax.errorbar(i + (k - .5) * .26, j[nm].mean(), yerr=j[nm].sem(), fmt='o', ms=4.4,
                    color=c, capsize=2, elinewidth=1.1, label=nm if i == 0 else None)
    p = wilcoxon(j.CI, j.CD).pvalue
    ax.text(i, .995, f'Δ={j.CI.mean()-j.CD.mean():+.3f}\np={p:.0e}', ha='center',
            va='top', fontsize=5.8)
ax.axhline(.5, color='#ccc', lw=.7, ls='--')
ax.set_xticks(range(3)); ax.set_xticklabels([x[0] for x in items], fontsize=5.8)
ax.set_ylabel('CCGP'); ax.set_ylim(.45, 1.02)
ax.legend(frameon=False, loc='lower left')
ax.set_title('Pooling over splits dilutes the effect 3×', loc='left')

# ── B: full stratified matrix ────────────────────────────────────────────
ax = axes[1]
order = ['ccgp_choice__across_context', 'ccgp_choice__across_prev_choice',
         'ccgp_prev_choice__across_context', 'ccgp_prev_choice__across_choice',
         'ccgp_context__across_choice', 'ccgp_context__across_prev_choice']
labs = ['choice | across context', 'choice | across prev_ch',
        'prev_ch | across context', 'prev_ch | across choice',
        'context | across choice', 'context | across prev_ch']
for i, k in enumerate(order):
    a = m[m.subpop == 'CI_fm'].set_index('sid')[k]
    b = m[m.subpop == 'CD_fm'].set_index('sid')[k]
    j = pd.concat([a, b], axis=1, keys=['CI', 'CD']).dropna()
    d = j.CI - j.CD
    p = wilcoxon(j.CI, j.CD).pvalue
    ax.errorbar(d.mean(), i, xerr=d.sem(), fmt='o', ms=4,
                color=CI_C if d.mean() > 0 else CD_C, capsize=2, elinewidth=1.1)
    ax.text(d.mean(), i - .34, f'p={p:.0e}', ha='center', fontsize=5.4)
# shuffle band
sh = np.concatenate([(msh[msh.subpop == 'CI_fm'][k] - msh[msh.subpop == 'CD_fm'][k]).values
                     for k in order])
ax.axvspan(-2 * np.nanstd(sh), 2 * np.nanstd(sh), color='#eee', zorder=0, label='shuffle ±2 SD')
ax.axvline(0, color='k', lw=.7)
ax.set_yticks(range(len(order))); ax.set_yticklabels(labs, fontsize=6)
ax.invert_yaxis(); ax.set_xlabel('Δ CCGP (CI − CD), n+FDE-matched')
ax.legend(frameon=False, loc='lower right')
ax.set_title('Every dichotomy × every split variable', loc='left')

# ── C: Fig-3f reconciliation ─────────────────────────────────────────────
ax = axes[2]
mr = rec.groupby(['sid', 'variant', 'subpop'])['ccgp'].mean().reset_index()
variants = list(dict.fromkeys(rec.variant))
short = ['0.8, matched,\nall trials', '+ CD thr 0.9', '+ unmatched n',
         '+ correct only', '+ Fig-3f window']
gaps, sems = [], []
for v in variants:
    w = mr[mr.variant == v].pivot(index='sid', columns='subpop', values='ccgp').dropna()
    gaps.append((w.CI - w.CD).mean()); sems.append((w.CI - w.CD).sem())
ax.errorbar(range(len(variants)), gaps, yerr=sems, fmt='o-', ms=4, lw=1.2,
            color='#1a1a1a', capsize=2)
ax.axhline(.380, color='#c0392b', ls='--', lw=1.0)
ax.text(.05, .380 + .012, 'published Fig. 3f gap = 0.380', fontsize=6, color='#c0392b')
ax.axhline(.046, color='#888', ls=':', lw=1.0)
ax.text(.05, .046 + .012, 'pooled CCGP(choice) = 0.046', fontsize=6, color='#888')
ax.set_xticks(range(len(variants))); ax.set_xticklabels(short, fontsize=5.6, rotation=30, ha='right')
ax.set_ylabel('CI − CD gap, CCGP(choice | across context)')
ax.set_ylim(0, .45)
ax.set_title('Reconciling with Fig. 3f', loc='left')

fig.tight_layout()
fig.savefig(os.path.join(FIG, 'geom_fig9_stratified_ccgp.svg'), bbox_inches='tight', format='svg')
print('wrote geom_fig9_stratified_ccgp.svg')

print('\nshuffle nulls, stratified (D8b, choice epoch):')
print(msh.groupby('subpop')[order].mean().T.to_string(float_format='%.4f'))
