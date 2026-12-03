"""Figure 8: CCGP for context — the double dissociation and its d-prime control."""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.stats import wilcoxon, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/figures/geometry'
rcParams['font.family'] = 'Arial'
rcParams['axes.spines.right'] = False
rcParams['axes.spines.top'] = False
for k in ['axes.labelsize', 'xtick.labelsize', 'ytick.labelsize']:
    rcParams[k] = 7
rcParams['legend.fontsize'] = 6.5
rcParams['axes.titlesize'] = 7.5
CI_C, CD_C, RND_C = '#2E86C1', '#C0392B', '#B2BABB'

m = pd.read_csv(os.path.join(HERE, 'battery_summary_bysession.csv'))
dm = pd.read_csv(os.path.join(HERE, 'context_dprime_matched.csv'))


def get(sub, ep, meas):
    s = m[(m.design == 'D8b') & (m.subpop == sub) & (m.epoch == ep) & (~m.shuffled)]
    return s.set_index('sid')[meas]


fig, axes = plt.subplots(1, 4, figsize=(7.6, 1.95))

# ── A: the double dissociation, vs random ────────────────────────────────
ax = axes[0]
ep = 'choice'
groups = [('CI_fm', CI_C, 'CI'), ('rand_nm', RND_C, 'random'), ('CD_fm', CD_C, 'CD')]
for j, (meas, mk, lab) in enumerate([('ccgp_choice', 'o', 'CCGP choice'),
                                     ('ccgp_context', 's', 'CCGP context')]):
    for i, (g, c, _) in enumerate(groups):
        v = get(g, ep, meas)
        ax.errorbar(i + (j - .5) * .22, v.mean(), yerr=v.sem(), fmt=mk, ms=4.2,
                    color=c, mfc=c if j == 0 else 'white', mew=1.1,
                    ecolor=c, elinewidth=1, capsize=2,
                    label=lab if i == 0 else None)
ax.axhline(.5, color='#ccc', lw=.7, ls='--')
ax.set_xticks(range(3)); ax.set_xticklabels([g[2] for g in groups])
ax.set_ylabel('CCGP'); ax.set_ylim(.45, 1.0)
ax.legend(frameon=False, loc='lower center')
ax.set_title('Double dissociation\n(filled = choice, open = context)', loc='left')

# ── B: decile trends in opposite directions ──────────────────────────────
ax = axes[1]
dec = m[(m.design == 'D8b') & (~m.shuffled) & m.subpop.str.startswith('dec')].copy()
dec['bin'] = dec.subpop.str[3:].astype(int)
for meas, c, lab in [('ccgp_choice', CI_C, 'CCGP choice'), ('ccgp_context', CD_C, 'CCGP context')]:
    g = dec[dec.epoch == 'choice'].groupby('bin')[meas]
    ax.errorbar(range(10), g.mean(), yerr=g.sem(), fmt='o-', ms=3, lw=1.1,
                color=c, capsize=1.6, label=lab)
    gg = dec[dec.epoch == 'choice'].groupby(['sid', 'bin'])[meas].mean().reset_index().dropna()
    rho, p = spearmanr(gg['bin'], gg[meas])
    ax.text(.03, .90 if meas == 'ccgp_choice' else .05, f'ρ={rho:+.2f}, p={p:.0e}',
            transform=ax.transAxes, fontsize=6, color=c)
ax.set_xlabel('|CPI| decile  (CI-like → CD-like)'); ax.set_ylabel('CCGP')
ax.legend(frameon=False, loc='center left')
ax.set_title('Opposite decile trends\n(n-matched per bin)', loc='left')

# ── C: |CPI| vs single-neuron context d-prime ────────────────────────────
ax = axes[2]
corr = pd.read_csv(os.path.join(HERE, 'context_dprime_corr.csv'))
for ep_, c in [('choice', '#1a1a1a'), ('stim', '#9B59B6')]:
    g = corr[corr.epoch == ep_]
    ax.scatter(np.full(len(g), 0 if ep_ == 'choice' else 1) + np.random.uniform(-.13, .13, len(g)),
               g.rho, s=6, color=c, alpha=.6, linewidths=0)
    ax.errorbar(0 if ep_ == 'choice' else 1, g.rho.mean(), yerr=g.rho.sem(),
                fmt='_', ms=14, color=c, elinewidth=1.2, capsize=3)
ax.axhline(0, color='k', lw=.7)
ax.set_xticks([0, 1]); ax.set_xticklabels(['choice', 'stim'])
ax.set_ylabel('Spearman ρ(|CPI|, context d′)'); ax.set_ylim(-.1, .6)
ax.set_title('|CPI| only weakly tracks\nsingle-neuron context selectivity', loc='left')

# ── D: the d-prime-matched control ───────────────────────────────────────
ax = axes[3]
mm = dm.groupby(['sid', 'epoch', 'subpop'])[
    ['ccgp_context', 'ps_context', 'ccgp_choice', 'ps_choice']].mean().reset_index()
rows = []
for meas, lab in [('ccgp_context', 'CCGP context'), ('ps_context', 'PS context'),
                  ('ccgp_choice', 'CCGP choice'), ('ps_choice', 'PS choice')]:
    raw = get('CI_fm', 'choice', meas) - get('CD_fm', 'choice', meas)
    w = mm[mm.epoch == 'choice'].pivot(index='sid', columns='subpop', values=meas).dropna()
    d = w.CI_dm - w.CD_dm
    rows.append((lab, raw.mean(), raw.sem(), d.mean(), d.sem(),
                 wilcoxon(w.CI_dm, w.CD_dm).pvalue))
for i, (lab, r0, s0, r1, s1, p) in enumerate(rows):
    ax.errorbar(r0, i - .16, xerr=s0, fmt='o', ms=3.4, color='#999',
                capsize=1.8, label='FDE-matched' if i == 0 else None)
    ax.errorbar(r1, i + .16, xerr=s1, fmt='o', ms=3.4,
                color='#1a7a3a' if p < .05 else '#c0392b',
                capsize=1.8, label="+ context d′-matched" if i == 0 else None)
ax.axvline(0, color='k', lw=.7)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=6.2)
ax.invert_yaxis(); ax.set_xlabel('Δ (CI − CD), choice epoch')
ax.legend(frameon=False, loc='lower right')
ax.set_title('Matching on context d′\n(green = still p<0.05)', loc='left')

fig.savefig(os.path.join(FIG, 'geom_fig8_context_ccgp.svg'), bbox_inches='tight', format='svg')
print('wrote geom_fig8_context_ccgp.svg')
for lab, r0, s0, r1, s1, p in rows:
    print(f'  {lab:14s} FDE-matched Δ={r0:+.3f}   +d′-matched Δ={r1:+.3f}  p={p:.2g}')
