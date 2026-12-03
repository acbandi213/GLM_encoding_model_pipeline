"""Figures for the geometry-battery report, in the Figure_4_analysis_plots house style."""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.stats import wilcoxon, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/figures/geometry'
os.makedirs(FIG, exist_ok=True)

rcParams['font.family'] = 'Arial'
rcParams['axes.spines.right'] = False
rcParams['axes.spines.top'] = False
rcParams['axes.labelsize'] = 7
rcParams['xtick.labelsize'] = 7
rcParams['ytick.labelsize'] = 7
rcParams['legend.fontsize'] = 6.5
rcParams['axes.titlesize'] = 7.5

CI_C, CD_C, INT_C, RND_C = '#2E86C1', '#C0392B', '#7F8C8D', '#B2BABB'


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), bbox_inches='tight', format='svg')
    plt.close(fig)
    print('  wrote', name)


m = pd.read_csv(os.path.join(HERE, 'battery_summary_bysession.csv'))
tc = pd.read_csv(os.path.join(HERE, 'phase0_trialcounts.csv'), index_col=0)
opt = pd.read_csv(os.path.join(HERE, 'phase0_8cond_options.csv'), index_col=0)
pp = pd.read_csv(os.path.join(HERE, 'battery_pseudopop.csv'))
ex = pd.read_csv(os.path.join(HERE, 'battery_extras.csv'))


def get(design, subpop, epoch, meas):
    s = m[(m.design == design) & (m.subpop == subpop) & (m.epoch == epoch) & (~m.shuffled)]
    return s.set_index('sid')[meas]


# ── Fig 1: feasibility ────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(5.0, 1.7))
ax = axes[0]
data = [tc.min_cell8.values, opt.b_all.values, tc.min_cell4_correct.values]
labs = ['(c) ctx×stim×choice\ncanonical', '(b) ctx×choice×prev\n8 cond', '(a) ctx×choice\n4 cond']
bp = ax.boxplot(data, vert=False, widths=.6, patch_artist=True, showfliers=False)
for p, c in zip(bp['boxes'], ['#C0392B', '#2E86C1', '#7F8C8D']):
    p.set_facecolor(c); p.set_alpha(.55); p.set_edgecolor('k'); p.set_linewidth(.6)
for med in bp['medians']:
    med.set_color('k'); med.set_linewidth(1.1)
for i, d in enumerate(data):
    ax.scatter(d, np.full(len(d), i + 1) + np.random.uniform(-.13, .13, len(d)),
               s=3, color='k', alpha=.45, zorder=3, linewidths=0)
ax.set_yticklabels(labs); ax.set_xlabel('min trials in the sparsest condition')
ax.axvline(4, color='#e8961c', ls='--', lw=.8)
ax.set_title('Per-session feasibility (39 sessions)', loc='left')

ax = axes[1]
floors = [1, 2, 3, 4, 5, 6, 8, 10]
ax.plot(floors, [(tc.min_cell8 >= f).sum() for f in floors], 'o-', ms=3, lw=1.1, color='#C0392B', label='(c) canonical')
ax.plot(floors, [(opt.b_all >= f).sum() for f in floors], 'o-', ms=3, lw=1.1, color='#2E86C1', label='(b) prev_choice')
ax.plot(floors, [(tc.min_cell4_correct >= f).sum() for f in floors], 'o-', ms=3, lw=1.1, color='#7F8C8D', label='(a) 4 cond')
ax.set_xlabel('required trials per condition'); ax.set_ylabel('sessions usable')
ax.set_ylim(0, 40); ax.axhline(39, color='#ccc', lw=.7, zorder=0)
ax.legend(frameon=False); ax.set_title('Session coverage vs floor', loc='left')
save(fig, 'geom_fig1_feasibility.svg')


# ── Fig 2: headline paired scatter ────────────────────────────────────────
fig, axes = plt.subplots(1, 4, figsize=(7.2, 1.85))
panels = [('D8b', 'choice', 'ccgp_choice', 'CCGP (choice)', (.4, 1.0)),
          ('D8b', 'choice', 'sd', 'Shattering dim.', (.55, .72)),
          ('D8b', 'choice', 'ps_choice', 'Parallelism (choice)', (0, .9)),
          ('D8b', 'choice', 'ccgp_prev_choice', 'CCGP (prev choice)', (.3, .8))]
for ax, (dz, ep, meas, title, lim) in zip(axes, panels):
    a, b = get(dz, 'CI_fm', ep, meas), get(dz, 'CD_fm', ep, meas)
    j = pd.concat([a, b], axis=1, keys=['CI', 'CD']).dropna()
    ax.scatter(j.CD, j.CI, s=9, color='k', alpha=.6, linewidths=0)
    ax.plot(lim, lim, color='#bbb', lw=.8, ls='--')
    ax.set_xlim(*lim); ax.set_ylim(*lim)
    ax.set_xlabel('CD units'); ax.set_ylabel('CI units')
    p = wilcoxon(j.CI, j.CD).pvalue
    ax.set_title(f'{title}\nΔ={j.CI.mean()-j.CD.mean():+.3f}, p={p:.1g}', loc='left')
fig.suptitle('n + FDE-matched, choice epoch, design (b), 35 sessions — each dot is one session',
             y=1.16, x=.02, ha='left', fontsize=7.5)
save(fig, 'geom_fig2_headline.svg')


# ── Fig 3: control ladder ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.0))
ladder = [('n-matched', 'CI_nm', 'CD_nm'), ('n + FDE-matched', 'CI_fm', 'CD_fm'),
          ('non-sensory, n-matched', 'CI_ns', 'CD_ns'),
          ('CI vs random', 'CI_nm', 'rand_nm'), ('CD vs random', 'CD_nm', 'rand_nm')]
for ax, meas, title in zip(axes, ['ccgp_choice', 'sd'], ['CCGP (choice)', 'Shattering dimensionality']):
    for k, (lab, A, B) in enumerate(ladder):
        for ei, (ep, off, mk) in enumerate([('choice', -.16, 'o'), ('stim', .16, 's')]):
            a, b = get('D8b', A, ep, meas), get('D8b', B, ep, meas)
            j = pd.concat([a, b], axis=1, keys=['a', 'b']).dropna()
            d = (j.a - j.b)
            p = wilcoxon(j.a, j.b).pvalue if len(j) > 5 else np.nan
            col = '#1a7a3a' if p < .05 else '#999'
            ax.errorbar(d.mean(), k + off, xerr=d.sem(), fmt=mk, ms=3.6, color=col,
                        ecolor=col, elinewidth=1.1, capsize=1.8,
                        label=('choice epoch' if ei == 0 else 'stimulus epoch') if k == 0 else None)
    ax.axvline(0, color='k', lw=.7)
    ax.set_yticks(range(len(ladder))); ax.set_yticklabels([l for l, _, _ in ladder])
    ax.invert_yaxis(); ax.set_xlabel(f'Δ {title}  (first group − second)')
    ax.set_title(title, loc='left')
    if meas == 'ccgp_choice':
        ax.legend(frameon=False, loc='lower right')
save(fig, 'geom_fig3_controls.svg')


# ── Fig 4: |CPI| decile trend ─────────────────────────────────────────────
dec = m[(m.design == 'D8b') & (~m.shuffled) & m.subpop.str.startswith('dec')].copy()
dec['bin'] = dec.subpop.str[3:].astype(int)
fig, axes = plt.subplots(1, 3, figsize=(6.4, 1.8))
for ax, meas, title in zip(axes, ['ccgp_choice', 'ps_choice', 'sd'],
                           ['CCGP (choice)', 'Parallelism (choice)', 'Shattering dim.']):
    for ep, c in [('choice', '#1a1a1a'), ('stim', '#9B59B6')]:
        g = dec[dec.epoch == ep].groupby('bin')[meas]
        ax.errorbar(range(10), g.mean(), yerr=g.sem(), fmt='o-', ms=3, lw=1.1,
                    color=c, capsize=1.6, label=f'{ep} epoch')
        gg = dec[dec.epoch == ep].groupby(['sid', 'bin'])[meas].mean().reset_index().dropna()
        r, p = spearmanr(gg['bin'], gg[meas])
        ax.text(.03, .06 if ep == 'stim' else .16, f'{ep}: ρ={r:+.2f}, p={p:.1g}',
                transform=ax.transAxes, fontsize=6, color=c)
    ax.set_xlabel('|CPI| decile  (CI-like → CD-like)'); ax.set_ylabel(title)
    ax.set_title(title, loc='left')
axes[0].legend(frameon=False, loc='lower left')
fig.suptitle('n-matched within every decile (n = 65 ± 4 neurons per bin, 36 sessions)',
             y=1.1, x=.02, ha='left', fontsize=7.5)
save(fig, 'geom_fig4_deciles.svg')


# ── Fig 5: CD alignment ───────────────────────────────────────────────────
al = ex[ex.kind == 'cd_align'].groupby(['sid', 'epoch', 'subpop'])['value'].mean().reset_index()
fig, axes = plt.subplots(1, 2, figsize=(4.4, 1.8))
order = ['all', 'CI', 'INT', 'CD']
cols = ['#34495E', CI_C, INT_C, CD_C]
for ax, ep in zip(axes, ['choice', 'stim']):
    g = al[al.epoch == ep]
    for i, (o, c) in enumerate(zip(order, cols)):
        v = g[g.subpop == o]['value']
        ax.bar(i, v.mean(), yerr=v.sem(), color=c, alpha=.75, width=.66,
               error_kw=dict(lw=.9, capsize=2))
        ax.scatter(np.full(len(v), i) + np.random.uniform(-.16, .16, len(v)), v,
                   s=2.5, color='k', alpha=.45, zorder=3, linewidths=0)
    ax.axhline(0, color='k', lw=.7)
    ax.set_xticks(range(4)); ax.set_xticklabels(order)
    ax.set_ylabel('cos(CD$_{choice,vis}$, CD$_{choice,aud}$)')
    ax.set_ylim(-.45, 1.0)
    w = g.pivot(index='sid', columns='subpop', values='value').dropna()
    ax.set_title(f'{ep} epoch — CI vs CD p={wilcoxon(w.CI, w.CD).pvalue:.1g}', loc='left')
save(fig, 'geom_fig5_cd_alignment.svg')


# ── Fig 6: pseudo-population confirmation ─────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(6.6, 1.9))
sub = pp[(pp.epoch == 'choice') & (pp.floor == 2)]
for ax, meas, title in zip(axes, ['ccgp_choice', 'sd', 'ccgp_outcome'],
                           ['CCGP (choice)', 'Shattering dim.', 'CCGP (outcome / XOR)']):
    for grp, c, lab in [('CI_fm', CI_C, 'CI'), ('CD_fm', CD_C, 'CD'), ('rand_nm', RND_C, 'random')]:
        g = sub[sub.subpop == grp].groupby('n_neurons')[meas]
        if not len(g):
            continue
        ax.errorbar(g.mean().index, g.mean(), yerr=g.sem(), fmt='o-', ms=3, lw=1.1,
                    color=c, capsize=1.6, label=lab)
    ax.set_xscale('log'); ax.set_xticks([50, 100, 200, 400])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.axhline(.5, color='#ccc', lw=.7, ls='--')
    ax.set_xlabel('neurons (matched)'); ax.set_ylabel(title); ax.set_title(title, loc='left')
axes[0].legend(frameon=False, loc='lower right')
fig.suptitle('Design (c) canonical pseudo-population — ctx × stimulus × choice, 23 sessions, '
             'n+FDE-matched, choice epoch', y=1.12, x=.02, ha='left', fontsize=7.5)
save(fig, 'geom_fig6_pseudopop.svg')


# ── Fig 7: per encoding class + intermediates ─────────────────────────────
bc = ex[ex.kind == 'by_class'].groupby(['sid', 'epoch', 'cls', 'subpop'])[
    ['ccgp_choice', 'sd']].mean().reset_index()
fig, axes = plt.subplots(1, 3, figsize=(6.8, 1.9))
for ax, meas, title in zip(axes[:2], ['ccgp_choice', 'sd'], ['CCGP (choice)', 'Shattering dim.']):
    g = bc[bc.epoch == 'choice']
    classes = ['Choice', 'Kinematics', 'Outcome']
    for i, cl in enumerate(classes):
        w = g[g.cls == cl].pivot(index='sid', columns='subpop', values=meas).dropna()
        if len(w) < 5:
            continue
        for j, (nm, c) in enumerate([('CI', CI_C), ('CD', CD_C)]):
            ax.bar(i + (j - .5) * .34, w[nm].mean(), yerr=w[nm].sem(), width=.32,
                   color=c, alpha=.8, error_kw=dict(lw=.9, capsize=2),
                   label=nm if i == 0 else None)
        p = wilcoxon(w.CI, w.CD).pvalue
        ax.text(i, max(w.CI.mean(), w.CD.mean()) * 1.03,
                f'p={p:.2g}\nn={len(w)}', ha='center', fontsize=5.6)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes)
    ax.set_ylabel(title); ax.set_title(f'{title} within encoding class', loc='left')
    if meas == 'ccgp_choice':
        ax.legend(frameon=False, loc='lower right')
        ax.set_ylim(0, 1.02)
    else:
        ax.set_ylim(.5, .72)

ax = axes[2]
rows = []
for ref in ['CI', 'CD']:
    iv = ex[ex.kind == f'int_vs_{ref}'].groupby(['sid', 'epoch', 'subpop'])[
        ['ccgp_choice', 'sd']].mean().reset_index()
    g = iv[iv.epoch == 'choice']
    for meas in ['ccgp_choice', 'sd']:
        w = g.pivot(index='sid', columns='subpop', values=meas).dropna()
        if len(w) < 5:
            continue
        rows.append((f'{meas}\nINT−{ref}', (w['INT'] - w[ref]).mean(),
                     (w['INT'] - w[ref]).sem(), wilcoxon(w['INT'], w[ref]).pvalue))
for i, (lab, d, se, p) in enumerate(rows):
    ax.errorbar(d, i, xerr=se, fmt='o', ms=3.6, capsize=2,
                color='#1a7a3a' if p < .05 else '#999')
ax.axvline(0, color='k', lw=.7)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=6)
ax.invert_yaxis(); ax.set_xlabel('Δ (intermediate − reference)')
ax.set_title('Intermediate units, n+FDE-matched', loc='left')
save(fig, 'geom_fig7_class_and_intermediate.svg')

print('\nall figures ->', FIG)
