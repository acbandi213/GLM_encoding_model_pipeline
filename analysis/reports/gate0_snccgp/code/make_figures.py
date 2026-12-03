"""Gate 0 figures. Reads the CSVs written by the Gate 0 runs; writes SVGs alongside them."""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': .7, 'xtick.major.width': .7, 'ytick.major.width': .7,
                     'figure.dpi': 200, 'savefig.bbox': 'tight'})
CI_C, CD_C, GR = '#3c6ce8', '#c0392b', '#888'


def save(fig, name):
    fig.savefig(os.path.join(D, name), format='svg', facecolor='white')
    plt.close(fig)
    print('wrote', name)


# ── F1: balancing feasibility ────────────────────────────────────────────────
T = pd.read_csv(os.path.join(D, 'trial_counts_by_session.csv'))
T = T[T.in_39]
fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.1))
mc = np.r_[T.ctx1_mincell, T.ctx2_mincell]
ax[0].hist(mc, bins=np.arange(0, 34, 2), color=GR, edgecolor='k', linewidth=.5)
for K, c in [(10, '#e8961c'), (15, CD_C)]:
    ax[0].axvline(K, color=c, ls='--', lw=1.2, label=f'K={K}')
ax[0].set_xlabel('smallest (stimulus × choice) cell, per session per context')
ax[0].set_ylabel('# session-contexts'); ax[0].legend(frameon=False, fontsize=6)
ax[0].set_title('78 session-contexts (39 sessions × 2)', fontsize=7)

Ks = np.arange(1, 31)
surv = [(T.min_cell_both >= k).sum() for k in Ks]
ax[1].plot(Ks, surv, '-o', color='k', ms=2.5, lw=1)
ax[1].axhline(39, color=GR, ls=':', lw=.8)
for K in (10, 15, 20, 25):
    n = (T.min_cell_both >= K).sum()
    ax[1].annotate(f'{n}', (K, n), textcoords='offset points', xytext=(0, 6),
                   ha='center', fontsize=6, color=CD_C)
ax[1].set_xlabel('minimum trials per (stimulus × choice) cell, K')
ax[1].set_ylabel('sessions surviving'); ax[1].set_ylim(0, 41)
ax[1].set_title('stimulus-balanced choice decoding is infeasible', fontsize=7, color=CD_C)
save(fig, 'F1_balancing_feasibility.svg')


# ── F2: Fig 3f decomposition ─────────────────────────────────────────────────
pub = pd.read_csv(os.path.join(D, 'fig3f_published_repro.csv'))
mw = pd.read_csv(os.path.join(D, 'fig3f_matchedwindow.csv'))
nm = pd.read_csv(os.path.join(D, 'fig3f_nmatched.csv'))
steps = [('published\n(as in Fig. 3f)', pub), ('matched\nwindow', mw), ('matched window\n+ matched n', nm)]
fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.3))
x = np.arange(len(steps))
for j, key in enumerate(['across', 'within']):
    for pop, c in [('CI', CI_C), ('CD', CD_C)]:
        m = [d[d['pop'] == pop][key].mean() for _, d in steps]
        e = [d[d['pop'] == pop][key].sem() for _, d in steps]
        ax[j].errorbar(x, m, yerr=e, marker='o', color=c, ms=4, lw=1.4, capsize=2, label=pop)
    ax[j].axhline(.5, color=GR, ls='--', lw=.8)
    ax[j].set_xticks(x); ax[j].set_xticklabels([s for s, _ in steps], fontsize=6)
    ax[j].set_ylabel(f'{key}-context accuracy'); ax[j].set_ylim(.45, 1.0)
    ax[j].legend(frameon=False, fontsize=6)
gaps = [d[d['pop'] == 'CI']['across'].mean() - d[d['pop'] == 'CD']['across'].mean() for _, d in steps]
for i, g in enumerate(gaps):
    ax[0].annotate(f'Δ={g:.3f}', (i, .48), ha='center', fontsize=6, color='k')
ax[0].set_title('CD "near chance" is partly the shorter window', fontsize=7)
save(fig, 'F2_fig3f_decomposition.svg')


# ── F3: choice vs stimulus under trial-set variants ──────────────────────────
V = pd.read_csv(os.path.join(D, 'gate0_variants.csv'))
order = [('correct', 'ch'), ('all', 'ch'), ('ipw', 'ch'), ('balanced', 'ch'),
         ('all', 'stim'), ('ipw', 'stim'), ('balanced', 'stim')]
names = ['correct\nchoice', 'all\nchoice', 'IPW\nchoice', 'balanced\nchoice',
         'all\nSTIM', 'IPW\nSTIM', 'balanced\nSTIM']
fig, ax = plt.subplots(figsize=(6.2, 2.3))
w = .26
for k, (pop, c) in enumerate([('CI', CI_C), ('CD', CD_C), ('resp', GR)]):
    m, e = [], []
    for v, l in order:
        g = V[(V['pop'] == pop) & (V.variant == v) & (V.label == l)]
        m.append(g.across.mean()); e.append(g.across.sem())
    ax.bar(np.arange(len(order)) + (k - 1) * w, m, w, yerr=e, color=c, capsize=1.5,
           edgecolor='k', linewidth=.4, label={'resp': 'all responsive'}.get(pop, pop))
ax.axhline(.5, color='k', ls='--', lw=.8)
ax.axvline(3.5, color='k', lw=.8)
ax.set_xticks(np.arange(len(order))); ax.set_xticklabels(names, fontsize=6)
ax.set_ylabel('across-context accuracy'); ax.set_ylim(.4, 1.0)
ax.legend(frameon=False, fontsize=6, ncol=3)
ax.set_title('choice generalises across contexts; the stimulus does not', fontsize=7)
save(fig, 'F3_choice_vs_stimulus.svg')


# ── F4: correct → error transfer ─────────────────────────────────────────────
X = pd.read_csv(os.path.join(D, 'transfer_correct_to_error.csv'))
fig, ax = plt.subplots(figsize=(3.1, 2.3))
pops = ['CI', 'CD', 'resp']
for i, p in enumerate(pops):
    g = X[X['pop'] == p].acc.values
    ax.scatter(np.full(len(g), i) + np.random.default_rng(0).normal(0, .06, len(g)), g,
               s=7, color={'CI': CI_C, 'CD': CD_C, 'resp': GR}[p], alpha=.55,
               edgecolors='none')
    ax.plot([i - .28, i + .28], [g.mean()] * 2, color='k', lw=1.6)
    pv = wilcoxon(g - .5).pvalue
    ax.annotate(f'{g.mean():.3f}\np={pv:.1e}', (i, 1.03), ha='center', fontsize=6)
ax.axhline(.5, color='k', ls='--', lw=.9)
ax.set_xticks(range(len(pops))); ax.set_xticklabels(['CI', 'CD', 'all responsive'], fontsize=7)
ax.set_ylabel('balanced accuracy on ERROR trials\n(trained on correct, labelled by choice)', fontsize=6)
ax.set_ylim(.2, 1.15)
ax.annotate('reads CHOICE', (2.45, .93), fontsize=6, color='#1a7a3a', ha='right')
ax.annotate('reads STIMULUS', (2.45, .30), fontsize=6, color=CD_C, ha='right')
save(fig, 'F4_correct_to_error.svg')


# ── F5: Fig 2 published vs repaired ──────────────────────────────────────────
fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.2))
for j, (f, tag, ref) in enumerate([('fig2_ch.csv', 'Fig. 2g  choice', (.93, .73)),
                                   ('fig2_oc.csv', 'Fig. 2h  outcome', (.97, .82))]):
    E = pd.read_csv(os.path.join(D, f))
    xs = np.arange(2)
    for k, (est, c) in enumerate([('published', GR), ('repaired', '#1a7a3a')]):
        g = E[E.est == est]
        m = [g.within.mean(), g.across.mean()]; e = [g.within.sem(), g.across.sem()]
        ax[j].bar(xs + (k - .5) * .34, m, .34, yerr=e, color=c, capsize=2,
                  edgecolor='k', linewidth=.4, label=est)
        for i, vv in enumerate(m):
            ax[j].annotate(f'{vv:.3f}', (xs[i] + (k - .5) * .34, vv + e[i] + .02),
                           ha='center', fontsize=5.5)
    ax[j].scatter(xs, ref, marker='_', s=110, color=CD_C, zorder=5, label='published value')
    ax[j].axhline(.5, color='k', ls='--', lw=.8)
    ax[j].set_xticks(xs); ax[j].set_xticklabels(['within', 'across'])
    ax[j].set_ylim(.4, 1.08); ax[j].set_ylabel('accuracy'); ax[j].set_title(tag, fontsize=7)
    ax[j].legend(frameon=False, fontsize=5.5, loc='lower left')
save(fig, 'F5_fig2_repaired.svg')
print('done')
