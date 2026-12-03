"""Scratch figure: within-task decoding in the preferred vs non-preferred task (populations) and the single-neuron held-out picture."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig_dir = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/figures/scratch/Fig4_td_preferred_task/v5/'
plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none'})
COL = {'TD': '#111111', 'random': '#888888', 'TI': '#1E86B5', 'Int': '#BBBBBB'}
T = pd.read_csv('td_pref_v5_acc.csv'); T = T[T.n_units >= 6]; N = pd.read_csv('td_pref_v5_single_neuron_sessions.csv')
fig, axs = plt.subplots(2, 2, figsize=(5.2, 4.4))
for r, (name, ttl) in enumerate((('Mouse PPC — choice', 'Mouse PPC'), ('Macaque FEF — hemifield', 'Monkey FEF'))):
    d = T[T.dataset == name]; C = d.groupby(['sid', 'pop'])[['w_pref', 'w_non']].mean().unstack('pop').dropna(); ax = axs[r, 0]
    for i, (pop, lab) in enumerate((('TD_pref', 'TD'), ('rand_pref', 'random'), ('TI_pref', 'TI'))):
        a, b = C['w_pref'][pop], C['w_non'][pop]; c = COL[lab]
        for u, v in zip(a, b): ax.plot([i - .17, i + .17], [u, v], color=c, lw=.4, alpha=.25)
        ax.scatter(np.full(len(a), i - .17), a, s=6, facecolors='none', edgecolors=c, lw=.4, alpha=.5); ax.scatter(np.full(len(b), i + .17), b, s=6, facecolors='none', edgecolors=c, lw=.4, alpha=.5)
        ax.errorbar(i - .17, a.mean(), yerr=a.sem(), fmt='o', ms=5, color=c, capsize=2, zorder=5); ax.errorbar(i + .17, b.mean(), yerr=b.sem(), fmt='o', ms=5, mfc='white', color=c, capsize=2, zorder=5)
        ax.text(i, 1.03, f'{a.mean():.2f} / {b.mean():.2f}', ha='center', fontsize=6, color=c)
    ax.axhline(.5, color='k', ls='--', lw=.6); ax.set_xticks(range(3)); ax.set_xticklabels(['TD only', 'random', 'TI only']); ax.set_ylim(.35, 1.08); ax.set_yticks([.4, .6, .8, 1])
    ax.set_ylabel('Within-task decoding acc.'); ax.set_title(f'{ttl}: populations (n = {len(C)} sessions)\nfilled = preferred task, open = non-preferred', fontsize=7)
    d = N[N.dataset == name]; ax = axs[r, 1]
    for i, cls in enumerate(('TD', 'Int', 'TI')):
        g = d[d.cls == cls]; c = COL[cls] if cls != 'Int' else '#888888'
        for u, v in zip(g.held_pref, g.held_non): ax.plot([i - .17, i + .17], [u, v], color=c, lw=.4, alpha=.25)
        ax.errorbar(i - .17, g.held_pref.mean(), yerr=g.held_pref.sem(), fmt='o', ms=5, color=c, capsize=2, zorder=5); ax.errorbar(i + .17, g.held_non.mean(), yerr=g.held_non.sem(), fmt='o', ms=5, mfc='white', color=c, capsize=2, zorder=5)
        ax.text(i, .86, f'same pref.\n{100 * g.same_pref.mean():.0f} %', ha='center', fontsize=6, color=c)
    ax.axhline(.5, color='k', ls='--', lw=.6); ax.set_xticks(range(3)); ax.set_xticklabels(['TD', 'Int', 'TI']); ax.set_ylim(.45, .92)
    ax.set_ylabel('Single-neuron acc. (held-out half)'); ax.set_title(f'{ttl}: single neurons\npreferred task set on the other half of the trials', fontsize=7)
plt.tight_layout()
plt.savefig(fig_dir + 'td_pref_vs_nonpref_v5.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.savefig(fig_dir + 'td_pref_vs_nonpref_v5.png', dpi=220, bbox_inches='tight', facecolor='white')
