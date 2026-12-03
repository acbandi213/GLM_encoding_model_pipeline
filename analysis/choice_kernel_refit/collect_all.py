"""Collect index_all.py results into one per-neuron table, report group sizes and repeatability, and draw candidate ways of showing the
cross-task 'generalization' continuum as a histogram.
    python -m analysis.choice_kernel_refit.collect_all"""
import os, glob, pickle
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from analysis.choice_kernel_refit.refit import OUT, ROOT
from analysis.choice_kernel_refit.index_all import RES, INDEX
rcParams['font.family'] = 'Arial'; rcParams['axes.spines.right'] = False; rcParams['axes.spines.top'] = False
fig_dir = os.path.join(ROOT, 'figures', 'scratch', 'choice_clusters', ''); INK, MUTED = '#222222', '#8A8A8A'; THR = 0.01
GCOL = {'same preference in both tasks': '#2a78d6', 'one task only': '#eda100', 'both tasks, unrelated pattern': '#1baf7a', 'opposite preference': '#e34948', 'no side preference': '#B8B8B8'}
cosine = lambda a, b: (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)


def groups(T, s=''):
    sel = (T[f'within1{s}'] > THR) | (T[f'within2{s}'] > THR); both = (T[f'within1{s}'] > THR) & (T[f'within2{s}'] > THR)
    return np.where(~sel, 'no side preference', np.where(T[f'transfer{s}'] > THR, 'same preference in both tasks', np.where(T[f'flipped{s}'] > THR, 'opposite preference', np.where(both, 'both tasks, unrelated pattern', 'one task only'))))


def load():
    rows = []
    for f in sorted(glob.glob(RES + '*.pkl')):
        r = pickle.load(open(f, 'rb')); d = pd.DataFrame({'sid': r['sid'], 'col': r['cols']}); d['animal'] = r['sid'].split('_')[0]; d['seconds'] = r['seconds']; d['min_trials_per_cell'] = min(r['n_all'])
        for h, s in (('all', ''), ('A', '_A'), ('B', '_B')):
            if h not in r: continue
            g = r[h]
            for k in ('within', 'transfer', 'flipped'): d[f'{k}1{s}'] = g[f'{k}1']; d[f'{k}2{s}'] = g[f'{k}2']; d[f'{k}{s}'] = (g[f'{k}1'] + g[f'{k}2']) / 2
            d[f'agreement{s}'] = (d[f'transfer{s}'] - d[f'flipped{s}']) / 2; d[f'fde_own{s}'] = (g['fde_own1'] + g['fde_own2']) / 2
            d[f'kernel_similarity{s}'] = cosine(r[f'diff_{h}'][1].T, r[f'diff_{h}'][2].T)
        if 'A' in r and 'B' in r:   # cross-task similarity with the two tasks' kernels taken from DIFFERENT trial halves, and each task's own repeatability
            d['kernel_similarity_xhalf'] = (cosine(r['diff_A'][1].T, r['diff_B'][2].T) + cosine(r['diff_B'][1].T, r['diff_A'][2].T)) / 2
            d['kernel_repeat'] = (cosine(r['diff_A'][1].T, r['diff_B'][1].T) + cosine(r['diff_A'][2].T, r['diff_B'][2].T)) / 2
        rows.append(d)
    T = pd.concat(rows, ignore_index=True); I = pd.read_csv(INDEX, dtype={'half': str})
    T = T.merge(I[I.half == 'all'][['sid', 'col', 'snCCGP', 'sn_within']], on=['sid', 'col'], how='left')
    T['group'] = groups(T); has = T.within_A.notna() & T.within_B.notna(); T.loc[has, 'group_A'] = groups(T[has], '_A'); T.loc[has, 'group_B'] = groups(T[has], '_B')
    T['transfer_fraction'] = np.where((T.within1 + T.within2) / 2 > THR, (T.transfer1 + T.transfer2) / (T.within1 + T.within2), np.nan)
    return T


if __name__ == '__main__':
    T = load(); T.to_csv(OUT + 'all_sessions_table.csv', index=False); pd.set_option('display.width', 250); order = list(GCOL)
    S = T.groupby('sid').agg(n=('col', 'size'), seconds=('seconds', 'first'), min_trials=('min_trials_per_cell', 'first'), halves=('within_A', lambda s: s.notna().all()))
    print(f'{len(T):,} neurons, {T.sid.nunique()} sessions, {T.animal.nunique()} animals; compute {S.seconds.sum() / 60:.0f} session-minutes (median {S.seconds.median():.0f} s per session); sessions with the two-halves repeat: {int(S.halves.sum())}')
    print('medians:', T[['within', 'transfer', 'flipped', 'agreement', 'fde_own']].median().round(4).to_dict())
    G = pd.DataFrame({'n': T.group.value_counts(), 'share': T.group.value_counts(normalize=True), 'within': T.groupby('group').within.median(), 'agreement': T.groupby('group').agreement.median(),
                      'kernel similarity': T.groupby('group').kernel_similarity.median(), 'snCCGP': T.groupby('group').snCCGP.median()}).reindex(order)
    H = T[T.group_A.notna()]; G['same group on other half'] = H.groupby('group_A').apply(lambda g: (g.group_B == g.group_A).mean()).reindex(order); G['by chance'] = H.group_B.value_counts(normalize=True).reindex(order)
    print('\ngroups (all trials), and how often a neuron grouped on half A gets the same group on half B:'); print(G.round(3).to_string())
    print('\nshare of each animal\'s neurons per group:'); print((100 * pd.crosstab(T.animal, T.group, normalize='index')).reindex(columns=order).round(0).astype(int).assign(n=T.groupby('animal').size()).to_string())
    r = lambda a, b, d=H: float(d[[a, b]].dropna().corr().iloc[0, 1]); rs = lambda a, b, d=T: float(d[[a, b]].dropna().corr(method='spearman').iloc[0, 1])
    print('\nrepeatability, same number from two disjoint trial halves (r across neurons): within %.2f, transfer %.2f, agreement %.2f, kernel similarity %.2f' % (r('within_A', 'within_B'), r('transfer_A', 'transfer_B'), r('agreement_A', 'agreement_B'), r('kernel_similarity_A', 'kernel_similarity_B')))
    I = pd.read_csv(INDEX, dtype={'half': str}); sn = I[I.half == '0'].merge(I[I.half == '1'], on=['sid', 'col'], suffixes=('_0', '_1')); print('   snCCGP on the paper\'s two halves, same neurons: %.2f' % np.corrcoef(sn.snCCGP_0, sn.snCCGP_1)[0, 1])
    print('per session, agreement A vs B: median r %.2f (range %.2f to %.2f)' % tuple(H.groupby('sid').apply(lambda g: np.corrcoef(g.agreement_A, g.agreement_B)[0, 1]).quantile([.5, 0, 1])))
    print('kernel similarity between tasks: all trials median %.2f; tasks taken from different halves %.2f; the same task across halves (ceiling) %.2f' % (T.kernel_similarity.median(), T.kernel_similarity_xhalf.median(), T.kernel_repeat.median()))
    print('rank correlation with snCCGP: agreement %.2f, transfer %.2f, kernel similarity %.2f, transfer fraction %.2f; within vs snCCGP within-task accuracy %.2f' % (rs('agreement', 'snCCGP'), rs('transfer', 'snCCGP'), rs('kernel_similarity', 'snCCGP'), rs('transfer_fraction', 'snCCGP'), rs('within', 'sn_within')))
    print('agreement vs within (rank) %.2f ; kernel similarity vs within %.2f ; transfer fraction vs within %.2f' % (rs('agreement', 'within'), rs('kernel_similarity', 'within'), rs('transfer_fraction', 'within')))
    sel = T.within > THR; print(f'neurons with a side preference (within > {THR}): {int(sel.sum()):,} ({100 * sel.mean():.0f}%); transfer fraction among them: median {T.transfer_fraction.median():.2f}, below 0 in {100 * (T.transfer_fraction < 0).mean() / sel.mean():.0f}%')

    # candidate histograms
    fig, axes = plt.subplots(1, 4, figsize=(8.6, 2.3))
    def stacked(ax, col, bins, d=T):
        ax.hist([d[col][d.group == g].clip(bins[0], bins[-1]).dropna() for g in order], bins=bins, stacked=True, color=[GCOL[g] for g in order], label=order, lw=0); ax.axvline(0, color=INK, lw=0.5)
    stacked(axes[0], 'agreement', np.linspace(-0.1, 0.4, 51)); axes[0].set_xlabel('agreement between tasks\n(held-out deviance; opposite ← 0 → same)', fontsize=6); axes[0].set_title('A. signed transfer gain', fontsize=7)
    stacked(axes[1], 'transfer_fraction', np.linspace(-1, 1.5, 51)); axes[1].set_xlabel('share of the side preference that\ncarries over to the other task', fontsize=6); axes[1].set_title('B. transfer fraction (side-selective neurons only)', fontsize=7); axes[1].axvline(1, color=INK, lw=0.5, ls='--')
    stacked(axes[2], 'kernel_similarity', np.linspace(-1, 1, 41)); axes[2].set_xlabel('similarity of the left / right pattern\nalong the maze in the two tasks (−1 to 1)', fontsize=6); axes[2].set_title('C. kernel similarity', fontsize=7)
    stacked(axes[3], 'snCCGP', np.linspace(0.3, 1, 36)); axes[3].set_xlabel('snCCGP (today\'s index)', fontsize=6); axes[3].set_title('for reference', fontsize=7); axes[3].axvline(0.5, color=INK, lw=0.5, ls='--')
    for ax in axes: ax.tick_params(labelsize=6, width=0.5, length=2)
    axes[0].set_ylabel('neurons', fontsize=6); axes[3].legend(frameon=False, fontsize=5, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    plt.tight_layout(); plt.savefig(fig_dir + 'generalization_index_candidates.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.savefig(fig_dir + 'preview/generalization_index_candidates.png', dpi=220, bbox_inches='tight', facecolor='white', edgecolor='none')
