"""Figures for Q1 and Q3 (read the small tables in results/; nothing is recomputed except the raw-tuning scatter).

    python -m analysis.reuse_separation.lib.plots

Style: Arial, 6-7 pt, panels <= 2.5 in wide, Fig. 3 / 4 colours. Each figure is written as .pdf and .png.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import rcParams

from analysis.reuse_separation.lib import paths as P, stats as ST

rcParams.update({'font.family': 'Arial', 'font.size': 6.5, 'axes.labelsize': 7, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
                 'axes.titlesize': 7, 'axes.spines.right': False, 'axes.spines.top': False, 'axes.linewidth': 0.6,
                 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
                 'pdf.fonttype': 42, 'legend.frameon': False, 'legend.fontsize': 6})
TITLE = {'mouse': 'Mouse PPC', 'fef': 'Macaque FEF'}
VAR = {'mouse': 'choice', 'fef': 'direction'}
C = P.COL


def _res(name, smoke=False):
    return pd.read_csv(os.path.join(P.RESULTS, 'smoke' if smoke else '', name))


def _save(fig, name):
    os.makedirs(P.FIGURES, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(P.FIGURES, f'{name}.{ext}'), dpi=400, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close(fig)
    return os.path.join(P.FIGURES, f'{name}.png')


def _p(p):
    return 'n.s.' if not np.isfinite(p) or p >= .05 else ('***' if p < .001 else ('**' if p < .01 else '*'))


def _mean_ci(ax, x, v, animals, color, ms=4.5):
    v = np.asarray(v, float); lo, hi = ST.hier_boot_ci(v, animals, n_boot=2000)
    m = np.nanmean(v)
    ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt='o', ms=ms, color=color, mec='white', mew=0.4, capsize=1.5, lw=1.0, zorder=5)


# ═══ raw tuning: what "interaction" looks like, one dot per neuron ════════════════════════════════════════════════════
def fig_raw_tuning():
    """d' for choice in task 1 against d' in task 2 on the DECODE half (split 0), coloured by the label-half class."""
    from analysis.nulls_labelfree import reuse
    from analysis.nulls_labelfree.surrogate import task_stats
    from analysis.reuse_separation.lib import data, labels as LB
    ns = reuse.function_namespace()
    fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.2))
    for ax, tag in zip(axes, ('mouse', 'fef')):
        pts = {k: [] for k in ('Int', 'TD', 'TI')}
        for sid in data.sessions(tag):
            e = data.load(tag, sid, cache=False); g = e['group']
            A, B = ns['make_halves'](e['y'], e['ctx'], seed=0, mode='interleaved')
            if np.bincount(2 * (e['ctx'][B] - 1) + e['y'][B], minlength=4).min() < P.MIN_PER:
                continue
            lab = LB.session_labels(tag, sid, 'interleaved', 0, len(g))['A']
            X = e['X'][:, g]
            d1 = task_stats(X, e['y'], B & (e['ctx'] == 1))['d']; d2 = task_stats(X, e['y'], B & (e['ctx'] == 2))['d']
            for k in pts:
                m = lab['cls'] == k
                pts[k].append(np.column_stack([d1[m], d2[m]]))
        lim = 2.6 if tag == 'mouse' else 2.2
        for k, col, a, s, z in (('Int', '#C8C8C8', .35, 1.5, 1), ('TD', C['TD'], .55, 2.5, 2), ('TI', C['TI'], .55, 2.5, 3)):
            v = np.concatenate(pts[k]); ax.scatter(v[:, 0], v[:, 1], s=s, color=col, alpha=a, lw=0, zorder=z, rasterized=True,
                                                   label=f'{k if k != "Int" else "middle"} (n = {len(v):,})')
        ax.plot([-lim, lim], [-lim, lim], color='k', lw=.5, ls='--', zorder=0); ax.axhline(0, color='k', lw=.4); ax.axvline(0, color='k', lw=.4)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect('equal')
        t1, t2 = P.TASKS[tag]
        ax.set_xlabel(f"{VAR[tag]} d′ in the {t1} task"); ax.set_ylabel(f"{VAR[tag]} d′ in the {t2} task"); ax.set_title(TITLE[tag])
        ax.legend(loc='upper left', handletextpad=.2, borderpad=.2, markerscale=2.5, fontsize=5.5, frameon=True, framealpha=.85, edgecolor='none')
    fig.tight_layout()
    return _save(fig, 'q1_0_raw_tuning')


# ═══ Q1 ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
Q1_ORDER = [('TD', 'TD'), ('matchTD', 'matched\nto TD'), ('random', 'random'), ('matchTI', 'matched\nto TI'), ('TI', 'TI')]


def fig_q1(smoke=False):
    S, R, T = _res('q1_sessions.csv', smoke), _res('q1_removal_sessions.csv', smoke), _res('q1_tests.csv', smoke)
    fig, axes = plt.subplots(2, 2, figsize=(4.9, 4.0))
    for j, tag in enumerate(('mouse', 'fef')):
        # (a) XOR accuracy by subset
        ax = axes[0, j]; d = S[S.tag == tag]
        W = ST.wide(d, 'acc_xor', [k for k, _ in Q1_ORDER]).dropna()
        x = np.arange(len(Q1_ORDER))
        for _, r in W.iterrows():
            ax.plot(x, [r[k] for k, _ in Q1_ORDER], color='#BBBBBB', lw=.4, alpha=.6, zorder=1)
        for i, (k, _) in enumerate(Q1_ORDER):
            _mean_ci(ax, i, W[k], W.animal, C[k])
        ax.axhline(.5, color='k', ls='--', lw=.5)
        t = T[(T.tag == tag) & (T.metric == 'XOR (pooled z)')].set_index('test')
        ax.text(.02, .98, f"TD vs matched {_p(t.loc['TD vs tuning-matched random', 'p'])}\nTI vs matched {_p(t.loc['TI vs tuning-matched random', 'p'])}"
                          f"\nTI vs chance {_p(t.loc['TI vs chance', 'p'])}", transform=ax.transAxes, va='top', fontsize=5.5)
        ax.set_xticks(x); ax.set_xticklabels([l for _, l in Q1_ORDER]); ax.set_xlim(-.5, len(x) - .5)
        ax.set_ylim(.42, 1.0); ax.set_ylabel('XOR (choice × task) accuracy'); ax.set_title(f'{TITLE[tag]}  (n = {len(W)} sessions)')
        ax.set_xlabel(f'{VAR[tag]} neurons in the decoder (n matched)')
        # (b) removal
        ax = axes[1, j]; r = R[R.tag == tag]; rng = np.random.default_rng(0)
        pos = {('TI', 'dccgp'): 0, ('TI', 'dxor'): 1, ('TD', 'dccgp'): 2.6, ('TD', 'dxor'): 3.6}
        for (cls, q), xx in pos.items():
            v = r[f'{q}_{cls}'].to_numpy(); col = C[cls]; filled = q == 'dxor'
            ax.scatter(xx + rng.normal(0, .07, len(v)), v, s=5, facecolor=col if filled else 'white', edgecolor=col, lw=.5, alpha=.7, zorder=2)
            lo, hi = ST.hier_boot_ci(v, r.animal, n_boot=2000); m = np.nanmean(v)
            ax.errorbar(xx, m, yerr=[[m - lo], [hi - m]], fmt='_', color='k', ms=9, capsize=1.5, lw=1.0, zorder=4)
            ax.text(xx, 1.0, _p(ST.wsr(v)), ha='center', va='bottom', fontsize=5.5, transform=ax.get_xaxis_transform())
        ax.axhline(0, color='k', ls='--', lw=.5)
        ax.set_xticks(list(pos.values())); ax.set_xticklabels(['CCGP\n(choice)', 'XOR', 'CCGP\n(choice)', 'XOR'])
        ax.text(.5, -.30, '− TI', ha='center', color=C['TI'], transform=ax.get_xaxis_transform(), fontsize=7)
        ax.text(3.1, -.30, '− TD', ha='center', color=C['TD'], transform=ax.get_xaxis_transform(), fontsize=7)
        ax.set_xlim(-.7, 4.3); ax.set_ylim((-.29, .09) if tag == 'mouse' else (-.47, .32))
        ax.set_ylabel('Δ accuracy vs matched\nrandom removal'); ax.set_title(f'n = {len(r)} sessions', fontsize=6)
    fig.tight_layout(h_pad=1.6)
    return _save(fig, 'q1_xor' + ('_smoke' if smoke else ''))


# ═══ Q3 ══════════════════════════════════════════════════════════════════════════════════════════════════════════════
def fig_q3(smoke=False):
    S, T = _res('q3_sessions.csv', smoke), _res('q3_tests.csv', smoke)
    fig, axes = plt.subplots(2, 2, figsize=(4.9, 4.1))
    for j, tag in enumerate(('mouse', 'fef')):
        d = S[S.tag == tag]
        # (a) CCGP(choice) vs SD for the full group and the removal conditions (sessions that have every condition)
        ax = axes[0, j]
        X, Y = ST.wide(d, 'pipe_across', ['full', '-TI', '-TD', '-rTI', '-rTD']).dropna(), ST.wide(d, 'sd', ['full', '-TI', '-TD', '-rTI', '-rTD']).dropna()
        style = {'full': ('#555555', 'o', 'full group'), '-TI': (C['TI'], 'o', '− TI'), '-TD': (C['TD'], 'o', '− TD'),
                 '-rTI': (C['TI'], 's', '− random (n of TI)'), '-rTD': (C['TD'], 's', '− random (n of TD)')}
        mx, my = {k: X[k].mean() for k in style}, {k: Y[k].mean() for k in style}
        for k, (col, mk, lab) in style.items():
            open_ = k.startswith('-r')
            if k == 'full':
                xe = ye = None
            else:           # error bars: 95% hierarchical-bootstrap CI of the WITHIN-SESSION change from the full group
                dx, dy = X[k] - X['full'], Y[k] - Y['full']
                xl, xh = ST.hier_boot_ci(dx, X.animal, n_boot=2000); yl, yh = ST.hier_boot_ci(dy, Y.animal, n_boot=2000)
                xe, ye = [[dx.mean() - xl], [xh - dx.mean()]], [[dy.mean() - yl], [yh - dy.mean()]]
            ax.errorbar(mx[k], my[k], xerr=xe, yerr=ye, fmt=mk, ms=4.2, color=col, mfc='white' if open_ else col, mec=col, mew=.8,
                        capsize=0, lw=.7, label=lab, zorder=4 if not open_ else 3)
        for k in ('-TI', '-TD'):
            ax.annotate('', xy=(mx[k], my[k]), xytext=(mx['full'], my['full']),
                        arrowprops=dict(arrowstyle='-|>', color=style[k][0], lw=.9, shrinkA=3, shrinkB=3, mutation_scale=6), zorder=2)
        ax.set_xlabel('CCGP (choice), across-task accuracy'); ax.set_ylabel('Shattering dimensionality')
        ax.set_title(f'{TITLE[tag]}  (n = {len(X)} sessions)')
        ax.set_ylim(min(my.values()) - .022, max(my.values()) + .012)
        if j == 0:
            ax.legend(loc='lower right', handletextpad=.3, borderpad=0, labelspacing=.25, fontsize=5.2)
        # (b) per-dichotomy accuracy, TI-only vs TD-only
        ax = axes[1, j]
        cols = [('acc_choice', 'choice'), ('acc_task', 'task'), ('acc_xor', 'XOR'), ('sd', 'SD\n(mean)')]
        for i, (c, lab) in enumerate(cols):
            W = ST.wide(d, c, ['TI', 'TD']).dropna()
            for k, off in (('TI', -.19), ('TD', .19)):
                m = W[k].mean(); lo, hi = ST.hier_boot_ci(W[k], W.animal, n_boot=2000)
                ax.bar(i + off, m - .5, bottom=.5, width=.34, color=C[k], alpha=.9 if c != 'sd' else .55, label=f'{k} only' if i == 0 else None)
                ax.errorbar(i + off, m, yerr=[[m - lo], [hi - m]], fmt='none', ecolor='#777777' if k == 'TD' else 'k', capsize=1.5, lw=.8)
            ax.text(i, 1.0, _p(ST.wsr(W.TI, W.TD)), ha='center', va='bottom', fontsize=5.5)
        ax.axhline(.5, color='k', ls='--', lw=.5)
        ax.set_xticks(range(len(cols))); ax.set_xticklabels([l for _, l in cols]); ax.set_ylim(.45, 1.04)
        ax.set_ylabel('5-fold accuracy'); ax.set_xlabel('dichotomy of the four conditions'); ax.set_title(f'n = {len(W)} sessions, n matched', fontsize=6)
        if j == 0:
            ax.legend(loc='upper right', bbox_to_anchor=(1.0, .93), handlelength=1, borderpad=0)
    fig.tight_layout(h_pad=1.6)
    return _save(fig, 'q3_ccgp_sd' + ('_smoke' if smoke else ''))


if __name__ == '__main__':
    for f in (fig_raw_tuning, fig_q1, fig_q3):
        print(f())
