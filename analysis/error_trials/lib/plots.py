"""Figures of the error-trial analysis (Arial 6-7 pt, panels <= 2.5 in; PDF + PNG in analysis/error_trials/figures/)."""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.error_trials.lib import paths as P
from analysis.ti_td_profile.lib import plots as TPL, stats as ST

RD = ['TI', 'matchTI', 'random', 'matchTD', 'TD', 'all']
RCOL = dict(P.COL, all='#777777')
RLAB = {'TI': 'TI', 'matchTI': 'match\nTI', 'random': 'rand', 'matchTD': 'match\nTD', 'TD': 'TD', 'all': 'all'}
SAVED = []
style = TPL.style


def save(fig, name):
    os.makedirs(P.FIGURES, exist_ok=True)
    for ext in ('pdf', 'png'):
        f = os.path.join(P.FIGURES, f'{name}.{ext}'); fig.savefig(f, bbox_inches='tight', facecolor='white'); SAVED.append(f)


def _W(A, mode, task):
    d = A[(A['mode'] == mode) & (A.task == task)].dropna(subset=['acc_error'])
    return d, d.drop_duplicates('sid').set_index('sid').animal


def fig_acc(A, mode='within', tasks=('visual', 'audio'), name='a_correct_vs_error'):
    """Turn accuracy on held-out correct trials (open) and on error trials (filled) for every reader; grey lines = sessions."""
    fig, axes = plt.subplots(1, len(tasks), figsize=(2.5 * len(tasks), 2.2), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        d, an = _W(A, mode, task)
        for k, r in enumerate(RD):
            w = d[d.reader == r].set_index('sid')[['acc_correct', 'acc_error']].join(an).dropna()
            for _, s in w.iterrows():
                ax.plot([k - .17, k + .17], [s.acc_correct, s.acc_error], color='#CCCCCC', lw=.3, zorder=1)
            for dx, c, fill in ((-.17, 'acc_correct', 'white'), (.17, 'acc_error', RCOL[r])):
                lo, hi = ST.hier_boot_ci(w[c], w.animal)
                ax.errorbar(k + dx, w[c].mean(), yerr=[[w[c].mean() - lo], [hi - w[c].mean()]], fmt='o', ms=4, mfc=fill, mec=RCOL[r], mew=.9,
                            ecolor=RCOL[r], elinewidth=.9, capsize=1.5, zorder=3)
        ax.axhline(.5, color='#999999', lw=.6, ls=':', zorder=0)
        ax.set_xticks(range(len(RD))); ax.set_xticklabels([RLAB[r] for r in RD]); ax.set_ylim(.2, 1.02)
        ttl = {'visual': 'visual task', 'audio': 'audio task', 'mean': 'mean of tasks'}[task]
        ax.set_title(f'{ttl} ({d.sid.nunique()} sessions)' + ('' if mode == 'within' else '\ntrained on the other task'))
    axes[0, 0].set_ylabel('turn accuracy\n(open: correct trials, filled: error trials)')
    fig.tight_layout(w_pad=1.0); save(fig, name); return fig


def fig_index(I, A, mode='within', tasks=('visual', 'audio', 'mean'), name='b_action_index'):
    """Action index per reader: the index of the session means with its hierarchical-bootstrap CI; dots = sessions."""
    fig, axes = plt.subplots(1, len(tasks), figsize=(2.2 * len(tasks), 2.2), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        d, _ = _W(A, mode, task)
        for k, r in enumerate(RD):
            v = d[d.reader == r].action_index.dropna().clip(-2, 2)
            ax.scatter(k + np.random.default_rng(k).uniform(-.15, .15, len(v)), v, s=4, color=RCOL[r], alpha=.35, lw=0, zorder=1)
            i = I[(I['mode'] == mode) & (I.task == task) & (I.reader == r)].iloc[0]
            ax.errorbar(k, i.index_of_means, yerr=[[i.index_of_means - max(i.ci_lo, -2)], [min(i.ci_hi, 2) - i.index_of_means]], fmt='o', ms=4.5, color=RCOL[r], mec='black', mew=.5,
                        elinewidth=1.1, capsize=2, zorder=3)
        for y, t in ((1, 'turn'), (0, ''), (-1, 'cue')):
            ax.axhline(y, color='#999999', lw=.6, ls=':' if y else '-', zorder=0)
        ax.set_xticks(range(len(RD))); ax.set_xticklabels([RLAB[r] for r in RD]); ax.set_ylim(-2.05, 2.05)
        ax.set_title({'visual': 'visual task', 'audio': 'audio task', 'mean': 'mean of tasks'}[task])
    axes[0, 0].set_ylabel('action index\n(+1 turn, −1 cue)')
    fig.tight_layout(w_pad=1.0); save(fig, name); return fig


def fig_neuron(NN, RHO, name='d_neuron_index_vs_snccgp'):
    fig, ax = plt.subplots(figsize=(2.5, 2.2))
    TPL._cuts(ax, 'mouse')
    B = TPL._trace(ax, NN, 'snCCGP', 'idx', '#555555')
    for y in (0, 1):
        ax.axhline(y, color='#999999', lw=.6, ls=':', zorder=0)
    r = RHO[RHO.task == 'mean'].iloc[0]
    ax.set_ylim(-1.0, 1.6); ax.set_xlabel('snCCGP'); ax.set_ylabel('per-neuron action index')
    ax.set_title(f'Mouse PPC\nρ = {r.rho_mean:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]')
    fig.tight_layout(); save(fig, name); return fig


def fig_disagree(S, DS, null, name='e_disagreement'):
    fig, axes = plt.subplots(1, 2, figsize=(4.4, 2.2), gridspec_kw=dict(width_ratios=[1.5, 1]))
    ax = axes[0]
    for j, (comp, col, lab) in enumerate((('TD', P.COL['TD'], 'TI vs TD'), ('matchTD', P.COL['matchTD'], 'TI vs\nmatched-to-TD'))):
        s = S[S.comparison == comp]
        for _, q in s.iterrows():
            ax.plot([2.5 * j, 2.5 * j + 1], [q.p_err_agree, q.p_err_disagree], color='#CCCCCC', lw=.3, zorder=1)
        for k, c in enumerate(('p_err_agree', 'p_err_disagree')):
            lo, hi = ST.hier_boot_ci(s[c], s.animal)
            ax.errorbar(2.5 * j + k, s[c].mean(), yerr=[[s[c].mean() - lo], [hi - s[c].mean()]], fmt='o', ms=4.5, color=col, mec='black', mew=.5, elinewidth=1.1, capsize=2, zorder=3)
    ax.set_xticks([0, 1, 2.5, 3.5]); ax.set_xticklabels(['agree', 'disagree'] * 2); ax.set_ylabel('P(error)'); ax.set_ylim(0, 1)
    ax.set_title('readers: TI vs TD (black), TI vs matched-to-TD (grey)')
    ax = axes[1]; s = S[S.comparison == 'TD']; obs = (s.p_err_disagree - s.p_err_agree).mean(); sm = S[S.comparison == 'matchTD']
    ax.hist(null, bins=30, color='#CCCCCC'); ax.axvline(obs, color=P.COL['TD'], lw=1.2); ax.axvline((sm.p_err_disagree - sm.p_err_agree).mean(), color=P.COL['matchTD'], lw=1.2, ls='--')
    ax.set_xlabel('P(error | disagree) − P(error | agree)'); ax.set_ylabel('shuffles'); ax.set_title('TD shuffled (grey), observed (black),\nmatched-to-TD (dashed)')
    fig.tight_layout(w_pad=1.0); save(fig, name); return fig


def fig_fef(FS, FI, name='f_fef_retained'):
    fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.2))
    an = FS.drop_duplicates('sid').set_index('sid').animal
    ax = axes[0]
    for k, r in enumerate(RD):
        w = FS[FS.reader == r].set_index('sid')[['acc_saccade', 'acc_pursuit']].join(an).dropna()
        for _, s in w.iterrows():
            ax.plot([k - .17, k + .17], [s.acc_saccade, s.acc_pursuit], color='#CCCCCC', lw=.3, zorder=1)
        for dx, c, fill in ((-.17, 'acc_saccade', 'white'), (.17, 'acc_pursuit', RCOL[r])):
            lo, hi = ST.hier_boot_ci(w[c], w.animal)
            ax.errorbar(k + dx, w[c].mean(), yerr=[[w[c].mean() - lo], [hi - w[c].mean()]], fmt='o', ms=4, mfc=fill, mec=RCOL[r], mew=.9, ecolor=RCOL[r], elinewidth=.9, capsize=1.5, zorder=3)
    ax.axhline(.5, color='#999999', lw=.6, ls=':'); ax.set_xticks(range(len(RD))); ax.set_xticklabels([RLAB[r] for r in RD]); ax.set_ylim(.1, 1.02)
    ax.set_ylabel('direction accuracy\n(open: saccade, filled: pursuit)'); ax.set_title(f'Macaque FEF ({FS.sid.nunique()} sessions)')
    ax = axes[1]
    for k, r in enumerate(RD):
        v = FS[FS.reader == r].retained.dropna()
        ax.scatter(k + np.random.default_rng(k).uniform(-.15, .15, len(v)), v, s=4, color=RCOL[r], alpha=.4, lw=0)
        i = FI[FI.reader == r].iloc[0]
        ax.errorbar(k, i.retained_of_means, yerr=[[i.retained_of_means - i.ci_lo], [i.ci_hi - i.retained_of_means]], fmt='o', ms=4.5, color=RCOL[r], mec='black', mew=.5, elinewidth=1.1, capsize=2, zorder=3)
    ax.axhline(0, color='#999999', lw=.6); ax.axhline(1, color='#999999', lw=.6, ls=':')
    ax.set_xticks(range(len(RD))); ax.set_xticklabels([RLAB[r] for r in RD]); ax.set_ylabel('retained fraction'); ax.set_title('trained on saccade, tested on pursuit')
    fig.tight_layout(w_pad=1.0); save(fig, name); return fig
