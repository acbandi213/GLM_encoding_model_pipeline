"""Figures of the TI / TD profile analysis. Arial, 6-7 pt, panels <= 2.5 in wide; every figure is saved as PDF and PNG in
analysis/ti_td_profile/figures/ and its paths are returned."""
from __future__ import annotations

import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams
from statsmodels.nonparametric.smoothers_lowess import lowess

from analysis.ti_td_profile.lib import paths as P, stats as ST
from analysis.ti_td_profile.lib import profile as PR

SAVED = []


def style():
    rcParams.update({'font.family': 'Arial', 'font.size': 6.5, 'axes.labelsize': 7, 'axes.titlesize': 7, 'xtick.labelsize': 6,
                     'ytick.labelsize': 6, 'legend.fontsize': 6, 'axes.spines.right': False, 'axes.spines.top': False,
                     'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 2.5,
                     'ytick.major.size': 2.5, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.dpi': 150, 'savefig.dpi': 300,
                     'legend.frameon': False})


def save(fig, name):
    os.makedirs(P.FIGURES, exist_ok=True)
    out = []
    for ext in ('pdf', 'png'):
        f = os.path.join(P.FIGURES, f'{name}.{ext}')
        fig.savefig(f, bbox_inches='tight', facecolor='white'); out.append(f)
    SAVED.extend(out)
    return out


def _cuts(ax, tag):
    ti, td = P.cuts(tag)
    ax.axvline(.5, color='#999999', lw=.6, zorder=0)
    ax.axvline(ti, color=P.COL['TI'], lw=.7, ls='--', zorder=0); ax.axvline(td, color=P.COL['TD'], lw=.7, ls='--', zorder=0)


def _trace(ax, D, x, y, color, points=True, label=None, n_bins=20, frac=.5):
    """Light points, binned means with 95% CI (20 quantile bins of x) and a LOWESS line."""
    d = D[[x, y, 'sid', 'animal']].dropna()
    if points:
        ax.scatter(d[x], d[y], s=1.2, color=color, alpha=.12, lw=0, rasterized=True, zorder=1)
    B = ST.binned(d, x, y, n_bins=n_bins)
    lo = lowess(d[y].to_numpy(), d[x].to_numpy(), frac=frac, it=0, delta=.005, return_sorted=True)
    lo = lo[(lo[:, 0] >= B.x.min()) & (lo[:, 0] <= B.x.max())]            # drawn over the range of the bin centres only
    ax.plot(lo[:, 0], lo[:, 1], color=color, lw=1.0, zorder=3, label=label)
    ax.errorbar(B.x, B['mean'], yerr=[B['mean'] - B.lo, B.hi - B['mean']], fmt='o', ms=2.2, color=color, mec='white', mew=.3,
                elinewidth=.6, capsize=0, zorder=4)
    return B


def _ylim(ax, Bs, D, cols, floor=0.0):
    top = max(float(np.nanmax(B.hi)) for B in Bs) * 1.35
    top = max(top, float(np.nanpercentile(D[cols].to_numpy(), 90)))
    ax.set_ylim(floor - .04 * top, top)


def share_panel(ax, D, tag, label, rho=None, title=None, ylabel=True):
    """snCCGP (x) vs lesion contribution share (y) of one simplified label. Mouse stimulus: visual, auditory and their sum."""
    _cuts(ax, tag)
    if tag == 'mouse' and label == 'stimulus':
        Bs = [_trace(ax, D, 'snCCGP', 'share_stimulus', P.COL['sum'], points=True, label='sum'),
              _trace(ax, D, 'snCCGP', 'share_stim_visual', P.COL['T1'], points=False, label='visual'),
              _trace(ax, D, 'snCCGP', 'share_stim_audio', P.COL['T2'], points=False, label='auditory')]
        _ylim(ax, Bs, D, ['share_stimulus'])
        ax.legend(loc='upper right', handlelength=1.2, borderaxespad=0.1, labelspacing=.2)
    else:
        Bs = [_trace(ax, D, 'snCCGP', f'share_{label}', P.COL['sum'])]
        _ylim(ax, Bs, D, [f'share_{label}'])
    ax.set_xlabel('snCCGP')
    if ylabel:
        ax.set_ylabel('lesion share (ΔFDE / FDE)')
    t = title or PR.PRETTY.get(label, label)
    if rho is not None:
        t += f'\nρ = {rho["rho_mean"]:+.2f} [{rho["ci_lo"]:+.2f}, {rho["ci_hi"]:+.2f}]'
    ax.set_title(t)


def fig_share_grid(DD, RHO, labels=None, name='item1_share_vs_snccgp'):
    """One row per species, one panel per simplified label."""
    labels = labels or PR.PRIMARY
    fig, axes = plt.subplots(2, len(labels), figsize=(2.0 * len(labels), 3.7), squeeze=False)
    for i, tag in enumerate(('mouse', 'fef')):
        for j, lab in enumerate(labels):
            r = RHO[(RHO.tag == tag) & (RHO.label == lab)].iloc[0]
            share_panel(axes[i, j], DD[tag], tag, lab, rho=r, ylabel=(j == 0),
                        title=f'{P.SPECIES_LABEL[tag]} · {PR.PRETTY[lab]}' + (' (target onset)' if (tag, lab) == ('fef', 'stimulus') else ''))
    fig.tight_layout(w_pad=.8, h_pad=1.2)
    return fig, save(fig, name)


def fig_ti_td_bars(PER, TESTS, name='item1_ti_td_bars'):
    """Session means of each share for TI and TD neurons: bars = mean over sessions, error = hierarchical-bootstrap 95% CI,
    grey lines = sessions, p = paired Wilcoxon across sessions."""
    panels = {'mouse': ['stim_visual', 'stim_audio', 'stimulus', 'context', 'outcome', 'kinematics'],
              'fef': ['stimulus', 'context', 'outcome', 'kinematics', 'events', 'direction_diff']}
    fig, axes = plt.subplots(2, 6, figsize=(7.4, 3.5), squeeze=False)
    for i, tag in enumerate(('mouse', 'fef')):
        for j, lab in enumerate(panels[tag]):
            ax = axes[i, j]
            W = PER[(PER.tag == tag) & (PER.label == lab)][['TI', 'TD', 'animal']].dropna()
            for _, r in W.iterrows():
                ax.plot([0, 1], [r.TI, r.TD], color='#BBBBBB', lw=.35, zorder=1)
            for k, c in enumerate(('TI', 'TD')):
                lo, hi = ST.hier_boot_ci(W[c], W.animal)
                ax.bar(k, W[c].mean(), width=.62, color=P.COL[c], alpha=.85, zorder=2)
                ax.errorbar(k, W[c].mean(), yerr=[[W[c].mean() - lo], [hi - W[c].mean()]], color='#E0452F', lw=.9, capsize=1.5, zorder=3)
            t = TESTS[(TESTS.tag == tag) & (TESTS.label == lab)].iloc[0]
            ax.set_title(f'{PR.PRETTY[lab]}' + (' (target)' if (tag, lab) == ('fef', 'stimulus') else '') + f'\np = {ST.fmt_p(t.p)}, n = {int(t.n)}')
            ax.set_xticks([0, 1]); ax.set_xticklabels(['TI', 'TD']); ax.set_xlim(-.6, 1.6)
            ax.set_ylim(0, max(float(np.nanpercentile(W[['TI', 'TD']].to_numpy(), 97)) * 1.15, 1e-3))
            if j == 0:
                ax.set_ylabel(f'{P.SPECIES_LABEL[tag]}\nlesion share (session mean)')
    fig.tight_layout(w_pad=.6, h_pad=1.2)
    return fig, save(fig, name)


def fig_dfde(DD, RHO, name='item1_dfde_vs_snccgp'):
    """snCCGP against the un-normalised ΔFDE: mouse, the visual and audio groups summed (visual_stim + visual_context +
    audio_stim + audio_context, the paper's Visual + Audio classes); FEF, the context group. ρ = within-session Spearman."""
    spec = {'mouse': ('sensory', 'ΔFDE, visual + audio groups'), 'fef': ('context', 'ΔFDE, context group')}
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 2.2))
    for ax, tag in zip(axes, ('mouse', 'fef')):
        lab, yl = spec[tag]; D = DD[tag]; _cuts(ax, tag)
        B = _trace(ax, D, 'snCCGP', f'dfde_{lab}', P.COL['sum'])
        _ylim(ax, [B], D, [f'dfde_{lab}'])
        r = RHO[(RHO.tag == tag) & (RHO.label == lab)].iloc[0]
        ax.set_xlabel('snCCGP'); ax.set_ylabel(yl)
        ax.set_title(f'{P.SPECIES_LABEL[tag]}\nρ = {r.abs_rho_mean:+.2f} [{r.abs_ci_lo:+.2f}, {r.abs_ci_hi:+.2f}], p = {ST.fmt_p(r.abs_p)}')
    fig.tight_layout(w_pad=1.2)
    return fig, save(fig, name)


SEC_COL = {'stimulus': '#C0504D', 'context': '#9467BD', 'outcome': '#2CA02C', 'kinematics': '#7F7F7F', 'events': '#BCBD22',
           'other': '#D9D9D9', 'none': '#F2F2F2'}


def fig_second_largest(F, name='item1_second_largest'):
    fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.0))
    for ax, tag in zip(axes, ('mouse', 'fef')):
        f = F[F.tag == tag].set_index('ti_td').reindex(['TI', 'Int', 'TD'])
        bottom = np.zeros(3)
        for c in PR.SECOND[tag] + ['none']:
            v = f[c].to_numpy(float)
            ax.bar(range(3), v, bottom=bottom, color=SEC_COL[c], width=.7, label=PR.PRETTY.get(c, c), edgecolor='white', lw=.3)
            bottom += v
        ax.set_xticks(range(3)); ax.set_xticklabels([f'{k}\n(n = {int(f.loc[k, "n"]):,})' for k in ('TI', 'Int', 'TD')])
        ax.set_ylim(0, 1); ax.set_ylabel('fraction of neurons'); ax.set_title(f'{P.SPECIES_LABEL[tag]} · largest non-choice share')
        ax.legend(loc='center left', bbox_to_anchor=(1.0, .5), handlelength=1, labelspacing=.25)
    fig.tight_layout(w_pad=1.0)
    return fig, save(fig, name)


def fig_modality(D, name='item1_mouse_modality'):
    """Mouse: visual vs auditory stimulus share per neuron, and the modality concentration of the stimulus share by class."""
    fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.1))
    ax = axes[0]
    for c in ('Int', 'TI', 'TD'):
        d = D[D.ti_td == c]
        ax.scatter(d.share_stim_visual, d.share_stim_audio, s=1.6, color=P.COL[c], alpha=.25 if c == 'Int' else .45, lw=0,
                   rasterized=True, label=c, zorder={'Int': 1, 'TI': 2, 'TD': 3}[c])
    lim = float(np.nanpercentile(D[['share_stim_visual', 'share_stim_audio']].to_numpy(), 99.5))
    ax.set_xlim(-.02 * lim, lim); ax.set_ylim(-.02 * lim, lim); ax.plot([0, lim], [0, lim], color='#999999', lw=.5, zorder=0)
    ax.set_xlabel('visual stimulus share'); ax.set_ylabel('auditory stimulus share'); ax.set_title('Mouse PPC · stimulus share by modality')
    ax.legend(loc='upper right', markerscale=3, handletextpad=.2)
    ax = axes[1]
    d = D[D.share_stimulus > PR.MIN_STIM].assign(conc=lambda t: np.maximum(t.share_stim_visual, t.share_stim_audio) / t.share_stimulus)
    for c in ('Int', 'TI', 'TD'):
        v = np.sort(d[d.ti_td == c].conc.to_numpy())
        ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=P.COL[c], lw=1, label=f'{c} (n = {len(v):,})')
    ax.set_xlabel('larger modality / (visual + auditory)'); ax.set_ylabel('cumulative fraction'); ax.set_xlim(.5, 1.0)
    ax.set_title(f'modality concentration (stimulus share > {PR.MIN_STIM})'); ax.legend(loc='upper left')
    fig.tight_layout(w_pad=1.0)
    return fig, save(fig, name)


# ═══ Item 2 ══════════════════════════════════════════════════════════════════════════════════════════════════════════
GROUPS = ['TI', 'matchTI', 'random', 'matchTD', 'TD']
GLAB = {'TI': 'TI', 'matchTI': 'match\nTI', 'random': 'rand', 'matchTD': 'match\nTD', 'TD': 'TD'}
WIN_LABEL = {'decode': 'decode window', 'prestim': 'pre-stimulus', 'prestim_1s': 'pre-stimulus −1..0 s',
             'stim': 'stimulus epoch', 'choice': 'choice epoch'}


def group_panel(ax, S, tag, window, n, col='acc_task', ylabel=True, ylim=None):
    d = S[(S.tag == tag) & (S.window == window) & (S.n == n)]
    W = d.pivot(index='sid', columns='set', values=col).reindex(columns=GROUPS).join(d.drop_duplicates('sid').set_index('sid').animal).dropna()
    for _, r in W.iterrows():
        ax.plot(range(5), [r[g] for g in GROUPS], color='#BBBBBB', lw=.35, zorder=1)
    for k, g in enumerate(GROUPS):
        lo, hi = ST.hier_boot_ci(W[g], W.animal)
        ax.errorbar(k, W[g].mean(), yerr=[[W[g].mean() - lo], [hi - W[g].mean()]], fmt='o', ms=4, color=P.COL[g], mec='black', mew=.4,
                    elinewidth=1.0, capsize=1.5, zorder=3)
    ax.axhline(.5, color='#999999', lw=.6, ls=':', zorder=0)
    ax.set_xticks(range(5)); ax.set_xticklabels([GLAB[g] for g in GROUPS]); ax.set_xlim(-.5, 4.5)
    if ylim:
        ax.set_ylim(*ylim)
    if ylabel:
        ax.set_ylabel('task decoding accuracy')
    ax.set_title(f'{P.SPECIES_LABEL[tag]} · {WIN_LABEL[window]} · n = {n}\n({len(W)} sessions)')
    return W


def fig_groups(S, name='item2_task_by_group', windows=('decode', 'prestim'), sizes=(5, 10), tags=('mouse', 'fef')):
    combos = [(w, n) for w in windows for n in sizes]
    fig, axes = plt.subplots(len(tags), len(combos), figsize=(1.95 * len(combos), 1.95 * len(tags)), squeeze=False)
    for i, tag in enumerate(tags):
        for j, (w, n) in enumerate(combos):
            group_panel(axes[i, j], S, tag, w, n, ylabel=(j == 0), ylim=(.4, 1.0))
    fig.tight_layout(w_pad=.6, h_pad=1.2)
    return fig, save(fig, name)


def fig_groups_show(S, window='prestim', n=10, name='item2_task_n10_prestim'):
    fig, axes = plt.subplots(1, 2, figsize=(4.4, 2.1))
    for ax, tag in zip(axes, ('mouse', 'fef')):
        group_panel(ax, S, tag, window, n, ylim=(.4, 1.0))
    fig.tight_layout(w_pad=1.0)
    return fig, save(fig, name)


def fig_single_neuron(NN, RHO, name='item2_single_neuron_task_vs_snccgp', windows=('decode', 'prestim'), tags=('mouse', 'fef')):
    """Single-neuron task accuracy (decode half, mean over splits) against the all-trial snCCGP."""
    fig, axes = plt.subplots(len(tags), len(windows), figsize=(2.3 * len(windows), 2.0 * len(tags)), squeeze=False)
    for i, tag in enumerate(tags):
        for j, w in enumerate(windows):
            ax = axes[i, j]; d = NN[(NN.tag == tag) & (NN.window == w)]
            _cuts(ax, tag)
            B = _trace(ax, d, 'snCCGP', 'acc_task', P.COL['sum'])
            ax.axhline(.5, color='#999999', lw=.6, ls=':', zorder=0)
            ax.set_ylim(.45, max(float(np.nanpercentile(d.acc_task, 97)), float(B.hi.max()) + .02))
            r = RHO[(RHO.tag == tag) & (RHO.window == w)].iloc[0]
            ax.set_title(f'{P.SPECIES_LABEL[tag]} · {WIN_LABEL[w]}\nρ = {r.rho_mean:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]')
            ax.set_xlabel('snCCGP')
            if j == 0:
                ax.set_ylabel('single-neuron task accuracy')
    fig.tight_layout(w_pad=.8, h_pad=1.2)
    return fig, save(fig, name)


def fig_binned_task(NN, RHO, name, windows=('stim', 'choice'), tags=('mouse',), n_bins=10):
    """Single-neuron task accuracy against snCCGP, binned only: means in n_bins snCCGP-quantile bins with hierarchical-
    bootstrap 95% CIs and the least-squares line through all neurons (no single-neuron cloud)."""
    fig, axes = plt.subplots(len(tags), len(windows), figsize=(2.2 * len(windows), 2.0 * len(tags)), squeeze=False)
    for i, tag in enumerate(tags):
        for j, w in enumerate(windows):
            ax = axes[i, j]; d = NN[(NN.tag == tag) & (NN.window == w)][['snCCGP', 'acc_task', 'sid', 'animal']].dropna()
            B = ST.binned(d, 'snCCGP', 'acc_task', n_bins=n_bins)
            b, a = np.polyfit(d.snCCGP, d.acc_task, 1)
            xx = np.array([B.x.min(), B.x.max()])
            ax.plot(xx, a + b * xx, color='#E0452F', lw=1.0, zorder=2)
            ax.errorbar(B.x, B['mean'], yerr=[B['mean'] - B.lo, B.hi - B['mean']], fmt='o', ms=3.5, color='#1E1E1E', mec='white', mew=.4,
                        elinewidth=.8, capsize=0, zorder=3)
            r = RHO[(RHO.tag == tag) & (RHO.window == w)].iloc[0]
            ax.set_title(f'{P.SPECIES_LABEL[tag]} · {WIN_LABEL[w]}\nρ = {r.rho_mean:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}], p = {ST.fmt_p(r.p)}')
            ax.set_xlabel('snCCGP')
            if j == 0:
                ax.set_ylabel('task decoding accuracy\n(single neuron)')
    fig.tight_layout(w_pad=1.0, h_pad=1.2)
    return fig, save(fig, name)


def fig_ti_td_task_bars(M, name, panels, n=10):
    """Task decoding accuracy of groups of n TI and n TD neurons, side by side. panels = [(tag, window), ...]. Bars = mean
    over sessions, error = hierarchical-bootstrap 95% CI, grey lines = sessions, p = paired Wilcoxon across sessions."""
    fig, axes = plt.subplots(1, len(panels), figsize=(1.45 * len(panels), 2.2), squeeze=False)
    for ax, (tag, w) in zip(axes[0], panels):
        d = M[(M.tag == tag) & (M.window == w) & (M.n == n)]
        W = d.pivot(index='sid', columns='set', values='acc_task')[['TI', 'TD']].join(d.drop_duplicates('sid').set_index('sid').animal).dropna()
        for _, r in W.iterrows():
            ax.plot([0, 1], [r.TI, r.TD], color='#BBBBBB', lw=.4, zorder=1)
        for k, c in enumerate(('TI', 'TD')):
            lo, hi = ST.hier_boot_ci(W[c], W.animal)
            ax.bar(k, W[c].mean(), width=.62, color=P.COL[c], alpha=.85, zorder=2)
            ax.errorbar(k, W[c].mean(), yerr=[[W[c].mean() - lo], [hi - W[c].mean()]], color='#E0452F', lw=1.0, capsize=2, zorder=3)
        ax.axhline(.5, color='#999999', lw=.6, ls=':', zorder=0)
        ax.set_xticks([0, 1]); ax.set_xticklabels(['TI', 'TD']); ax.set_xlim(-.6, 1.6); ax.set_ylim(.4, 1.0)
        ax.set_title(f'{P.SPECIES_LABEL[tag]}\n{WIN_LABEL[w]}\np = {ST.fmt_p(ST.wsr(W.TD, W.TI))}, n = {len(W)}')
        if not len(W):
            continue
    axes[0, 0].set_ylabel('task decoding accuracy\n' + (f'({n} neurons)' if n else '(n = min(TI, TD) per session)'))
    fig.tight_layout(w_pad=.8)
    return fig, save(fig, name)
