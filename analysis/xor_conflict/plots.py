"""Figures of the conflict XOR analysis. Plotting only, from analysis/xor_conflict/results/*.csv.
Every figure is written to analysis/xor_conflict/figures/ as SVG, PDF and PNG. One dot = one session pair
(marker = mouse: circle IS-2-1L, square KO-5-1L, triangle KO-6-00); bars = mean +- SEM; stars = paired Wilcoxon."""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import wilcoxon

from analysis.xor_conflict import lib as L

C = dict(L.COL)
STYLE = {'font.family': 'Arial', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'font.size': 6.5, 'axes.labelsize': 6.5, 'axes.titlesize': 6.5,
         'xtick.labelsize': 6, 'ytick.labelsize': 6, 'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 2.5,
         'ytick.major.size': 2.5, 'axes.spines.right': False, 'axes.spines.top': False, 'legend.frameon': False, 'figure.dpi': 200}
EXTS = ('svg', 'pdf', 'png')
SAVED = []
stars = lambda p: 'n/a' if not np.isfinite(p) else ('***' if p < .001 else ('**' if p < .01 else ('*' if p < .05 else 'ns')))
R = lambda n: pd.read_csv(os.path.join(L.RESULTS, n + '.csv'))


def style():
    plt.rcParams.update(STYLE)


def save(fig, name):
    os.makedirs(L.FIGURES, exist_ok=True)
    for ext in EXTS:
        fig.savefig(os.path.join(L.FIGURES, f'{name}.{ext}'), bbox_inches='tight', facecolor='white', edgecolor='none', dpi=600)
    SAVED.append(name)


def _p(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return wilcoxon(v).pvalue if len(v) >= 6 and np.any(v != 0) else np.nan


def dots(ax, x, v, mice, color, filled=True, rng=None, width=.2, size=7):
    """One marker per session (shape = mouse), mean +- SEM."""
    v = pd.Series(v).dropna(); rng = rng or np.random.default_rng(0)
    for m, mk in L.MOUSE_MARK.items():
        s = v[mice[v.index] == m]
        ax.scatter(x + rng.uniform(-width, width, len(s)), s, s=size, marker=mk, color=color, facecolor=color if filled else 'white', alpha=.6, lw=.4, zorder=2)
    if len(v) > 1:
        ax.errorbar(x, v.mean(), yerr=v.sem(), fmt='_', color='k', ms=6, mew=1.1, elinewidth=.8, zorder=3)


def _wide(S, group, kind, q):
    d = S[(S.group == group) & (S.kind == kind)]
    return d.pivot(index='pair', columns='set', values=q), d.drop_duplicates('pair').set_index('pair').mouse


def mouse_legend(ax, **kw):
    h = [Line2D([], [], marker=mk, ls='', color='#555555', ms=3, label=m) for m, mk in L.MOUSE_MARK.items()]
    ax.legend(handles=h, fontsize=5, handletextpad=.1, labelspacing=.25, borderpad=.1, **kw)


# ── T0 ────────────────────────────────────────────────────────────────────────────────────────────
def fig_raw(group='both'):
    """Per-neuron tuning. Left: choice d' in the two unisensory tasks (the labels come from these trials). Middle: choice d'
    under the two rules of the conflict task (independent trials). Right: cross-validated tuning magnitude in conflict, by class."""
    N = R('neurons'); N = N[N.group == group]
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 1.75), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.5], wspace=.55))
    for a, (x, y, xl, yl, tt) in zip(ax[:3], (('prim_d_vis', 'prim_d_aud', "choice d′, visual-only", "choice d′, audio-only", 'Unisensory (labels)'),
                                              ('conf_d_choice_visrule', 'conf_d_choice_audrule', "choice d′, visual rule", "choice d′, audio rule", 'Conflict: choice'),
                                              ('conf_d_stim', 'conf_d_rcx', "stimulus configuration d′", "rule × choice d′", 'Conflict: stimulus vs XOR'))):
        for k in ('Int', 'TD', 'TI'):
            d = N[N.cls == k]; a.scatter(d[x], d[y], s=1.5, color=C[k], alpha=.55, lw=0, rasterized=True, label=k)
        lim = np.nanpercentile(np.abs(N[[x, y]].to_numpy()), 99.5); a.set_xlim(-lim, lim); a.set_ylim(-lim, lim)
        a.axhline(0, color='#999999', lw=.4, zorder=0); a.axvline(0, color='#999999', lw=.4, zorder=0); a.set_xlabel(xl); a.set_ylabel(yl); a.set_title(tt); a.set_aspect('equal')
    ax[0].legend(fontsize=5, markerscale=3, handletextpad=.1, loc='upper left', borderpad=0)
    a = ax[3]; qs = (('conf_cv_choice', 'choice'), ('conf_cv_stim', 'stimulus'), ('conf_cv_rcx', 'rule ×\nchoice'), ('conf_cv_followvis', 'followed\nvisual'))
    m = N.groupby(['pair', 'cls'])[[q for q, _ in qs]].mean(); mice = N.drop_duplicates('pair').set_index('pair').mouse; rng = np.random.default_rng(3)
    for i, (q, lab) in enumerate(qs):
        w = m[q].unstack()
        for j, k in enumerate(('TI', 'Int', 'TD')):
            dots(a, i + (j - 1) * .27, w[k], mice, C[k], rng=rng, width=.07, size=4)
        a.text(i, 1.0, stars(_p(w['TD'] - w['TI'])), transform=a.get_xaxis_transform(), ha='center', va='bottom', fontsize=5)
    a.axhline(0, color='k', lw=.5, ls='--', zorder=0); a.set_xticks(range(len(qs))); a.set_xticklabels([l for _, l in qs]); a.set_ylabel("cross-validated |d′|"); a.set_title('Conflict tuning by class (stars: TD vs TI)', pad=8)
    save(fig, f'fig0_raw_tuning_{group}'); return fig


def fig_examples(group='both', n_each=2):
    """Example neurons, picked by a rule on the priming recording only: TI = largest same-sign choice d' in both unisensory tasks;
    TD = largest difference in choice d' between the tasks. Mean +- SEM response in the four cells of each recording."""
    E = L.load(); N = R('neurons'); N = N[N.group == group].copy()
    N['ti_score'] = np.sign(N.prim_d_vis) * np.sign(N.prim_d_aud) * np.minimum(N.prim_d_vis.abs(), N.prim_d_aud.abs()); N['td_score'] = (N.prim_d_vis - N.prim_d_aud).abs()
    pick = pd.concat([N[N.cls == 'TI'].nlargest(n_each, 'ti_score'), N[N.cls == 'TD'].nlargest(n_each, 'td_score')])
    fig, ax = plt.subplots(len(pick), 3, figsize=(4.6, 1.15 * len(pick)), gridspec_kw=dict(wspace=.6, hspace=.75))
    for r, (_, n) in enumerate(pick.iterrows()):
        e = E[n.pair]; p, c = e['prim'], e['conf']
        for a, (X, a_, b_, an, ttl) in zip(ax[r], ((p['X'], p['ctx'] - 1, p['y'], ('visual', 'audio'), 'unisensory'), (c['X'], c['rule'] - 1, c['y'], ('vis. rule', 'aud. rule'), 'conflict'),
                                                   (c['X'], c['vis'], c['y'], ('vis-L/aud-R', 'vis-R/aud-L'), 'conflict'))):
            x = X[:, int(n.col)]
            for i in (0, 1):
                for j in (0, 1):
                    v = x[(a_ == i) & (b_ == j)]
                    if len(v):
                        a.errorbar(i + (j - .5) * .3, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0, fmt='o', ms=3, color=('#3B4BA8', '#C8413B')[j], elinewidth=.7)
            a.set_xticks([0, 1]); a.set_xticklabels(an, fontsize=5); a.set_xlim(-.5, 1.5)
            if r == 0:
                a.set_title(ttl)
        ax[r, 0].set_ylabel(f'{n.cls}  ΔF/F', color=C[n.cls])
    fig.legend(handles=[Line2D([], [], marker='o', ls='', color='#3B4BA8', ms=3, label='chose left'), Line2D([], [], marker='o', ls='', color='#C8413B', ms=3, label='chose right')], loc='upper center', ncol=2, fontsize=5.5, bbox_to_anchor=(.5, 1.0))
    save(fig, f'fig0_examples_{group}'); return fig


# ── T1: removal ───────────────────────────────────────────────────────────────────────────────────
MAIN = (('within', 'within', False), ('across', 'across', True), ('rcx', 'rule ×\nchoice', True), ('stim', 'stimulus', True))
REMOVALS = (('rand', '− random'), ('TI', '− TI'), ('Int', '− Int'), ('TD', '− TD'))


def _removal(W):
    """Change from the whole group after each removal, and the difference from the size-matched random removal."""
    d = pd.DataFrame({'rand': W[['-rTI', '-rTD']].mean(1) - W['full'], 'TI': W['-TI'] - W['full'], 'TD': W['-TD'] - W['full'], 'Int': W['-IntTD'] - W['full']})
    c = pd.DataFrame({'TI': W['-TI'] - W['-rTI'], 'TD': W['-TD'] - W['-rTD'], 'Int': W['-IntTD'] - W['-rTD']})
    return d, c


def fig_removal(group='both', ylim=(-.2, .2)):
    """Cosyne Fig 3 layout for the conflict task. Left: accuracy of the whole group. Right: change after removing random, TI,
    Int (as many random Int neurons as there are TD neurons) or TD neurons. Stars: against the size-matched random removal."""
    S = R('sessions'); fig = plt.figure(figsize=(6.6, 1.55)); rng = np.random.default_rng(1)
    ax = fig.add_axes([.06, .28, .16, .6])
    for i, (q, lab, filled) in enumerate(MAIN):
        W, mice = _wide(S, group, 'removal', q); dots(ax, i, W['full'], mice, C['all'], filled, rng)
    ax.axhline(.5, color='#555555', lw=.6, ls=':', zorder=0); ax.set_xticks(range(4)); ax.set_xticklabels([m[1] for m in MAIN], fontsize=5); ax.set_ylim(.35, 1.02); ax.set_yticks([.5, .75, 1])
    ax.set_ylabel('Decoding acc.'); ax.set_title('All neurons')
    for i, (q, lab, filled) in enumerate(MAIN):
        a = fig.add_axes([.31 + i * .155, .28, .125, .6]); W, mice = _wide(S, group, 'removal', q); d, c = _removal(W)
        for j, (k, _) in enumerate(REMOVALS):
            dots(a, j, d[k].clip(*ylim), mice, C[k], filled, rng)
            if k != 'rand':
                a.text(j, 1.0, stars(_p(c[k])), transform=a.get_xaxis_transform(), ha='center', va='bottom', fontsize=5, color=C[k])
        a.axhline(0, color='k', lw=.6, ls='--', zorder=0); a.set_xticks([1.5]); a.set_xticklabels([lab.replace('\n', ' ')], fontsize=5.5); a.tick_params(axis='x', length=0); a.set_xlim(-.7, 3.7)
        a.set_ylim(*ylim); a.set_yticks([-.2, 0, .2])
        if i:
            a.set_yticklabels([])
        else:
            a.set_ylabel('Δ decoding acc.')
    fig.text(.31 + 1.5 * .155 + .06, .97, 'Change after removal', ha='center', fontsize=6.5)
    fig.legend(handles=[Line2D([], [], marker='o', ls='', color=C[k], ms=3, label=lab) for k, lab in REMOVALS] + [Line2D([], [], marker=mk, ls='', color='#555555', ms=3, label=m) for m, mk in L.MOUSE_MARK.items()],
               loc='center left', bbox_to_anchor=(.93, .58), fontsize=5.5, handletextpad=.1)
    save(fig, f'removal_conflict_{group}'); return fig


def fig_terciles(group='both'):
    """Graded version: every neuron of the lowest, middle and highest tercile of the session's priming snCCGP removed in turn;
    difference from the same number of random neurons."""
    S = R('sessions'); fig, ax = plt.subplots(1, 4, figsize=(5.4, 1.5), sharey=True, gridspec_kw=dict(wspace=.15)); rng = np.random.default_rng(2)
    col = (C['TD'], C['Int'], C['TI'])
    for a, (q, lab, filled) in zip(ax, MAIN):
        W, mice = _wide(S, group, 'removal', q)
        for j in (1, 2, 3):
            v = W[f'-T{j}'] - W[f'-rT{j}']; dots(a, j, v, mice, col[j - 1], filled, rng); a.text(j, 1.0, stars(_p(v)), transform=a.get_xaxis_transform(), ha='center', va='bottom', fontsize=5, color=col[j - 1])
        a.axhline(0, color='k', lw=.6, ls='--', zorder=0); a.set_xticks([1, 2, 3]); a.set_xticklabels(['low', 'mid', 'high'], fontsize=5.5); a.set_xlim(.4, 3.6); a.set_title(lab.replace('\n', ' '), pad=8)
    ax[0].set_ylabel('Δ acc. vs random removal'); fig.supxlabel('removed snCCGP tercile', fontsize=6.5, y=-.12)
    save(fig, f'removal_terciles_{group}'); return fig


def fig_subsets(group='both'):
    """Size-matched subsets (n = min(n_TI, n_TD)): accuracy of TI, Int, TD and random neurons."""
    S = R('sessions'); fig, ax = plt.subplots(1, 4, figsize=(5.4, 1.5), sharey=True, gridspec_kw=dict(wspace=.15)); rng = np.random.default_rng(4)
    for a, (q, lab, filled) in zip(ax, MAIN):
        W, mice = _wide(S, group, 'subset', q)
        for j, (k, kc) in enumerate((('random', 'rand'), ('TI', 'TI'), ('Int', 'Int'), ('TD', 'TD'))):
            dots(a, j, W[k], mice, C[kc], filled, rng)
        a.text(2.5, 1.0, 'TD vs TI ' + stars(_p(W['TD'] - W['TI'])) + '\nTD vs rand ' + stars(_p(W['TD'] - W['random'])), transform=a.get_xaxis_transform(), ha='center', va='bottom', fontsize=4.5)
        a.axhline(.5, color='#555555', lw=.6, ls=':', zorder=0); a.set_xticks(range(4)); a.set_xticklabels(['rand', 'TI', 'Int', 'TD'], fontsize=5.5); a.set_title(lab.replace('\n', ' '), pad=14)
    ax[0].set_ylabel('Decoding acc.'); ax[0].set_ylim(.35, 1.02)
    save(fig, f'subsets_conflict_{group}'); return fig


# ── T3: what the conflict XOR is ──────────────────────────────────────────────────────────────────
def fig_cube(group='both'):
    """The seven dichotomies of the balanced rule x stimulus x choice cube, whole group, in the pairs that fill every corner (>= 5 trials)."""
    S = R('sessions'); S = S[(S.group == group) & (S.kind == 'removal') & (S.set == 'full')].set_index('pair'); mice = S.mouse
    qs = (('c_choice', 'choice'), ('c_stim', 'stimulus'), ('c_rule', 'rule'), ('c_rcx', 'rule ×\nchoice'), ('c_followvis', 'stimulus ×\nchoice'), ('c_target', 'rule ×\nstimulus'), ('c_outcome', 'outcome\n(triple)'))
    fig, ax = plt.subplots(figsize=(3.4, 1.5)); rng = np.random.default_rng(5)
    for i, (q, _) in enumerate(qs):
        dots(ax, i, S[q], mice, C['all'], True, rng)
    ax.axhline(.5, color='#555555', lw=.6, ls=':', zorder=0); ax.set_xticks(range(len(qs))); ax.set_xticklabels([l for _, l in qs], fontsize=5); ax.set_ylabel('Decoding acc.'); ax.set_ylim(.35, 1.02)
    ax.set_title(f'Balanced cube, {int(S.c_rcx.notna().sum())} pairs: every variable balanced against the others'); mouse_legend(ax, loc='upper right')
    save(fig, f'cube_{group}'); return fig


# ── T2: frozen decoders ───────────────────────────────────────────────────────────────────────────
def fig_frozen(group='both'):
    """Left: the unisensory XOR rule ({visual-L, audio-R} vs {visual-R, audio-L}) applied unchanged to conflict trials, whole group.
    Right: the same transfer to the stimulus configuration for size-matched subsets, and the reverse direction."""
    F = R('frozen'); F = F[F.group == group]; mice = F.drop_duplicates('pair').set_index('pair').mouse
    fig, ax = plt.subplots(1, 3, figsize=(6.6, 1.6), gridspec_kw=dict(width_ratios=[1.5, 1, 1], wspace=.4)); rng = np.random.default_rng(6)
    full = F[F.set == 'full'].set_index('pair'); a = ax[0]
    qs = (('uni_xor_to_stim', 'stimulus\nall trials'), ('uni_xor_to_stim_correct', 'stimulus\ncorrect'), ('uni_xor_to_stim_error', 'stimulus\nerror'), ('uni_xor_to_rcx', 'rule ×\nchoice'), ('uni_xor_to_congruent_side', 'congruent\nside'), ('uni_choice_to_choice', 'choice\n(control)'))
    for i, (q, _) in enumerate(qs):
        dots(a, i, full[q], mice, C['all'], True, rng); a.text(i, 1.0, stars(_p(full[q] - .5)), transform=a.get_xaxis_transform(), ha='center', va='bottom', fontsize=5)
    a.set_xticks(range(len(qs))); a.set_xticklabels([l for _, l in qs], fontsize=5); a.set_title('Unisensory rule → conflict trials, scored against', pad=8); a.set_ylabel('Accuracy'); mouse_legend(a, loc='lower left')
    for a, q, tt in ((ax[1], 'uni_xor_to_stim', 'uni XOR → conflict stimulus'), (ax[2], 'conf_stim_to_uni_xor', 'conflict stimulus → uni XOR')):
        W = F[F.kind == 'subset'].pivot(index='pair', columns='set', values=q)
        for j, (k, kc) in enumerate((('random', 'rand'), ('TI', 'TI'), ('Int', 'Int'), ('TD', 'TD'))):
            dots(a, j, W[k], mice, C[kc], True, rng)
        a.text(2.5, 1.0, 'TD vs TI ' + stars(_p(W['TD'] - W['TI'])) + '\nTD vs rand ' + stars(_p(W['TD'] - W['random'])), transform=a.get_xaxis_transform(), ha='center', va='bottom', fontsize=4.5)
        a.set_xticks(range(4)); a.set_xticklabels(['rand', 'TI', 'Int', 'TD'], fontsize=5.5); a.set_title(tt, pad=14)
    for a in ax:
        a.axhline(.5, color='#555555', lw=.6, ls=':', zorder=0); a.set_ylim(.3, 1.02)
    save(fig, f'frozen_{group}'); return fig


# ── T5: priming vs conflict ───────────────────────────────────────────────────────────────────────
def fig_matched(group='both'):
    """Same neurons, labels from one half of the priming trials, the same number of trials per cell in both recordings.
    Difference from random removal for the unisensory XOR and for the two conflict readouts; lines join one session."""
    M = R('matched'); M = M[M.group == group]; mice = M.drop_duplicates('pair').set_index('pair').mouse
    qs = (('uni_xor', 'uni\nXOR'), ('conf_stim', 'conflict\nstimulus'), ('conf_rcx', 'conflict\nrule × choice'))
    fig, ax = plt.subplots(1, 2, figsize=(3.6, 1.6), sharey=True, gridspec_kw=dict(wspace=.12)); rng = np.random.default_rng(7)
    for a, cls in zip(ax, ('TD', 'TI')):
        E = pd.DataFrame({q: M.pivot(index='pair', columns='set', values=q).pipe(lambda w: w[f'-{cls}'] - w[f'-r{cls}']) for q, _ in qs})
        a.plot(range(3), E.to_numpy().T, color='#BBBBBB', lw=.4, zorder=1)
        for i, (q, _) in enumerate(qs):
            dots(a, i, E[q], mice, C[cls], True, rng, width=.04); a.text(i, 1.0, stars(_p(E[q])), transform=a.get_xaxis_transform(), ha='center', va='bottom', fontsize=5, color=C[cls])
        a.axhline(0, color='k', lw=.6, ls='--', zorder=0); a.set_xticks(range(3)); a.set_xticklabels([l for _, l in qs], fontsize=5); a.set_title(f'− {cls}', pad=8, color=C[cls]); a.set_xlim(-.5, 2.5)
    ax[0].set_ylabel('Δ acc. vs random removal')
    save(fig, f'matched_uni_vs_conflict_{group}'); return fig
