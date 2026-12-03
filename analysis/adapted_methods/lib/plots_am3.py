"""Figures of AM3 (how readouts weight the continuum), drawn ONLY from the files in results/am3/ (results/smoke/am3/ in a
smoke test), so the notebook calls the same functions as run_am3.py.

    fig1_weight_vs_index    normalised |weight| against snCCGP for the four readouts, both species
    fig2_group_share        share of |weight| over share of neurons for the TI / intermediate / TD parts of the index
    fig3_signed_weight      signed weight against snCCGP (within-task and pooled readouts) and its group means
    fig4_time_share         the group share over time for the pooled and XOR readouts, with the readouts' accuracy per task
    fig5_controls           weights against activation patterns, tuning strength, lambda, stable weights only

Every function takes `kind` (the readout type whose weights are drawn: 'logit' primary, 'cd', or 'pat' = activation
patterns), works with whatever sessions are in the tables, writes "no eligible session" into the panels of a species
without one, returns the figure, and saves PDF + PNG through style.save when save=True.
TI and TD are the quartile tails of the continuous index; the colours only mark where a bin or a group sits on it.
A group quantity needs at least 6 neurons of that part of the index in the session, so the groups of one panel can
rest on different sessions: the number of sessions is written under every group (and in the Figure 4 legend).
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from analysis.adapted_methods.lib import paths as P
from analysis.adapted_methods.lib import style as ST
from analysis.adapted_methods.lib import am3 as A

plt = ST.plt
TAGS = tuple(P.SPECIES)
GROUP_X = A.GROUPS + ('matchTD',)                     # the three parts of the index, then the neurons tuning-matched to TD
GCOL = {g: ST.COL[g] for g in GROUP_X}
GLAB = {'TI': 'TI', 'Int': 'intermediate', 'TD': 'TD', 'matchTD': 'matched to TD'}
KIND_LABEL = {'logit': 'L2-logistic weights', 'logit_lo': 'L2-logistic weights, λ × 0.1', 'logit_hi': 'L2-logistic weights, λ × 10',
              'cd': 'coding-direction weights', 'pat': 'activation patterns'}
XLAB = 'Generalisation index\n(snCCGP, label half)'
EVENT = {'mouse': 'turn onset', 'fef': 'movement onset'}
WINDOW_LABEL = {'fig3f': 'window the index comes from', 'dec': 'choice epoch, 2 to 1 s before turn onset', 'move': '±50 ms around movement onset'}


# ═══ reading results ═════════════════════════════════════════════════════════════════════════════════════════════════
def table(name):
    """A results table as a DataFrame (empty when the file is missing or has no rows)."""
    f = os.path.join(P.results(A.AM), name)
    try:
        return pd.read_csv(f) if os.path.exists(f) else pd.DataFrame()
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def meta():
    f = os.path.join(P.results(A.AM), 'meta.json')
    return json.load(open(f)) if os.path.exists(f) else {}


def _sel(D, **kw):
    if not len(D):
        return D
    m = np.ones(len(D), bool)
    for k, v in kw.items():
        m &= (D[k] == v).to_numpy()
    return D[m]


def readout_title(tag, r):
    t1, t2 = P.TASKS[tag]
    return {'w1': f'Choice, {t1} task', 'w2': f'Choice, {t2} task', 'pooled': 'Pooled choice, both tasks', 'xor': 'XOR (task × side)'}[r]


def _short(tag, r):
    return {'w1': P.TASKS[tag][0], 'w2': P.TASKS[tag][1], 'pooled': 'pooled', 'xor': 'XOR'}[r]


def _empty(ax, text='no eligible session'):
    ax.text(.5, .5, text, transform=ax.transAxes, ha='center', va='center', color='0.5')
    ax.set_xticks([]); ax.set_yticks([])


def _species(ax, tag, n=None, y=1.2, win=None):
    """Row header: species, number of eligible sessions, and the window of a single-window figure."""
    extra = ([] if n is None else [f'n = {n} sessions']) + ([] if win is None else [WINDOW_LABEL[win]])
    ax.annotate(P.SPECIES_LABEL[tag] + (f"  ({'; '.join(extra)})" if extra else ''), xy=(0, y), xycoords='axes fraction',
                ha='left', va='bottom', fontsize=7, fontweight='bold')


def _mean_sem(v):
    """Mean and SEM over axis 0, ignoring NaN (NaN where nothing is finite; SEM 0 with one value)."""
    v = np.asarray(v, float); n = np.isfinite(v).sum(0)
    with np.errstate(invalid='ignore', divide='ignore'):
        m = np.nansum(v, 0) / n
        s = np.sqrt(np.nansum((v - m) ** 2, 0) / (n - 1)) / np.sqrt(n)
    return np.where(n > 0, m, np.nan), np.where(n > 1, s, 0.0), n


def _finish(fig, name, save):
    if save:
        ST.save(fig, A.AM, name)
    return fig


# ═══ weight against the index (Figures 1 and 3) ══════════════════════════════════════════════════════════════════════
BY_TASK = (('signed_t1', 'T1'), ('signed_t2', 'T2'))                  # pooled weight signed by the preferred side of one task


def _index_panel(ax, C, L, S, cut, tag, win, r, kind, measure, by_task=False):
    """Binned means (20 within-session quantile bins, mean ± SEM over sessions; colour = part of the index the bin lies
    in), LOWESS of the same measure (solid) and of the activation pattern (dashed), the tail limits (dashed verticals).
    by_task: also the LOWESS of the weight signed by the preferred side in task 1 and in task 2 (task colours)."""
    d = _sel(C, tag=tag, window=win, readout=r, kind=kind, measure=measure).sort_values('qbin')
    if not len(d):
        _empty(ax)
        return
    ax.axhline(1.0 if measure == 'abs' else 0.0, color='0.6', lw=0.5, ls=':')
    grp = np.full(len(d), 'Int', dtype=object)
    if cut:
        grp[d.x.to_numpy() <= cut['TD']] = 'TD'; grp[d.x.to_numpy() >= cut['TI']] = 'TI'
        for g in ('TD', 'TI'):
            ax.axvline(cut[g], color=GCOL[g], lw=0.6, ls='--')
    lines = [(kind, measure, ST.COL['full'], '-', 1.0)] + ([('pat', measure, ST.COL['full'], '--', 0.8)] if kind != 'pat' else [])
    lines += [(kind, m, ST.COL[c], '-', 0.9) for m, c in BY_TASK] if by_task else []
    for k, m, col, ls, lw in lines:
        l = _sel(L, tag=tag, window=win, readout=r, kind=k, measure=m)
        if len(l):
            ax.plot(l.x, l.y, color=col, ls=ls, lw=lw, zorder=2)
    for g in A.GROUPS:
        q = d[grp == g]
        ax.errorbar(q.x, q['mean'], yerr=q['sem'].fillna(0), fmt='o', ms=2.6, color=GCOL[g], mec='k', mew=0.25, elinewidth=0.6, zorder=3)
    s = _sel(S, tag=tag, window=win, readout=r, kind=kind)
    col = 'rho_abs' if measure == 'abs' else 'rho_signed'
    if len(s) and s[col].notna().any():
        ax.text(0.04, 0.97, f'ρ = {s[col].mean():+.2f}', transform=ax.transAxes, ha='left', va='top', fontsize=6, zorder=5,
                bbox=dict(fc='white', ec='none', alpha=0.85, pad=0.8))


def _index_legend(ax, kind, by_task=False, **kw):
    h = [plt.Line2D([], [], marker='o', ls='', ms=2.6, color=GCOL[g], mec='k', mew=0.25, label={'TI': 'bins in the TI tail', 'Int': 'intermediate bins', 'TD': 'bins in the TD tail'}[g])
         for g in A.GROUPS]
    h.append(plt.Line2D([], [], color=ST.COL['full'], lw=1.0, label=f'LOWESS, {KIND_LABEL[kind]}'))
    if kind != 'pat':
        h.append(plt.Line2D([], [], color=ST.COL['full'], lw=0.8, ls='--', label='LOWESS, activation patterns'))
    if by_task:
        h += [plt.Line2D([], [], color=ST.COL[c], lw=0.9, label=f'pooled readout, signed by the\ntask-{k} preferred side ({" / ".join(P.TASKS[t][k - 1] for t in TAGS)})')
              for k, (_, c) in enumerate(BY_TASK, 1)]
    ax.legend(handles=h, **{**dict(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=5.5, handlelength=1.6), **kw})


def fig1_weight_vs_index(kind='logit', window=None, save=True):
    """Figure 1. Normalised |weight| against the label-half generalisation index for the four readouts, both species."""
    ST.apply()
    C, L, S, M = table('curves.csv'), table('lowess.csv'), table('sessions.csv'), meta()
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 4.0), sharey='row', sharex='row')
    for i, tag in enumerate(TAGS):
        win = window if (window in A.WINDOWS[tag]) else A.WINDOWS[tag][0]
        n = _sel(S, tag=tag, window=win, readout='pooled', kind=kind)
        _species(axes[i, 0], tag, len(n) if len(n) else None, win=win)
        for j, r in enumerate(A.READOUTS):
            ax = axes[i, j]
            _index_panel(ax, C, L, S, M.get('cuts', {}).get(tag), tag, win, r, kind, 'abs')
            ax.set_title(readout_title(tag, r)); ax.set_xlabel(XLAB)
        axes[i, 0].set_ylabel('Normalised |weight|\n(1 = session mean)')
    _index_legend(axes[0, -1], kind)
    fig.subplots_adjust(hspace=1.0, wspace=0.12, right=0.82)
    return _finish(fig, 'fig1_weight_vs_index' + ('' if kind == 'logit' else f'_{kind}'), save)


def _group_dots(ax, d, dp, T, col, ref, tag, win, r, kind):
    """One group quantity for the three parts of the index and for the neurons outside the TD tail tuning-matched to TD:
    session dots (left of each position), mean ± SEM of the weights (filled marker), mean ± SEM of the activation
    patterns (open diamond), the Wilcoxon result of the weights against `ref` (session as the unit), and in every tick
    label the number of sessions the group rests on (a group needs at least 6 such neurons in the session)."""
    rng = np.random.default_rng(0)
    ax.axhline(ref, color='0.6', lw=0.5, ls=':')
    labels = []
    for x, g in enumerate(GROUP_X):
        c = f'{col}_{g}'; edge = GCOL[g] if g in ('TI', 'TD') else '0.45'
        v = d[c].dropna().to_numpy() if c in d else np.zeros(0)
        if len(v):
            ax.scatter(x - 0.27 + rng.uniform(-0.07, 0.07, len(v)), v, s=4, color=GCOL[g], alpha=0.6, lw=0, zorder=2)
            m, s, _ = _mean_sem(v)
            ax.errorbar(x, m, yerr=s, fmt='o', ms=3.8, color=GCOL[g], mec='k', mew=0.5, ecolor='k', elinewidth=0.7, zorder=4)
            t = _sel(T, species=tag, window=win, readout=r, kind=kind, quantity=A.QUANTITY.get(c, ''))
            if len(t) and np.isfinite(t.p_wilcoxon.iloc[0]):
                ax.annotate(ST.stars(t.p_wilcoxon.iloc[0]), xy=(x, max(v.max(), m + s)), xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=5.5)
        vp = dp[c].dropna().to_numpy() if (c in dp and kind != 'pat') else np.zeros(0)
        if len(vp):
            m, s, _ = _mean_sem(vp)
            ax.errorbar(x + 0.27, m, yerr=s, fmt='D', ms=3.0, mfc='white', mec=edge, mew=0.7, ecolor=edge, elinewidth=0.7, zorder=4)
        labels.append(f'{GLAB[g]} (n = {len(v)})')
    ax.set_xticks(range(len(GROUP_X))); ax.set_xticklabels(labels, rotation=30, ha='right', rotation_mode='anchor', fontsize=5.5)
    ax.set_xlim(-0.6, len(GROUP_X) - 0.4); ax.margins(y=0.15)


def _group_legend(ax, kind, **kw):
    h = [plt.Line2D([], [], marker='o', ls='', ms=3.8, color='0.5', mec='k', mew=0.5, label=f'{KIND_LABEL[kind]}\n(mean ± SEM; small dots: sessions)')]
    if kind != 'pat':
        h.append(plt.Line2D([], [], marker='D', ls='', ms=3.0, mfc='white', mec='0.3', mew=0.7, label='activation patterns\n(mean ± SEM)'))
    h += [plt.Line2D([], [], ls='', label=lab) for lab in ('n: sessions with at least 6\nsuch neurons', 'matched to TD: neurons outside\nthe TD tail matched to the TD\nneurons on tuning strength\nand mean activity')]
    ax.legend(handles=h, **{**dict(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=5.5), **kw})


def fig2_group_share(kind='logit', window=None, save=True):
    """Figure 2. Share of |weight| held by the TI, intermediate and TD parts of the index, over their share of neurons
    (= the mean normalised |weight| of the group), with the tuning-matched neurons beside the TD part."""
    ST.apply()
    S, T = table('sessions.csv'), table('tests.csv')
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.0), sharey='row')
    for i, tag in enumerate(TAGS):
        win = window if (window in A.WINDOWS[tag]) else A.WINDOWS[tag][0]
        n = _sel(S, tag=tag, window=win, readout='pooled', kind=kind)
        _species(axes[i, 0], tag, len(n) if len(n) else None, win=win)
        for j, r in enumerate(A.READOUTS):
            ax = axes[i, j]
            d, dp = _sel(S, tag=tag, window=win, readout=r, kind=kind), _sel(S, tag=tag, window=win, readout=r, kind='pat')
            if len(d):
                _group_dots(ax, d, dp, T, 'ratio', 1.0, tag, win, r, kind)
            else:
                _empty(ax)
            ax.set_title(readout_title(tag, r))
        axes[i, 0].set_ylabel('Share of |weight| /\nshare of neurons')
    _group_legend(axes[0, -1], kind)
    fig.subplots_adjust(hspace=1.05, wspace=0.12, right=0.82)
    return _finish(fig, 'fig2_group_share' + ('' if kind == 'logit' else f'_{kind}'), save)


def fig3_signed_weight(kind='logit', window=None, save=True):
    """Figure 3. Signed weight (positive = the readout uses the neuron on its own label-half preferred side) against
    the index for the within-task and pooled readouts, and its mean in the three parts of the index (pooled readout).
    For the pooled readout the preferred side is that of d'1 + d'2, which for a neuron with opposite preferred sides is
    the side of the task that dominates in the label half; the coloured lines sign the same weight by each task alone."""
    ST.apply()
    C, L, S, T, M = table('curves.csv'), table('lowess.csv'), table('sessions.csv'), table('tests.csv'), meta()
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 4.2))
    for i, tag in enumerate(TAGS):
        win = window if (window in A.WINDOWS[tag]) else A.WINDOWS[tag][0]
        n = _sel(S, tag=tag, window=win, readout='pooled', kind=kind)
        _species(axes[i, 0], tag, len(n) if len(n) else None, win=win)
        for j, r in enumerate(('w1', 'w2', 'pooled')):
            ax = axes[i, j]
            _index_panel(ax, C, L, S, M.get('cuts', {}).get(tag), tag, win, r, kind, 'signed', by_task=r == 'pooled')
            ax.set_title(readout_title(tag, r)); ax.set_xlabel(XLAB)
            if j:
                ax.sharey(axes[i, 0]); ax.tick_params(labelleft=False)
        axes[i, 0].set_ylabel('Signed weight\n(+ = own preferred side)')
        ax = axes[i, 3]
        d, dp = _sel(S, tag=tag, window=win, readout='pooled', kind=kind), _sel(S, tag=tag, window=win, readout='pooled', kind='pat')
        if len(d):
            _group_dots(ax, d, dp, T, 'sw', 0.0, tag, win, 'pooled', kind)
        else:
            _empty(ax)
        ax.set_title('Pooled choice: group means'); ax.set_ylabel('Mean signed weight')
    _index_legend(axes[0, -1], kind, by_task=True)
    _group_legend(axes[1, -1], kind)
    fig.subplots_adjust(hspace=1.0, wspace=0.14, right=0.80)
    for i in range(2):                                              # room for the y label of the group panel
        b = axes[i, 3].get_position(); axes[i, 3].set_position([b.x0 + 0.045, b.y0, b.width - 0.03, b.height])
    return _finish(fig, 'fig3_signed_weight' + ('' if kind == 'logit' else f'_{kind}'), save)


# ═══ time-resolved (Figure 4) ════════════════════════════════════════════════════════════════════════════════════════
def _sig_bar(ax, t, sig, y, color):
    if sig.any():
        ax.plot(t, np.where(sig, y, np.nan), color=color, lw=1.6, solid_capstyle='butt', clip_on=False)


def fig4_time_share(kind='logit', save=True):
    """Figure 4. Share of |weight| over share of neurons through the trial for the pooled and XOR readouts (mean ± SEM
    over sessions; bars on top: cluster-corrected difference from 1, sign-flip permutation across sessions), and the
    cross-validated accuracy of the two readouts on the trials of each task. FEF trials are aligned to their own
    movement onset; the shading ends at the median pursuit target-motion onset, before which pursuit trials hold no
    direction signal, so there both readouts can only read the saccade trials."""
    ST.apply()
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.2))
    for i, tag in enumerate(TAGS):
        f = os.path.join(P.results(A.AM), f'time_{tag}.npz')
        if not os.path.exists(f):
            _species(axes[i, 0], tag)
            for ax in axes[i]:
                _empty(ax)
            continue
        z = np.load(f, allow_pickle=False)
        t = z['t']; m = list(z['meas']).index(kind); ro = list(z['readouts'])
        n_g = (z['n_group'] >= P.MIN_UNITS).sum(0)                     # sessions behind every group trace
        lat = z['pur_latency_s'][:, 1]
        motion = -float(np.nanmean(lat)) if np.isfinite(lat).any() else None
        _species(axes[i, 0], tag, len(z['sids']))
        for ax in axes[i]:
            ax.axvline(0.0, color='0.3', lw=0.5)
            if motion is not None:
                ax.axvspan(t[0], motion, color=ST.COL['T2'], alpha=0.12, lw=0, zorder=0)
        for j, r in enumerate(('pooled', 'xor')):
            ax = axes[i, j]
            ax.axhline(1.0, color='0.6', lw=0.5, ls=':')
            for g, name in enumerate(A.GROUPS):
                mu, se, _ = _mean_sem(z['ratio'][:, ro.index(r), m, g])
                ax.fill_between(t, mu - se, mu + se, color=GCOL[name], alpha=0.22, lw=0)
                ax.plot(t, mu, color=GCOL[name], lw=1.0)
            lo, hi = ax.get_ylim()
            for k, name in enumerate(('TI', 'TD')):
                _sig_bar(ax, t, z['sig_ratio'][ro.index(r), m, A.GROUPS.index(name)], hi + (0.04 + 0.05 * k) * (hi - lo), GCOL[name])
            ax.set_ylim(lo, hi + 0.12 * (hi - lo))
            ax.set_title(readout_title(tag, r)); ax.set_xlabel(f'Time from {EVENT[tag]} (s)')
        axes[i, 0].set_ylabel('Share of |weight| /\nshare of neurons')
        ax = axes[i, 2]
        ax.axhline(0.5, color='0.6', lw=0.5, ls=':')
        k = 1 if kind == 'cd' else 0
        acc_h = []
        for r, ls in (('pooled', '-'), ('xor', '--')):                  # accuracy on the trials of each task
            for q, c in ((1, 'T1'), (2, 'T2')):
                mu, se, _ = _mean_sem(z['acc'][:, ro.index(r), k, :, q])
                ax.fill_between(t, mu - se, mu + se, color=ST.COL[c], alpha=0.15, lw=0)
                acc_h += ax.plot(t, mu, color=ST.COL[c], ls=ls, lw=1.0, label=f'{"pooled choice" if r == "pooled" else "XOR"}, {P.TASKS[tag][q - 1]} trials')
        ax.set_ylim(0.3, 1.02); ax.set_title('Accuracy per task'); ax.set_xlabel(f'Time from {EVENT[tag]} (s)')
        ax.set_ylabel('Cross-validated accuracy')
        grp_h = [plt.Line2D([], [], color=GCOL[g], lw=1.0, label=f'{GLAB[g]} (n = {n_g[j]})') for j, g in enumerate(A.GROUPS)]
        grp_h.append(plt.Line2D([], [], color='0.4', lw=1.6, label='cluster p < 0.05\n(TI, TD against 1)'))
        if motion is not None:
            grp_h.append(plt.Rectangle((0, 0), 1, 1, fc=ST.COL['T2'], alpha=0.12, lw=0, label='before the median pursuit\ntarget-motion onset'))
        leg = ax.legend(handles=grp_h, title='Share panels (n: sessions)', loc='upper left', bbox_to_anchor=(1.04, 1.22), fontsize=5.5, title_fontsize=5.5, handlelength=1.4)
        ax.add_artist(leg)
        ax.legend(handles=acc_h, title='Accuracy panel', loc='lower left', bbox_to_anchor=(1.04, -0.42), fontsize=5.5, title_fontsize=5.5, handlelength=1.8)
    fig.subplots_adjust(hspace=1.0, wspace=0.42, right=0.81)
    return _finish(fig, 'fig4_time_share' + ('' if kind == 'logit' else f'_{kind}'), save)


# ═══ controls (Figure 5) ═════════════════════════════════════════════════════════════════════════════════════════════
MARK = {'main': ('o', ST.COL['full']), 'b': ('s', ST.COL['Int']), 'c': ('D', 'white')}     # 'main' = the primary readout, everywhere
CONTROL_PANELS = (                                                    # (readout type, column of sessions.csv, label, marker)
    ('Weights and activation patterns', (('logit', 'rho_abs', 'L2-logistic weights', 'main'), ('cd', 'rho_abs', 'coding-direction weights', 'b'),
                                         ('pat', 'rho_abs', 'activation patterns', 'c'))),
    ('Tuning strength', (('logit', 'rho_abs', 'raw ρ', 'main'), ('logit', 'prho_abs', 'partial ρ (tuning strength,\nmean activity removed)', 'b'),
                         ('logit_zt', 'rho_abs', 'each task z-scored on its own', 'c'))),
    ('Regularisation', (('logit_lo', 'rho_abs', 'λ × 0.1', 'b'), ('logit', 'rho_abs', 'λ = 1/20', 'main'), ('logit_hi', 'rho_abs', 'λ × 10', 'c'))),
    ('Stable weights only', (('logit', 'rho_abs', 'all neurons', 'main'), ('logit', 'rho_abs_stable', 'weight interval excludes 0', 'b'))))


def fig5_controls(window=None, save=True):
    """Figure 5. Per-session Spearman rho between |weight| and snCCGP for every readout under the four controls: weights
    against activation patterns; tuning strength (partial rho, and each task z-scored on its own); lambda x 0.1 and
    x 10; neurons with a stable weight only. The dark circle is the primary readout in every column. Small dots:
    sessions; markers: mean; bars: hierarchical-bootstrap 95% CI (none with fewer than 3 sessions)."""
    ST.apply()
    S, T = table('sessions.csv'), table('tests.csv')
    fig = plt.figure(figsize=(7.4, 4.3))
    outer = fig.add_gridspec(2, 1, height_ratios=(0.2, 1), hspace=0.16)
    top, gs = outer[0].subgridspec(1, 4, wspace=0.12), outer[1].subgridspec(2, 4, hspace=0.62, wspace=0.12)
    rng = np.random.default_rng(0)
    for j, (title, variants) in enumerate(CONTROL_PANELS):             # top row: what the markers of each column are
        ax = fig.add_subplot(top[0, j]); ax.axis('off'); ax.set_title(title)
        h = [plt.Line2D([], [], marker=MARK[mk][0], ls='', ms=3.4, mfc=MARK[mk][1], mec='k', mew=0.5, label=lab) for _, _, lab, mk in variants]
        if j == 3:
            h.append(plt.Line2D([], [], ls='', label='%: neurons with such a weight'))
        ax.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, 1.0), fontsize=5.5, handletextpad=0.3, borderpad=0.2, labelspacing=0.3)
    for i, tag in enumerate(TAGS):
        win = window if (window in A.WINDOWS[tag]) else A.WINDOWS[tag][0]
        n = _sel(S, tag=tag, window=win, readout='pooled', kind='logit')
        row = []
        for j, (title, variants) in enumerate(CONTROL_PANELS):
            ax = fig.add_subplot(gs[i, j], sharey=row[0] if row else None); row.append(ax)
            ax.axhline(0.0, color='0.6', lw=0.5, ls=':')
            off = np.linspace(-0.25, 0.25, len(variants)) if len(variants) > 2 else np.array([-0.16, 0.16])
            drawn = False
            for x, r in enumerate(A.READOUTS):
                for (kind, col, lab, mk), o in zip(variants, off):
                    d = _sel(S, tag=tag, window=win, readout=r, kind=kind)
                    v = d[col].dropna().to_numpy() if len(d) else np.zeros(0)
                    if not len(v):
                        continue
                    drawn = True
                    ax.scatter(x + o + rng.uniform(-0.04, 0.04, len(v)), v, s=3, color='0.6', alpha=0.5, lw=0, zorder=1)
                    t = _sel(T, species=tag, window=win, readout=r, kind=kind, quantity=A.QUANTITY[col])
                    ci = t[['ci_lo', 'ci_hi']].iloc[0].to_numpy(float) if len(t) else np.array([np.nan, np.nan])
                    if np.isfinite(ci).all():                          # the bar is always the bootstrap CI of the mean
                        ax.plot([x + o, x + o], ci, color='k', lw=0.7, zorder=2)
                    ax.plot(x + o, v.mean(), marker=MARK[mk][0], ms=3.4, mfc=MARK[mk][1], mec='k', mew=0.5, ls='', zorder=3)
                if j == 3:                                             # fraction of neurons with a stable weight
                    d = _sel(S, tag=tag, window=win, readout=r, kind='logit')
                    if len(d) and d.frac_stable.notna().any():
                        ax.annotate(f'{d.frac_stable.mean():.0%}', xy=(x, 1.0), xycoords=('data', 'axes fraction'), xytext=(0, 1),
                                    textcoords='offset points', ha='center', va='bottom', fontsize=5.5, color='0.35')
            if not drawn:
                _empty(ax)
            ax.set_xticks(range(4)); ax.set_xticklabels([_short(tag, r) for r in A.READOUTS], rotation=30, ha='right')
            ax.set_xlim(-0.6, 3.6); ax.margins(y=0.12)
            if j:
                ax.tick_params(labelleft=False)
        _species(row[0], tag, len(n) if len(n) else None, y=1.12, win=win)
        row[0].set_ylabel('ρ(|weight|, snCCGP)\nper session')
    fig.text(0.5, 0.005, 'Small dots: sessions. Markers: mean over sessions. Bars: hierarchical-bootstrap 95% CI of the mean (none with fewer than 3 sessions).',
             ha='center', va='bottom', fontsize=5.5, color='0.3')
    return _finish(fig, 'fig5_controls', save)


# ═══ tables for the notebook ═════════════════════════════════════════════════════════════════════════════════════════
TEST_COLS = ['test_id', 'species', 'window', 'readout', 'kind', 'quantity', 'prediction', 'n', 'mean', 'effect', 'ci_lo', 'ci_hi', 'p_wilcoxon',
             'frac_sessions_positive', 'per_animal']


def results_table(block='primary'):
    """Rows of tests.csv for the notebook (effect = mean over sessions of value - reference, or of the paired
    difference; CI = hierarchical bootstrap). The `window` column labels the rows: both mouse windows are in every block.
      'primary'   P7 (pooled, XOR; both species), P8 and P8b (FEF)
      'views'     the same quantities for the coding-direction weights and the activation patterns, the mouse value of
                  the P8 quantity, and the second mouse window
      'controls'  partial rho, lambda x 0.1 / x 10, each task z-scored on its own, stable neurons only, intermediate
                  neurons only, sessions whose readout exceeds its label-shuffle null only (pooled and XOR readouts)
      'groups'    share of |weight| over share of neurons, and mean signed weight, for TI / intermediate / TD (pooled
                  and XOR readouts; the within-task readouts are in tests.csv)
      'p8'        beside P8: TD neurons in the within-task readouts, the pooled weight signed by each task separately,
                  and TD against tuning-matched neurons outside the TD tail
      'xor'       beside P7: accuracy of the pooled and XOR readouts on the trials of each task, and how close their
                  |weight| is to that of the within-task choice readouts"""
    T = table('tests.csv')
    if not len(T):
        return T
    q = lambda *cols: T.quantity.isin([A.QUANTITY[c] for c in cols])
    px, logit, lp = T.readout.isin(['pooled', 'xor']), T.kind == 'logit', T.kind.isin(['logit', 'pat'])
    main = (q('rho_abs') & px) | (q('sw_TD') & (T.readout == 'pooled'))
    beside = q('ratio_TDm-ratio_matchTD', 'sw_TDm-sw_matchTD')
    m = {'primary': T.primary,
         'views': main & ~T.primary & T.kind.isin(A.VIEWS),
         'controls': (px & q('prho_abs', 'rho_abs_stable', 'rho_abs_int', 'rho_abs_work', 'frac_stable') & logit)
                     | (main & T.kind.isin(['logit_lo', 'logit_hi', 'logit_zt'])),
         'groups': ~T.primary & px & lp & q(*[f'{c}_{g}' for c in ('ratio', 'sw') for g in A.GROUPS]),
         'p8': lp & ((T.readout.isin(['w1', 'w2']) & q('sw_TD')) | q('sw1_TD', 'sw2_TD', 'sw12_TD', 'sw1_TD-sw2_TD') | ((T.readout == 'pooled') & beside)),
         'xor': px & ((q('acc', 'acc_t1', 'acc_t2') & T.kind.isin(['logit', 'logit_zt'])) | (q('r_abs_w1', 'r_abs_w2') & lp)
                      | ((T.readout == 'xor') & beside & lp))}[block]
    return T[m][TEST_COLS].reset_index(drop=True)


def per_animal_primary():
    """Per-animal rows of the primary comparisons (number of sessions, mean and range of the per-session values; for
    P8b the per-session value is the paired difference TD - tuning-matched)."""
    S = table('sessions.csv'); rows = []
    for tid, r, col, col_b in (('P7_pooled', 'pooled', 'rho_abs', None), ('P7_xor', 'xor', 'rho_abs', None), ('P8', 'pooled', 'sw_TD', None),
                               ('P8b', 'pooled', 'ratio_TDm', 'ratio_matchTD')):
        for tag in TAGS:
            d = _sel(S, tag=tag, window=A.WINDOWS[tag][0], readout=r, kind='logit') if len(S) else S
            if not len(d) or any(c not in d for c in (col, col_b) if c):
                continue
            d = d.assign(value=d[col] if col_b is None else d[col] - d[col_b]).dropna(subset=['value'])
            if len(d):
                g = d.groupby('animal')['value'].agg(n_sessions='size', mean='mean', min='min', max='max').reset_index()
                rows.append(g.assign(test_id=tid if (tid not in ('P8', 'P8b') or tag == 'fef') else f'{tid} quantity (exploratory in the mouse)',
                                     species=P.SPECIES_LABEL[tag], quantity=A.QUANTITY[col if col_b is None else f'{col}-{col_b}']))
    cols = ['test_id', 'species', 'animal', 'n_sessions', 'mean', 'min', 'max', 'quantity']
    return pd.concat(rows, ignore_index=True)[cols] if rows else pd.DataFrame(columns=cols)


def group_sessions():
    """Sessions behind every group quantity (at least 6 neurons of that part of the index), per species, window and
    animal; 'all' = the eligible sessions of the row header, 'matchTD' = TD against tuning-matched neurons."""
    rows = [dict(species=P.SPECIES_LABEL[tag], window=win, group=g, n_sessions=sum(a.values()), per_animal='; '.join(f'{k}: {v}' for k, v in a.items()))
            for tag, W in meta().get('n_sessions_group', {}).items() for win, G in W.items() for g, a in G.items()]
    return pd.DataFrame(rows, columns=['species', 'window', 'group', 'n_sessions', 'per_animal'])


# ═══ plain-language tables for the notebook ═════════════════════════════════════════════════════════════════════════
SPECIES_WORD = {'mouse': 'mouse', 'fef': 'macaque'}
# (plain description, readout, key of am3.QUANTITY, kind, window: None = primary window, 'index' = the mouse window the index comes from)
PLAIN_ROWS = (
    ('Both-task choice readout: rank correlation between absolute weight and index (prediction: above 0)', 'pooled', 'rho_abs', 'logit', None),
    ('Interaction readout: rank correlation between absolute weight and index (prediction: below 0)', 'xor', 'rho_abs', 'logit', None),
    ('Both-task readout, TD neurons: mean weight signed by the neuron\'s own preferred side (prediction: 0 or below; positive by construction)', 'pooled', 'sw_TD', 'logit', None),
    ('Both-task readout: mean absolute weight, TD neurons minus tuning-matched neurons (prediction: below 0)', 'pooled', 'ratio_TDm-ratio_matchTD', 'logit', None),
    ('Both-task readout: the same correlation with tuning strength and mean activity removed', 'pooled', 'prho_abs', 'logit', None),
    ('Interaction readout: the same correlation with tuning strength and mean activity removed', 'xor', 'prho_abs', 'logit', None),
    ('Both-task readout: correlation among intermediate neurons only', 'pooled', 'rho_abs_int', 'logit', None),
    ('Both-task readout: correlation for activation patterns', 'pooled', 'rho_abs', 'pat', None),
    ('Interaction readout: correlation for activation patterns', 'xor', 'rho_abs', 'pat', None),
    ('Interaction readout: correlation for activation patterns, activity standardised within each task separately', 'xor', 'rho_abs', 'pat_zt', None),
    ('Interaction readout: correlation for weights, activity standardised within each task separately', 'xor', 'rho_abs', 'logit_zt', None),
    ('Interaction readout: similarity of its absolute pattern to that of the task-1 choice readout (Pearson r across neurons)', 'xor', 'r_abs_w1', 'pat', None),
    ('Interaction readout: similarity of its absolute pattern to that of the task-2 choice readout (Pearson r across neurons)', 'xor', 'r_abs_w2', 'pat', None),
    ('Both-task readout: share of weight / share of neurons, TI tail (reference 1)', 'pooled', 'ratio_TI', 'logit', None),
    ('Both-task readout: share of weight / share of neurons, intermediate neurons (reference 1)', 'pooled', 'ratio_Int', 'logit', None),
    ('Both-task readout: share of weight / share of neurons, TD tail (reference 1)', 'pooled', 'ratio_TD', 'logit', None),
    ('Interaction readout: share of weight / share of neurons, TI tail (reference 1)', 'xor', 'ratio_TI', 'logit', None),
    ('Interaction readout: share of weight / share of neurons, intermediate neurons (reference 1)', 'xor', 'ratio_Int', 'logit', None),
    ('Interaction readout: share of weight / share of neurons, TD tail (reference 1)', 'xor', 'ratio_TD', 'logit', None),
    ('Interaction readout: mean absolute weight, TD neurons minus tuning-matched neurons', 'xor', 'ratio_TDm-ratio_matchTD', 'logit', None),
    ('Choice readout of task 1, TD neurons: mean weight signed by the task-1 preferred side', 'w1', 'sw_TD', 'logit', None),
    ('Choice readout of task 2, TD neurons: mean weight signed by the task-2 preferred side', 'w2', 'sw_TD', 'logit', None),
    ('Both-task readout, TD neurons: mean weight signed by the task-1 preferred side', 'pooled', 'sw1_TD', 'logit', None),
    ('Both-task readout, TD neurons: mean weight signed by the task-2 preferred side', 'pooled', 'sw2_TD', 'logit', None),
    ('Both-task readout, TD neurons: mean activation pattern signed by the task-1 preferred side', 'pooled', 'sw1_TD', 'pat', None),
    ('Both-task readout, TD neurons: mean activation pattern signed by the task-2 preferred side', 'pooled', 'sw2_TD', 'pat', None),
    ('Both-task readout: correlation, neurons with a reliable weight only', 'pooled', 'rho_abs_stable', 'logit', None),
    ('Interaction readout: correlation, neurons with a reliable weight only', 'xor', 'rho_abs_stable', 'logit', None),
    ('Both-task readout: cross-validated accuracy (reference 0.5)', 'pooled', 'acc', 'logit', None),
    ('Both-task readout: accuracy on task-1 trials (reference 0.5)', 'pooled', 'acc_t1', 'logit', None),
    ('Both-task readout: accuracy on task-2 trials (reference 0.5)', 'pooled', 'acc_t2', 'logit', None),
    ('Interaction readout: cross-validated accuracy (reference 0.5)', 'xor', 'acc', 'logit', None),
    ('Mouse, window the index comes from: both-task readout, rank correlation between absolute weight and index', 'pooled', 'rho_abs', 'logit', 'index'),
    ('Mouse, window the index comes from: interaction readout, rank correlation between absolute weight and index', 'xor', 'rho_abs', 'logit', 'index'),
    ('Mouse, window the index comes from: both-task readout, mean absolute weight, TD minus tuning-matched', 'pooled', 'ratio_TDm-ratio_matchTD', 'logit', 'index'),
)


def _row(T, tag, r, key, kind='logit', window=None):
    """One row of tests.csv: species, readout, quantity (key of am3.QUANTITY), kind; window None = the primary window,
    'index' = the second mouse window. None when the row is absent."""
    if not len(T):
        return None
    wins = A.WINDOWS[tag]
    if window == 'index' and len(wins) < 2:
        return None
    win = wins[1] if window == 'index' else wins[0]
    d = T[(T.species == tag) & (T.window == win) & (T.readout == r) & (T.kind == kind) & (T.quantity == A.QUANTITY[key])]
    return d.iloc[0] if len(d) else None


def _est(row, digits=3):
    """'+0.207 [+0.135, +0.290]' (effect and hierarchical-bootstrap 95% CI) of one row of tests.csv."""
    if row is None:
        return 'no eligible session'
    ci = f' [{row.ci_lo:+.{digits}f}, {row.ci_hi:+.{digits}f}]' if np.isfinite([row.ci_lo, row.ci_hi]).all() else ''
    return f'{row.effect:+.{digits}f}{ci}'


def _count(row, above=True):
    """'36 of 37' sessions above (or not above) the reference."""
    k = int(round(row.frac_sessions_positive * row.n))
    return f'{k if above else int(row.n) - k} of {int(row.n)}'


def summary_table(primary=None):
    """Compact results table in plain language, primary tests first (primary: True / False / None = all rows). One
    row per test and species: number of sessions, mean value, effect (mean difference from the reference, or mean
    paired difference) with the hierarchical-bootstrap 95% CI, Wilcoxon p across sessions, sessions above the
    reference, per-animal means of the effect, and the row id in tests.csv."""
    T = table('tests.csv'); rows = []
    for what, r, key, kind, window in PLAIN_ROWS:
        for tag in TAGS:
            row = _row(T, tag, r, key, kind, window)
            if row is None:
                continue
            rows.append({'primary': 'yes' if row.primary else '', 'test': what, 'species': SPECIES_WORD[tag], 'n sessions': int(row.n),
                         'mean': f'{float(row["mean"]):.3f}', 'effect [95% CI]': _est(row),
                         'p': f'{row.p_wilcoxon:.2g}' if np.isfinite(row.p_wilcoxon) else '', 'sessions above reference': _count(row),
                         'per animal (mean effect, n sessions)': row.per_animal, 'row in tests.csv': row.test_id})
    D = pd.DataFrame(rows)
    if not len(D):
        return D
    D = D.sort_values('primary', ascending=False, kind='stable').reset_index(drop=True)
    return D if primary is None else D[(D.primary == 'yes') == primary].reset_index(drop=True)


def verdict_table():
    """One row per primary test in plain language: what was tested, prediction, observed in the mouse, observed in the
    macaque, verdict (the leading verdict of verdicts.csv: supports / partly / against / not decided / not testable)
    and the deciding number. Every number is read from tests.csv, verdicts.csv and sessions.csv."""
    T, V, S = table('tests.csv'), table('verdicts.csv'), table('sessions.csv')
    if not len(T) or not len(V):
        return pd.DataFrame()
    verdict = V.set_index('id').leading_verdict.to_dict()
    state = {'holds': 'as predicted', 'null': 'not different from 0', 'reversed': 'opposite to the prediction', None: 'too few sessions'}

    def part(tag, r, kind='logit'):
        row = _row(T, tag, r, 'rho_abs', kind)
        return 'no eligible session' if row is None else f'{_est(row)} ({state[A._state(row, +1 if r == "pooled" else -1)]})'

    def n_of(tag, r, key):
        row = _row(T, tag, r, key)
        return '' if row is None else f'; {int(row.n)} sessions'
    n_hold = sum(A._state(_row(T, tag, r, 'rho_abs'), +1 if r == 'pooled' else -1) == 'holds' for tag in TAGS for r in ('pooled', 'xor'))
    p7 = {tag: f'both-task readout {part(tag, "pooled")}; interaction readout {part(tag, "xor")}{n_of(tag, "pooled", "rho_abs")}' for tag in TAGS}
    p8, p8b, p8bp = (_row(T, 'fef', 'pooled', k, kind) for k, kind in (('sw_TD', 'logit'), ('ratio_TDm-ratio_matchTD', 'logit'), ('ratio_TDm-ratio_matchTD', 'pat')))
    m8, m8b = _row(T, 'mouse', 'pooled', 'sw_TD'), _row(T, 'mouse', 'pooled', 'ratio_TDm-ratio_matchTD')
    rows = [
        {'test': 'Does the absolute weight of a neuron follow its index? (P7)',
         'what was tested': 'Rank correlation, per session, between the absolute weight of a neuron and its index, for the readout of the choice in both '
                            'tasks and for the readout of the task-by-choice interaction.',
         'prediction': 'Above 0 for the both-task readout and below 0 for the interaction readout, in both species (four parts).',
         'observed in the mouse': p7['mouse'], 'observed in the macaque': p7['fef'], 'verdict': verdict.get('P7', ''),
         'deciding number': f'{n_hold} of 4 parts hold. The both-task part is partly expected by construction. The interaction part: mouse '
                            f'{_est(_row(T, "mouse", "xor", "rho_abs"))}, macaque {_est(_row(T, "fef", "xor", "rho_abs"))}. Activation patterns: mouse '
                            f'{part("mouse", "xor", "pat")}, macaque {part("fef", "xor", "pat")}.'},
        {'test': 'Does the both-task readout use macaque TD neurons against their own preferred side? (P8)',
         'what was tested': 'Mean weight of TD neurons in the both-task readout, counted positive when it agrees with the side the neuron prefers '
                            'when the two tasks are added.',
         'prediction': 'Macaque: 0 or below.',
         'observed in the mouse': 'not part of the test' + ('' if m8 is None else f'; value {_est(m8)}; {int(m8.n)} sessions'),
         'observed in the macaque': 'no eligible session' if p8 is None else f'{_est(p8)}; above 0 in {_count(p8)} sessions',
         'verdict': verdict.get('P8', ''),
         'deciding number': f'{A._opposite(S, "fef")} macaque TD neurons prefer opposite sides in the two tasks. Their "own preferred side" is then the side '
                            'of the task with the stronger tuning, so the value is positive by construction and says nothing about the prediction.'},
        {'test': 'Does the both-task readout give macaque TD neurons less weight than equally tuned neurons? (P8b, replaces P8)',
         'what was tested': 'Mean absolute weight of TD neurons minus that of neurons outside the TD tail matched one-to-one on tuning strength and '
                            'mean activity, in units of the session-mean weight.',
         'prediction': 'Macaque: below 0.',
         'observed in the mouse': 'not part of the test' + ('' if m8b is None else f'; value {_est(m8b)}; {int(m8b.n)} sessions'),
         'observed in the macaque': 'no eligible session' if p8b is None else f'{_est(p8b)}; p = {p8b.p_wilcoxon:.2g}; below 0 in {_count(p8b, above=False)} sessions',
         'verdict': verdict.get('P8b', ''),
         'deciding number': '' if p8b is None else f'TD {p8b["mean"]:.2f} against matched {p8b.mean_b_or_reference:.2f} of the session-mean weight: difference '
                            f'{_est(p8b)}. Activation patterns: {_est(p8bp)}.'}]
    return pd.DataFrame(rows)


def show_table(D):
    """A table with long text cells, wrapped and left-aligned (for the notebook)."""
    return D.style.hide(axis='index').set_properties(**{'white-space': 'pre-wrap', 'text-align': 'left', 'vertical-align': 'top'}).set_table_styles(
        [dict(selector='th', props=[('text-align', 'left')])])


FIGURES = (fig1_weight_vs_index, fig2_group_share, fig3_signed_weight, fig4_time_share, fig5_controls)


def all_figures():
    """Draw and save the five figures; returns the PNG paths."""
    out = []
    for fn in FIGURES:
        fn(save=True)
        name = fn.__name__ + '.png'
        out.append(os.path.join(P.figures(A.AM), name))
    return out
