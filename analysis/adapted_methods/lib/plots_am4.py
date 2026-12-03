"""Figures of AM4 (order of task-specific and shared choice signals; single-trial lead-lag).

Every function draws only from the files run_am4.py --stage stats wrote to analysis/adapted_methods/results/am4/
(results/smoke/am4/ when AM_SMOKE=1), so the notebook can call them. Each works with whatever sessions exist and leaves
a panel blank, with a note, when a species has no eligible session.

    fig1_timing        Part A: balanced-accuracy curves and per-session onsets (within vs across task; TD vs TI subsets)
    fig2_maps          Part B: trial-by-trial correlation maps C(t, t') of the TD and TI projections, with the TI split-half map
    fig3_lagprofiles   lag profiles with Gaussian fits: TD vs TI against the controls
    fig4_asymmetry     asymmetry index per session against the controls, per animal, and by window / variant
    fig5_history       own-history gain in R2 (minus its shuffle null) in both directions, autocorrelation of the two
                       signals, time-specific axes

save=True writes PDF + PNG through style.save and returns the PNG path; save=False returns the Figure.
"""
from __future__ import annotations

import os
import warnings

from analysis.adapted_methods.lib import paths as P
import numpy as np                                                          # noqa: E402
import pandas as pd                                                         # noqa: E402
import matplotlib.pyplot as plt                                             # noqa: E402
from matplotlib.lines import Line2D                                         # noqa: E402

from analysis.adapted_methods.lib import style as ST                        # noqa: E402

AM = 'am4'
TAGS = ('mouse', 'fef')
W, H = 2.3, 1.9                                                             # panel size, inches
FS = 6                                                                      # smallest text in any panel (pt)
SIGNALS = {'mouse': ('dff', 'deconv'), 'fef': ('spikes',)}
SIGNAL_NAME = {'dff': 'dF/F', 'deconv': 'deconvolved (sensitivity)', 'spikes': 'spike counts'}
A_EVENT = {'mouse': 'cue onset', 'fef': 'target onset'}
UNITS = {'mouse': ((1, 'cue'), (1, 'turn'), (2, 'cue'), (2, 'turn')), 'fef': ((1, 'sac_targ'), (2, 'pur_targ'), (1, 'sac_move'))}
PRIMARY = {'mouse': UNITS['mouse'], 'fef': UNITS['fef'][:2]}
UNIT_EVENT = {'cue': 'cue onset', 'turn': 'turn onset', 'sac_targ': 'target onset', 'sac_move': 'saccade onset', 'pur_targ': 'target-motion onset'}
AI_RANGE = {'mouse': (0.2, 1.0), 'fef': (0.02, 0.15)}                       # s
LAG_SCALE = {'mouse': (1.0, 's'), 'fef': (1e3, 'ms')}
C_WRONG, C_NULL, C_FIT = '#7B5EA7', '#B8926A', '#D1495B'                    # other-task axis; trial-shuffle null; fits / time-specific axes
COND = (('main', 'TD', ST.COL['TD'], '-'), ('wrong_raw', 'TD, axis of the other task', C_WRONG, '--'),
        ('wrong_orth', 'TD, other-task axis, orthogonalised', C_WRONG, '-'), ('match', 'matched intermediate neurons', ST.COL['matchTD'], '-'),
        ('split', 'TI half (vs other TI half)', ST.COL['TI'], '-'))
AI_COND = (('main', 'TD', ST.COL['TD']), ('wrong_raw', 'TD, other-task axis', C_WRONG), ('wrong_orth', 'TD, other-task axis, orth.', C_WRONG),
           ('td_draw', 'TD, size-matched', '#555555'), ('match', 'matched intermediate', ST.COL['matchTD']), ('split', 'TI half', ST.COL['TI']),
           ('shuffle', 'TD, trials shuffled', C_NULL))


# ═══ loading ═════════════════════════════════════════════════════════════════════════════════════════════════════════
def _csv(name):
    f = P.results(AM, name)
    return pd.read_csv(f) if os.path.exists(f) and os.path.getsize(f) > 2 else pd.DataFrame()


def _npz(name):
    f = P.results(AM, name)
    return dict(np.load(f, allow_pickle=False)) if os.path.exists(f) else {}


def _test(T, tag, tid):
    r = T[(T.id == tid) & (T.species == P.SPECIES_LABEL[tag])] if len(T) else T
    return None if not len(r) else r.iloc[0]


def _ptxt(r):
    if r is None or not r.n:
        return 'n = 0'
    return f'n = {int(r.n)}' + ('' if not np.isfinite(r.p) else f', p = {r.p:.2g}')


def _msem(S):
    """Mean, SEM and number of sessions (rows with any finite value) of a (sessions, x) array."""
    S = np.asarray(S, float); n = int(np.isfinite(S).any(1).sum()) if S.size else 0
    with np.errstate(invalid='ignore', divide='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)                     # bins without a finite session
        m = np.nanmean(S, 0) if n else np.full(S.shape[1:], np.nan)
        e = np.nanstd(S, 0, ddof=1) / np.sqrt(np.isfinite(S).sum(0)) if n > 1 else np.zeros_like(m)
    return m, e, n


def _blank(ax, msg='no eligible session'):
    ax.text(.5, .5, msg, transform=ax.transAxes, ha='center', va='center', color='#888888')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def _band(ax, x, m, e, color, ls='-', lw=1.0, label=None, alpha=.18):
    ax.plot(x, m, color=color, ls=ls, lw=lw, label=label)
    if np.any(np.nan_to_num(e) > 0):
        ax.fill_between(x, m - e, m + e, color=color, alpha=alpha, lw=0)


def _paired(ax, groups, ylabel, zero=False):
    """groups: [(x positions (2,), a values, b values, colours (2,), filled)]. Session lines, dots, mean +- SEM."""
    for (x0, x1), a, b, cols, filled in groups:
        a, b = np.asarray(a, float), np.asarray(b, float)
        for u, v in zip(a, b):
            ax.plot([x0, x1], [u, v], color='#BBBBBB', lw=.5, zorder=1)
        for x, v, c in ((x0, a, cols[0]), (x1, b, cols[1])):
            ax.scatter(np.full(len(v), x), v, s=7, facecolor=c if filled else 'white', edgecolor=c, lw=.6, zorder=2)
            if len(v):
                ax.errorbar(x + .22, np.mean(v), yerr=np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0, fmt='_', color=c, ms=7, mew=1.2, lw=1, zorder=3)
    if zero:
        ax.axhline(0, color='#888888', lw=.5, ls=':')
    ax.set_ylabel(ylabel)


def _finish(fig, name, save):
    return ST.save(fig, AM, name) if save else fig


# ═══ Figure 1: population timing ═════════════════════════════════════════════════════════════════════════════════════
def fig1_timing(save=True):
    ST.apply()
    CU, PR, T = _npz('partA_curves.npz'), _csv('partA_pairs.csv'), _csv('tests.csv')
    rowspec = [(tag, s) for tag in TAGS for s in SIGNALS[tag]]
    fig, axes = plt.subplots(len(rowspec), 4, figsize=(4 * W, len(rowspec) * H), squeeze=False)
    tc = (ST.COL['T1'], ST.COL['T2'])
    lkw = dict(loc='upper left', ncol=2, handlelength=1.5, fontsize=FS, columnspacing=.9, borderaxespad=.2, labelspacing=.3)
    for r, (tag, sig) in enumerate(rowspec):
        ax = axes[r]; tasks = P.TASKS[tag]; ev = A_EVENT[tag]
        sfx = '' if sig == SIGNALS[tag][0] else '.' + sig
        have = f'{tag}__{sig}__t__1' in CU
        # a: within vs across, all choice neurons, on the bins common to the two tasks
        if have and f'{tag}__{sig}__within_all__1' in CU:
            for k in (1, 2):
                t, cm = CU[f'{tag}__{sig}__t__{k}'], CU[f'{tag}__{sig}__common__{k}']
                m, e, n = _msem(CU[f'{tag}__{sig}__within_all__{k}'][:, cm]); _band(ax[0], t[cm], m, e, tc[k - 1])
                if f'{tag}__{sig}__across_all__{k}' in CU:
                    m, e, _ = _msem(CU[f'{tag}__{sig}__across_all__{k}']); _band(ax[0], t[cm], m, e, tc[k - 1], ls='--')
                s_ = CU.get(f'{tag}__{sig}__WA__{k}__sig')
                if s_ is not None and s_.any():
                    ax[0].plot(t[cm], np.where(s_, 1.02 + .02 * k, np.nan), color=tc[k - 1], lw=1.5, solid_capstyle='butt')
            ax[0].legend(handles=[Line2D([], [], color='k', ls='-', label='within-task'), Line2D([], [], color='k', ls='--', label='across-task')] +
                         [Line2D([], [], color=tc[i], label=f'tested in {tasks[i]}') for i in (0, 1)], **lkw)
            ax[0].set_title(f'{P.SPECIES_LABEL[tag]}, {SIGNAL_NAME[sig]}\nall choice neurons (n = {n} sessions)')
        else:
            _blank(ax[0])
        # c: TD vs TI subsets, within task
        if have and f'{tag}__{sig}__within_TD__1' in CU:
            for k in (1, 2):
                t = CU[f'{tag}__{sig}__t__{k}']
                for name in ('TI', 'TD'):
                    m, e, n = _msem(CU[f'{tag}__{sig}__within_{name}__{k}']); _band(ax[2], t, m, e, ST.COL[name], ls='-' if k == 1 else '--')
                s_ = CU.get(f'{tag}__{sig}__TDTI__{k}__sig')
                if s_ is not None and s_.any():
                    ax[2].plot(t, np.where(s_, 1.02 + .02 * k, np.nan), color=tc[k - 1], lw=1.5, solid_capstyle='butt')
            ax[2].legend(handles=[Line2D([], [], color=ST.COL['TI'], label='TI subset'), Line2D([], [], color=ST.COL['TD'], label='TD subset'),
                                  Line2D([], [], color='k', ls='-', label=tasks[0]), Line2D([], [], color='k', ls='--', label=tasks[1])], **lkw)
            ax[2].set_title(f'within-task accuracy, equal-size subsets\n(n = {n} sessions)')
        else:
            _blank(ax[2])
        for a in (ax[0], ax[2]):
            if a.has_data():
                a.axhline(.5, color='#888888', lw=.5, ls=':'); a.axvline(0, color='#888888', lw=.5)
                a.set_ylim(.35, 1.36); a.set_yticks([.4, .6, .8, 1.0])
                a.set_xlabel(f'Time from {ev} (s)'); a.set_ylabel('Choice readout accuracy\n(balanced over sides)')
        # b, d: per-session onsets (half-rise of the Gaussian-CDF fit to the rising phase)
        q = PR[(PR.tag == tag) & (PR.signal == sig) & (PR.method == 'half')] if len(PR) else PR
        g = q[q.comparison == 'WA'] if len(q) else q
        if len(g):
            _paired(ax[1], [((0, 1), g.a, g.b, ('#555555', '#555555'), True)], f'Half-rise time from {ev} (s)')   # a = within, b = across
            ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(['within-task', 'across-task']); ax[1].set_xlim(-.5, 1.6)
            ax[1].set_title('onset, all choice neurons\n' + _ptxt(_test(T, tag, 'P9b' + sfx)))
        else:
            _blank(ax[1], 'no session with both onsets')
        g, gp = (q[q.comparison == 'TDTI'], q[q.comparison == 'pairs']) if len(q) else (q, q)                             # a = TD, b = TI
        if len(g) or len(gp):
            _paired(ax[3], [((0, 1), g.a, g.b, (ST.COL['TD'], ST.COL['TI']), True), ((2.2, 3.2), gp.a, gp.b, (ST.COL['matchTD'], ST.COL['matchTI']), False)],
                    f'Half-rise time from {ev} (s)')
            ax[3].set_xticks([0, 1, 2.2, 3.2]); ax[3].set_xticklabels(['TD', 'TI', 'TD', 'TI']); ax[3].set_xlim(-.5, 3.8)
            ax[3].set_title(f'equal size: {_ptxt(_test(T, tag, "P9a" + sfx))}\ntuning-matched pairs (open): {_ptxt(_test(T, tag, "P9a.pairs" + sfx))}')
        else:
            _blank(ax[3], 'no session with both onsets')
    fig.tight_layout(w_pad=1.2, h_pad=1.4)
    return _finish(fig, 'fig1_population_timing', save)


# ═══ Figure 2: correlation maps ══════════════════════════════════════════════════════════════════════════════════════
def _lims(MP, kind):
    """One symmetric colour limit per map kind, shared by both species: the largest |session-mean correlation| (98th
    percentile over the bins of each panel), rounded up to 0.05 (the TD-vs-TI and TI-vs-TI maps differ several-fold in
    size, so each kind has its own scale and nothing saturates)."""
    v = [np.nanpercentile(np.abs(MP[k]), 98) for k in MP if k.endswith('__' + kind) and '__fixed__' in k and np.isfinite(MP[k]).any()]
    return float(np.clip(np.ceil(max(v) / .05) * .05, .05, 1.0)) if v else ST.CORR_LIM[1]


def fig2_maps(save=True):
    ST.apply()
    MP = _npz('partB_maps.npz')
    rows = (('mouse', (1, 'cue'), (2, 'cue')), ('mouse', (1, 'turn'), (2, 'turn')), ('fef', (1, 'sac_targ'), (2, 'pur_targ')))
    lim = {k: _lims(MP, k) for k in ('main', 'split')}
    fig, axes = plt.subplots(3, 4, figsize=(4 * 2.15, 3 * 2.05), squeeze=False)
    im = {}
    for r, (tag, *units) in enumerate(rows):
        for j, (task, align) in enumerate(units):
            for i, kind in enumerate(('main', 'split')):
                ax = axes[r, 2 * j + i]; key = f'{tag}__fixed__{task}__{align}__'
                if key + kind not in MP or not np.isfinite(MP[key + kind]).any():
                    _blank(ax); continue
                t = MP[key + 't']; h = (t[1] - t[0]) / 2; ext = [t[0] - h, t[-1] + h, t[0] - h, t[-1] + h]
                im[kind] = ax.imshow(MP[key + kind], origin='lower', extent=ext, cmap=ST.CMAP, norm=ST.corr_norm((-lim[kind], lim[kind])), aspect='equal',
                                     interpolation='nearest')
                ax.plot(ext[:2], ext[:2], color='k', lw=.4, ls=':')
                sig = MP.get(key + 'main__sig')
                if kind == 'main' and sig is not None and sig.any():
                    ax.contour(t, t, sig.astype(float), levels=[.5], colors='k', linewidths=.6)
                ev = UNIT_EVENT[align]; n = int(MP[key + kind + '__n'])
                a, b = ('TD', 'TI') if kind == 'main' else ('TI half A', 'TI half B')
                ax.set_xlabel(f'{b} projection: time from\n{ev} (s)'); ax.set_ylabel(f'{a} projection: time from\n{ev} (s)')
                ax.set_title(f'{P.SPECIES_LABEL[tag]}, {P.TASKS[tag][task - 1]}\n{"TD vs TI" if kind == "main" else "TI vs TI (split halves)"}, n = {n}')
                if kind == 'main':
                    box = dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=.7)
                    ax.text(.96, .05, 'TD precedes', transform=ax.transAxes, ha='right', va='bottom', fontsize=FS, color='#222222', bbox=box)
                    ax.text(.04, .95, 'TI precedes', transform=ax.transAxes, ha='left', va='top', fontsize=FS, color='#222222', bbox=box)
    fig.tight_layout(w_pad=.6, h_pad=1.2, rect=(0, 0, .9, 1))
    for i, kind in enumerate(('main', 'split')):
        if kind in im:
            cax = fig.add_axes([.915, .58 - .42 * i, .012, .28])
            cb = fig.colorbar(im[kind], cax=cax, ticks=[-lim[kind], 0, lim[kind]], extend='both')
            cb.set_label('Trial-by-trial correlation of residual\nprojections, ' + ('TD vs TI maps' if kind == 'main' else 'TI vs TI maps'), fontsize=FS)
    return _finish(fig, 'fig2_correlation_maps', save)


# ═══ Figure 3: lag profiles ══════════════════════════════════════════════════════════════════════════════════════════
def _lag_panel(ax, LG, F, tag, variant, unit, conds=COND, fit=True, null=True):
    key = f'{tag}__{variant}__{unit}__'
    if key + 'main' not in LG or not np.isfinite(LG[key + 'main']).any():
        _blank(ax); return 0
    sc, un = LAG_SCALE[tag]; x = LG[f'{tag}__lags'] * sc
    for lo, hi in ((AI_RANGE[tag][0], AI_RANGE[tag][1]), (-AI_RANGE[tag][1], -AI_RANGE[tag][0])):
        ax.axvspan(lo * sc, hi * sc, color='#F1F1F1', lw=0, zorder=0)
    if null and key + 'null' in LG:
        m, _, _ = _msem(LG[key + 'null']); ax.plot(x, m, color=C_NULL, lw=.9, ls=':')
    n, have = 0, np.zeros(len(x), bool)
    for cond, _, col, ls in conds[::-1]:
        if key + cond in LG:
            m, e, k = _msem(LG[key + cond])
            _band(ax, x, m, e if cond == 'main' else np.zeros_like(m), col, ls=ls, lw=1.4 if cond == 'main' else .9)
            n, have = (k, np.isfinite(m)) if cond == 'main' else (n, have)
    f = F[(F.tag == tag) & (F.variant == variant) & (F.unit == unit) & (F.cond == 'main')] if len(F) else F
    if fit and len(f) and bool(f.iloc[0].ok):               # a peak is drawn only for a fit with R2 >= 0.5 and the peak inside the lag range
        f = f.iloc[0]
        ax.plot(x[have], f.base + f.amp * np.exp(-(x[have] / sc - f.mu) ** 2 / (2 * f.sigma ** 2)), color=C_FIT, lw=.7, ls='--')
        ax.plot([f.mu * sc], [1.0], marker='v', ms=3.5, color=C_FIT, transform=ax.get_xaxis_transform(), clip_on=False)
        lo, hi = ax.get_ylim(); ax.set_ylim(lo - .14 * (hi - lo), hi)             # an empty strip under the curves for the label
        ax.text(.03, .02, f'fit peak at {f.mu * sc:+.3g} {un}', transform=ax.transAxes, fontsize=FS, color=C_FIT, va='bottom')
    ax.axvline(0, color='#888888', lw=.5); ax.axhline(0, color='#888888', lw=.5, ls=':')
    ax.set_xlabel(f'Lag (TI time minus TD time, {un})'); ax.set_ylabel('Mean trial-by-trial correlation')
    return n


def fig3_lagprofiles(save=True):
    ST.apply()
    LG, F = _npz('partB_lag.npz'), _csv('partB_lagfit.csv')
    fig, axes = plt.subplots(2, 4, figsize=(4 * W, 2 * H + .2), squeeze=False)
    for r, tag in enumerate(TAGS):
        for j, (task, align) in enumerate(UNITS[tag]):
            n = _lag_panel(axes[r, j], LG, F, tag, 'fixed', f'{task}__{align}')
            axes[r, j].set_title(f'{P.SPECIES_LABEL[tag]}, {P.TASKS[tag][task - 1]}\nwindow from {UNIT_EVENT[align]}' + (f', n = {n}' if n else '') +
                                 (' (secondary)' if (task, align) not in PRIMARY[tag] else ''))
    ax = axes[1, 3]; ax.axis('off')
    hs = [Line2D([], [], color=c, ls=ls, lw=1.4 if k == 'main' else .9, label=f'{lab} vs TI' if k != 'split' else lab) for k, lab, c, ls in COND]
    hs += [Line2D([], [], color=C_NULL, ls=':', label='trial-shuffle null (mean)'),
           Line2D([], [], color=C_FIT, ls='--', lw=.7, label='Gaussian fit to TD vs TI (drawn if it explains half\nof the variance and peaks inside the lag range)'),
           plt.Rectangle((0, 0), 1, 1, color='#F1F1F1', label='lag range of the asymmetry index')]
    ax.legend(handles=hs, loc='center left', fontsize=FS, handlelength=2, title='First signal (lag > 0: it precedes TI)', title_fontsize=FS, borderaxespad=0)
    fig.tight_layout(w_pad=1.0, h_pad=1.4)
    return _finish(fig, 'fig3_lag_profiles', save)


# ═══ Figure 4: asymmetry index ═══════════════════════════════════════════════════════════════════════════════════════
def _dots(ax, x, v, col, rng):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if not len(v):
        return
    ax.scatter(x + rng.uniform(-.16, .16, len(v)), v, s=6, facecolor=col, edgecolor='none', alpha=.55, zorder=2)
    ax.errorbar(x, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0, fmt='_', color='k', ms=8, mew=1.1, lw=1, zorder=3)


def _slanted(ax, labels):
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=FS, rotation=38, ha='right', rotation_mode='anchor')


def fig4_asymmetry(save=True):
    ST.apply()
    SQ, T = _csv('partB_session.csv'), _csv('tests.csv')
    S = SQ[SQ.quantity == 'AI'] if len(SQ) else SQ
    fig, axes = plt.subplots(2, 4, figsize=(4 * W, 2 * H + .9), squeeze=False)
    rng = np.random.default_rng(0)
    ylab = 'Asymmetry index\n(> 0: correlation larger when the\nfirst signal is the earlier one)'
    for c0, tag in enumerate(TAGS):
        St = S[(S.tag == tag) & (S.variant == 'fixed')] if len(S) else S
        for k in (1, 2):                                                        # a: per task, the primary windows of that task
            ax = axes[0, 2 * c0 + k - 1]
            units = [f'{t}_{a}' for t, a in PRIMARY[tag] if t == k]
            g = St[St.units.isin(units)].groupby(['sid', 'cond']).value.mean().unstack('cond') if len(St) else St
            if not len(g):
                _blank(ax); continue
            for i, (cond, lab, col) in enumerate(AI_COND):
                if cond in g:
                    _dots(ax, i, g[cond], col, rng)
            ax.axhline(0, color='#888888', lw=.5, ls=':')
            _slanted(ax, [c[1] for c in AI_COND])
            ax.set_ylabel(ylab); ax.set_title(f'{P.SPECIES_LABEL[tag]}, {P.TASKS[tag][k - 1]} (n = {len(g)} sessions)')
        # b: per-animal rows (session mean over the primary windows)
        ax = axes[1, c0]
        g = St[St.units == 'primary'].pivot_table(index=['animal', 'sid'], columns='cond', values='value') if len(St) else St
        if len(g):
            animals = sorted(g.index.get_level_values('animal').unique())
            for yi, an in enumerate(animals):
                for off, (cond, lab, col) in zip((.22, 0, -.22), (AI_COND[0], AI_COND[2], AI_COND[4])):
                    if cond in g:
                        v = g.loc[an, cond].dropna().to_numpy()
                        ax.scatter(v, np.full(len(v), yi + off), s=5, facecolor=col, edgecolor='none', alpha=.45)
                        if len(v):
                            ax.scatter(v.mean(), yi + off, s=22, marker='D', facecolor=col, edgecolor='white', lw=.5, zorder=3)
            ax.axvline(0, color='#888888', lw=.5, ls=':'); ax.set_yticks(range(len(animals))); ax.set_yticklabels(animals, fontsize=FS)
            ax.set_ylim(-.6, len(animals) - .6 + max(1.5, .5 * len(animals))); ax.set_xlabel('Asymmetry index')      # room for the legend above the rows
            ax.set_title(f'{P.SPECIES_LABEL[tag]}, per animal\nTD vs 0: {_ptxt(_test(T, tag, "P10a"))}')         # short: neighbouring titles must not touch
            ax.legend(handles=[Line2D([], [], marker='D', ls='', ms=3.5, color=c, label=l) for c, l in
                               ((AI_COND[0][2], 'TD'), (AI_COND[2][2], 'TD, other-task axis, orth.'), (AI_COND[4][2], 'matched intermediate'))],
                      fontsize=FS, loc='upper left', ncol=1, handletextpad=.2, labelspacing=.25, borderaxespad=.2,
                      title='dots: sessions; diamonds: animal means', title_fontsize=FS, alignment='left')
        else:
            _blank(ax)
        # c: TD vs TI asymmetry: the tested session value, its sign-corrected version, then by window and by variant
        ax = axes[1, 2 + c0]
        Sa = SQ[(SQ.tag == tag) & (SQ.cond == 'main') & SQ.quantity.isin(['AI', 'AI_sgn'])] if len(SQ) else SQ
        spec = [('tested value', 'fixed', ['primary'], 'AI'), ('sign-corrected', 'fixed', ['primary'], 'AI_sgn')]
        if tag == 'mouse':
            spec += [('visual, cue', 'fixed', ['1_cue'], 'AI'), ('visual, turn', 'fixed', ['1_turn'], 'AI'), ('auditory, cue', 'fixed', ['2_cue'], 'AI'),
                     ('auditory, turn', 'fixed', ['2_turn'], 'AI'), ('all trials', 'alltrials', ['primary'], 'AI'), ('time-specific axes', 'timespec', ['primary'], 'AI')]
        else:
            spec += [('saccade, target', 'fixed', ['1_sac_targ'], 'AI'), ('saccade, movement', 'fixed', ['1_sac_move'], 'AI'), ('pursuit', 'fixed', ['2_pur_targ'], 'AI'),
                     ('hemifield-only condition', 'hemifield', ['primary'], 'AI'), ('time-specific axes', 'timespec', ['primary'], 'AI')]
        if len(Sa):
            for i, (lab, variant, units, q) in enumerate(spec):
                _dots(ax, i, Sa[(Sa.variant == variant) & Sa.units.isin(units) & (Sa.quantity == q)].groupby('sid').value.mean(),
                      ST.COL['TD'] if q == 'AI' else C_FIT, rng)
            ax.axvline(1.5, color='#BBBBBB', lw=.5)
            ax.axhline(0, color='#888888', lw=.5, ls=':'); _slanted(ax, [s[0] for s in spec])
            ax.set_ylabel('Asymmetry index, TD vs TI'); ax.set_title(f'{P.SPECIES_LABEL[tag]}: tested value, sign-corrected\nvalue, single windows and variants')
        else:
            _blank(ax)
    fig.tight_layout(w_pad=1.0, h_pad=1.6)
    return _finish(fig, 'fig4_asymmetry_index', save)


# ═══ Figure 5: own history, autocorrelation, time-specific axes ══════════════════════════════════════════════════════
def fig5_history(save=True):
    ST.apply()
    HL, LG, S, T = _npz('partB_history_lag.npz'), _npz('partB_lag.npz'), _csv('partB_session.csv'), _csv('tests.csv')
    fig, axes = plt.subplots(2, 4, figsize=(4 * W, 2 * H + .2), squeeze=False)
    dirs = (('TD_to_TI', 'TD past added to TI history', ST.COL['TD']), ('TI_to_TD', 'TI past added to TD history', ST.COL['TI']))
    gain = 'Gain in cross-validated R$^2$\nminus shuffle-null mean'
    for c0, tag in enumerate(TAGS):
        sc, un = LAG_SCALE[tag]
        key = f'{tag}__fixed__adjacent__'
        ax = axes[0, c0]                                                        # a: null-corrected gain in R2 against lag
        if key + 'obs' in HL and np.isfinite(HL[key + 'obs']).any():
            x = HL[key + 'lags'] * sc
            for i, (_, lab, col) in enumerate(dirs):
                m, e, n = _msem(HL[key + 'obs'][:, i] - HL[key + 'nullmean'][:, i]); _band(ax, x, m, e, col, label=lab)
                ax.plot(x, _msem(HL[key + 'null95'][:, i] - HL[key + 'nullmean'][:, i])[0], color=col, lw=.6, ls='-.')
            ax.axhline(0, color='#888888', lw=.5, ls=':'); ax.set_xlabel(f'Lag of the predicted bin ({un})'); ax.set_ylabel(gain)
            lo, hi = ax.get_ylim(); ax.set_ylim(lo - .6 * (hi - lo), hi)                  # room for the legend under the curves
            ax.legend(handles=[Line2D([], [], color=c, label=l) for _, l, c in dirs] + [Line2D([], [], color='k', ls='-.', lw=.6, label='95th percentile of the null')],
                      fontsize=FS, loc='lower left', handlelength=1.8, borderaxespad=.2, labelspacing=.3)
            ax.set_title(f'{P.SPECIES_LABEL[tag]}: own-history test\n(n = {n} sessions)')
        else:
            _blank(ax)
        ax = axes[0, 2 + c0]                                                    # b: per-session null-corrected gain, both directions
        g = S[(S.tag == tag) & (S.variant == 'fixed') & (S.quantity == 'dR2_corr_adjacent')].pivot_table(index='sid', columns='cond', values='value') if len(S) else S
        if len(g) and {'TD_to_TI', 'TI_to_TD'} <= set(g.columns):
            _paired(ax, [((0, 1), g.TD_to_TI, g.TI_to_TD, (ST.COL['TD'], ST.COL['TI']), True)], gain + ' (lags pooled)', zero=True)
            ax.set_xticks([0, 1]); ax.set_xticklabels(['TD past\npredicts TI', 'TI past\npredicts TD']); ax.set_xlim(-.5, 1.6)
            ax.set_title(f'{P.SPECIES_LABEL[tag]}: gain per session\n{_ptxt(_test(T, tag, "P11"))}')
        else:
            _blank(ax)
        ax = axes[1, c0]                                                        # c: autocorrelation of the two residual signals
        if f'{tag}__ac_TD' in LG and np.isfinite(LG[f'{tag}__ac_TD']).any():
            x = np.arange(LG[f'{tag}__ac_TD'].shape[1]) * (LG[f'{tag}__lags'][1] - LG[f'{tag}__lags'][0]) * sc
            tau = S[(S.tag == tag) & (S.variant == 'fixed') & (S.quantity == 'tau')].groupby('cond').value.median() if len(S) else {}
            for name in ('TD', 'TI'):
                m, e, n = _msem(LG[f'{tag}__ac_{name}'])
                lab = f'{name} projection' + (f', {tau[name] * sc:.3g} {un}' if name in tau and np.isfinite(tau[name]) else '')
                _band(ax, x, m, e, ST.COL[name], label=lab)
            ax.axhline(0, color='#888888', lw=.5, ls=':'); ax.set_xlabel(f'Lag ({un})'); ax.set_ylabel('Autocorrelation across trials')
            ax.set_ylim(-.08, 1.7); ax.set_yticks([0, .5, 1])
            ax.legend(fontsize=FS, loc='upper right', borderaxespad=.2, title='signal, median time constant', title_fontsize=FS, labelspacing=.3)
            ax.set_title(f'{P.SPECIES_LABEL[tag]}: persistence of each\nresidual signal (n = {n})')
        else:
            _blank(ax)
        ax = axes[1, 2 + c0]                                                    # d: fixed vs time-specific axes
        k_f, k_t = f'{tag}__fixed__session__main', f'{tag}__timespec__session__main'
        if k_f in LG and np.isfinite(LG[k_f]).any():
            x = LG[f'{tag}__lags'] * sc
            for lo, hi in ((AI_RANGE[tag][0], AI_RANGE[tag][1]), (-AI_RANGE[tag][1], -AI_RANGE[tag][0])):
                ax.axvspan(lo * sc, hi * sc, color='#F1F1F1', lw=0, zorder=0)
            m, e, n = _msem(LG[k_f]); _band(ax, x, m, e, ST.COL['TD'], label='fixed axes (choice epoch)')
            if k_t in LG:
                m, e, _ = _msem(LG[k_t]); _band(ax, x, m, e, C_FIT, label='time-specific axes')
            ax.axvline(0, color='#888888', lw=.5); ax.axhline(0, color='#888888', lw=.5, ls=':')
            ax.set_xlabel(f'Lag (TI time minus TD time, {un})'); ax.set_ylabel('Mean trial-by-trial correlation,\nTD vs TI')
            lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + .42 * (hi - lo))
            ax.legend(fontsize=FS, loc='upper left', borderaxespad=.2, labelspacing=.3)
            ax.set_title(f'{P.SPECIES_LABEL[tag]}: time-specific axes\nasymmetry vs 0: {_ptxt(_test(T, tag, "P10a.timespec"))}')
        else:
            _blank(ax)
    fig.tight_layout(w_pad=1.0, h_pad=1.5)
    return _finish(fig, 'fig5_own_history', save)


FIGURES = (fig1_timing, fig2_maps, fig3_lagprofiles, fig4_asymmetry, fig5_history)


def all_figures():
    return [f() for f in FIGURES]
