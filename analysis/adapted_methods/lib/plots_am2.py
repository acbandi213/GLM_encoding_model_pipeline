"""AM2 figures. Every function draws only from the files run_am2.py writes to results/am2/ (results/smoke/am2/ in a smoke
test), saves PDF + PNG through style.save and returns the PNG path (with save=False it returns the figure and writes
nothing: the notebook's call). A panel whose species has no eligible session is left empty with a note; nothing here
computes a readout.

    fig1_fef_matrices      Macaque FEF, all choice neurons: within-task and across-task cross-temporal maps for the three
                           alignment pairs; across-task maps under both baseline conventions, and their difference
                           where train and test bins match
    fig2_fef_targeted      FEF targeted tests (target position T1, direction plan T2, movement T3): time courses per
                           neuron set and step type, and the test windows
    fig3_mouse_matrices    Mouse PPC, all choice neurons: the same maps, turn-aligned and cue-aligned, and the early cue
                           window against the choice epoch (2 to 1 s before turn onset)
    fig4_ti_td             across-task maps of the TI and TD tails, their difference, and transfer to the reference window
                           (mouse: choice epoch; FEF: -50 to 50 ms around movement onset) as a function of train time

Accuracy is balanced accuracy (mean of the accuracies on right-choice and on left-choice trials) throughout.
Maps: rows = train time, columns = test time; diverging colour map centred on 0.5 (accuracy) or 0 (difference) with the
same limits in both species; black contours = clusters with p < 0.05 (sign-flip cluster-mass test across sessions).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from analysis.adapted_methods.lib import paths as P
from analysis.adapted_methods.lib import style as ST, timeres as TR
from analysis.adapted_methods.lib.am2 import KINDS, LAT_TEXT, MOUSE_DEC, MOUSE_WINDOWS, STEPS, STEP_TEXT, TESTS, TT_SETS, am, kind_aligns, pair_key

plt = ST.plt
UNIT = {'mouse': ('s', 1.0, 2.0), 'fef': ('ms', 1e3, 200.0)}                 # axis unit, factor from seconds, tick step
DIFF_LIM = (-0.4, 0.4)                                                      # accuracy differences, both species
FIG4_PAIR = {'mouse': ('turn', 'turn'), 'fef': ('sac_move', 'pur_move')}    # the pairs that contain the reference window
SET_STYLE = {'full': dict(color=ST.COL['full'], ls=(0, (4, 1.5)), lw=1.0), 'TI': dict(color=ST.COL['TI'], ls='-', lw=1.1),
             'TD': dict(color=ST.COL['TD'], ls='-', lw=1.1), 'random': dict(color=ST.COL['random'], ls='-', lw=1.1),
             'matchTD': dict(color=ST.COL['matchTD'], ls=(0, (1, 1)), lw=1.1)}
KIND_STYLE = {'w1': dict(color=ST.COL['T1'], ls='-'), 'w2': dict(color=ST.COL['T2'], ls='-'),          # colour = train task
              'a12': dict(color=ST.COL['T1'], ls=(0, (3, 1.5))), 'a21': dict(color=ST.COL['T2'], ls=(0, (3, 1.5)))}
STEP_NOTE = {'backward': 'target opposite to movement', 'forward': 'target on movement side', 'all': 'both step types'}
TEST_NAME = {'T1': 'target-position test (T1)', 'T2': 'direction-plan test (T2)', 'T3': 'movement test (T3)'}
TEST_LABEL = {'T1': f'{TEST_NAME["T1"]}: readout of the\nsaccade visual response (50 to 200 ms)',
              'T2': f'{TEST_NAME["T2"]}: readout of the\nsaccade delay period (last 300 ms)',
              'T3': f'{TEST_NAME["T3"]}: readout of the\nsaccade movement epoch (-50 to 50 ms)'}
WINDOW_LABEL = {'T1': '50 to 120 ms after target-motion onset', 'T2': '-50 to 50 ms around pursuit onset', 'T3': '-50 to 50 ms around pursuit onset'}


def npz(name):
    """One results array file (None when the stats stage has not written it: no eligible session)."""
    f = P.results(am(), name + '.npz')
    return np.load(f) if os.path.exists(f) else None


def table(name):
    """One results table (empty when it has no row)."""
    try:
        return pd.read_csv(P.results(am(), name + '.csv'))
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def _done(fig, name, save):
    return ST.save(fig, am(), name) if save else fig


def _event(align):
    """Event name of one alignment (the mouse turn anchor is 'turn onset', or 'turn entry' in the sensitivity run)."""
    return TR.EVENT_LABEL[P.MOUSE_ANCHOR if align == 'turn' else align]


def _late():
    """Name of the mouse window 2 to 1 s before the turn anchor: the paper's choice epoch when the anchor is turn onset
    (arrival at the arm end); in the turn-entry sensitivity run it is only the 'late window'."""
    return 'choice epoch' if P.MOUSE_ANCHOR == 'iti' else 'late window'


def _empty(ax, text='no eligible session'):
    ax.text(0.5, 0.5, text, ha='center', va='center', transform=ax.transAxes, color='0.5')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def _sem(a):
    """Mean and SEM across sessions (axis 0), NaN-aware; SEM is NaN below 2 sessions."""
    a = np.asarray(a, float); n = np.isfinite(a).sum(0)
    with np.errstate(invalid='ignore', divide='ignore'):
        m = np.nansum(a, 0) / n
        s = np.sqrt(np.nansum((a - m) ** 2, 0) / (n - 1)) / np.sqrt(n)
    return m, np.where(n > 1, s, np.nan), n


def _kind_title(tag, kind):
    a, b = P.TASKS[tag]
    return {'w1': f'within {a}', 'w2': f'within {b}', 'a12': f'{a} → {b}', 'a21': f'{b} → {a}'}[kind]


def _map(ax, z, key, tag, a1, a2, title, norm=None):
    """One session-mean map with its cluster contours. Returns the mesh (None when the map is missing)."""
    ax.set_title(title)
    if z is None or f'mean__{key}' not in z.files or not np.isfinite(z[f'mean__{key}']).any():
        return _empty(ax)
    unit, k, step = UNIT[tag]
    tr, te = kind_aligns(key.split('__')[-1], a1, a2)
    t = {a1: z['t1'], a2: z['t2']}
    im = ax.pcolormesh(t[te] * k, t[tr] * k, z[f'mean__{key}'], cmap=ST.CMAP, norm=norm or ST.acc_norm(), shading='nearest', rasterized=True)
    if z[f'sig__{key}'].any():
        ax.contour(t[te] * k, t[tr] * k, z[f'sig__{key}'].astype(float), levels=[0.5], colors='k', linewidths=0.6)
    ax.axvline(0, color='k', lw=0.5, ls=':'); ax.axhline(0, color='k', lw=0.5, ls=':')
    ax.set_box_aspect(1)
    ax.xaxis.set_major_locator(MultipleLocator(step)); ax.yaxis.set_major_locator(MultipleLocator(step))
    ax.set_xlabel(f'test: time from\n{_event(te)} ({unit})'); ax.set_ylabel(f'train: time from\n{_event(tr)} ({unit})')
    return im


def _n_sessions(z, key):
    return int(z[f'n__{key}']) if z is not None and f'n__{key}' in z.files else 0


def _diag(ax, z, tag, a1, a2, title):
    """Fixed scale minus per-task z-score where train and test bins match (the diagonal of each map), mean +- SEM across
    sessions with cluster bars. Only there does the difference between the two conventions isolate what the per-task
    z-score removes (the task baseline, or drift between the blocks); the within-task curves show the size of any
    change when no task baseline is involved."""
    ax.set_title(title)
    key = 'diag__zfixed-ztask__full__'
    if z is None or 't_diag' not in z.files or not any(np.isfinite(z[key + k]).any() for k in KINDS):
        return _empty(ax, 'no eligible session' if z is None or 't_diag' in z.files else 'train and test times are\nfrom two different events')
    unit, f, step = UNIT[tag]
    t = z['t_diag'] * f
    for i, k in enumerate(KINDS):
        m, e, _ = _sem(z[key + k])
        ax.fill_between(t, m - e, m + e, color=KIND_STYLE[k]['color'], alpha=0.12, lw=0)
        ax.plot(t, m, lw=1.0, label=_kind_title(tag, k), **KIND_STYLE[k])
        ax.plot(t, np.where(z[f'sig__{key}{k}'], -0.27 + 0.02 * i, np.nan), lw=1.4, solid_capstyle='butt', **KIND_STYLE[k])
    ax.axvline(0, color='k', lw=0.5, ls=':'); ax.axhline(0, color='k', lw=0.5, ls=':')
    ax.set_ylim(-0.3, 0.3); ax.set_yticks([-0.2, 0, 0.2]); ax.set_xlim(t[0], t[-1]); ax.xaxis.set_major_locator(MultipleLocator(step))
    ax.set_box_aspect(1)
    ev = _event(a1) if _event(a1) == _event(a2) else f'{_event(a1)} /\n{_event(a2)}'
    ax.set_xlabel(f'train = test: time from\n{ev} ({unit})'); ax.set_ylabel('accuracy difference, fixed\nscale minus per-task z-score')


def _matrix_rows(fig, axes, tag):
    """Rows = alignment pairs; columns = within task 1, within task 2, the two transfer directions (per-task z-score),
    the two transfer directions with one fixed scale per neuron, and the difference between the two conventions at
    matched train and test bins."""
    cols = [('ztask', k) for k in KINDS] + [('zfixed', 'a12'), ('zfixed', 'a21')]
    im, n = None, 0
    for i, (a1, a2) in enumerate(TR.ALIGN_PAIRS[tag]):
        z = npz(f'maps_{tag}_{pair_key(a1, a2)}')
        n = max(n, _n_sessions(z, 'ztask__full__a12'))
        for j, (norm, kind) in enumerate(cols):
            title = _kind_title(tag, kind) + ('\nfixed scale' if norm == 'zfixed' else '\nper-task z-score' if kind[0] == 'a' else '\n')
            m = _map(axes[i, j], z, f'{norm}__full__{kind}', tag, a1, a2, title if i == 0 else '')
            im = im if m is None else m
        _diag(axes[i, 6], z, tag, a1, a2, 'same train and test time:\nfixed scale minus z-score' if i == 0 else '')
    if im is not None:
        cb = fig.colorbar(im, ax=axes[:, :6], shrink=0.35, aspect=18, pad=0.01, ticks=[0.2, 0.35, 0.5, 0.65, 0.8], extend='both')
        cb.set_label('accuracy (session mean)')
    h = [Line2D([], [], lw=1.0, label=_kind_title(tag, k), **KIND_STYLE[k]) for k in KINDS]
    fig.legend(handles=h, loc='outside lower right', ncol=4, title='right column (bars at the bottom: cluster-corrected p < 0.05 against 0)')
    return n


def fig1_fef_matrices(save=True):
    ST.apply()
    pairs = TR.ALIGN_PAIRS['fef']
    fig, axes = plt.subplots(len(pairs), 7, figsize=(12.6, 1.95 * len(pairs) + 0.35), constrained_layout=True, squeeze=False)
    n = _matrix_rows(fig, axes, 'fef')
    fig.suptitle(f'{P.SPECIES_LABEL["fef"]}, all choice neurons, choice (movement hemifield) readout, n = {n} sessions; '
                 'accuracy = mean of the accuracies on the two sides; contours: cluster-corrected p < 0.05', fontsize=7)
    return _done(fig, 'fig1_fef_matrices', save)


# ── figure 2 ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def _course(ax, z, test, align, lat, j):
    """Time course of one targeted test on one trial set: mean +- SEM across sessions per neuron set, cluster bars, the
    number of sessions behind the all-neuron curve and behind the subset curves, median pursuit latency per monkey."""
    t = z[f't__{align}'] * 1e3
    A = z[f'acc__{test}__{align}__{lat}'][:, :, j, 0]                         # (sessions, set, B), against movement hemifield
    n = dict.fromkeys(TT_SETS, 0)
    for i, s in enumerate(TT_SETS):
        m, e, k = _sem(A[:, i])
        if not np.isfinite(m).any():
            continue
        n[s] = int(k.max())
        ax.fill_between(t, m - e, m + e, color=SET_STYLE[s]['color'], alpha=0.15, lw=0)
        ax.plot(t, m, **SET_STYLE[s])
        sig = z[f'sig__{test}__{align}__{lat}__{s}__{STEPS[j]}']
        ax.plot(t, np.where(sig, 0.13 + 0.022 * i, np.nan), color=SET_STYLE[s]['color'], lw=1.4, solid_capstyle='butt')
    if not any(n.values()):
        return _empty(ax, 'no session with at least\n8 trials on each side')
    ax.text(0.03, 0.97, f'n = {n["full"]} | {max(n[s] for s in TT_SETS[1:])}', transform=ax.transAxes, va='top', fontsize=5.5, color='0.3')
    sign, ls = (1, '--') if align == 'pur_targ' else (-1, ':')                # pursuit onset, or target-motion onset seen from it
    xs = {}                                                                   # median over sessions of the session median
    for a in np.unique(z['animal']):
        v = z[f'lat_median__{lat}'][z['animal'] == a, j]
        if np.isfinite(v).any():
            xs[a] = sign * np.nanmedian(v)
    near = len(xs) == 2 and abs(np.subtract(*xs.values())) < 30               # two lines closer than 30 ms: labels side by side
    for a, x in xs.items():
        ax.axvline(x, color=ST.COL['T2'], lw=0.8, ls=ls)
        ax.text(x, 1.0, a, transform=ax.get_xaxis_transform(), ha=('right' if x == min(xs.values()) else 'left') if near else 'center',
                va='bottom', fontsize=5.5, color=ST.COL['T2'])
    lo, hi = TESTS[test]['window'][1:]
    if align == TESTS[test]['window'][0]:
        ax.axvspan(lo, hi, color='0.85', lw=0, zorder=0)
    ax.axvline(0, color='k', lw=0.5); ax.axhline(0.5, color='k', lw=0.5, ls=':')
    ax.set_ylim(0.1, 0.95); ax.set_yticks([0.25, 0.5, 0.75]); ax.set_xlim(t[0], t[-1]); ax.xaxis.set_major_locator(MultipleLocator(100 if align == 'pur_targ' else 200))


def _windows(ax, W, test, lat):
    """Test-window accuracy per neuron set and step type: session dots, mean +- SEM."""
    marks = {'backward': ('o', True), 'forward': ('o', False), 'all': ('s', True)}
    for i, s in enumerate(TT_SETS):
        for k, (step, (mk, filled)) in enumerate(marks.items()):
            v = W[(W.test == test) & (W.lat == lat) & (W.set == s) & (W.step == step)].acc_hemifield.dropna().to_numpy()
            if not len(v):
                continue
            x = i + 0.27 * (k - 1); col = SET_STYLE[s]['color']
            ax.scatter(np.full(len(v), x), v, s=2.5, color=col, alpha=0.35, lw=0, zorder=1)
            ax.errorbar(x, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else None, fmt=mk, ms=3.6, color=col,
                        mfc=col if filled else 'white', mew=0.8, elinewidth=0.8, zorder=3)
    ax.axhline(0.5, color='k', lw=0.5, ls=':')
    ax.set_xticks(range(len(TT_SETS))); ax.set_xticklabels(['all', 'TI', 'TD', 'random', 'matched to TD'], rotation=30, ha='right', rotation_mode='anchor')
    ax.set_xlim(-0.6, len(TT_SETS) - 0.4); ax.set_ylim(0.0, 1.0); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel('accuracy against\nmovement hemifield')


def fig2_fef_targeted(save=True):
    ST.apply()
    cols = [('T1', 'pur_targ', 'any'), ('T1', 'pur_targ', 'above120'), ('T2', 'pur_move', 'any'), ('T3', 'pur_move', 'any'), ('T3', 'pur_targ', 'any')]
    rows = ('backward', 'forward', 'all')
    fig, axes = plt.subplots(4, 5, figsize=(11.0, 7.6), constrained_layout=True)
    z, W = npz('targeted_fef'), table('targeted_windows')
    for i, step in enumerate(rows):
        for c, (test, align, lat) in enumerate(cols):
            ax = axes[i, c]
            if i == 0:
                ax.set_title(f'{TEST_LABEL[test]}\n{LAT_TEXT[lat]}', pad=9)
            _empty(ax) if z is None else _course(ax, z, test, align, lat, STEPS.index(step))
            if i == len(rows) - 1:
                ax.set_xlabel(f'time from {_event(align)} (ms)')
            if c == 0:
                ax.set_ylabel(f'{STEP_TEXT[step]}\n{STEP_NOTE[step]}\n\naccuracy against\nmovement hemifield')
    for c, (test, lat) in enumerate((('T1', 'any'), ('T1', 'above120'), ('T2', 'any'), ('T3', 'any'))):
        ax = axes[3, c]
        ax.set_title(f'{TEST_NAME[test]}, test window\n{WINDOW_LABEL[test]}\n{LAT_TEXT[lat]}')
        _windows(ax, W, test, lat) if len(W) else _empty(ax)
    ax = axes[3, 4]; ax.axis('off')
    h = [Line2D([], [], label=ST.SET_LABEL[s], **SET_STYLE[s]) for s in TT_SETS]
    h += [Line2D([], [], ls='', label='n = sessions: all choice neurons | subsets'),
          Line2D([], [], color=ST.COL['T2'], lw=0.8, ls='--', label='median pursuit onset, per monkey (S, Y)'),
          Line2D([], [], color=ST.COL['T2'], lw=0.8, ls=':', label='median target-motion onset, per monkey'),
          Line2D([], [], color='0.85', lw=5, label='test window'), Line2D([], [], color='0.3', lw=1.4, label='cluster-corrected p < 0.05 (vs 0.5)'),
          Line2D([], [], color='0.3', marker='o', ls='', ms=3.6, label='backward-step trials'),
          Line2D([], [], color='0.3', marker='o', mfc='white', ls='', ms=3.6, label='forward-step trials'),
          Line2D([], [], color='0.3', marker='s', ls='', ms=3.6, label='all pursuit trials')]
    ax.legend(handles=h, loc='center', handlelength=2.6)
    fig.suptitle(f'{P.SPECIES_LABEL["fef"]}: readouts trained in fixed windows of saccade trials, applied to pursuit trials '
                 '(100-ms windows plotted at their centre; mean ± SEM across sessions)', fontsize=7)
    return _done(fig, 'fig2_fef_targeted', save)


# ── figure 3 ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def _paired(ax, M, col, ylabel):
    """Early cue window against the choice epoch, all choice neurons: one line per session, mean +- SEM."""
    W = M[M.set == 'full'].pivot(index='sid', columns='window', values=col).reindex(columns=MOUSE_WINDOWS).dropna()
    if not len(W):
        return _empty(ax)
    ax.plot([0, 1], W.to_numpy().T, color='0.7', lw=0.5, zorder=1)
    m, e, _ = _sem(W.to_numpy())
    ax.errorbar([0, 1], m, yerr=e if np.isfinite(e).all() else None, color='k', marker='o', ms=3, lw=1.1, zorder=3)
    ax.axhline(0.5, color='k', lw=0.5, ls=':')
    ax.set_ylim(0.35, 1.0)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['early cue\n0 to 1 s after cue', f'{_late()}\n2 to 1 s before turn']); ax.set_xlim(-0.4, 1.4)
    ax.set_ylabel(ylabel); ax.set_title(f'all choice neurons (n = {len(W)})')


def _by_set(ax, M, col, ylabel):
    """The same two windows for the TI and TD tails and a random set: mean +- SEM, session dots."""
    for i, s in enumerate(('TI', 'TD', 'random')):
        for k, w in enumerate(MOUSE_WINDOWS):
            v = M[(M.set == s) & (M.window == w)][col].dropna().to_numpy()
            if not len(v):
                continue
            x = i + 0.2 * (2 * k - 1)
            ax.scatter(np.full(len(v), x), v, s=2.5, color=ST.COL[s], alpha=0.35, lw=0, zorder=1)
            ax.errorbar(x, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else None, fmt='o', ms=3.6, color=ST.COL[s],
                        mfc='white' if k == 0 else ST.COL[s], mew=0.8, elinewidth=0.8, zorder=3)
    ax.axhline(0.5, color='k', lw=0.5, ls=':')
    ax.set_ylim(0.35, 1.0)
    ax.set_xticks(range(3)); ax.set_xticklabels(['TI', 'TD', 'random']); ax.set_xlim(-0.6, 2.6); ax.set_ylabel(ylabel)
    ax.set_title(f'open: early cue; filled: {_late()}')


def _transfer(ax, M, sets, dots, title):
    """Across-task against within-task accuracy in the two windows (open: early cue; filled: choice epoch), mean +- SEM across
    sessions (and the sessions as dots). On the diagonal all of the within-task signal transfers, on the horizontal
    line none of it does; unlike the difference within - across, the position between the two lines is not bounded by
    within-task accuracy."""
    for s in sets:
        for k, w in enumerate(MOUSE_WINDOWS):
            d = M[(M.set == s) & (M.window == w)][['within', 'across']].dropna().to_numpy()
            if not len(d):
                continue
            col = ST.COL[s]; fill = 'white' if k == 0 else col
            if dots:
                ax.scatter(*d.T, s=5, facecolor=fill, edgecolor=col, lw=0.4, alpha=0.6, zorder=2)
            e = d.std(0, ddof=1) / np.sqrt(len(d)) if len(d) > 1 else (None, None)
            ax.errorbar(*d.mean(0), xerr=e[0], yerr=e[1], fmt='o', ms=4.2, color=col, mfc=fill, mew=0.9, elinewidth=0.8, zorder=3)
    ax.plot([0.5, 1], [0.5, 1], color='k', lw=0.5, ls=':'); ax.axhline(0.5, color='k', lw=0.5, ls=':'); ax.axvline(0.5, color='k', lw=0.5, ls=':')
    ax.text(0.52, 0.985, 'diagonal: all of the within-\ntask signal transfers', ha='left', va='top', fontsize=5.5, color='0.4')
    ax.text(0.985, 0.43, 'horizontal line: none transfers', ha='right', va='top', fontsize=5.5, color='0.4')
    ax.set_xlim(0.4, 1.0); ax.set_ylim(0.35, 1.0); ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel('within-task accuracy'); ax.set_ylabel('across-task accuracy'); ax.set_title(title)


def fig3_mouse_matrices(save=True):
    ST.apply()
    pairs = TR.ALIGN_PAIRS['mouse']
    fig = plt.figure(figsize=(12.6, 1.95 * len(pairs) + 2.3), constrained_layout=True)
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.95 * len(pairs) + 0.35, 1.95])
    axes = top.subplots(len(pairs), 7, squeeze=False)
    n = _matrix_rows(top, axes, 'mouse')
    top.suptitle(f'{P.SPECIES_LABEL["mouse"]}, all choice neurons, choice (turn side) readout, n = {n} sessions; '
                 'accuracy = mean of the accuracies on the two sides; contours: cluster-corrected p < 0.05', fontsize=7)
    ax = bottom.subplots(1, 5)
    M = table('mouse_summary')
    if len(M):
        _paired(ax[0], M, 'within', 'within-task accuracy'); _paired(ax[1], M, 'across', 'across-task accuracy')
        _transfer(ax[2], M, ('full',), True, f'all choice neurons\nopen: early cue; filled: {_late()}')
        _by_set(ax[3], M, 'across', 'across-task accuracy')
        _transfer(ax[4], M, ('TI', 'TD', 'random'), False, f'TI, TD and random sets\nopen: early cue; filled: {_late()}')
    else:
        for a in ax:
            _empty(a)
    bottom.suptitle(f'One readout per window: early cue window (0 to 1 s after cue onset) against the {_late()} (2 to 1 s before {_event("turn")})', fontsize=7)
    return _done(fig, 'fig3_mouse_matrices', save)


# ── figure 4 ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def _transfer_curve(ax, z, tag, kind, a1, a2):
    """Transfer to the reference window of the other task (mouse: choice epoch; FEF: -50 to 50 ms around movement
    onset) as a function of train time: TI, TD and random sets."""
    unit, k, step = UNIT[tag]
    tr, te = kind_aligns(kind, a1, a2)
    t = {a1: z['t1'], a2: z['t2']}[tr] * k
    for i, s in enumerate(('TI', 'TD', 'random')):
        m, e, _ = _sem(z[f'curve__ztask__{s}__{kind}'])
        if not np.isfinite(m).any():
            continue
        ax.fill_between(t, m - e, m + e, color=ST.COL[s], alpha=0.15, lw=0)
        ax.plot(t, m, color=ST.COL[s], lw=1.1, label=ST.SET_LABEL[s])
        ax.plot(t, np.where(z[f'sig__curve__ztask__{s}__{kind}'], 0.13 + 0.022 * i, np.nan), color=ST.COL[s], lw=1.4, solid_capstyle='butt')
    ax.plot(t, np.where(z[f'sig__curve__ztask__TI-TD__{kind}'], 0.13 + 0.022 * 3, np.nan), color='#B5651D', lw=1.4, solid_capstyle='butt')
    if tag == 'mouse':
        ax.axvspan(*MOUSE_DEC, color='0.85', lw=0, zorder=0)
    else:
        ax.axvspan(-50, 50, color='0.85', lw=0, zorder=0)
    ax.axvline(0, color='k', lw=0.5); ax.axhline(0.5, color='k', lw=0.5, ls=':')
    ax.set_ylim(0.1, 1.0); ax.set_yticks([0.25, 0.5, 0.75, 1.0]); ax.set_xlim(t[0], t[-1]); ax.xaxis.set_major_locator(MultipleLocator(step))
    ax.set_xlabel(f'train: time from\n{_event(tr)} ({unit})')
    ax.set_ylabel(f'accuracy in the {_late()}\nof the other task' if tag == 'mouse' else 'accuracy at movement onset\nof the other task')


def fig4_ti_td(save=True):
    ST.apply()
    rows = [(tag, kind) for tag in P.SPECIES for kind in ('a12', 'a21')]
    fig, axes = plt.subplots(len(rows), 4, figsize=(8.0, 1.95 * len(rows)), constrained_layout=True)
    dnorm = TwoSlopeNorm(vmin=DIFF_LIM[0], vcenter=0.0, vmax=DIFF_LIM[1])
    im = imd = None
    for i, (tag, kind) in enumerate(rows):
        a1, a2 = FIG4_PAIR[tag]
        z = npz(f'maps_{tag}_{pair_key(a1, a2)}')
        head = f'{P.SPECIES_LABEL[tag]}, {_kind_title(tag, kind)}'
        n = _n_sessions(z, f'ztask__TI__{kind}')
        m = _map(axes[i, 0], z, f'ztask__TI__{kind}', tag, a1, a2, f'{head}\nTI (n = {n} sessions)')
        _map(axes[i, 1], z, f'ztask__TD__{kind}', tag, a1, a2, '\nTD')
        d = _map(axes[i, 2], z, f'ztask__TI-TD__{kind}', tag, a1, a2, '\nTI minus TD', norm=dnorm)
        im, imd = im if m is None else m, imd if d is None else d
        axes[i, 3].set_title(f'\ntest in the {_late()}' if tag == 'mouse' else '\ntest at movement onset (-50 to 50 ms)')
        if z is not None and f'curve__ztask__TI__{kind}' in z.files and n:
            _transfer_curve(axes[i, 3], z, tag, kind, a1, a2)
        else:
            _empty(axes[i, 3])
    if im is not None:                                                       # one colour bar per kind of map, for all four rows
        fig.colorbar(im, ax=axes[:, :2], shrink=0.3, aspect=20, pad=0.015, ticks=[0.2, 0.35, 0.5, 0.65, 0.8],
                     extend='both').set_label('TI and TD maps (all rows):\nacross-task accuracy (session mean)')
    if imd is not None:
        fig.colorbar(imd, ax=axes[:, 2], shrink=0.3, aspect=20, pad=0.03, ticks=[-0.4, -0.2, 0, 0.2, 0.4],
                     extend='both').set_label('TI minus TD maps (all rows):\naccuracy difference')
    h = [Line2D([], [], color=ST.COL[s], lw=1.1, label=ST.SET_LABEL[s]) for s in ('TI', 'TD', 'random')]
    h += [Line2D([], [], color='#B5651D', lw=1.4, label='TI differs from TD'),
          Line2D([], [], color='0.85', lw=5, label=f'the tested window on the train axis ({_late()}; movement onset ± 50 ms)')]
    fig.legend(handles=h, loc='outside lower center', ncol=len(h))
    fig.suptitle('Transfer by the TI and TD tails of the continuum (size-matched sets, per-task z-score); contours and bars: cluster-corrected p < 0.05', fontsize=7)
    return _done(fig, 'fig4_ti_td', save)


FIGURES = (fig1_fef_matrices, fig2_fef_targeted, fig3_mouse_matrices, fig4_ti_td)
MOUSE_FIGURES = (fig3_mouse_matrices, fig4_ti_td)                           # the turn-entry sensitivity run has no FEF part
