"""AM4 walk-through figures: what each step of the analysis measures, on one example session and then on all sessions.

    explain_timing    Part A. How an onset is measured (example session: accuracy over time, fitted rise, half-rise time),
                      then the session-mean curves behind the two comparisons (within task vs across tasks; TD vs TI sets).
    explain_leadlag   Part B. What the single-trial correlation at a lag is (example session: TD signal now against the TI
                      signal later / earlier), the lag profile and the two lag bands whose difference is the asymmetry
                      index, then the session-mean lag profiles with their controls.

Everything is read from results/am4/, except the single-trial signals of the example session, which are recomputed with
lib/am4.part_b (its lead_lag step is replaced by a function that keeps the signals). Saved to figures/key/.
"""
from __future__ import annotations

import collections
import os

import numpy as np
import pandas as pd
from scipy.special import ndtr

from analysis.adapted_methods.lib import paths as P
from analysis.adapted_methods.lib import am4 as A, cache as CA, style as ST

plt = ST.plt
C = ST.COL
EX_A = {'mouse': ('IS-2-1L_2025-04-08', 1), 'fef': ('0137a', 1)}          # example session and test task of Part A
EX_B = ('mouse', 'IS-2-1L_2025-04-09', 2, 'turn')                         # example unit of Part B (auditory task, turn-aligned)
SIGNAL = {'mouse': 'dff', 'fef': 'spikes'}
EVENT = {'mouse': 'cue onset', 'fef': 'target onset'}
TASKS = P.TASKS
WCOL, ACOL = '#444444', '#B8926A'


def _r(name):
    return os.path.join(P.results('am4'), name)


def _mean_sem(Y):
    Y = np.asarray(Y, float); n = np.isfinite(Y).sum(0)
    with np.errstate(invalid='ignore'):
        return np.nanmean(Y, 0), np.nanstd(Y, 0, ddof=1) / np.sqrt(np.maximum(n, 1))


def _band(ax, t, Y, col, lab, ls='-'):
    m, s = _mean_sem(Y)
    ax.plot(t, m, color=col, ls=ls, lw=1.1, label=lab); ax.fill_between(t, m - s, m + s, color=col, alpha=0.18, lw=0)


def _curve(z, tag, sig, curve, task):
    """(t, Y) of one stored curve on the time points the two tasks share (across-task curves exist only there)."""
    t = z[f'{tag}__{sig}__t__{task}']; cm = z[f'{tag}__{sig}__common__{task}'].astype(int)
    Y = z[f'{tag}__{sig}__{curve}__{task}']
    return t[cm], (Y if Y.shape[1] == len(cm) else Y[:, cm])


def explain_timing():
    ST.apply()
    z = np.load(_r('partA_curves.npz'), allow_pickle=True)
    O = pd.read_csv(_r('partA_onsets.csv'))
    O = O[O.score == 'balanced']
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.0))
    for i, tag in enumerate(('mouse', 'fef')):
        sig = SIGNAL[tag]; sids = list(z[f'{tag}__sids'].astype(str)); sc = 1.0 if tag == 'mouse' else 1000.0; un = 's' if tag == 'mouse' else 'ms'
        # (1) one session: the two curves, their fitted rise and the half-rise time
        ax = axs[i, 0]; sid, task = EX_A[tag]; k = sids.index(sid)
        for curve, col, lab, ls in (('within_all', WCOL, f'within task: trained and tested in {TASKS[tag][task - 1]}', '-'),
                                    ('across_all', ACOL, f'across tasks: trained in {TASKS[tag][2 - task]}, tested in {TASKS[tag][task - 1]}', '--')):
            t, Y = _curve(z, tag, sig, curve, task); y = Y[k]
            ax.plot(t * sc, y, color=col, ls=ls, lw=1.0, label=lab)
            r = O[(O.tag == tag) & (O.sid == sid) & (O.signal == sig) & (O.task == task) & (O.curve == curve)]
            if len(r) and bool(r.has_onset.iloc[0]) and np.isfinite(r.half.iloc[0]):
                r = r.iloc[0]; tt = np.linspace(t[np.isfinite(y)][0], r.t_peak, 100)
                ax.plot(tt * sc, r.base + r.fit_amp * ndtr((tt - r.fit_mu) / r.fit_sigma), color=col, lw=2.2, alpha=0.35)
                ax.plot([r.half * sc] * 2, [0.42, r.base + r.fit_amp / 2], color=col, lw=0.8, ls=':')
                ax.plot(r.half * sc, 0.42, marker='^', color=col, ms=5, clip_on=False)
        ax.set_title(f'{P.SPECIES_LABEL[tag]}: one session\n(▲ = onset, the half-rise time of the fitted curve)', fontsize=6.3)
        ax.legend(loc='upper left' if tag == 'mouse' else 'center right', fontsize=4.8, handlelength=1.6, frameon=True, facecolor='white', edgecolor='none', framealpha=0.9)
        # (2), (3) all sessions, mean over the two test tasks, on the time points both tasks share
        for j, (pair, title) in enumerate(((((('within_all', WCOL, 'within task', '-'), ('across_all', ACOL, 'across tasks', '--'))), 'all choice neurons'),
                                           ((('within_TD', C['TD'], 'TD set', '-'), ('within_TI', C['TI'], 'TI set', '-')), 'within-task accuracy, equal-sized sets'))):
            ax = axs[i, j + 1]
            for curve, col, lab, ls in pair:
                (tc, Y1), (_, Y2) = _curve(z, tag, sig, curve, 1), _curve(z, tag, sig, curve, 2)
                Y = 0.5 * (Y1 + Y2)
                _band(ax, tc * sc, Y, col, lab, ls)
                n = int(np.isfinite(Y).any(1).sum())
            ax.set_title(f'{P.SPECIES_LABEL[tag]}: {title}\n(mean of {n} sessions)', fontsize=6.3)
            ax.legend(loc='upper left', fontsize=5.5, handlelength=1.6, frameon=True, facecolor='white', edgecolor='none', framealpha=0.9)
        for ax in axs[i]:
            ax.axhline(0.5, color='k', lw=0.5, ls=':'); ax.axvline(0, color='k', lw=0.5)
            ax.set_ylim(0.4, 1.02); ax.set_xlabel(f'time from {EVENT[tag]} ({un})')
        axs[i, 0].set_ylabel('accuracy of the choice readout')
    fig.tight_layout()
    return ST.save(fig, 'key', 'am4_explain_timing')


def _example_signals(tag, sid, task, align):
    """TD and TI single-trial signals (trials, bins) of one unit, as lib/am4.part_b builds them (fixed axes)."""
    cap = {}
    orig = A.lead_lag

    def grab(U, lay, cond, side, tag_, rng, fold_seed, pre, out, rows):
        cap[pre] = dict(U=U.copy(), lay=dict(lay), side=side.copy(), t=out[pre + 't'].copy())
    A.lead_lag = grab
    try:
        A.part_b(CA.load(tag, sid, memo=False), {}, collections.defaultdict(list))
    finally:
        A.lead_lag = orig
    d = cap[f'B__fixed__{task}__{align}__']
    n = d['U'].shape[1]
    return d['U'][d['lay']['TD']] * np.sqrt(n), d['U'][d['lay']['TI']] * np.sqrt(n), d['t']       # unit variance over trials at every bin


def explain_leadlag(lag_show=0.6):
    ST.apply()
    tag, sid, task, align = EX_B
    td, ti, t = _example_signals(tag, sid, task, align)
    dt = A.DT[tag]; k = int(round(lag_show / dt)); B = td.shape[1]
    k0, k1 = A.AI_BINS[tag]; L = A.L_PROF
    lags = np.arange(-L, L + 1) * dt
    prof = A.lag_profile(td.T @ ti / td.shape[0])                          # correlation of TD at t with TI at t + lag
    ai = float(A.asym(prof, tag))
    fig, axs = plt.subplots(1, 4, figsize=(7.6, 2.2))
    # (1), (2): one dot = one trial at one time point
    for ax, (a, b, lab, col) in zip(axs[:2], ((td[:, :B - k], ti[:, k:], f'TI signal {lag_show:.1f} s LATER', '#333333'),
                                              (td[:, k:], ti[:, :B - k], f'TI signal {lag_show:.1f} s EARLIER', '#999999'))):
        x, y = a.ravel(), b.ravel(); r = float(np.corrcoef(x, y)[0, 1])
        ax.plot(x, y, '.', ms=1.2, color=col, alpha=0.25, rasterized=True)
        sl = np.polyfit(x, y, 1); xx = np.array([-3, 3]); ax.plot(xx, np.polyval(sl, xx), color='#C0392B', lw=1.0)
        ax.set_xlim(-3.5, 3.5); ax.set_ylim(-3.5, 3.5); ax.set_aspect('equal')
        ax.set_xlabel('TD signal now (z)'); ax.set_ylabel(f'{lab} (z)')
        ax.set_title(f'one dot = one trial at one time point\ncorrelation = {r:+.2f}', fontsize=6.3)
    # (3): the example session's lag profile and the two bands
    for ax in axs[2:]:
        ax.axvspan(k0 * dt, k1 * dt, color='#333333', alpha=0.12, lw=0); ax.axvspan(-k1 * dt, -k0 * dt, color='#999999', alpha=0.12, lw=0)
        ax.axvline(0, color='k', lw=0.5, ls=':'); ax.set_xlabel('lag (s)')
    ax = axs[2]
    ax.plot(lags, prof, color='k', lw=1.1)
    hi, lo = np.mean(prof[L + k0:L + k1 + 1]), np.mean(prof[L - k1:L - k0 + 1])
    ax.plot([k0 * dt, k1 * dt], [hi, hi], color='#333333', lw=1.6); ax.plot([-k1 * dt, -k0 * dt], [lo, lo], color='#999999', lw=1.6)
    ax.set_ylabel('correlation, TD signal vs TI signal')
    ax.set_title(f'same session, every lag\nasymmetry = {hi:.2f} − {lo:.2f} = {ai:+.2f}', fontsize=6.3)
    y0, y1 = ax.get_ylim()
    ax.text(-0.6, y0 + 0.04 * (y1 - y0), 'TI earlier', ha='center', fontsize=5.5, color='#777777'); ax.text(0.6, y0 + 0.04 * (y1 - y0), 'TD earlier', ha='center', fontsize=5.5)
    # (4): all sessions, with the two controls
    z = np.load(_r('partB_lag.npz'), allow_pickle=True)
    ax = axs[3]
    for cond, col, lab in (('split', C['TI'], 'two halves of TI'), ('match', '#8A8A8A', 'matched middle neurons vs TI'), ('main', 'k', 'TD vs TI')):
        Y = z[f'{tag}__fixed__session__{cond}']
        _band(ax, z[f'{tag}__lags'], Y, col, lab)
    n = int(np.isfinite(z[f'{tag}__fixed__session__main']).any(1).sum())
    ax.set_title(f'all {n} mouse sessions\n(mean ± SEM)', fontsize=6.3); ax.legend(loc='upper left', fontsize=4.8, handlelength=1.4)
    ax.set_ylabel('correlation with the TI signal')
    fig.tight_layout()
    return ST.save(fig, 'key', 'am4_explain_leadlag'), dict(sid=sid, task=task, align=align, n_trials=int(td.shape[0]), asymmetry=ai)


if __name__ == '__main__':
    print(explain_timing())
    print(explain_leadlag())
