"""AM5 figures (figures/key/am5_*.png): does choice selectivity appear earlier in TD than in TI neurons inside one task?

    am5_examples   one TD and one TI neuron per species: activity on the preferred and on the other side over time
    am5_timing     per species: the average neuron's selectivity over time (TD, TI), the same curves scaled to their own
                   peak, the time to half-peak of every session (TD vs TI, equal numbers of neurons), and the
                   distribution of single-neuron latencies
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from analysis.adapted_methods.lib import paths as P
from analysis.adapted_methods.lib import am5 as A, cache as CA, stats as SS, style as ST

plt = ST.plt
C = ST.COL
UNIT = {'mouse': (1.0, 's'), 'fef': (1000.0, 'ms')}
EVENT = {'mouse': 'cue onset', 'fef': 'target onset'}
EX = {'mouse': ('IS-2-1L_2025-04-08', 1), 'fef': ('0139a', 1)}


def _r(name):
    return os.path.join(P.results('am5'), name)


def _band(ax, t, Y, col, lab):
    Y = np.asarray(Y, float); n = np.isfinite(Y).sum(0)
    with np.errstate(invalid='ignore'):
        m = np.nanmean(Y, 0); s = np.nanstd(Y, 0, ddof=1) / np.sqrt(np.maximum(n, 1))
    ax.plot(t, m, color=col, lw=1.1, label=lab); ax.fill_between(t, m - s, m + s, color=col, alpha=0.18, lw=0)


def _paired(ax, d, sc, un, ylabel, title):
    for _, r in d.iterrows():
        ax.plot([0, 1], [r.a * sc, r.b * sc], color='#BBBBBB', lw=0.5)
    for x, col, v in ((0, C['TD'], d.a), (1, C['TI'], d.b)):
        ax.plot(np.full(len(v), x), v * sc, 'o', ms=2.6, color=col, alpha=0.6)
        if len(v):
            ax.errorbar(x + 0.2 * (1 if x else -1), v.mean() * sc, yerr=v.std(ddof=1) / np.sqrt(len(v)) * sc if len(v) > 1 else 0, fmt='_', color=col, ms=9, mew=1.6)
    p = SS.wsr(d.a, d.b) if len(d) else np.nan
    ax.set_xticks([0, 1]); ax.set_xticklabels(['TD', 'TI']); ax.set_xlim(-0.6, 1.6); ax.set_ylabel(ylabel)
    ax.set_title(f'{title}\nn = {len(d)} sessions' + (f', p = {p:.2g}' if np.isfinite(p) else ''), fontsize=6.3)


def am5_timing(kind='event'):
    """Per species: (1) the average neuron's choice selectivity over time, TD and TI, with the early and late windows
    shaded; (2) when each set's selectivity starts (first time above its shuffled level), every session; (3) the size
    of the selectivity early and late; (4) the time each set takes to reach half of its own peak, every session."""
    ST.apply()
    z = np.load(_r('curves.npz'), allow_pickle=True)
    L = pd.read_csv(_r('latencies.csv')); E = pd.read_csv(_r('early_late.csv'))
    fig, axs = plt.subplots(2, 4, figsize=(7.6, 3.9))
    for i, tag in enumerate(P.SPECIES):
        sc, un = UNIT[tag]
        t = z[f'{tag}__{kind}__t']; Y = z[f'{tag}__{kind}__sel'].astype(float)            # (sessions, [TD, TI], B)
        ok = np.isfinite(Y).all((1, 2))
        ax = axs[i, 0]
        for w in (A.EARLY[tag], A.LATE[tag]):
            ax.axvspan(w[0] * sc, w[1] * sc, color='#EEEEEE', lw=0)
        _band(ax, t * sc, Y[ok, 0], C['TD'], 'TD neurons'); _band(ax, t * sc, Y[ok, 1], C['TI'], 'TI neurons')
        ax.axvline(0, color='k', lw=0.5); ax.axhline(0, color='k', lw=0.4, ls=':'); ax.set_xlabel(f'time from {EVENT[tag]} ({un})')
        ax.set_ylabel('choice selectivity\n(preferred − other side, SD units)')
        ax.set_title(f'{P.SPECIES_LABEL[tag]}: average neuron\n({int(ok.sum())} sessions; grey = early and late windows)', fontsize=6.3)
        ax.legend(loc='upper left', fontsize=5.5)
        d = L[(L.tag == tag) & (L.kind == kind) & (L.set == 'equal')]
        _paired(axs[i, 1], d[d.measure == 'onset'].dropna(subset=['a', 'b']), sc, un, f'start of selectivity ({un} after {EVENT[tag]})', 'when the signal starts')
        # early and late size of the signal
        ax = axs[i, 2]
        e = E[(E.tag == tag) & (E.set == 'full')]
        w = L[(L.tag == tag) & (L.kind == kind) & (L.measure == 'onset') & (L.set == 'full')].dropna(subset=['early_a'])
        for x, col, cols in ((0, C['TD'], ('early_a', 'late_a')), (1, C['TI'], ('early_b', 'late_b'))):
            for k, cname in enumerate(cols):
                v = w[cname]; ax.bar(x * 2.5 + k, v.mean(), 0.8, color=col, alpha=0.45 if k == 0 else 0.95, yerr=v.std(ddof=1) / np.sqrt(len(v)), error_kw=dict(lw=0.7))
        ax.set_xticks([0, 1, 2.5, 3.5]); ax.set_xticklabels(['early', 'late', 'early', 'late'], fontsize=5.8)
        ax.text(0.5, -0.2, 'TD', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=6.5); ax.text(3.0, -0.2, 'TI', color=C['TI'], transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=6.5)
        ax.set_ylabel('choice selectivity (SD units)')
        if len(e):
            r = e.iloc[0]
            ax.set_title(f'size of the signal, early and late\nlate ÷ early: TD {r.ratio_TD:.2g}, TI {r.ratio_TI:.2g}', fontsize=6.3)
        _paired(axs[i, 3], d[d.measure == 'sel'].dropna(subset=['a', 'b']), sc, un, f'time to half of own peak ({un})', 'when the signal is half-way to its peak')
    fig.tight_layout()
    return ST.save(fig, 'key', 'am5_timing' if kind == 'event' else f'am5_timing_{kind}')


def am5_examples():
    """One TD and one TI neuron per species (the neuron of each tail with the largest decode-half selectivity peak in the
    example session and task): mean activity on its preferred and on its other side, decode-half trials."""
    ST.apply()
    N = pd.read_csv(_r('neurons.csv.gz'))
    fig, axs = plt.subplots(2, 2, figsize=(4.6, 3.6))
    for i, tag in enumerate(P.SPECIES):
        sid, task = EX[tag]; sc, un = UNIT[tag]
        c = CA.load(tag, sid, memo=False)
        X, t, ix, _ = CA.aligned(c, A.ALIGN[tag]['event'][task - 1], win=A.WIN[tag][0], step=A.WIN[tag][1])
        m = (c['ctx'][ix] == task) & c['decode'][ix]; y = c['y'][ix][m]; Xd = X[m].astype(float)
        if tag == 'fef':
            Xd = Xd / (A.WIN[tag][0] / 1e3)                              # spikes per window -> Hz
        d = N[(N.tag == tag) & (N.sid == sid) & (N.task == task) & (N.kind == 'event') & N.qualifies]
        for j, (g, col) in enumerate((('TD', C['TD']), ('TI', C['TI']))):
            ax = axs[i, j]; dg = d[d.set == g]
            if not len(dg):
                ax.set_axis_off(); continue
            r = dg.sort_values('peak').iloc[-1]; k = int(r.pos)
            pref = int((c['n_d1'] if task == 1 else c['n_d2'])[k] > 0)
            for side, ls, lab in ((pref, '-', 'preferred side'), (1 - pref, '--', 'other side')):
                v = Xd[y == side][:, k]; mu = v.mean(0); se = v.std(0, ddof=1) / np.sqrt(len(v))
                ax.plot(t * sc, mu, color=col, ls=ls, lw=1.0, label=lab); ax.fill_between(t * sc, mu - se, mu + se, color=col, alpha=0.15, lw=0)
            ax.axvline(0, color='k', lw=0.5); ax.axvline(r.latency * sc, color=col, lw=0.6, ls=':')
            ax.set_title(f'{P.SPECIES_LABEL[tag]}: one {g} neuron\n(index {r.snCCGP:.2f}; latency {r.latency * sc:.0f} {un})' if tag == 'fef'
                         else f'{P.SPECIES_LABEL[tag]}: one {g} neuron\n(index {r.snCCGP:.2f}; latency {r.latency * sc:.2f} {un})', fontsize=6.3)
            ax.set_xlabel(f'time from {EVENT[tag]} ({un})'); ax.set_ylabel('firing rate (Hz)' if tag == 'fef' else 'dF/F (%)')
            if j == 0:
                ax.legend(loc='upper left', fontsize=5.5)
    fig.tight_layout()
    return ST.save(fig, 'key', 'am5_examples')


def make():
    out = {}
    for fn in (am5_timing, am5_examples):
        try:
            out[fn.__name__] = fn()
        except Exception as exc:                                         # noqa: BLE001
            out[fn.__name__] = f'FAILED: {type(exc).__name__}: {exc}'
    return out
