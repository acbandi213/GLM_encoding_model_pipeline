"""Key-result figures: one to three plain panels per analysis, drawn only from results/am{1..4}/.

The analysis figures (lib/plots_am{k}.py) show everything the prompt lists and are dense. These are the few panels that
carry each result, with one idea per panel and plain axis labels. Saved to figures/key/ as PDF and PNG.

    am1_index       is the generalisation index one continuous distribution?          (snCCGP histogram, tails shaded)
    am1_structure   are response profiles organised beyond a matched population?       (nearest-neighbour angle vs nulls)
    am1_clusters    do response-profile clusters line up with the index?               (index by cluster)
    am2_transfer    when does a choice readout transfer between tasks?                 (accuracy over time, TI / TD / random)
    am2_maps        which time in one task shares a choice code with which time in the other?   (train time x test time)
    am2_fef_tests   FEF: what do saccade readouts read out in pursuit trials?          (three fixed-window readouts)
    am3_weights     how do readouts weight neurons along the index?                    (|weight| vs snCCGP)
    am3_share       how much of each readout sits in the TD, middle and TI parts?      (share of |weight| / share of neurons)
    am4_onsets      does choice information appear earlier in TD than in TI neurons?   (onset per session, paired)
    am4_lag         do single-trial TD fluctuations precede TI fluctuations?           (correlation vs lag, with controls)
    am4_asymmetry   the lead-lag asymmetry per session against its controls
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from analysis.adapted_methods.lib import paths as P
from analysis.adapted_methods.lib import stats as ST_, style as ST

plt = ST.plt
C = ST.COL
SP = P.SPECIES_LABEL
TAGS = ('mouse', 'fef')
TASK = {'mouse': ('visual', 'auditory'), 'fef': ('saccade', 'pursuit')}


def _r(am, name):
    return os.path.join(P.results(am), name)


def _csv(am, name):
    f = _r(am, name)
    try:
        return pd.read_csv(f)
    except Exception:                                                    # noqa: BLE001  (missing or empty table)
        return pd.DataFrame()


def _npz(am, name):
    f = _r(am, name)
    return np.load(f, allow_pickle=True) if os.path.exists(f) else None


def _ms(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return (np.nan, np.nan) if not len(v) else (v.mean(), v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)


def _band(ax, t, Y, color, label=None, ls='-', lw=1.1, alpha=0.18):
    """Mean +- SEM across sessions (rows of Y)."""
    Y = np.asarray(Y, float)
    n = np.isfinite(Y).sum(0)
    with np.errstate(invalid='ignore'):
        m = np.nanmean(Y, 0); s = np.nanstd(Y, 0, ddof=1) / np.sqrt(np.maximum(n, 1))
    ax.plot(t, m, color=color, ls=ls, lw=lw, label=label)
    if Y.shape[0] > 1:
        ax.fill_between(t, m - s, m + s, color=color, alpha=alpha, lw=0)
    return m


def _dots(ax, x, v, color, jitter=0.09, seed=0, ms=2.6, open_=False):
    """Session dots and their mean +- SEM at position x."""
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if not len(v):
        return
    rng = np.random.default_rng(seed)
    ax.plot(x + rng.uniform(-jitter, jitter, len(v)), v, 'o', ms=ms, mfc='none' if open_ else color, mec=color, mew=0.5, alpha=0.55, zorder=2)
    m, s = _ms(v)
    ax.errorbar(x, m, yerr=s, fmt='_', color=color, ms=9, mew=1.6, elinewidth=1.1, capsize=0, zorder=3)


def _finish(fig, name):
    fig.tight_layout()
    return ST.save(fig, 'key', name)


# ═══ AM1 ═════════════════════════════════════════════════════════════════════════════════════════════════════════════
def am1_index():
    ST.apply()
    I = _csv('am1', 'index.csv')
    fig, axs = plt.subplots(1, 2, figsize=(4.8, 1.9))
    for ax, tag in zip(axs, TAGS):
        N = _csv('am1', f'neurons_{tag}.csv')
        if not len(N):
            ax.set_axis_off(); continue
        bins = np.linspace(0.15, 0.95, 41)
        for cls, col in (('TD', C['TD']), ('Int', C['Int']), ('TI', C['TI'])):
            ax.hist(N.snCCGP[N.cls == cls], bins=bins, color=col, alpha=0.9, lw=0)
        ax.axvline(0.5, color='k', lw=0.5, ls=':')
        r = I[(I.species == tag) & (I.scope == 'species')]
        txt = f'n = {len(N):,} neurons'
        if len(r):
            txt += f'\ndip test p = {r.p_dip.iloc[0]:.2f}\nsplit-half r = {r.r_split.iloc[0]:.2f}'
        ax.text(0.98, 0.97, txt, transform=ax.transAxes, ha='right', va='top', fontsize=6)
        ax.set_title(SP[tag]); ax.set_xlabel('cross-task generalisation index (snCCGP)')
        ax.set_ylabel('choice neurons')
    axs[0].text(0.02, 0.97, 'TD', color=C['TD'], transform=axs[0].transAxes, va='top', fontsize=6.5)
    axs[0].text(0.02, 0.87, 'middle', color='#8A8A8A', transform=axs[0].transAxes, va='top', fontsize=6.5)
    axs[0].text(0.02, 0.77, 'TI', color=C['TI'], transform=axs[0].transAxes, va='top', fontsize=6.5)
    return _finish(fig, 'am1_index')


def am1_structure():
    """Nearest-neighbour angle of the 16-feature response profiles, data minus null (deg), under three nulls."""
    ST.apply()
    E = _csv('am1', 'epairs.csv')
    rows = (('k3', "Gaussian null\n(as in Osako et al.)"), ('copula', 'null with the data\'s\nfeature distributions'),
            ('copula_other', 'same null, neighbours\nfrom other sessions only'))
    fig, axs = plt.subplots(1, 2, figsize=(4.9, 1.9), sharey=True)
    for ax, tag in zip(axs, TAGS):
        e = E[(E.species == tag) & (E.scope == 'species') & (E.feature_set == 'primary')] if len(E) else E
        for i, (v, lab) in enumerate(rows):
            r = e[e.variant == v] if len(e) else e
            if not len(r):
                continue
            r = r.iloc[0]
            ax.plot([r.null_lo - r.angle_null, r.null_hi - r.angle_null], [i, i], color='#BBBBBB', lw=5, solid_capstyle='butt', zorder=1)
            ax.plot(r.effect, i, 'o', color='k', ms=4, zorder=3)
            if np.isfinite(r.get('calib_effect', np.nan)) and v == 'k3':
                ax.plot(r.calib_effect, i, 'D', mfc='white', mec='#B8926A', ms=3.5, mew=0.9, zorder=2)
        ax.axvline(0, color='k', lw=0.5, ls=':')
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([lab for _, lab in rows]); ax.invert_yaxis(); ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_title(SP[tag]); ax.set_xlabel('nearest-neighbour angle,\ndata − null (deg)')
    axs[0].plot([], [], 'o', color='k', ms=4, label='data'); axs[0].plot([], [], color='#BBBBBB', lw=5, label='null, 95% range')
    axs[0].plot([], [], 'D', mfc='white', mec='#B8926A', ms=3.5, mew=0.9, label='a population with no clusters')
    fig.legend(loc='lower center', ncol=3, bbox_to_anchor=(0.55, -0.12), fontsize=6)
    return _finish(fig, 'am1_structure')


def am1_clusters():
    ST.apply()
    CS = _csv('am1', 'cluster_summary.csv')
    fig, axs = plt.subplots(1, 2, figsize=(4.9, 1.9), sharey=True)
    for ax, tag in zip(axs, TAGS):
        N = _csv('am1', f'neurons_{tag}.csv')
        col = next((c for c in ('cluster_reg0.35', 'cluster_reg0.001') if c in N and N[c].nunique() > 1), None) if len(N) else None
        if col is None:
            ax.text(0.5, 0.5, 'no clusters selected', transform=ax.transAxes, ha='center'); ax.set_title(SP[tag]); continue
        g = N[N[col] >= 0].groupby(col).snCCGP
        order = g.median().sort_values().index
        data = [N.snCCGP[N[col] == k].to_numpy() for k in order]
        parts = ax.violinplot(data, showextrema=False, widths=0.85)
        for b in parts['bodies']:
            b.set_facecolor('#BBBBBB'); b.set_alpha(0.9); b.set_edgecolor('none')
        ax.plot(np.arange(1, len(order) + 1), [np.median(d) for d in data], '_', color='k', ms=7, mew=1.2)
        td, ti = N.snCCGP[N.cls == 'TD'].max(), N.snCCGP[N.cls == 'TI'].min()
        ax.axhspan(ti, 1.0, color=C['TI'], alpha=0.12, lw=0); ax.axhspan(0.0, td, color=C['TD'], alpha=0.10, lw=0)
        ax.set_ylim(0.2, 0.9); ax.set_xticks(np.arange(1, len(order) + 1)); ax.set_xticklabels([str(len(d)) for d in data], fontsize=5, rotation=90 if len(order) > 8 else 0)
        ax.set_xlabel('response-profile cluster (number of neurons)')
        reg = float(col.replace('cluster_reg', ''))
        r = CS[(CS.species == tag) & np.isclose(CS.reg, reg)] if len(CS) else CS
        if len(r) and 'share_reliable' in r:
            ax.set_title(f'{SP[tag]}: clusters hold {100 * r.share_reliable.iloc[0]:.0f}% of the\nreliable variance of the index', fontsize=6.5)
        else:
            ax.set_title(SP[tag])
    axs[0].set_ylabel('generalisation index (snCCGP)')
    axs[0].text(0.02, 0.96, 'TI tail', color=C['TI'], transform=axs[0].transAxes, va='top', fontsize=6)
    axs[0].text(0.02, 0.04, 'TD tail', color=C['TD'], transform=axs[0].transAxes, va='bottom', fontsize=6)
    return _finish(fig, 'am1_clusters')


# ═══ AM2 ═════════════════════════════════════════════════════════════════════════════════════════════════════════════
KEY_PAIR = {'mouse': 'turn-turn', 'fef': 'sac_move-pur_move'}
XLAB = {'mouse': 'time from turn onset (s)', 'fef': 'time from movement onset (s)'}
EPOCH = {'mouse': (-2.0, -1.0), 'fef': (-0.05, 0.05)}


def _across(M, s, norm='ztask'):
    """Session curves of across-task accuracy at matched times, mean of the two directions."""
    a, b = M.get(f'curve__{norm}__{s}__a12'), M.get(f'curve__{norm}__{s}__a21')
    return None if a is None or b is None else 0.5 * (np.asarray(a, float) + np.asarray(b, float))


def am2_transfer():
    ST.apply()
    fig, axs = plt.subplots(1, 2, figsize=(5.0, 2.0), sharey=True)
    for ax, tag in zip(axs, TAGS):
        z = _npz('am2', f'maps_{tag}_{KEY_PAIR[tag]}.npz')
        if z is None:
            ax.set_axis_off(); continue
        M = {k: z[k] for k in z.files}; t = M['t_diag']
        ax.axvspan(*EPOCH[tag], color='#EEEEEE', lw=0)
        ax.axhline(0.5, color='k', lw=0.5, ls=':'); ax.axvline(0, color='k', lw=0.5)
        w = M.get('curve__ztask__full__w1')
        if w is not None:
            _band(ax, t, 0.5 * (np.asarray(w, float) + np.asarray(M['curve__ztask__full__w2'], float)), '#999999', 'within task, all choice neurons', ls=':', alpha=0.0)
        for s, col, lab in (('random', C['random'], 'across tasks, random'), ('TD', C['TD'], 'across tasks, TD'), ('TI', C['TI'], 'across tasks, TI')):
            Y = _across(M, s)
            if Y is not None:
                _band(ax, t, Y, col, lab)
        n = _across(M, 'TI'); n = 0 if n is None else int(np.isfinite(n).any(1).sum())
        ax.set_title(f'{SP[tag]} (n = {n} sessions)'); ax.set_xlabel(XLAB[tag]); ax.set_ylim(0.2, 1.0)
    axs[0].set_ylabel('choice accuracy\n(same time in both tasks)')
    axs[0].legend(loc='upper left', fontsize=5.5, handlelength=1.6)
    return _finish(fig, 'am2_transfer')


def am2_maps(n_flips=P.N_FLIPS):
    """Across-task accuracy for every (train time, test time), all choice neurons, mean of the two directions;
    contour = cluster-corrected p < 0.05 against 0.5 (sign-flip across sessions)."""
    ST.apply()
    fig, axs = plt.subplots(1, 2, figsize=(5.4, 2.3), constrained_layout=True)
    im = None
    for ax, tag in zip(axs, TAGS):
        z = _npz('am2', f'maps_{tag}_{KEY_PAIR[tag]}.npz')
        if z is None or 'sess__ztask__full__a12' not in z.files:
            ax.set_axis_off(); continue
        A = 0.5 * (z['sess__ztask__full__a12'].astype(float) + z['sess__ztask__full__a21'].astype(float))      # (sessions, train, test)
        t1, t2 = z['t1'], z['t2']
        with np.errstate(invalid='ignore'):
            m = np.nanmean(A, 0)
        im = ax.pcolormesh(t2, t1, m, cmap=ST.CMAP, norm=ST.acc_norm(), shading='nearest', rasterized=True)
        if A.shape[0] >= 5:                                              # bins outside a significant cluster are faded
            r = ST_.cluster_signflip(A - 0.5, n_flips=n_flips, seed=11)
            ax.pcolormesh(t2, t1, np.where(r['sig'], np.nan, 1.0), cmap='gray', vmin=0, vmax=1, alpha=0.65, shading='nearest', rasterized=True)
        ax.axvline(0, color='k', lw=0.4, ls=':'); ax.axhline(0, color='k', lw=0.4, ls=':')
        lo, hi = EPOCH[tag]
        ax.plot([lo, hi, hi, lo, lo], [lo, lo, hi, hi, lo], color='k', lw=0.7, ls='--')
        ax.set_aspect('equal'); ax.set_title(f'{SP[tag]} (n = {A.shape[0]} sessions)')
        ax.set_xlabel('test time in the other task (s)'); ax.set_ylabel('train time in one task (s)')
    if im is not None:
        cb = fig.colorbar(im, ax=axs, fraction=0.035, pad=0.02, extend='both'); cb.set_label('across-task accuracy', fontsize=6)
    f = ST.save(fig, 'key', 'am2_maps')
    return f


def am2_fef_tests():
    """Three fixed-window readouts trained on saccade trials and applied to pursuit trials (accuracy for the side of
    the movement). Left: the primary target-position test. Middle: the readout from saccade onset at pursuit onset, split
    by where the pursuit target appeared (sessions that have both step types: Monkey S). Right: the delay-period readout."""
    ST.apply()
    W = _csv('am2', 'targeted_windows.csv')
    sets = (('full', 'all', C['full']), ('TI', 'TI', C['TI']), ('TD', 'TD', C['TD']), ('random', 'random', C['random']), ('matchTD', 'matched\nto TD', C['matchTD']))
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.3), sharey=True)
    # left and right: one value per session and neuron set
    for ax, test, lat, step, title in ((axs[0], 'T1', 'above120', 'backward', 'trained on the saccade VISUAL response\ntested before the eye moves (50–120 ms\nafter target motion; target opposite to movement)'),
                                       (axs[2], 'T2', 'any', 'all', 'trained on the saccade DELAY period\ntested at pursuit onset\n(all pursuit trials)')):
        d = W[(W.test == test) & (W.step == step) & (W.lat == lat)] if len(W) else W
        for i, (st, lab, col) in enumerate(sets):
            _dots(ax, i, d[d.set == st].acc_hemifield if len(d) else [], col, seed=i)
        ax.set_xticks(range(len(sets))); ax.set_xticklabels([lab for _, lab, _ in sets], fontsize=5.5)
        ax.set_title(title, fontsize=6.0)
    # middle: saccade-onset readout at pursuit onset, by step type, paired within session
    ax = axs[1]
    d = W[(W.test == 'T3') & (W.lat == 'any') & W.step.isin(['backward', 'forward'])] if len(W) else W
    ticks, labs = [], []
    for i, (st, lab, col) in enumerate(sets[:3]):
        p = d[d.set == st].pivot_table(index='sid', columns='step', values='acc_hemifield').dropna() if len(d) else pd.DataFrame()
        x0, x1 = 3 * i, 3 * i + 1
        for _, r in p.iterrows():
            ax.plot([x0, x1], [r.backward, r.forward], color='#CCCCCC', lw=0.4, zorder=1)
        if len(p):
            _dots(ax, x0, p.backward, col, jitter=0, seed=i); _dots(ax, x1, p.forward, col, jitter=0, seed=i, open_=True)
        ticks += [x0, x1]; labs += ['away', 'toward']
        ax.text(x0 + 0.5, 1.02, lab, color=col, ha='center', va='bottom', fontsize=6.5, transform=ax.get_xaxis_transform())
    ax.set_xticks(ticks); ax.set_xticklabels(labs, fontsize=5.5); ax.set_xlim(-0.8, 7.8)
    ax.set_xlabel('target steps away from / toward the movement side', fontsize=6)
    ax.set_title('trained at SACCADE onset, tested at pursuit onset\n(sessions with both step types)\n', fontsize=6.0)
    for ax in axs:
        ax.axhline(0.5, color='k', lw=0.5, ls=':'); ax.set_ylim(0.0, 1.0)
    axs[0].set_ylabel('accuracy on pursuit trials\n(side of the movement)')
    return _finish(fig, 'am2_fef_tests')


# ═══ AM3 ═════════════════════════════════════════════════════════════════════════════════════════════════════════════
def _am3_window(tag):
    import json
    f = _r('am3', 'meta.json')
    if os.path.exists(f):
        w = json.load(open(f)).get('primary_window')
        if isinstance(w, dict) and tag in w:
            return w[tag]
    return {'mouse': 'dec', 'fef': 'move'}[tag]


READOUT_LABEL = {'pooled': 'one choice readout for both tasks', 'xor': 'task × choice interaction readout'}


def am3_weights():
    ST.apply()
    Cv = _csv('am3', 'curves.csv')
    fig, axs = plt.subplots(2, 2, figsize=(4.8, 3.4), sharex='row', sharey=True)
    for i, tag in enumerate(TAGS):
        N = _csv('am1', f'neurons_{tag}.csv')
        for j, r in enumerate(('pooled', 'xor')):
            ax = axs[i, j]
            d = Cv[(Cv.tag == tag) & (Cv.window == _am3_window(tag)) & (Cv.readout == r) & (Cv.measure == 'abs')] if len(Cv) else Cv
            if len(N):
                ax.axvspan(N.snCCGP[N.cls == 'TI'].min(), 1.0, color=C['TI'], alpha=0.10, lw=0)
                ax.axvspan(0.0, N.snCCGP[N.cls == 'TD'].max(), color=C['TD'], alpha=0.08, lw=0)
            for kind, col, lab, ls in (('logit', 'k', 'readout weight', '-'), ('pat', '#B8926A', 'activation pattern', '--')):
                k = d[d.kind == kind].sort_values('qbin') if len(d) else d
                if len(k):
                    ax.plot(k.x, k['mean'], color=col, ls=ls, lw=1.0, label=lab)
                    ax.fill_between(k.x, k['mean'] - k['sem'], k['mean'] + k['sem'], color=col, alpha=0.15, lw=0)
            ax.axhline(1.0, color='k', lw=0.5, ls=':')
            if len(d):
                ax.set_xlim(d.x.min() - 0.02, d.x.max() + 0.02)
            ax.set_title(f'{SP[tag]}: {READOUT_LABEL[r]}', fontsize=6.3)
            if i == 1:
                ax.set_xlabel('generalisation index (snCCGP)')
            if j == 0:
                ax.set_ylabel('|weight|, relative to\nthe session mean')
    axs[0, 0].legend(loc='upper left', fontsize=5.5)
    return _finish(fig, 'am3_weights')


def am3_share():
    ST.apply()
    S = _csv('am3', 'sessions.csv')
    fig, axs = plt.subplots(1, 2, figsize=(4.9, 2.0), sharey=True)
    groups = (('TD', 'TD', C['TD']), ('Int', 'middle', '#8A8A8A'), ('TI', 'TI', C['TI']))
    for ax, tag in zip(axs, TAGS):
        s = S[(S.tag == tag) & (S.window == _am3_window(tag)) & (S.kind == 'logit')] if len(S) else S
        ticks, labs = [], []
        for j, r in enumerate(('pooled', 'xor')):
            d = s[s.readout == r] if len(s) else s
            for i, (g, lab, col) in enumerate(groups):
                x = j * 4 + i
                _dots(ax, x, d[f'ratio_{g}'] if len(d) else [], col, seed=x)
                ticks.append(x); labs.append(lab)
        ax.axhline(1.0, color='k', lw=0.5, ls=':')
        ax.set_xticks(ticks); ax.set_xticklabels(labs, fontsize=5.8)
        ax.text(1, -0.24, 'one choice readout\nfor both tasks', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=6)
        ax.text(5, -0.24, 'task × choice\ninteraction readout', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=6)
        ax.set_title(SP[tag])
    axs[0].set_ylabel('share of |weight| ÷ share of neurons')
    fig.subplots_adjust(bottom=0.3)
    return ST.save(fig, 'key', 'am3_share')


# ═══ AM4 ═════════════════════════════════════════════════════════════════════════════════════════════════════════════
UNIT = {'mouse': (1.0, 's'), 'fef': (1000.0, 'ms')}
SIGNAL = {'mouse': 'dff', 'fef': 'spikes'}


def am4_onsets(method='half'):
    ST.apply()
    Pa = _csv('am4', 'partA_pairs.csv')
    comps = (('TDTI', 'TD', 'TI', C['TD'], C['TI'], 'within-task onset'), ('WA', 'within\ntask', 'across\ntasks', '#777777', '#B8926A', 'all choice neurons'))
    fig, axs = plt.subplots(1, 4, figsize=(6.4, 1.9))
    for k, tag in enumerate(TAGS):
        sc, un = UNIT[tag]
        for j, (cmp_, la, lb, ca, cb, title) in enumerate(comps):
            ax = axs[2 * k + j]
            d = Pa[(Pa.tag == tag) & (Pa.signal == SIGNAL[tag]) & (Pa.method == method) & (Pa.comparison == cmp_)] if len(Pa) else Pa
            d = d.groupby('sid')[['a', 'b']].mean().dropna() if len(d) else d
            for _, r in d.iterrows():
                ax.plot([0, 1], [r.a * sc, r.b * sc], color='#BBBBBB', lw=0.5, zorder=1)
            if len(d):
                _dots(ax, 0, d.a * sc, ca, jitter=0, seed=0); _dots(ax, 1, d.b * sc, cb, jitter=0, seed=1)
                p = ST_.wsr(d.a, d.b)
                ax.text(0.5, 1.0, f'n = {len(d)}' + (f', p = {p:.2g}' if np.isfinite(p) else ''), transform=ax.transAxes, ha='center', va='bottom', fontsize=5.5)
            ax.set_xticks([0, 1]); ax.set_xticklabels([la, lb], fontsize=6); ax.set_xlim(-0.5, 1.5)
            ax.set_title(f'{SP[tag]}\n{title}', fontsize=6.2, pad=9)
            ax.set_ylabel(f'onset after cue / target ({un})' if j == 0 else '')
    return _finish(fig, 'am4_onsets')


LAG_CONDS = (('split', C['TI'], 'two halves of TI (same ensemble)', '-'), ('match', '#8A8A8A', 'matched middle neurons → TI', '-'),
             ('main', 'k', 'TD → TI', '-'))


def am4_lag(variant='fixed'):
    ST.apply()
    z = _npz('am4', 'partB_lag.npz')
    fig, axs = plt.subplots(1, 2, figsize=(5.0, 2.0))
    for ax, tag in zip(axs, TAGS):
        if z is None or f'{tag}__lags' not in z.files or f'{tag}__{variant}__session__main' not in z.files:
            ax.set_axis_off(); continue
        sc, un = UNIT[tag]
        lags = z[f'{tag}__lags'] * sc
        n = 0
        for cond, col, lab, ls in LAG_CONDS:
            Y = z.get(f'{tag}__{variant}__session__{cond}')
            if Y is not None:
                _band(ax, lags, Y, col, lab, ls=ls); n = max(n, int(np.isfinite(Y).any(1).sum()))
        ax.axvline(0, color='k', lw=0.5, ls=':'); ax.axhline(0, color='k', lw=0.5, ls=':')
        ax.set_title(f'{SP[tag]} (n = {n} sessions)')
        ax.set_xlabel(f'lag ({un}); positive = first signal earlier'); ax.set_ylabel('single-trial correlation')
    axs[0].legend(loc='upper left', fontsize=5.3, handlelength=1.5)
    return _finish(fig, 'am4_lag')


def am4_asymmetry(variant='fixed', quantity='AI'):
    ST.apply()
    S = _csv('am4', 'partB_session.csv')
    conds = (('main', 'TD\n→ TI', 'k'), ('wrong_orth', 'TD, other\ntask\'s axis\n→ TI', '#B8926A'), ('match', 'matched\nmiddle\n→ TI', '#8A8A8A'),
             ('split', 'TI → TI\n(two\nhalves)', C['TI']), ('shuffle', 'trial\nshuffle', '#CCCCCC'))
    fig, axs = plt.subplots(1, 2, figsize=(5.4, 2.2))
    for ax, tag in zip(axs, TAGS):
        s = S[(S.tag == tag) & (S.variant == variant) & (S.units == 'primary') & (S.quantity == quantity)] if len(S) else S
        for i, (cnd, lab, col) in enumerate(conds):
            _dots(ax, i, s[s.cond == cnd].value if len(s) else [], col, seed=i)
        ax.axhline(0, color='k', lw=0.5, ls=':')
        ax.set_xticks(range(len(conds))); ax.set_xticklabels([lab for _, lab, _ in conds], fontsize=5.3)
        n = int(s[s.cond == 'main'].value.notna().sum()) if len(s) else 0
        ax.set_title(f'{SP[tag]} (n = {n} sessions)')
        ax.set_ylabel('lead–lag asymmetry\n(positive = first signal leads)')
    return _finish(fig, 'am4_asymmetry')


ALL = (am1_index, am1_structure, am1_clusters, am2_transfer, am2_maps, am2_fef_tests, am3_weights, am3_share, am4_onsets, am4_lag, am4_asymmetry)


def make(which=ALL):
    out = {}
    for fn in which:
        try:
            out[fn.__name__] = fn()
        except Exception as exc:                                         # noqa: BLE001
            out[fn.__name__] = f'FAILED: {type(exc).__name__}: {exc}'
    return out


if __name__ == '__main__':
    for k, v in make().items():
        print(k, v)


# ═══ TD against TI within-task decoding, through time (Akhil, 2026-10-11) ════════════════════════════════════════════
TDTI_EXAMPLE = {'mouse': 'IS-2-1L_2025-03-13', 'fef': '0158a'}


def td_vs_ti_decoding():
    """Four panels: within-task choice accuracy of the TD set (y) against that of the TI set (x) at every time step,
    coloured by time. Equal numbers of TD and TI neurons in every session (n = the smaller of the two sets, 20 draws,
    5-fold cross-validation inside each task, decode-half trials; the two tasks averaged). One session and the mean over
    sessions, per species. Points above the diagonal: the TD set reads out the choice better at that time."""
    from matplotlib.collections import LineCollection
    ST.apply()
    z = _npz('am4', 'partA_curves.npz'); S4 = _csv('am4', 'sessions.csv')
    sig = {'mouse': 'dff', 'fef': 'spikes'}; unit = {'mouse': (1.0, 's'), 'fef': (1000.0, 'ms')}; event = {'mouse': 'cue onset', 'fef': 'target onset'}
    fig, axs = plt.subplots(2, 2, figsize=(5.0, 4.6))
    for i, tag in enumerate(TAGS):
        sids = list(z[f'{tag}__sids'].astype(str)); sc, un = unit[tag]
        cur = {}
        for g in ('TI', 'TD'):
            parts = []
            for task in (1, 2):
                t = z[f'{tag}__{sig[tag]}__t__{task}']; cm = z[f'{tag}__{sig[tag]}__common__{task}'].astype(int)
                parts.append(z[f'{tag}__{sig[tag]}__within_{g}__{task}'][:, cm]); tc = t[cm]
            with np.errstate(invalid='ignore'):
                cur[g] = np.nanmean(np.stack(parts), 0)                      # (sessions, time): mean of the two tasks
        ok = np.isfinite(cur['TI']).all(1) & np.isfinite(cur['TD']).all(1)
        k = sids.index(TDTI_EXAMPLE[tag])
        r = S4[(S4.tag == tag) & (S4.sid == TDTI_EXAMPLE[tag])]
        n_eq = int(min(r.n_TI.iloc[0], r.n_TD.iloc[0])) if len(r) else 0
        for j, (x, y, title) in enumerate(((cur['TI'][k], cur['TD'][k], f'{SP[tag]}: one session\n({n_eq} TD and {n_eq} TI neurons)'),
                                           (cur['TI'][ok].mean(0), cur['TD'][ok].mean(0), f'{SP[tag]}: mean of {int(ok.sum())} sessions\n(equal numbers of TD and TI neurons)'))):
            ax = axs[i, j]
            ax.plot([0.4, 1.0], [0.4, 1.0], color='k', lw=0.5, ls='--')
            pts = np.column_stack([x, y]); seg = np.stack([pts[:-1], pts[1:]], 1)
            lc = LineCollection(seg, cmap='plasma', norm=plt.Normalize(tc[0] * sc, tc[-1] * sc), lw=1.0); lc.set_array(0.5 * (tc[:-1] + tc[1:]) * sc); ax.add_collection(lc)
            sca = ax.scatter(x, y, c=tc * sc, cmap='plasma', vmin=tc[0] * sc, vmax=tc[-1] * sc, s=9, lw=0, zorder=3)
            i0 = int(np.argmin(np.abs(tc)))
            ax.plot(x[i0], y[i0], 'o', mfc='none', mec='k', ms=6, mew=0.8, zorder=4)
            ax.set_xlim(0.4, 1.0); ax.set_ylim(0.4, 1.0); ax.set_aspect('equal'); ax.set_title(title, fontsize=6.5)
            ax.set_xlabel('choice accuracy from TI neurons'); ax.set_ylabel('choice accuracy from TD neurons')
            ax.text(0.43, 0.96, 'TD better', fontsize=5.5, va='top', color='#555555'); ax.text(0.97, 0.43, 'TI better', fontsize=5.5, ha='right', color='#555555')
            cb = fig.colorbar(sca, ax=ax, fraction=0.046, pad=0.03); cb.set_label(f'time from {event[tag]} ({un})', fontsize=6); cb.ax.tick_params(labelsize=5.5)
    fig.tight_layout()
    return ST.save(fig, 'key', 'td_vs_ti_decoding')


def td_vs_ti_time_map(lim=0.3):
    """Four heat maps (Akhil, 2026-10-11). x = time of the TI readout, y = time of the TD readout, both from turn onset
    (mouse) or movement onset (macaque). Colour = within-task choice accuracy of the TD set at the y time minus that of
    the TI set at the x time. On the diagonal the two sets are compared at the same time. Equal numbers of TD and TI
    neurons per session (n = the smaller set, 20 draws; 5-fold cross-validation inside each task; decode-half trials;
    the two tasks averaged). One session and the mean over sessions, per species."""
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    ST.apply()
    cmap = LinearSegmentedColormap.from_list('ti_td', [C['TI'], '#FFFFFF', C['TD']])
    pair = {'mouse': 'turn-turn', 'fef': 'sac_move-pur_move'}; unit = {'mouse': (1.0, 's'), 'fef': (1000.0, 'ms')}
    event = {'mouse': 'turn onset', 'fef': 'movement onset'}
    S4 = _csv('am4', 'sessions.csv')
    fig, axs = plt.subplots(2, 2, figsize=(5.2, 4.7))
    for i, tag in enumerate(TAGS):
        z = _npz('am2', f'maps_{tag}_{pair[tag]}.npz'); sids = list(z['sid'].astype(str)); t = z['t1']; sc, un = unit[tag]
        acc = {g: 0.5 * (np.diagonal(z[f'sess__ztask__{g}__w1'].astype(float), axis1=1, axis2=2) + np.diagonal(z[f'sess__ztask__{g}__w2'].astype(float), axis1=1, axis2=2))
               for g in ('TI', 'TD')}                                        # (sessions, time): accuracy at each time, mean of the two tasks
        ok = np.isfinite(acc['TI']).all(1) & np.isfinite(acc['TD']).all(1)
        k = sids.index(TDTI_EXAMPLE[tag]); r = S4[(S4.tag == tag) & (S4.sid == TDTI_EXAMPLE[tag])]
        n_eq = int(min(r.n_TI.iloc[0], r.n_TD.iloc[0])) if len(r) else 0
        for j, (ti, td, title) in enumerate(((acc['TI'][k], acc['TD'][k], f'{SP[tag]}: one session\n({n_eq} TD and {n_eq} TI neurons)'),
                                             (acc['TI'][ok].mean(0), acc['TD'][ok].mean(0), f'{SP[tag]}: mean of {int(ok.sum())} sessions'))):
            ax = axs[i, j]
            D = td[:, None] - ti[None, :]                                    # rows: TD time (y), columns: TI time (x)
            im = ax.pcolormesh(t * sc, t * sc, D, cmap=cmap, norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim), shading='nearest', rasterized=True)
            ax.plot([t[0] * sc, t[-1] * sc], [t[0] * sc, t[-1] * sc], color='k', lw=0.6, ls='--')
            ax.axvline(0, color='k', lw=0.4, ls=':'); ax.axhline(0, color='k', lw=0.4, ls=':')
            ax.set_aspect('equal'); ax.set_title(title, fontsize=6.5)
            ax.set_xlabel(f'time of TI readout, from {event[tag]} ({un})'); ax.set_ylabel(f'time of TD readout, from {event[tag]} ({un})')
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, extend='both'); cb.ax.tick_params(labelsize=5.5)
            cb.set_label('choice accuracy, TD − TI', fontsize=6)
    fig.tight_layout()
    return ST.save(fig, 'key', 'td_vs_ti_time_map')
