"""Figures of AM1 (label-free test of the continuum), drawn only from the tables in results/am1/ (results/smoke/am1/ in a
smoke test), so the notebook calls the same functions. One row per species in every figure; a species without results
gets an empty row. Every function returns the figure; make_all() saves the five as PDF and PNG.

    fig1_index()      snCCGP distribution with the 1-D mixture fits and the dip test; split-half reliability; dip-test
                      power against two groups at the TI and TD medians and at the largest separation the variance allows
    fig2_epairs()     nearest-neighbour angles, data vs the Gaussian null of the source and vs the calibrated (copula)
                      null: primary and control vectors; per-animal effects; variants (k, top-PC space, neighbours from
                      other / the same session, right - left contrasts, other feature sets) with the effect that a
                      population without structure gives
    fig3_bic()        BIC and held-out log-likelihood against the number of clusters; t-SNE by cluster and by snCCGP
    fig4_clusters()   snCCGP per cluster; TI and TD fraction per cluster against chance; mutual information vs shuffle
    fig5_profiles()   response vectors sorted by cluster with an snCCGP side bar; cluster-sorted correlation matrix
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from analysis.adapted_methods.lib import paths as P
from analysis.adapted_methods.lib import style as ST
import matplotlib.pyplot as plt                                              # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, TwoSlopeNorm   # noqa: E402
from scipy.stats import norm                                                 # noqa: E402

TAGS = ('mouse', 'fef')
COL = ST.COL
REG_MAIN = 0.35
INDEX_CMAP = LinearSegmentedColormap.from_list('index', [COL['TD'], COL['Int'], COL['TI']])   # low snCCGP (TD) -> high (TI)
INDEX_NORM = ST.acc_norm((0.3, 0.7))                                         # centred on 0.5, same limits in both species
Z_NORM = TwoSlopeNorm(vmin=-2.5, vcenter=0.0, vmax=2.5)
CLUSTER_COLORS = [plt.get_cmap('tab20')(i) for i in (0, 2, 4, 6, 8, 10, 12, 16, 18, 1, 3, 5, 7, 9, 11, 13, 17, 19)]
CONTROL = {'mouse': 'pre-cue control', 'fef': 'pre-target control'}
NULL_COL = {'k3': '#B08D1E', 'copula': '#7B4EA3'}                            # Gaussian null of the source / calibrated (copula) null
SERIES = {'primary': ('o', '#222222'), 'control': ('s', '#999999')}          # marker, colour of a feature set in the variants panel
MARK = '#C0392B'                                                             # reference marks (fits, observed value, unstructured population)


# ═══ loading ═════════════════════════════════════════════════════════════════════════════════════════════════════════
def _csv(name):
    f = P.results('am1', name)
    try:
        return pd.read_csv(f)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def _npz(name):
    f = P.results('am1', name)
    return np.load(f, allow_pickle=False) if os.path.exists(f) else None


def _summary():
    """summary.json lists the species of the last run; a species that is not in it is drawn as an empty row."""
    f = P.results('am1', 'summary.json')
    return json.load(open(f)) if os.path.exists(f) else {}


def _sub(D, **eq):
    """Rows of a table that match every column = value (an empty table stays empty)."""
    if not len(D):
        return D
    m = np.ones(len(D), bool)
    for k, v in eq.items():
        m &= np.isclose(D[k].to_numpy(float), v) if isinstance(v, float) else (D[k] == v).to_numpy()
    return D[m]


def _empty(ax, text='no eligible session'):
    ax.text(.5, .5, text, ha='center', va='center', transform=ax.transAxes, color='#888888')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def _grid(ncol, w=2.1, h=1.75, **kw):
    ST.apply()
    return plt.subplots(2, ncol, figsize=(w * ncol, h * 2), squeeze=False, **kw)


def _p(p, n_null=None):
    """p for an annotation. With n_null, a percentile p that sits on the smallest value n_null null samples can give
    (2 / (1 + n_null)) is printed as the bound it is."""
    if n_null is not None and p <= 2 / (1 + n_null) * (1 + 1e-9):
        return f'p \u2264 {2 / (1 + n_null):.3f}'
    return 'p < 0.001' if p < 1e-3 else f'p = {p:.3f}'


def _cluster_ticks(cl, K, min_rows):
    """Positions and labels of the cluster numbers beside a sorted matrix. A cluster with fewer than min_rows rows has no
    room for a number of its own: a run of such neighbours shares one label 'a-b' (clusters are in ascending order)."""
    runs, small = [], []
    for c in range(1, K + 1):
        idx = np.flatnonzero(cl == c)
        if not len(idx):
            continue
        if len(idx) >= min_rows:
            runs += ([small] if small else []) + [[(c, idx)]]; small = []
        else:
            small.append((c, idx))
    runs += [small] if small else []
    return ([float(np.mean(np.concatenate([i for _, i in r]))) for r in runs],
            [str(r[0][0]) if len(r) == 1 else f'{r[0][0]}\u2013{r[-1][0]}' for r in runs])


# ═══ Figure 1 ════════════════════════════════════════════════════════════════════════════════════════════════════════
def fig1_index():
    """The index is one distribution: histogram with 1-D mixture fits, split-half reliability, power of the dip test."""
    fig, axes = _grid(3)
    S, G1, PC = _summary(), _csv('gmm1d.csv'), _csv('power_curve.csv')
    for row, tag in enumerate(TAGS):
        N = _csv(f'neurons_{tag}.csv')
        if tag not in S or not len(N):
            for ax in axes[row]:
                _empty(ax)
            continue
        s = S[tag]['index']; x = N.snCCGP.to_numpy()
        ax = axes[row, 0]
        edges = np.arange(0.1, 1.0001, 0.02); ctr = edges[:-1] + 0.01
        h = np.histogram(x, edges, density=True)[0]
        col = np.where(ctr <= s['cut_TD'], COL['TD'], np.where(ctr >= s['cut_TI'], COL['TI'], COL['Int']))
        ax.bar(ctr, h, width=0.02, color=col, linewidth=0)
        xx = np.linspace(x.min() - .03, x.max() + .03, 300)
        kb = int(s['k_bic_1d'])                                             # the mixture with the lowest BIC (dashed), beside one Gaussian
        for k, ls, lab in ((1, '-', '1 Gaussian'),) + (((kb, '--', f'{kb} Gaussians *'),) if kb > 1 else ()):
            g = _sub(G1, species=tag, k=k).iloc[0]
            dens = sum(w * norm.pdf(xx, m, sd) for w, m, sd in zip(*(json.loads(g[c]) for c in ('weights', 'means', 'sds'))))
            ax.plot(xx, dens, ls, color=MARK, lw=0.9, label=lab)
        ax.set_xlim(xx[0], xx[-1]); ax.set_ylim(0, 2.2 * h.max())
        ax.set_xlabel('cross-task generalisation index\n(snCCGP, label half)'); ax.set_ylabel('density')
        ax.set_title(f'{P.SPECIES_LABEL[tag]} (n = {len(x)} choice neurons)')
        peaks = s.get('peaks_bic_1d')
        ax.text(.02, .97, f'dip test\n{_p(s["p_dip"])}', transform=ax.transAxes, va='top')
        if kb > 1:                                                          # more Gaussians is not more peaks: say what the selected fit looks like
            ax.text(.02, .71, '* lowest BIC' + ('' if peaks is None else f'; their sum has {peaks} peak{"s" if peaks != 1 else ""}'), transform=ax.transAxes, va='top')
        ax.text(.02, .59, 'TD tail', transform=ax.transAxes, va='top', color=COL['TD'])
        ax.text(.98, .59, 'TI tail', transform=ax.transAxes, va='top', ha='right', color=COL['TI'])
        ax.legend(loc='upper right', handlelength=1.6, borderaxespad=0.1)

        ax = axes[row, 1]
        c = N.cls.map({'TI': COL['TI'], 'TD': COL['TD']}).fillna(COL['Int'])
        ax.scatter(N.snCCGP, N.snCCGP_dec, s=2, c=c, alpha=.5, linewidths=0, rasterized=True)
        lim = [min(x.min(), N.snCCGP_dec.min()) - .02, max(x.max(), N.snCCGP_dec.max()) + .02]
        ax.plot(lim, lim, ':', color='#888888', lw=0.7)
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect('equal')
        ax.set_xlabel('snCCGP, label half'); ax.set_ylabel('snCCGP, decode half')
        ax.set_title(f'split-half reliability\nr = {s["r_split"]:.2f}, noise SD = {s["noise_sd"]:.3f}')

        ax = axes[row, 2]
        c = _sub(PC, species=tag)
        ax.plot(c.separation, c.power, '-o', color='#333333', ms=2)
        ax.axhline(0.8, ls=':', color='#888888', lw=0.7)
        marks = sorted([(s['separation_compatible'], MARK, '--', 'variance limit'), (s['separation'], COL['TI'], '-', 'TI - TD medians')])
        for (xv, col, ls, lab), ha in zip(marks, ('right', 'left')):
            ax.axvline(xv, color=col, lw=0.9, ls=ls)
            ax.text(xv, 1.04, lab, color=col, ha=ha, va='bottom', fontsize=6)
        ax.set_ylim(-.03, 1.03)
        ax.set_xlabel('separation of two latent groups\n(snCCGP)'); ax.set_ylabel('power of the dip test\n(fraction of simulations, p < 0.05)')
        ax.set_title(f'dip-test power at the observed n:\n{s["power_compatible"]:.2f} (variance limit), {s["power"]:.2f} (medians)', pad=11)
    fig.tight_layout()
    return fig


# ═══ Figure 2 ════════════════════════════════════════════════════════════════════════════════════════════════════════
def _angle_panel(ax, D, fs, rows, title):
    """Per-neuron statistic of the data against the two nulls (pooled null populations): densities in 1-deg bins, medians marked."""
    if D is None or f'{fs}__k3__data' not in D.files or not len(_sub(rows, variant='k3')):
        return _empty(ax)
    d = D[f'{fs}__k3__data']; edges = D['bins'][::2]
    hd = ax.hist(d, edges, density=True, color=COL['full'], alpha=.6, linewidth=0)[0]
    top = hd.max(); lo, hi = np.percentile(d, [.5, 99.5])
    notes = [(f'data: median {np.median(d):.1f} deg', COL['full'], np.median(d), '-')]
    for v, name in (('k3', 'source null'), ('copula', 'calibrated null')):
        r = _sub(rows, variant=v)
        if not len(r):
            continue
        r = r.iloc[0]
        hn = D[f'{fs}__{v}__null_hist'].reshape(-1, 2).sum(1).astype(float)
        hn /= hn.sum() * np.diff(edges)
        ax.stairs(hn, edges, color=NULL_COL[v], lw=1.0)
        cum = np.cumsum(hn * np.diff(edges))
        lo, hi, top = min(lo, edges[np.searchsorted(cum, .005)]), max(hi, edges[np.searchsorted(cum, .995)]), max(top, hn.max())
        notes.append((f'{name}: {r.angle_null:.1f} deg, {_p(r.p_cal, r.n_null)}', NULL_COL[v], r.angle_null, '--'))
    for j, (txt, col, x, ls) in enumerate(notes):
        ax.plot([x, x], [0, 1.04 * top], color='k' if j == 0 else col, lw=0.9, ls=ls)
        ax.text(.03, .97 - .1 * j, txt, transform=ax.transAxes, va='top', color=col)
    ax.set_xlim(max(0, lo - 2), hi + 2); ax.set_ylim(0, 1.65 * top)
    ax.set_xlabel('median angle to the\n3 nearest neighbours (deg)'); ax.set_ylabel('density')
    ax.set_title(title)


VARIANT_ROWS = (('k3', 'source null: k = 3'), ('k5', 'k = 5'), ('k10', 'k = 10'), ('pc', 'top PCs (90%)'), ('copula', 'calibrated null: k = 3'),
                ('copula_other', 'neighbours in other sessions'), ('copula_same', 'neighbours in the same session'), ('rl', 'right - left contrasts'),
                ('rl_other', 'right - left, other sessions'))
EXTRA_ROWS = (('dir8', 'k3', '8 directions: source null'), ('dir8', 'copula', '8 directions: calibrated null'), ('primary14', 'copula', '14 features: calibrated null'))


def _variant_point(ax, r, y, fs):
    """One row of the variants panel: data - null with the 95% range of the null and the effect of an unstructured population."""
    marker, col = SERIES[fs]
    ax.plot([r.null_lo - r.angle_null, r.null_hi - r.angle_null], [y, y], color='#DDDDDD', lw=2.6, solid_capstyle='butt', zorder=1)
    if np.isfinite(r.calib_effect):
        ax.plot([r.calib_effect], [y], marker='|', ms=5.5, mew=1.1, color=MARK, zorder=2)
    ax.scatter([r.effect], [y], s=11, marker=marker, facecolor=col if r.p_cal < .05 else 'white', edgecolor=col, linewidths=0.7, zorder=3)


def fig2_epairs():
    """ePAIRS: nearest-neighbour angles of the response vectors against the Gaussian null of the source and the calibrated null."""
    ST.apply()
    fig, axes = plt.subplots(2, 4, figsize=(9.4, 5.1), squeeze=False, gridspec_kw=dict(width_ratios=[1, 1, .85, 1.3]))
    S, E = _summary(), _csv('epairs.csv')
    for row, tag in enumerate(TAGS):
        e = _sub(E, species=tag); D = _npz(f'epairs_dist_{tag}.npz')
        if tag not in S or not len(e):
            for ax in axes[row]:
                _empty(ax)
            continue
        sp = _sub(e, scope='species')
        _angle_panel(axes[row, 0], D, 'primary', _sub(sp, feature_set='primary'), f'{P.SPECIES_LABEL[tag]}: primary vectors')
        _angle_panel(axes[row, 1], D, 'control', _sub(sp, feature_set='control'), CONTROL[tag])

        ax = axes[row, 2]                                                   # per animal: data median - null median, both nulls
        an = _sub(e, scope='animal')
        for j, fs in enumerate(('primary', 'control')):
            pts = {v: _sub(an, feature_set=fs, variant=v).set_index('id') for v in ('k3', 'copula')}
            ids = list(pts['k3'].index)
            for a, dx in zip(ids, np.linspace(-.16, .16, len(ids)) if len(ids) > 1 else [0.0]):
                if a in pts['copula'].index:
                    ax.plot([2.6 * j + dx, 2.6 * j + 1 + dx], [pts['k3'].effect[a], pts['copula'].effect[a]], '-', color='#CCCCCC', lw=0.6, zorder=1)
                for i, v in enumerate(('k3', 'copula')):
                    if a in pts[v].index:
                        ax.scatter([2.6 * j + i + dx], [pts[v].effect[a]], s=9, facecolor=NULL_COL[v] if pts[v].p_cal[a] < .05 else 'white', edgecolor=NULL_COL[v],
                                   linewidths=0.7, zorder=2)
            for i, v in enumerate(('k3', 'copula')):
                r = _sub(sp, feature_set=fs, variant=v)
                if len(r):
                    ax.plot([2.6 * j + i - .32, 2.6 * j + i + .32], [r.effect.iloc[0]] * 2, color='k', lw=1.3, zorder=3)
            ax.text(2.6 * j + .5, .98, 'primary' if fs == 'primary' else 'control', transform=ax.get_xaxis_transform(), ha='center', va='top')
        ax.axhline(0, color='k', lw=0.6)
        ax.set_xticks([0, 1, 2.6, 3.6]); ax.set_xticklabels(['source null', 'calibrated null'] * 2, rotation=30, ha='right', rotation_mode='anchor')
        ax.set_xlim(-.6, 4.2)
        lim = ax.get_ylim(); ax.set_ylim(lim[0], max(lim[1], 1.0) + .18 * np.ptp(lim))
        ax.set_ylabel('data - null median angle (deg)')
        ax.set_title('animals (dots; filled: p < 0.05),\nall neurons (bar)')

        ax = axes[row, 3]                                                   # variants
        y = 0; ticks = []
        for v, lab in VARIANT_ROWS:
            rr = {fs: _sub(sp, feature_set=fs, variant=v) for fs in SERIES}
            if not any(len(r) for r in rr.values()):
                continue
            for fs, dy in (('primary', .17), ('control', -.17)):
                if len(rr[fs]):
                    _variant_point(ax, rr[fs].iloc[0], y + dy, fs)
            ticks.append((y, lab)); y -= 1
        for fs, v, lab in EXTRA_ROWS:
            r = _sub(sp, feature_set=fs, variant=v)
            if len(r):
                _variant_point(ax, r.iloc[0], y, 'primary')
                ticks.append((y, lab)); y -= 1
        ax.axvline(0, color='k', lw=0.6)
        ax.set_yticks([t[0] for t in ticks]); ax.set_yticklabels([t[1] for t in ticks]); ax.set_ylim(y + .4, .6)
        ax.set_xlabel('data - null median angle (deg)')
        handles = [plt.Line2D([], [], ls='', marker=SERIES[fs][0], ms=3.5, mfc=SERIES[fs][1], mec=SERIES[fs][1]) for fs in SERIES] + \
                  [plt.Line2D([], [], ls='', marker='|', ms=5.5, mew=1.1, color=MARK), plt.Line2D([], [], color='#DDDDDD', lw=2.6)]
        ax.legend(handles, ['primary', 'control', 'population without structure', '95% of the null'], loc='lower left', bbox_to_anchor=(-.02, 1.0), ncol=2,
                  handlelength=1.2, columnspacing=1.0, handletextpad=0.4, borderaxespad=0.2)
        ax.set_title('variants (filled: p < 0.05)', pad=24)
    fig.tight_layout()
    return fig


# ═══ Figure 3 ════════════════════════════════════════════════════════════════════════════════════════════════════════
def _display_clusters(N, S, tag):
    """Cluster column shown in the figures: the primary regularisation, or the other one when BIC selects k = 1 there."""
    reg = S[tag].get('display_reg')
    return (None, None) if reg is None else (f'cluster_reg{reg:g}', reg)


def fig3_bic():
    """Number of clusters by BIC and by held-out log-likelihood; t-SNE embedding by cluster and by snCCGP."""
    fig, axes = _grid(4, w=2.0)
    S, B = _summary(), _csv('bic.csv')
    for row, tag in enumerate(TAGS):
        N = _csv(f'neurons_{tag}.csv'); b = _sub(B, species=tag, feature_set='primary')
        if tag not in S or not len(b):
            for ax in axes[row]:
                _empty(ax)
            continue
        for reg, color, ls in ((0.35, 'k', '-'), (0.001, '#999999', '--')):
            d = _sub(b, reg=reg).sort_values('k')
            if not len(d):
                continue
            edge = lambda k: ' (largest k tried)' if k == d.k.max() else ''
            kb = int(d.k[d.bic.idxmin()])
            axes[row, 0].plot(d.k, (d.bic - d.bic.min()) / d.n, ls, color=color, label=f'{reg:g}: k = {kb}{edge(kb)}')
            axes[row, 0].scatter([kb], [0], s=14, color=color, zorder=3)
            kc = int(d.k[d.cv_ll.idxmax()])
            axes[row, 1].errorbar(d.k, d.cv_ll - d.cv_ll.max(), d.cv_sem, fmt=ls, color=color, lw=1, elinewidth=0.6, label=f'{reg:g}: k = {kc}{edge(kc)}')
            axes[row, 1].scatter([kc], [0], s=14, color=color, zorder=3)
        axes[row, 0].set_ylabel('BIC - minimum (per neuron)'); axes[row, 0].set_title(f'{P.SPECIES_LABEL[tag]}: BIC')
        axes[row, 1].set_ylabel('held-out log-likelihood - maximum\n(per neuron, 5 folds)'); axes[row, 1].set_title('cross-validation')
        for ax in axes[row, :2]:
            ax.set_xlabel('number of clusters k'); ax.set_xticks([1, 5, 10, 15])
        for ax, loc, k in ((axes[row, 0], 'upper center', 1), (axes[row, 1], 'lower center', 0)):   # room for the legend above / below the curves
            lim = list(ax.get_ylim()); lim[k] += (2 * k - 1) * 0.55 * np.ptp(lim); ax.set_ylim(lim)
            ax.legend(loc=loc, handlelength=1.8, title='regularisation: best k', title_fontsize=6)

        M = N[N.in_primary].copy() if 'in_primary' in N else N.iloc[:0]
        col, reg = _display_clusters(N, S, tag)
        ax = axes[row, 2]
        if col is None:
            ax.scatter(M.tsne1, M.tsne2, s=2, color='#888888', linewidths=0, rasterized=True)
            ax.set_title('BIC selects one component')
        else:
            K = int(M[col].max())
            ax.scatter(M.tsne1, M.tsne2, s=2, c=M[col] - 1, cmap=ListedColormap(CLUSTER_COLORS[:K]), vmin=-.5, vmax=K - .5, linewidths=0, rasterized=True)
            for c in range(1, K + 1):
                m = M[col] == c
                ax.text(M.tsne1[m].median(), M.tsne2[m].median(), str(c), ha='center', va='center', fontsize=6, fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=.75))
            ax.set_title(f'{K} clusters (regularisation {reg:g})')
        ax = axes[row, 3]
        sc = ax.scatter(M.tsne1, M.tsne2, s=2, c=M.snCCGP, cmap=INDEX_CMAP, norm=INDEX_NORM, linewidths=0, rasterized=True)
        cb = fig.colorbar(sc, ax=ax, fraction=.05, pad=.02, extend='both', ticks=[.3, .4, .5, .6, .7]); cb.set_label('snCCGP (label half)'); cb.outline.set_linewidth(0.4)
        ax.set_title('same embedding, by index')
        for ax in axes[row, 2:]:
            ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel('t-SNE 1'); ax.set_ylabel('t-SNE 2')
    fig.tight_layout()
    return fig


# ═══ Figure 4 ════════════════════════════════════════════════════════════════════════════════════════════════════════
def fig4_clusters():
    """Do the clusters follow the index? snCCGP per cluster, TI / TD fraction per cluster vs chance, mutual information."""
    fig, axes = _grid(3)
    S, T, CS_, STAB = _summary(), _csv('clusters.csv'), _csv('cluster_summary.csv'), _csv('cluster_stability.csv')
    for row, tag in enumerate(TAGS):
        N = _csv(f'neurons_{tag}.csv')
        col, reg = _display_clusters(N, S, tag) if tag in S else (None, None)
        if tag not in S or col is None:
            for ax in axes[row]:
                _empty(ax, 'no eligible session' if tag not in S else 'BIC selects one component:\nno clusters to compare with the index')
            continue
        s = S[tag]['index']; M = N[N[col] > 0]; K = int(M[col].max())
        t = _sub(T, species=tag, reg=float(reg)).sort_values('cluster')
        ax = axes[row, 0]
        vp = ax.violinplot([M.snCCGP[M[col] == c].to_numpy() for c in range(1, K + 1)], positions=range(1, K + 1), widths=.8, showextrema=False)
        for body, c in zip(vp['bodies'], range(K)):
            body.set_facecolor(CLUSTER_COLORS[c]); body.set_edgecolor('none'); body.set_alpha(.85)
        ax.scatter(range(1, K + 1), t.snCCGP_median, s=8, color='k', zorder=3)
        ax.axhline(s['cut_TI'], color=COL['TI'], lw=0.8, ls='--'); ax.axhline(s['cut_TD'], color=COL['TD'], lw=0.8, ls='--')
        ax.text(1.01, s['cut_TI'], 'TI', color=COL['TI'], va='center', transform=ax.get_yaxis_transform())
        ax.text(1.01, s['cut_TD'], 'TD', color=COL['TD'], va='center', transform=ax.get_yaxis_transform())
        ax.set_xticks(range(1, K + 1)); ax.set_xlabel('cluster (ordered by mean snCCGP)'); ax.set_ylabel('snCCGP (label half)')
        ax.set_title(f'{P.SPECIES_LABEL[tag]}: {K} clusters')
        for a in axes[row, :2]:
            a.tick_params(axis='x', labelsize=6 if K <= 10 else 4.8)

        ax = axes[row, 1]
        for tail, dx in (('TD', -.17), ('TI', .17)):
            xx = t.cluster + dx
            ax.vlines(xx, t[f'enrich_{tail}_lo'], t[f'enrich_{tail}_hi'], color='#CCCCCC', lw=3.5)
            sig = (t[f'p_{tail}'] < .05).to_numpy()
            ax.scatter(xx, t[f'enrich_{tail}'], s=13, facecolor=np.where(sig, COL[tail], 'white'), edgecolor=COL[tail], linewidths=0.8, zorder=3)
        ax.axhline(1, color='k', lw=0.6)
        ax.set_xticks(range(1, K + 1)); ax.set_xlabel('cluster (filled: p < 0.05 against shuffles)'); ax.set_ylabel('fraction in cluster /\nfraction overall')
        ax.set_title('TI and TD tails per cluster')
        ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
        for xpos, txt, c in ((.02, 'TD tail', COL['TD']), (.24, 'TI tail', COL['TI']), (.46, 'grey: 95% of shuffles', '#888888')):
            ax.text(xpos, .98, txt, transform=ax.transAxes, va='top', color=c)

        ax = axes[row, 2]
        cs = _sub(CS_, species=tag, reg=float(reg), shuffle='across neurons')
        Z = _npz(f'mi_null_{tag}.npz')
        if Z is None or f'reg{reg:g}' not in Z.files or not len(cs):
            _empty(ax)
            continue
        cs = cs.iloc[0]; null = Z[f'reg{reg:g}']
        ax.hist(null, 40, color='#BBBBBB', linewidth=0)
        ax.axvline(cs.mi, color=MARK, lw=1.1)
        ax.set_xlabel('mutual information, cluster id x\nsnCCGP quartile (bits)'); ax.set_ylabel('shuffles of the index (count)')
        ax.set_title('cluster id vs index (red: observed)')
        rf = _sub(STAB, species=tag, kind='refit') if len(STAB) else STAB
        refit = f';\nrefits {rf.sd_ratio_reliable.min():.2f}\u2013{rf.sd_ratio_reliable.max():.2f}' if len(rf) else ''
        ax.text(.99, .97, f'{cs.mi:.3f} bits, {_p(cs.p_mi)}\n= {100 * cs.mi_fraction_ceiling:.0f}% of exact latent\nquartile groups\n\nSD of snCCGP,\nwithin cluster /'
                          f'\ntotal = {cs.sd_ratio:.2f}\n({cs.sd_ratio_reliable:.2f} of the\nreliable variance{refit})', transform=ax.transAxes, va='top', ha='right')
        ax.set_xlim(0, max(cs.mi, null.max()) * 3.0)
    fig.tight_layout()
    return fig


# ═══ Figure 5 ════════════════════════════════════════════════════════════════════════════════════════════════════════
def fig5_profiles():
    """Response vectors sorted by cluster (then by snCCGP) with the index as a side bar, and their correlation matrix."""
    ST.apply()
    fig = plt.figure(figsize=(5.6, 6.1))
    gs = fig.add_gridspec(2, 6, width_ratios=[.07, 1, .07, .22, 1, .06], wspace=.06, hspace=.62)
    S = _summary()
    for row, tag in enumerate(TAGS):
        D = _npz(f'display_{tag}.npz')
        if tag not in S or D is None:
            _empty(fig.add_subplot(gs[row, :]))
            continue
        Z, C, cl, x = D['Z'], D['corr'].astype(float), D['cluster'], D['snCCGP']
        n, K = len(Z), int(cl.max()); has = not np.isnan(float(D['reg']))
        bounds = np.flatnonzero(np.diff(cl)) + 0.5
        ax0, ax, ax1, axc, axb = (fig.add_subplot(gs[row, j]) for j in (0, 1, 2, 4, 5))
        ax0.imshow(cl[:, None] - 1, aspect='auto', cmap=ListedColormap(CLUSTER_COLORS[:K]), vmin=-.5, vmax=K - .5, interpolation='nearest')
        pos, lab = _cluster_ticks(cl, K, 0.05 * n) if has else ([], [])     # small neighbouring clusters share one label
        ax0.set_xticks([]); ax0.set_yticks(pos); ax0.set_yticklabels(lab); ax0.tick_params(length=0)
        ax0.set_ylabel(f'{n} neurons' + (' (cluster number)' if has else ''))
        im = ax.imshow(Z, aspect='auto', cmap=ST.CMAP, norm=Z_NORM, interpolation='nearest')
        for b in bounds:
            ax.axhline(b, color='k', lw=0.4)
        for v in (3.5, 7.5, 11.5):
            ax.axvline(v, color='k', lw=0.7 if v == 7.5 else 0.3)
        t = P.TASKS[tag]
        ax.set_xticks(range(16)); ax.set_xticklabels(D['ticks'], rotation=90, fontsize=5.5)
        ax.set_yticks([]); ax.tick_params(axis='x', length=0, pad=1.5)
        ax.set_xlabel(str(D['tick_note']), fontsize=6)
        grp = ax.secondary_xaxis('top'); grp.set_xticks([1.5, 5.5, 9.5, 13.5]); grp.tick_params(length=0, pad=1)
        grp.set_xticklabels([f'{t[0]}\nleft', f'{t[0]}\nright', f'{t[1]}\nleft', f'{t[1]}\nright']); grp.spines['top'].set_visible(False)
        ax.set_title(f'{P.SPECIES_LABEL[tag]}: response vectors,\nsorted by ' + ('cluster, then by snCCGP' if has else 'snCCGP'), pad=19)
        cb = fig.colorbar(im, ax=[ax0, ax, ax1], orientation='horizontal', location='bottom', fraction=.035, pad=.31, aspect=30, ticks=[-2, 0, 2])
        cb.set_label('activity (z-score across the 16 features)'); cb.outline.set_linewidth(0.4)
        ax1.imshow(x[:, None], aspect='auto', cmap=INDEX_CMAP, norm=INDEX_NORM, interpolation='nearest')
        ax1.set_xticks([]); ax1.set_yticks([])
        cb = fig.colorbar(plt.cm.ScalarMappable(INDEX_NORM, INDEX_CMAP), ax=[axc, axb], orientation='horizontal', location='bottom', fraction=.035, pad=.31, aspect=30,
                          extend='both', ticks=[.3, .5, .7])
        cb.set_label('snCCGP, label half (bar right of the response vectors)'); cb.outline.set_linewidth(0.4)
        im = axc.imshow(C, aspect='auto', cmap=ST.CMAP, norm=ST.corr_norm((-1.0, 1.0)), interpolation='nearest')
        for b in bounds:
            axc.axhline(b, color='k', lw=0.4); axc.axvline(b, color='k', lw=0.4)
        axc.set_xticks([]); axc.set_yticks([]); axc.set_xlabel('neurons, same order'); axc.set_title('correlation of response vectors', pad=19)
        cb = fig.colorbar(im, cax=axb, ticks=[-1, 0, 1]); cb.set_label('Pearson r'); cb.outline.set_linewidth(0.4)
    return fig


FIGS = (('fig1_index_continuum', fig1_index), ('fig2_epairs', fig2_epairs), ('fig3_bic_embedding', fig3_bic), ('fig4_clusters_vs_index', fig4_clusters),
        ('fig5_sorted_profiles', fig5_profiles))


def make_all():
    """Draw and save the five figures (PDF and PNG); returns the PNG paths."""
    return [ST.save(fn(), 'am1', name) for name, fn in FIGS]
