"""SANDBOX DRAFT — one cross-task generalization index for mouse and monkey choice neurons, with shared TI / TD cuts.

Question: Figure 4 e, k cut TI / TD inside each species (20 % each by construction). On ONE scale with ONE pair of cuts,
how does the TI / TD mix differ between mouse PPC and monkey FEF?

Input: the cached Figure 4 label table (analysis/sandbox/cache/066f0f72/labels.csv; paper window pre_2_1, full setting)
and the cached full-group decoding table (cache/ed8664c1/s2_all_neurons.csv). No session data is read, so this runs
without the lab drive. NOT trial-matched yet: FEF has more trials per neuron than the mouse (see README).

Run:  python analysis/sandbox/master_index/master_index.py
Out:  figures/sandbox/master_index/master_index_draft.{svg,png}, analysis/sandbox/master_index/results/*.csv
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'paper_figures'))
from paper_style import *                      # type scale, spines, MK_MARK, C_TI / C_TD

LABELS = os.path.join(ROOT, 'analysis', 'sandbox', 'cache', '066f0f72', 'labels.csv')
ALLGRP = os.path.join(ROOT, 'analysis', 'sandbox', 'cache', 'ed8664c1', 's2_all_neurons.csv')
FIG_DIR = os.path.join(ROOT, 'figures', 'sandbox', 'master_index', ''); RES_DIR = os.path.join(HERE, 'results', '')
for d in (FIG_DIR, RES_DIR): os.makedirs(d, exist_ok=True)

MOUSE, FEF = 'Mouse PPC — choice', 'Macaque FEF — hemifield'
SP = {MOUSE: 'Mouse PPC', FEF: 'Monkey FEF'}
SP_COL = {MOUSE: '#7B5EA7', FEF: '#E08A2E'}    # species colours for this figure only: purple / orange, clear of the TI blue, TD black, Int grey and random yellow
Q_TD, Q_TI = 0.20, 0.80                        # shared cuts: 20th / 80th percentile of the species-balanced pool
MIN_NEURONS = 10                               # a session needs this many choice neurons to get a % TI / % TD
N_BOOT = 1000
PANEL = (130.8, 99.9); AXES = (30.0, 8.0, 84.8, 69.9)   # Fig 4 e canvas and plot area, pt


# ── data ────────────────────────────────────────────────────────────────────────────────────────────────────────
def load():
    L = pd.read_csv(LABELS)
    A = L[L.half == 'all'][['dataset', 'sid', 'col', 'snCCGP', 'sn_within', 'wmax']].rename(columns={'snCCGP': 'x'}).reset_index(drop=True)
    A['animal'] = np.where(A.dataset == FEF, np.where(A.sid.str.startswith('Ya_'), 'Y', 'S'), A.sid.str.split('_').str[0])
    H = L[L.half != 'all'].pivot_table(index=['dataset', 'sid', 'col', 'seed'], columns='half', values='snCCGP').reset_index()
    rel = {}                                    # reliability of the all-trial index: split-half r, Spearman-Brown to full length
    for name, h in H.groupby('dataset'):
        r = np.mean([g.A.corr(g.B) for _, g in h.groupby('seed')]); rel[name] = dict(r_half=r, r_full=2 * r / (1 + r))
    return A, rel


def wquantile(x, w, q):
    o = np.argsort(x); x, w = np.asarray(x)[o], np.asarray(w)[o]; c = (np.cumsum(w) - .5 * w) / w.sum()
    return float(np.interp(q, c, x))


def pooled_cuts(D):
    """Shared cuts on the species-balanced pool: each species' neurons sum to weight 1, whatever its neuron count."""
    w = D.w / D.groupby('dataset').w.transform('sum')
    return wquantile(D.x, w, Q_TD), wquantile(D.x, w, Q_TI)


def species_pct(D, cuts):
    lo, hi = cuts; out = {}
    for name, d in D.groupby('dataset'):
        out[name] = dict(TD=100 * np.average(d.x <= lo, weights=d.w), TI=100 * np.average(d.x >= hi, weights=d.w))
    return out


def variant(A, rel, kind):
    """The neuron table for one version of the index, with column x (the index) and w (neuron weight within its species)."""
    D = A.copy(); D['w'] = 1.0
    if kind == 'trials':                        # the index at the same trial count in every session (matched.py); sessions below K drop out
        Mt = pd.read_csv(RES_DIR + 'matched_neurons.csv')[['dataset', 'sid', 'col', 'x_matched', 'wmax_matched']]
        D = D.merge(Mt, on=['dataset', 'sid', 'col']); D['x'] = D.x_matched; D['wmax'] = D.wmax_matched
    if kind == 'tuning':                        # reweight mouse neurons so best-task accuracy (wmax) is distributed as in FEF
        edges = np.arange(.40, 1.0001, .025); b = np.clip(np.digitize(D.wmax, edges), 1, len(edges) - 1)
        pf = np.bincount(b[D.dataset == FEF], minlength=len(edges) + 1) / (D.dataset == FEF).sum()
        pm = np.bincount(b[D.dataset == MOUSE], minlength=len(edges) + 1) / (D.dataset == MOUSE).sum()
        ratio = np.divide(pf, pm, out=np.zeros_like(pf), where=pm > 0); m = (D.dataset == MOUSE).to_numpy()
        D.loc[m, 'w'] = ratio[b[m]]
    if kind == 'noise':                         # shrink each neuron toward its session mean by the index reliability
        mu = D.groupby(['dataset', 'sid']).x.transform('mean'); r = D.dataset.map(lambda n: rel[n]['r_full'])
        D['x'] = mu + r * (D.x - mu)
    return D


def boot_diff(D):
    """Session bootstrap (sessions resampled within species, cuts recomputed each time): mouse − FEF difference in % TD and % TI."""
    groups = {name: [g for _, g in d.groupby('sid')] for name, d in D.groupby('dataset')}; rng = np.random.default_rng(0); out = []
    for _ in range(N_BOOT):
        B = pd.concat([groups[n][i] for n in groups for i in rng.integers(0, len(groups[n]), len(groups[n]))], ignore_index=True)
        p = species_pct(B, pooled_cuts(B)); out.append((p[MOUSE]['TD'] - p[FEF]['TD'], p[MOUSE]['TI'] - p[FEF]['TI']))
    return np.array(out)


def session_table(D, cuts):
    lo, hi = cuts
    T = D.groupby(['dataset', 'sid', 'animal']).apply(lambda d: pd.Series(dict(n=len(d), pct_TD=100 * np.mean(d.x <= lo), pct_TI=100 * np.mean(d.x >= hi), mean_x=d.x.mean()))).reset_index()
    return T[T.n >= MIN_NEURONS].reset_index(drop=True)


# ── panels ──────────────────────────────────────────────────────────────────────────────────────────────────────
def draft_grid(n_rows, n_cols, n_panels=None):
    """Every panel is drawn at the Fig 4 e size (canvas 130.8 x 99.9 pt, plot area 84.8 x 69.9 pt) on one draft page."""
    apply_style(); W, Hh = n_cols * PANEL[0], n_rows * PANEL[1]; fig = plt.figure(figsize=(W / 72, Hh / 72)); axes = []
    for r in range(n_rows):
        for c in range(n_cols):
            if n_panels is not None and r * n_cols + c >= n_panels: continue
            x0, y0 = c * PANEL[0] + AXES[0], r * PANEL[1] + AXES[1]
            axes.append(fig.add_axes([x0 / W, 1 - (y0 + AXES[3]) / Hh, AXES[2] / W, AXES[3] / Hh]))
            fig.text((c * PANEL[0] + 2) / W, 1 - (r * PANEL[1] + 7) / Hh, 'abcdefgh'[r * n_cols + c], fontsize=8, fontweight='bold', va='center')
    return fig, axes


def cut_lines(ax, cuts, y_td, y_ti=None, ymax=1.0):
    for v, lab, ha, dx, yt in ((cuts[0], 'TD', 'right', -.012, y_td), (cuts[1], 'TI', 'left', .012, y_td if y_ti is None else y_ti)):
        ax.axvline(v, ymax=ymax, color='k', lw=REF_LW, ls=':'); ax.text(v + dx, yt, lab, ha=ha, va='top', fontsize=FS_ANNOT)


def panel_pooled(ax, D, cuts, bin_w=.04):
    """Both species in one histogram (each species weighted equally), stacked TD / Int / TI by the shared cuts, as in Fig 4 e, k:
    bin edges fall on the cuts, so no bar mixes two classes. Legend n = neurons of both species in the class."""
    lo, hi = .2, 1.0; td, ti = cuts; w = D.w / D.groupby('dataset').w.transform('sum')
    edges = np.unique(np.concatenate([np.linspace(a, b, max(int(round((b - a) / bin_w)), 1) + 1) for a, b in ((lo, td), (td, ti), (ti, hi))]))
    cls = np.where(D.x >= ti, 'TI', np.where(D.x <= td, 'TD', 'Int')); order = ('TD', 'Int', 'TI')
    ax.hist([D.x[cls == c].clip(lo, hi) for c in order], bins=edges, weights=[w[cls == c] for c in order], stacked=True, density=True, edgecolor='none', alpha=.3,
            color=[CLS_COL[c] for c in order], label=[f'{c} (n = {int((cls == c).sum()):,})' for c in order])
    for v in cuts: ax.axvline(v, ymax=.6, color='k', lw=REF_LW, ls=':')        # classes are named by the legend colours
    ax.set_xlim(lo, hi); ax.set_xticks([.2, .4, .6, .8, 1.0]); ax.set_ylim(0, 8); ax.set_yticks([0, 2, 4, 6, 8]); ax.set_xlabel('cross task generalization index (choice)'); ax.set_ylabel('Density')
    ax.legend(loc='upper right', bbox_to_anchor=(1.02, 1.03), handlelength=1, handletextpad=.4, borderaxespad=0)


def panel_hist(ax, D, cuts, xlabel='cross task generalization index (choice)', ytop=8):
    bins = np.arange(.2, 1.0001, .04)
    for name in (MOUSE, FEF):
        d = D[D.dataset == name]
        ax.hist(d.x.clip(.2, 1), bins=bins, weights=d.w, density=True, color=SP_COL[name], alpha=.3, edgecolor='none', label=f'{SP[name]} (n = {len(d):,})')
        ax.hist(d.x.clip(.2, 1), bins=bins, weights=d.w, density=True, histtype='step', color=SP_COL[name], lw=.6)
    cut_lines(ax, cuts, .74 * ytop, ymax=.75)
    ax.set_xlim(.2, 1); ax.set_xticks([.2, .4, .6, .8, 1.0]); ax.set_ylim(0, ytop); ax.set_yticks(np.arange(0, ytop + 1, ytop // 4)); ax.set_xlabel(xlabel); ax.set_ylabel('Density')
    ax.legend(loc='upper right', bbox_to_anchor=(1.02, 1.03), handlelength=1, handletextpad=.4, borderaxespad=0)


def panel_sessions(ax, T):
    rng = np.random.default_rng(1); pos = {('pct_TD', MOUSE): 0, ('pct_TD', FEF): 1, ('pct_TI', MOUSE): 2.6, ('pct_TI', FEF): 3.6}; tests = {}
    for col in ('pct_TD', 'pct_TI'):
        for name in (MOUSE, FEF):
            d = T[T.dataset == name]; x0 = pos[(col, name)]
            marks = d.animal.map(MK_MARK) if name == FEF else pd.Series('o', index=d.index)
            for mk in marks.unique():
                v = d.loc[marks == mk, col]; ax.scatter(x0 + rng.uniform(-.22, .22, len(v)), v, s=6, color=SP_COL[name], alpha=.5, lw=0, marker=mk)
            ax.errorbar(x0, d[col].mean(), d[col].sem(), color='k', marker='_', ms=7, mew=.8, lw=.8, capsize=0, zorder=5)
        u = stats.mannwhitneyu(T.loc[T.dataset == MOUSE, col], T.loc[T.dataset == FEF, col]); tests[col] = u.pvalue
        xm = .5 * (pos[(col, MOUSE)] + pos[(col, FEF)]); ax.plot([pos[(col, MOUSE)], pos[(col, FEF)]], [84, 84], color='k', lw=.6)
        ax.text(xm, 85, 'p < 0.001' if u.pvalue < .001 else f'p = {u.pvalue:.2g}', ha='center', va='bottom', fontsize=FS_ANNOT)
    ax.axhline(20, color='k', ls='--', lw=REF_LW)
    ax.set_xticks(list(pos.values())); ax.set_xticklabels(['Mouse', 'Monkey', 'Mouse', 'Monkey']); ax.set_xlim(-.6, 4.2)
    ax.text(.5, -18, 'TD', ha='center', va='top', fontsize=FS_LABEL, clip_on=False); ax.text(3.1, -18, 'TI', ha='center', va='top', fontsize=FS_LABEL, clip_on=False)
    ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel('% of session choice neurons')
    return tests


def panel_ecdf(ax, D, cuts):
    for name in (MOUSE, FEF):
        x = np.sort(D.loc[D.dataset == name, 'x']); ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=SP_COL[name], lw=1, label=SP[name])
    cut_lines(ax, cuts, 1.0, .62)
    ks = stats.ks_2samp(D.loc[D.dataset == MOUSE, 'x'], D.loc[D.dataset == FEF, 'x'])
    ax.set_xlim(.2, 1); ax.set_xticks([.2, .4, .6, .8, 1.0]); ax.set_ylim(0, 1.02); ax.set_yticks([0, .5, 1]); ax.set_xlabel('cross task generalization index (choice)'); ax.set_ylabel('Cumulative fraction')
    ax.legend(loc='lower right', handlelength=1, handletextpad=.4, borderaxespad=.2)
    return ks


def panel_robust(ax, R):
    """Mouse − FEF difference in % TD (black) and % TI (blue) for each version of the index; bars = 95 % session-bootstrap interval."""
    names = list(R)
    for i, k in enumerate(names):
        for j, (cls, c, off) in enumerate((('TD', C_TD, -.15), ('TI', C_TI, .15))):
            b = R[k]['boot'][:, j]; lo, hi = np.percentile(b, [2.5, 97.5]); pt = R[k]['pct'][MOUSE][cls] - R[k]['pct'][FEF][cls]
            ax.plot([i + off, i + off], [lo, hi], color=c, lw=.9); ax.scatter(i + off, pt, s=9, color=c, lw=0, zorder=5, label=cls if i == 0 else None)
    ax.axhline(0, color='k', ls='--', lw=REF_LW); ax.set_xticks(range(len(names))); ax.set_xticklabels([n.replace(' ', '\n') for n in names]); ax.set_xlim(-.6, len(names) - .4)
    ax.set_ylim(-20, 30); ax.set_yticks([-20, -10, 0, 10, 20, 30]); ax.set_ylabel('Mouse − monkey (% of neurons)')
    ax.legend(loc='upper right', handletextpad=.2, borderaxespad=0, markerscale=1)


def panel_link(ax, K, col='pct_TI'):
    """One point per session, shared cuts, the paper's non-circular design (matched.py): % TI among half of the session's choice
    neurons (index from one trial half) vs across-task accuracy decoded from the other neurons on the other trial half."""
    out = {}
    for name in (MOUSE, FEF):
        d = K[K.dataset == name]; marks = d.animal.map(MK_MARK) if name == FEF else pd.Series('o', index=d.index)
        for mk in marks.unique(): ax.scatter(d.loc[marks == mk, col], d.loc[marks == mk, 'across_cd'], s=8, color=SP_COL[name], alpha=.6, lw=0, marker=mk)
        f = stats.linregress(d[col], d.across_cd); xl = np.linspace(d[col].min(), d[col].max(), 20); ax.plot(xl, f.intercept + f.slope * xl, color=SP_COL[name], lw=1.1); out[name] = f
    ax.axhline(.5, color='k', ls='--', lw=REF_LW); ax.set_xlim(0, 60); ax.set_xticks([0, 20, 40, 60]); ax.set_ylim(.4, 1.05)
    ax.set_xlabel('% TI (shared cuts) in half of the neurons'); ax.set_ylabel('Across-task decoding acc.')
    return out


# ── run ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def main():
    A, rel = load(); K = pd.read_csv(RES_DIR + 'link_sessions.csv')
    R = {}
    for label, kind in (('all neurons', 'raw'), ('tuning matched', 'tuning'), ('noise corrected', 'noise')):
        D = variant(A, rel, kind); cuts = pooled_cuts(D); R[label] = dict(D=D, cuts=cuts, pct=species_pct(D, cuts), boot=boot_diff(D))
    D0, cuts0 = R['all neurons']['D'], R['all neurons']['cuts']; T = session_table(D0, cuts0)

    fig, ax = draft_grid(2, 3)
    panel_pooled(ax[0], D0, cuts0)
    panel_hist(ax[1], D0, cuts0)
    tests = panel_sessions(ax[2], T)
    ks = panel_ecdf(ax[3], D0, cuts0)
    panel_robust(ax[4], R)
    fits = panel_link(ax[5], K)
    for ext in ('svg', 'png'): fig.savefig(FIG_DIR + 'master_index_draft.' + ext, dpi=400, facecolor='white')
    print('saved', FIG_DIR + 'master_index_draft.svg')

    # ── numbers ──
    rows = []
    for label, r in R.items():
        ci = np.percentile(r['boot'], [2.5, 97.5], axis=0)
        rows.append(dict(index=label, TD_cut=round(r['cuts'][0], 3), TI_cut=round(r['cuts'][1], 3),
                         mouse_pct_TD=round(r['pct'][MOUSE]['TD'], 1), fef_pct_TD=round(r['pct'][FEF]['TD'], 1), diff_TD_ci=f'[{ci[0, 0]:+.1f}, {ci[1, 0]:+.1f}]',
                         mouse_pct_TI=round(r['pct'][MOUSE]['TI'], 1), fef_pct_TI=round(r['pct'][FEF]['TI'], 1), diff_TI_ci=f'[{ci[0, 1]:+.1f}, {ci[1, 1]:+.1f}]'))
    S = pd.DataFrame(rows); S.to_csv(RES_DIR + 'summary.csv', index=False); T.to_csv(RES_DIR + 'session_table.csv', index=False)
    pd.set_option('display.width', 250); print(S.to_string(index=False))
    print('\nreliability of the all-trial index:', {SP[k]: {a: round(b, 3) for a, b in v.items()} for k, v in rel.items()})
    print('sessions with >=', MIN_NEURONS, 'neurons:', T.groupby('dataset').size().to_dict())
    print('per session, mean ± SEM:'); print(T.groupby('dataset')[['pct_TD', 'pct_TI']].agg(['mean', 'sem', 'median']).round(1).to_string())
    print('per animal:'); print(T.groupby(['dataset', 'animal'])[['pct_TD', 'pct_TI']].agg(['mean', 'count']).round(1).to_string())
    print('Mann-Whitney over sessions:', {k: f'{v:.2g}' for k, v in tests.items()}, '| KS over neurons: D =', round(ks.statistic, 3), 'p =', f'{ks.pvalue:.2g}')
    print('link panel:', {SP[k]: f'slope per +10 % TI {10 * f.slope:+.3f}, r = {f.rvalue:.2f}, p = {f.pvalue:.2g}, n = {int((K.dataset == k).sum())}' for k, f in fits.items()})
    import statsmodels.formula.api as smf
    for lab, r in (('all neurons', R['all neurons']),):
        Ts = session_table(r['D'], r['cuts']); Ts['fef'] = (Ts.dataset == FEF).astype(int)
        for col in ('pct_TD', 'pct_TI'):
            mm = smf.mixedlm(f'{col} ~ fef', Ts, groups=Ts.animal).fit(reml=True)
            print(f'mixed model, animal as random intercept ({lab}): {col} monkey − mouse = {mm.params["fef"]:+.1f} [{mm.conf_int().loc["fef", 0]:+.1f}, {mm.conf_int().loc["fef", 1]:+.1f}], p = {mm.pvalues["fef"]:.2g}; sessions {Ts.groupby("dataset").size().to_dict()}')
    K['fef'] = (K.dataset == FEF).astype(int); K['ti_c'] = K.pct_TI - 20
    ol = smf.ols('across_cd ~ ti_c * fef', K).fit(); print('link, across ~ %TI x species (centred at 20 % TI):', {k: f'{v:+.4f} (p = {ol.pvalues[k]:.2g})' for k, v in ol.params.items()})
    tm = R['tuning matched']['D']; m = tm.dataset == MOUSE
    print('tuning match: effective mouse n =', round(tm.w[m].sum() ** 2 / (tm.w[m] ** 2).sum()), '| weighted mouse wmax median', round(wquantile(tm.wmax[m], tm.w[m], .5), 3), 'vs FEF', round(tm.wmax[~m].median(), 3))


if __name__ == '__main__':
    main()
