"""Writes analysis/notebooks/Sandbox_TI_TD.ipynb. Re-run after editing the cells below. All figure code is in the notebook; one plot type per cell."""
import json, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
cells = []
md = lambda s: cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))
code = lambda s: cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n')))

md(r'''
# Sandbox — from choice neurons to TI / TD and everything that follows

A test bench for the TI / TD story. One dataset (the paper's GLM choice / direction neurons, fig3f window), one settings block, one
cache keyed by the settings. Sections 3-8 all read the same label table, so a change to how the index is computed (section 3)
propagates to every later section. Sections:

1. load all choice neurons (mouse PPC, macaque FEF)
2. within- and across-task choice decoding from all of them (projection histograms, cosine, accuracy; Fig2 style)
3. the per-neuron index and the TI / Int / TD labels, with the variants selectable in `S`
4. session heterogeneity: across-task accuracy vs % TI / % TD in the session (Fig3 i-j style)
5. decoding from TI-only / random / TD-only populations (Fig4 a-b)
6. mixing TI or TD into a 10-neuron decoder (Fig4 c-d)
7. task identity and XOR from TI-only / random / TD-only populations (Fig7 decoders)
8. change in each decoded variable after removing TI / Int / TD / random neurons (Fig7 d, f)

Data, index, decoders and runners live in `analysis/sandbox/sandbox.py`. **Every figure is drawn by code in this notebook**; each plot
function says which paper notebook cell it was ported from. Results go to `analysis/sandbox/cache/<settings hash>/`, figures to
`figures/sandbox/<settings hash>/`. The paper cache and the paper figure folders are never written.
''')
md(r'''
## Settings — change here, then run everything below
''')
code(r'''
import os, sys
ROOT = os.path.abspath(os.path.join(os.getcwd(), '..', '..'))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
from analysis.sandbox import sandbox as sb
import importlib; importlib.reload(sb)

S = sb.settings(
    mode='fast',                      # 'fast': 2 trial splits, few draws (about a minute for the whole notebook) | 'full': the paper's 10 splits and draw counts
    sn_method='fast',                 # per-neuron decoder: 'fast' (threshold) | 'linearsvc' (the Fig3f SVM; roughly 50x slower)
    sn_weights=None,                  # None | 'ipw' (inverse-propensity weights over stimulus x choice, mouse only)
    gate=None,                        # None | ('wmax', 0.55) best-task accuracy | ('shuffle', 0.05) label-shuffle test per neuron
    index='snCCGP',                   # 'snCCGP' | 'contribution' (d1 x d2, the neuron's share of the cosine between the two tasks' coding directions)
    rule=('bins', {'Mouse PPC — choice': 2, 'Macaque FEF — hemifield': 1}),   # TD = lowest k bins, TI = highest k bins | ('quartiles', 0.25, 0.25) | ('fixed', 0.45, 0.60)
    n_bins={'Mouse PPC — choice': 10, 'Macaque FEF — hemifield': 5},           # equal-count bins of the index, per species (sections 3 and 9)
    norm='zctx',                      # population decoder: 'zctx' (per-task z-score) | 'raw'
    axis='meandiff',                  # 'meandiff' | 'dprime'
    min_units=6,                      # floor for size-matched populations (sections 5, 7) and lesions (8)
    n_per_bin={'Mouse PPC — choice': 10, 'Macaque FEF — hemifield': 6},        # neurons drawn per index bin in section 9 (and its random reference)
)
fig_dir = os.path.join(ROOT, 'figures', 'sandbox', sb.shash(S, sb.DEC_KEYS), '')
sb.describe(S)
''')
md(r'''
## 1. Load all choice neurons

Mouse: GLM choice class (choice x position and turn-onset kernels, FDE > 0.10), fig3f window, all trials (correct and error),
two-photon sessions. Macaque: GLM direction class on QC-passed units, counts ±50 ms around movement onset, saccade and pursuit
trials, hemifield as the decoded variable. This is `setup_population.py`, the paper's single definition of the neuron group; it prints
the neuron accounting table.
''')
code(r'''
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.lines import Line2D
from scipy import stats
from scipy.stats import linregress
sb.init(fig_dir); globals().update({k: v for k, v in sb.NS.items() if not k.startswith('__')})   # SESS_OF, PANEL_SIZE, MK_MARK, wsr, _save, ...
rcParams['figure.dpi'] = 150                        # inline preview; saved panels are SVG
pd.set_option('display.width', 250)
print({sb.SHORT[n]: f'{len(SESS)} sessions, {sum(len(e["group"]) for e in SESS.values()):,} neurons, median {np.median([len(e["group"]) for e in SESS.values()]):.0f} per session' for n, SESS in sb.SESS_OF.items()})
''')
md(r'''
### Plot style shared by every section (Fig3 / Fig4 colours and labels)
''')
code(r'''
CLS_COL = {'TI': '#1E86B5', 'TD': '#111111', 'Int': '#BBBBBB'}                        # blue / black / grey (Fig3 cell 18)
POP_ORDER = ('TD', 'random', 'TI'); POP_C = {'TI': CLS_COL['TI'], 'TD': CLS_COL['TD'], 'random': '#D9B44A'}   # Fig4 cell 6
SHORT = {'Mouse PPC — choice': 'Mouse PPC', 'Macaque FEF — hemifield': 'Macaque FEF'}
tag_of = lambda name: 'mouse' if 'Mouse' in name else 'fef'
pstr = lambda p: '***' if p < .001 else ('**' if p < .01 else ('*' if p < .05 else f'p={p:.2f}'))
stars = lambda p: 'ns' if not p < .05 else ('***' if p < .001 else ('**' if p < .01 else '*'))
_ptxt = lambda p: 'n/a' if not np.isfinite(p) else ('p < 0.001' if p < 0.001 else f'p = {p:.3f}')

def _paired_bars(ax, a, b, names, title, test, chance, ylim=(0, 1.15), seed=0, ms_mean=5, ms_sess=3):
    """Fig2 cell 13 `plot_within_across` / cell 16 `plot_alignment`, restyled (Akhil, 2026-10-12): no bars; the mean ± SEM over sessions as a
    filled black circle, every session as a smaller open circle, thin grey paired lines, dashed chance, bracket with the paired test."""
    rng = np.random.default_rng(seed); a, b = np.asarray(a, float), np.asarray(b, float); x = np.array([0.0, 1.0])
    means = np.array([a.mean(), b.mean()]); sems = np.array([a.std(ddof=1), b.std(ddof=1)]) / np.sqrt(len(a)); jit = rng.normal(0, 0.04, len(a))
    for i in range(len(a)): ax.plot(x + jit[i], [a[i], b[i]], color='gray', lw=0.4, alpha=0.5, zorder=1)
    for xi, v in zip(x, (a, b)): ax.scatter(xi + jit, v, s=ms_sess ** 2, facecolor='white', edgecolor='black', lw=0.5, alpha=0.8, zorder=2)
    ax.errorbar(x, means, yerr=sems, fmt='o', ms=ms_mean, color='black', capsize=2, lw=1.0, zorder=4)
    if chance is not None: ax.axhline(chance, ls='--', color='black', lw=1, alpha=0.7, zorder=0)
    p = stats.ttest_rel(a, b).pvalue if test == 'ttest' else stats.wilcoxon(a, b).pvalue; y = max(a.max(), b.max()) + 0.05
    ax.plot([0, 0, 1, 1], [y - 0.01, y, y, y - 0.01], 'k-', lw=0.8); ax.text(0.5, y + 0.01, _ptxt(p), ha='center', va='bottom', fontsize=5)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=6); ax.set_xlim(-0.6, 1.6); ax.set_ylim(*ylim); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.tick_params(axis='both', labelsize=5); ax.set_title(title, fontsize=6)
    print(f'  {title}: {names[0]} {means[0]:.3f} ± {sems[0]:.3f}, {names[1]} {means[1]:.3f} ± {sems[1]:.3f}, diff {np.mean(b - a):+.3f}, {test} {_ptxt(p)}, n = {len(a)} sessions'.replace('\n', ' '))
''')
md(r'''
## 2. Within- and across-task choice decoding from all choice neurons

The sandbox decoder (coding direction = difference of class means on per-task z-scored activity, midpoint threshold; within = 5-fold
inside each task, across = train one task, test the other, both directions averaged), on every choice neuron of the session, all trials.
Three figures per species in the Fig2 style: single-trial projections on the coding direction (within and across), axis alignment
(cosine between the two tasks' coding directions against the split-half cosine inside a task), and the accuracies.
''')
code(r'''
T2, PR = sb.all_neurons(S)
T2.groupby('dataset')[['n_neurons', 'within_cd', 'across_cd', 'cos_cd', 'cos_within', 'cos_across']].agg(['mean', 'sem']).round(3)
''')
code(r'''
def plot_all_projections(PR, fname='s2_projection_hist', n_edges=21, xlim_pct=99.5):
    """Fig2 cell 9 `pg_plot_hist_within_across` with pooled data: single-trial projections on the coding direction, within (held-out) and across
    (frozen rule of the other task), all sessions pooled, red = right / blue = left."""
    for name, D in PR.items():
        lim = 1.05 * np.nanpercentile(np.abs(np.concatenate([D[k][0] for k in D])), xlim_pct); edges = np.linspace(-lim, lim, n_edges); ctr = .5 * (edges[1:] + edges[:-1]); wd = edges[1] - edges[0]
        fig, axs = plt.subplots(1, 2, figsize=(2.9, 1.15), sharey=True); ymax = 0
        for ax, key, title in zip(axs, ('within', 'across'), ('Within task', 'Across task')):
            p, lab = np.clip(D[key][0], -lim, lim), D[key][1]; ok = np.isfinite(p); p, lab = p[ok], lab[ok]; acc = float(((p > 0) == lab).mean())
            for v, colr, cname in ((1, 'red', 'Right'), (0, 'blue', 'Left')):
                n, _ = np.histogram(p[lab == v], bins=edges); ax.bar(ctr, n, width=wd, color=colr, alpha=0.45, lw=0, label=cname); ax.step(edges, np.r_[n, n[-1]], where='post', color=colr, lw=0.5); ymax = max(ymax, n.max())
                ax.plot(p[lab == v].mean(), 0, marker='^', color=colr, ms=3, clip_on=False, zorder=5)
            ax.axvline(0, color='black', ls='--', lw=0.8); ax.set_title(title, fontsize=6); ax.text(0.03, 0.97, f'{100 * acc:.0f}% correct\nn = {len(p):,}', transform=ax.transAxes, fontsize=4, va='top')
            ax.set_xlim(-2.5, 2.5); ax.set_xlabel('CD$_{choice}$ projection (a.u.)', fontsize=5); ax.tick_params(labelsize=5)
        axs[0].set_ylim(0, 1.15 * ymax); axs[0].set_ylabel('Trials', fontsize=6); axs[0].legend(fontsize=4, frameon=False, loc='upper right')
        plt.tight_layout(); _save(fig, f'{fname}_{tag_of(name)}'); print(f'  {SHORT[name]}: saved {fname}_{tag_of(name)}.svg')

plot_all_projections(PR)
''')
code(r'''
def plot_all_alignment(T, fname='s2_axis_alignment_both'):
    """Fig2 cell 16: cosine between the two tasks' coding directions against the split-half cosine within a task."""
    fig, axs = plt.subplots(1, 2, figsize=(2.9, 1.15))
    for ax, (name, d) in zip(axs, T.groupby('dataset', sort=False)):
        _paired_bars(ax, d.cos_within, d.cos_across, ('Within\n(split-half)', 'Across'), SHORT[name], 'wilcoxon', None)
        print(f'    shuffle cosine {d.cos_shuffle.mean():+.3f}; full-data cos(CD_1, CD_2) {d.cos_cd.mean():.3f}')
    axs[0].set_ylabel('Axis alignment (cosine)', fontsize=6); axs[1].set_yticklabels([]); plt.tight_layout(w_pad=1.0); _save(fig, fname)

plot_all_alignment(T2)
''')
code(r'''
def plot_all_accuracy(T, fname='s2_decoding_within_across_both'):
    """Fig2 cell 13: within vs across accuracy, mouse and macaque side by side. Paired Wilcoxon for both species (the paper's Fig2 used a t-test for the mouse; every later figure uses Wilcoxon)."""
    fig, axs = plt.subplots(1, 2, figsize=(2, 1.3))
    for ax, (name, d) in zip(axs, T.groupby('dataset', sort=False)):
        _paired_bars(ax, d.within_cd, d.across_cd, ('Within\ntask', 'Across\ntask'), SHORT[name], 'wilcoxon', 0.5)
    axs[0].set_ylabel('Decoding accuracy', fontsize=6); axs[1].set_yticklabels([]); plt.tight_layout(w_pad=1.0); _save(fig, fname)

plot_all_accuracy(T2)
''')
md(r'''
## 3. The per-neuron index and the TI / Int / TD labels

For every neuron: within-task accuracy in each task (`w1`, `w2`), snCCGP (train one task, test the other, one neuron), the signed
contribution index (d1 x d2), and the shuffle p value when that gate is on. Computed on all trials (for the histogram) and on each half
of every trial split (for the decoding sections, which always pair labels from one half with trials of the other).

The index is cut into equal-count bins (`n_bins` per species, pooled over sessions, per split and half) and the classes come from the
bins: with `rule=('bins', ...)` TD is the lowest k bins and TI the highest k (2 of 10 in the mouse, 1 of 5 in the FEF), so the
histogram colouring, the bin-by-bin decoding of section 9 and sections 4-8 use one and the same assignment. Dotted lines on the
histogram mark every bin edge. Variants are set in `S` above: `sn_method`, `sn_weights`, `gate`, `index`, `rule`, `n_bins`. The summary table says what the TD tail is made of
(best-task accuracy >= 0.55 in both tasks / one task / neither) and the reliability table says how well the classes reproduce between
the two halves of a split (chance = the class proportion).
''')
code(r'''
L = sb.label_table(S)
display(sb.label_summary(L, S))
display(sb.label_reliability(L, S))
''')
code(r'''
HIST_DENSITY = True          # False = number of neurons (the paper's panel); True = density, both species on one y scale

def plot_index_hist(L, S, fname='s3_index_hist', bin_w=0.04, density=False, share_y=True):
    """Fig3 cell 18 (`snccgp_hist_neurons_cls_*`): stacked histogram of the index on all trials, TD / Int / TI, bins aligned to the cuts, median dotted.
    Thin dotted lines = the edges of the equal-count index bins the classes come from.
    density=False: y = number of neurons (the paper). density=True: y = neurons per unit of the index, divided by the total, so the bar AREA is the
    fraction of neurons in the bin (areas sum to 1) and the two species share one scale; share_y then gives both panels the same y range."""
    panels, ymax = [], 0
    for name, d in L[L.half == 'all'].groupby('dataset', sort=False):
        d = d[d.cls != 'out']; td_cut, ti_cut = float(d.cut_lo.iloc[0]), float(d.cut_hi.iloc[0])
        edges = d.groupby('bin')[S['index']].max().values[:-1]
        if S['index'] == 'snCCGP': lo, hi, w = .2, 1.0, bin_w
        else: lo, hi = float(d[S['index']].quantile(.002)), float(d[S['index']].quantile(.998)); w = (hi - lo) / 20
        below = np.linspace(lo, td_cut, max(int(round((td_cut - lo) / w)), 1) + 1); mid = np.linspace(td_cut, ti_cut, max(int(round((ti_cut - td_cut) / w)), 1) + 1)
        above = np.linspace(ti_cut, hi, max(int(round((hi - ti_cut) / w)), 1) + 1); bins = np.unique(np.concatenate([below, mid, above]))
        fig, ax = plt.subplots(figsize=PANEL_SIZE); order = ('TD', 'Int', 'TI')
        x = [d.loc[d.cls == c, S['index']].clip(lo, hi).values for c in order]
        n, _, _ = ax.hist(x, bins=bins, stacked=True, density=density, edgecolor='none', alpha=.3, color=[CLS_COL[c] for c in order], label=[f'{c} (n = {len(a):,})' for c, a in zip(order, x)])
        ymax = max(ymax, float(np.max(n)))
        for e_ in edges: ax.axvline(e_, color='#888888', lw=.4, ls=':', zorder=0)
        ax.axvline(float(np.nanmedian(d[S['index']])), color='k', lw=.6, ls=':'); ax.set_xlim(lo, hi)
        ax.set_xlabel('snCCGP (choice)' if S['index'] == 'snCCGP' else 'contribution to across-task CD (d1 x d2)')
        ax.set_ylabel('Density (neurons per unit index)' if density else '# neurons', fontsize=6 if density else None)
        ax.legend(frameon=False, fontsize=5, loc='upper left'); panels.append((fig, ax, f'{fname}{"_density" if density else ""}_{tag_of(name)}'))
    for fig, ax, name in panels:
        if density and share_y: ax.set_ylim(0, 1.08 * ymax)
        _save(fig, name)

plot_index_hist(L, S, density=HIST_DENSITY)
''')
md(r'''
## 4. Session heterogeneity: across-task accuracy vs % TI / % TD

Two designs. `neuron_split` (Fig3 i-j, non-circular): the neurons of a session are split in half; % TI and % TD are counted on one half,
the decoder uses the other half, on the decode trial half; both ways, several splits, averaged. `session`: % of all the session's
neurons vs decoding from all of them (circular through the neuron count, but the plain version of the question).
''')
code(r'''
H = sb.heterogeneity(L, S)
''')
code(r'''
def plot_heterogeneity(D, ycol='across_cd', ylab='Across-task decoding acc.', design='neuron_split', fname='s4_heldout', chance=.5, ylim=(0.4, 1.05), alpha=.6):
    """Fig3 cell 23 `plot_noncirc_metric`: one panel per (species, % TI | % TD); dots = sessions (FEF: circles monkey S, squares monkey Y), line = fit."""
    rows = []
    for name, d in D[D.design == design].groupby('dataset', sort=False):
        for xcol, cls in (('pct_TI', 'TI'), ('pct_TD', 'TD')):
            gg = d[np.isfinite(d[ycol]) & np.isfinite(d[xcol])]; c = CLS_COL[cls]; fig, ax = plt.subplots(figsize=PANEL_SIZE)
            sl, ic, r, p, se = linregress(gg[xcol], gg[ycol])
            if 'FEF' in name:
                for mk in ('S', 'Y'): m = gg.animal == mk; ax.scatter(gg.loc[m, xcol], gg.loc[m, ycol], s=12, color=c, marker=MK_MARK[mk], alpha=alpha, lw=0)
            else: ax.scatter(gg[xcol], gg[ycol], s=12, color=c, alpha=alpha, lw=0)
            xl = np.linspace(gg[xcol].min(), gg[xcol].max(), 50); ax.plot(xl, ic + sl * xl, color=c, lw=1.1)
            if chance is not None: ax.axhline(chance, color='k', ls='--', lw=.6)
            ax.text(.03, .97, f'slope {10 * sl:+.3f}\nr = {r:+.2f}, ' + ('p < 0.001' if p < .001 else f'p = {p:.2g}'), transform=ax.transAxes, ha='left', va='top', fontsize=5.5)
            if ylim is not None: ax.set_ylim(*ylim)
            ax.set_xlim(0, 50); ax.set_xlabel(f'% choice neurons - {cls}'); ax.set_ylabel(ylab, fontsize=6); _save(fig, f'{fname}_{ycol}_{tag_of(name)}_{cls}')
            rows.append(dict(dataset=SHORT[name], design=design, x=xcol, y=ycol, n=len(gg), slope_per10=10 * sl, r=r, p=p))
    return pd.DataFrame(rows)

ST4 = pd.concat([plot_heterogeneity(H, 'across_cd', 'Across-task decoding acc.', design='neuron_split'),
                 plot_heterogeneity(H, 'within_cd', 'Within-task decoding acc.', design='neuron_split')])
display(ST4.round(3))
''')
code(r'''
# the plain session dial (circular through the neuron count)
display(plot_heterogeneity(H, 'across_cd', 'Across-task decoding acc.', design='session', fname='s4_session').round(3))
''')
md(r'''
## 5. Decoding from TI-only, random or TD-only neurons

Size-matched populations (n = the smaller of the session's TI and TD counts, at least 6), labels from one trial half, decoding on the
other, within and across task. 'random' draws from every neuron that passed the gate.
''')
code(r'''
C5 = sb.three_point(L, S)
display(sb.three_point_stats(C5).round(4))
''')
code(r'''
def plot_three_point(C, fname='s5_comp3', alpha=.5, order=POP_ORDER, colors=None, ycols=(('across_cd', 'Across-task decoding acc.'), ('within_cd', 'Within-task decoding acc.')), xlabel='choice neurons used in decoder'):
    """Fig4 cell 6 `plot_three_point`: the same session decoded from a TD-only, random and TI-only population of matched size. Thin lines = sessions, dots = mean ± SEM."""
    colors = colors or POP_C
    for name, d in C.groupby('dataset', sort=False):
        W = d.pivot(index='sid', columns='pop', values=[y for y, _ in ycols]).dropna()
        for ycol, ylab in ycols:
            w = W[ycol][list(order)]; fig, ax = plt.subplots(figsize=PANEL_SIZE); x = np.arange(len(order))
            for _, r in w.iterrows(): ax.plot(x, r.values, color='#BBBBBB', lw=.5, alpha=alpha, zorder=1)
            for i, p in enumerate(order): ax.errorbar(i, w[p].mean(), yerr=w[p].sem(), fmt='o', ms=4.5, color=colors[p], capsize=2, lw=1.2, zorder=3)
            ax.axhline(.5, color='k', ls='--', lw=.6)
            ax.text(.03, .97, '\n'.join(f'{p} vs rand {pstr(wsr(w[p], w["random"]))}' for p in order if p != 'random'), transform=ax.transAxes, fontsize=5, va='top')
            ax.set_xticks(x); ax.set_xticklabels([f'{p} only' if p != 'random' else p for p in order], fontsize=6); ax.set_xlim(-.4, len(order) - .6); ax.set_ylim(.2, 1.02)
            ax.set_ylabel(ylab, fontsize=6); ax.set_xlabel(xlabel, fontsize=6); _save(fig, f'{fname}_{ycol}_{tag_of(name)}')

plot_three_point(C5)
''')
md(r'''
## 6. Mixing TI or TD into a 10-neuron decoder

k neurons from the class (0, 2, ... 10) plus 10 − k from the rest of the gated population; one slope per session.
''')
code(r'''
W6 = sb.sweep(L, S); SL6 = sb.sweep_slopes(W6)
display(sb.sweep_stats(SL6).round(4))
''')
code(r'''
def plot_sweep(W, SL, fname='s6_sweep', alpha=.35, min_sessions=5):
    """Fig4 cell 8 `plot_sweep`: accuracy vs % of a 10-neuron decoder that is TI (or TD). Thin lines = sessions, thick = mean ± SEM over sessions."""
    for (name, cls), d in W.groupby(['dataset', 'cls'], sort=False):
        c = CLS_COL[cls]; sl = SL[(SL.dataset == name) & (SL.cls == cls)]
        for ycol, ylab in (('across_cd', 'Across-task decoding acc.'), ('within_cd', 'Within-task decoding acc.')):
            fig, ax = plt.subplots(figsize=PANEL_SIZE)
            for _, g in d.groupby('sid'): ax.plot(g.pct, g[ycol], color=c, lw=.5, alpha=alpha, zorder=1)
            m = d.groupby('pct')[ycol].agg(['mean', 'sem', 'size']); m = m[m['size'] >= min_sessions]
            ax.errorbar(m.index, m['mean'], yerr=m['sem'], color=c, lw=1.4, marker='o', ms=3, capsize=1.5, zorder=3); ax.axhline(.5, color='k', ls='--', lw=.6)
            v = sl[f'slope_{ycol.split("_")[0]}']; ax.text(.03, .04, f'slope {v.mean():+.3f}\n{pstr(wsr(v))}', transform=ax.transAxes, fontsize=5, va='bottom')
            ax.set_xlim(-5, 105); ax.set_ylim(.3, 1.02); ax.set_xticks([0, 50, 100]); ax.set_xlabel(f'% {cls} in choice decoder', fontsize=6); ax.set_ylabel(ylab, fontsize=6)
            _save(fig, f'{fname}_{cls}_{ycol}_{tag_of(name)}')

plot_sweep(W6, SL6)
''')
md(r'''
## 7. Task identity and XOR from TI-only, random or TD-only neurons

Same size-matched populations as section 5. XOR = {T1-left, T2-right} vs {T1-right, T2-left}; task = {T1} vs {T2}. The Fig7 dichotomy
decoder: z-score over all trials (the per-task z-score removes the task difference), equal trials per condition, 5-fold. Plotted with
the section-5 three-point function.
''')
code(r'''
X7 = sb.xor_task(L, S)
display(X7.groupby(['dataset', 'pop'])[['xor', 'task', 'n_units']].agg(['mean', 'sem']).round(3))
''')
code(r'''
# same three-point function as section 5, on XOR and task
plot_three_point(X7, fname='s7_comp3', ycols=(('xor', 'XOR decoding acc.'), ('task', 'Task decoding acc.')))
''')
md(r'''
## 8. Change in each decoded variable after removing TI, Int, TD or random neurons

Whole choice population of the session, then every TI (TD) neuron removed, or the same number of random neurons, or the same number
of intermediate neurons. Four variables: choice within task, choice across task, XOR, task. Dots = sessions, change from the whole
population; stars = the lesion against its size-matched random lesion.
''')
code(r'''
S8 = sb.lesions(L, S)
display(sb.lesion_stats(S8).round(4))
''')
code(r'''
# ── Fig7 cell 5: settings and helpers shared by the two lesion figures ──
LES_C = {'all': '#777777', 'random': '#D9B449', 'TI': '#2186B5', 'Int': '#8C8C8C', 'TD': '#121313'}
LES_LABEL, LES_ORDER, PANELS = sb.LES_LABEL, sb.LES_ORDER, sb.PANELS          # (variable, label, filled marker); the stats table uses the same
YLIM_ACC, YTICKS_ACC = (0.35, 1.02), [0.5, 0.75, 1.0]; YLIM_DELTA, YTICKS_DELTA = (-0.25, 0.25), [-0.2, 0, 0.2]
AX_H, W_VAR, W_COL, GAP, DOT, DOT_ALPHA, TICK_FS = 0.78, 0.24, 0.14, 0.17, 3, 0.55, 5.5; PAD_L, PAD_B, PAD_T = 0.42, 0.42, 0.36
STYLE7 = {'font.family': 'Arial', 'svg.fonttype': 'none', 'font.size': 6.5, 'axes.labelsize': 6.5, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6, 'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6,
          'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.spines.right': False, 'axes.spines.top': False, 'legend.frameon': False}

def row_of_axes(widths, legend_w=0.0, gap=None):
    """Fig7 cell 5: one row of axes with the given widths (inches) and height AX_H."""
    gap = GAP if gap is None else gap; W = PAD_L + sum(widths) + gap * (len(widths) - 1) + legend_w + 0.05; H = PAD_B + AX_H + PAD_T
    fig = plt.figure(figsize=(W, H)); axs = []; x = PAD_L
    for w in widths: axs.append(fig.add_axes([x / W, PAD_B / H, w / W, AX_H / H])); x += w + gap
    return fig, axs

def species_label(fig, name): fig.text(0.02 / fig.get_figwidth(), 1 - 0.02 / fig.get_figheight(), SHORT[name].split()[0], fontsize=6.5, fontweight='bold', ha='left', va='top')

def dots(ax, x, v, color, filled, rng, width=.22, clip=False):
    """Fig7 cell 5: session dots with mean ± SEM."""
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    ax.scatter(x + rng.uniform(-width, width, len(v)), v, s=DOT, color=color, facecolor=color if filled else 'white', alpha=DOT_ALPHA, lw=.4, zorder=2, clip_on=clip)
    ax.errorbar(x, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), fmt='_', color='k', ms=5.5, mew=1.1, capsize=0, elinewidth=.8, zorder=3)

def choice_bracket(fig, ax0, ax1, x0, x1):
    f = lambda ax, x: fig.transFigure.inverted().transform(ax.transData.transform((x, 0)))[0]; y = (PAD_B - 0.20) / fig.get_figheight()
    fig.add_artist(Line2D([f(ax0, x0), f(ax1, x1)], [y, y], color='k', lw=.5)); fig.text((f(ax0, x0) + f(ax1, x1)) / 2, y - 0.02 / fig.get_figheight(), 'choice', ha='center', va='top', fontsize=TICK_FS)
''')
code(r'''
def plot_all_four(St, fname='s8_all_neurons'):
    """Fig7 cell 5 `plot_all_neurons`: whole choice population: choice within (open), across, XOR, task. One dot per session, mean ± SEM."""
    with plt.rc_context(STYLE7):
        for name in SESS_OF:
            xs = 1.3 * np.arange(len(PANELS)); rng = np.random.default_rng(0); fig, (ax,) = row_of_axes([W_VAR * len(PANELS)])
            for x, (v, lab, filled) in zip(xs, PANELS): dots(ax, x, sb.lesion_values(St, name, v)['all'], LES_C['all'], filled, rng)
            ax.axhline(.5, color='#555555', lw=.6, ls=':', zorder=0); ax.set_xticks(xs); ax.set_xticklabels([p[1] for p in PANELS], fontsize=TICK_FS); ax.set_xlim(xs[0] - .65, xs[-1] + .65)
            ax.set_ylim(*YLIM_ACC); ax.set_yticks(YTICKS_ACC); ax.set_ylabel('Decoding acc.'); ax.set_title('All choice neurons', fontsize=7, pad=11)
            choice_bracket(fig, ax, ax, xs[0] - .5, xs[1] + .5); species_label(fig, name)
            plt.savefig(fig_dir + f'{fname}_{tag_of(name)}.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.show()

plot_all_four(S8)
''')
code(r'''
def plot_lesion_change(St, fname='s8_lesion_change', test='random'):
    """Fig7 cell 7 `plot_lesion_change`: accuracy after the lesion minus the whole population, one dot per session; stars = the lesion against its
    size-matched random lesion (paired Wilcoxon), or against zero with test='zero'."""
    with plt.rc_context(STYLE7):
        for name in SESS_OF:
            fig, axs = row_of_axes([W_COL * len(LES_ORDER)] * len(PANELS), legend_w=0.62)
            for i, (ax, (v, lab, filled)) in enumerate(zip(axs, PANELS)):
                D, R = sb.lesion_values(St, name, v, 'd_all_'), sb.lesion_values(St, name, v, 'd_rand_'); rng = np.random.default_rng(1 + i)
                for j, k in enumerate(LES_ORDER):
                    dots(ax, j, D[k], LES_C[k], filled, rng, clip=True)
                    if test == 'zero': ax.text(j, 1.01, stars(wsr(D[k])), transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=5, color=LES_C[k])
                    elif k != 'random': ax.text(j, 1.01, stars(wsr(R[k])), transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=5, color=LES_C[k])
                ax.axhline(0, color='k', lw=.6, ls='--', zorder=0); ax.set_xticks([(len(LES_ORDER) - 1) / 2]); ax.set_xticklabels([lab], fontsize=TICK_FS); ax.tick_params(axis='x', length=0, pad=6)
                ax.set_xlim(-.7, len(LES_ORDER) - .3); ax.set_ylim(*YLIM_DELTA); ax.set_yticks(YTICKS_DELTA)
                if i == 0: ax.set_ylabel('Δ decoding acc.')
                else: ax.set_yticklabels([])
            choice_bracket(fig, axs[0], axs[1], -.5, len(LES_ORDER) - .5)
            h = [Line2D([], [], marker='o', ls='', color=LES_C[k], ms=3, label=LES_LABEL[k]) for k in LES_ORDER]; b = axs[-1].get_position()
            fig.legend(handles=h, loc='center left', bbox_to_anchor=(b.x1 + 0.06 / fig.get_figwidth(), b.y0 + b.height / 2), fontsize=5.5, handletextpad=.1, labelspacing=.35, borderpad=0, borderaxespad=0)
            species_label(fig, name); b0, b1 = axs[0].get_position(), axs[-1].get_position()
            fig.text((b0.x0 + b1.x1) / 2, b0.y1 + 0.13 / fig.get_figheight(), 'Change after lesion', ha='center', va='bottom', fontsize=7)
            plt.savefig(fig_dir + f'{fname}_{tag_of(name)}.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.show()

plot_lesion_change(S8)
''')
md(r'''
## 9. Decoding along the index: every variable from the neurons of one bin

The continuous version of sections 5 and 7, on the same bins the classes come from (`n_bins` in `S`: 10 in the mouse, 5 in the FEF,
where a session has only 3 neurons per decile). From each bin `n_per_bin` neurons are drawn (10 mouse, 6 FEF, several draws) and the
four variables are decoded on the other trial half; "random" draws the same number from the whole gated population. A session contributes a bin only when it has at least that many neurons in it. The first table says
what the neurons in each bin look like; the stats give the per-session rank correlation of each variable with the bin.
''')
code(r'''
B9 = sb.index_bins(L, S)
display(sb.bin_neuron_table(L, S))
display(sb.bin_stats(B9).round(3))
''')
code(r'''
def plot_bins(B, fname='s9_bins', alpha=.3, min_sessions=5, variables=(('within', 'Within-task choice acc.'), ('across', 'Across-task choice acc.'), ('xor', 'XOR acc.'), ('task', 'Task acc.'))):
    """Fig4 cell 8 `plot_sweep` look, one panel per variable: accuracy vs index bin. Thin lines = sessions, dots = mean ± SEM over sessions
    (bins with >= min_sessions sessions), dashed grey = random draw of the same size, dotted = chance. Text = mean per-session rank correlation with the bin."""
    for name, d in B.groupby('dataset', sort=False):
        nb = int(d.bin.max()); fig, axs = plt.subplots(1, len(variables), figsize=(PANEL_SIZE[0] * len(variables), PANEL_SIZE[1]))
        for ax, (v, ylab) in zip(axs, variables):
            db = d[d.bin > 0]
            for _, g in db.groupby('sid'): ax.plot(g.bin, g[v], color='#BBBBBB', lw=.5, alpha=alpha, zorder=1)
            m = db.groupby('bin')[v].agg(['mean', 'sem', 'size']); m = m[m['size'] >= min_sessions]
            ax.errorbar(m.index, m['mean'], yerr=m['sem'], color='k', lw=1.4, marker='o', ms=3, capsize=1.5, zorder=3)
            ax.axhline(d[d.bin == 0][v].mean(), color='#D9B44A', ls='--', lw=1.0, zorder=2); ax.axhline(.5, color='k', ls=':', lw=.6)
            rho = [stats.spearmanr(g.bin, g[v]).correlation for _, g in db.groupby('sid') if len(g) >= 4 and g[v].std() > 0]
            ax.text(.03, .04, f'rho {np.mean(rho):+.2f} {pstr(wsr(rho))}', transform=ax.transAxes, fontsize=5, va='bottom')
            ax.set_xlim(.4, nb + .6); ax.set_xticks([1, nb]); ax.set_xticklabels(['TD end', 'TI end'], fontsize=6); ax.set_ylim(.3, 1.02)
            ax.set_xlabel(f'index bin (1 - {nb})', fontsize=6); ax.set_ylabel(ylab, fontsize=6)
        fig.suptitle(f'{SHORT[name]}: {S["n_per_bin"][name]} neurons per bin, dashed = random of the same size', fontsize=6)
        plt.tight_layout(); _save(fig, f'{fname}_{tag_of(name)}')

plot_bins(B9)
''')
md(r'''
## 10. Same analyses under the quartile definition, side by side

The bin definition above (TD = lowest 20 %, TI = highest 20 %) against the paper's quartiles (25 % / 25 %), everything else equal: the
three-point populations of section 5 and the lesions of section 8. Both come from the cache, so this costs nothing once each has run.
''')
code(r'''
S_Q = sb.settings(**{**{k: S[k] for k in sb.DEFAULTS if k not in ('splits', 'draws_cls')}, 'rule': ('quartiles', 0.25, 0.25)})
L_Q = sb.label_table(S_Q, verbose=False)
rows = []
for lab, (S_, L_) in {'bins (20 % / 20 %)': (S, L), 'quartiles (25 % / 25 %)': (S_Q, L_Q)}.items():
    t = sb.three_point_stats(sb.three_point(L_, S_)); t.insert(0, 'definition', lab); rows.append(t[['definition', 'dataset', 'y', 'n', 'TD', 'random', 'TI', 'p_TD_random', 'p_TI_random']])
display(pd.concat(rows).sort_values(['dataset', 'y', 'definition']).round(4).reset_index(drop=True))
rows = []
for lab, (S_, L_) in {'bins (20 % / 20 %)': (S, L), 'quartiles (25 % / 25 %)': (S_Q, L_Q)}.items():
    t = sb.lesion_stats(sb.lesions(L_, S_)); t = t[t.lesion.isin(['− TI', '− TD'])]; t.insert(0, 'definition', lab); rows.append(t[['definition', 'species', 'variable', 'lesion', 'n_sessions', 'change', 'vs_random', 'p', 'stars']])
display(pd.concat(rows).sort_values(['species', 'variable', 'lesion', 'definition']).round(4).reset_index(drop=True))
''')
md(r'''
## Notes

- Every table above is cached under the settings hash; change a setting and only the affected sections recompute. Delete a folder in
  `analysis/sandbox/cache/` to force a rerun.
- To compare two settings side by side, build a second `S2 = sb.settings(...)`, a second `L2 = sb.label_table(S2)`, and call the same
  functions with `(L2, S2)`; set `fig_dir` accordingly so figures from both land in their own `figures/sandbox/<hash>/` folder.
- `mode='full'` reproduces the paper's split and draw counts (the labels then match Fig4's cached `comp_labels_*` files when the
  other settings are the defaults).
''')
nb = dict(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, nbformat=4, nbformat_minor=5)
out = os.path.join(ROOT, 'analysis', 'notebooks', 'Sandbox_TI_TD.ipynb')
json.dump(nb, open(out, 'w'), indent=1); print('wrote', out)