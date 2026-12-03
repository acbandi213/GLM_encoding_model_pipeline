#!/usr/bin/env python
"""Builds analysis/notebooks/old/TI_TD_noise_correlations.ipynb (standalone; no model fits).

    python analysis/build_ti_td_noise_corr_notebook.py
    jupyter nbconvert --to notebook --execute --inplace analysis/notebooks/old/TI_TD_noise_correlations.ipynb
"""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'notebooks', 'old', 'TI_TD_noise_correlations.ipynb')   # working notebooks live in notebooks/old/
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))

md(r"""
# TI / TD noise correlations — mouse PPC and macaque FEF

**Question.** Do task-invariant (TI) and task-dependent (TD) neurons behave as ensembles — do two TI neurons fluctuate
together, trial by trial, more than a TI and a TD neuron do? And do two TD neurons?

**Method (no model is fitted here).** The base encoding model of every session is already on disk. Its prediction is rebuilt
exactly from the saved weights and subtracted from each neuron's activity. The **residual** is what the task variables
(stimulus, choice/direction, movement, position, reward …) do not explain. The **noise correlation** of a pair is the
correlation of their residuals. It is computed three ways:

* `r_frame` — over all imaging frames / 40-ms bins (the timescale of the coupling GLM);
* `r_frame_test` — the same on held-out frames only (frames the base model was never fitted to);
* `r_trial` — residuals summed within each trial, condition means removed, correlated over trials (the classic
  spike-count correlation, slow shared fluctuations).

Pairs are always within one simultaneously recorded population (mouse: one session/FOV; FEF: one probe = one hemisphere).
Classes are the `Updated_Figure_4` snCCGP quartiles within the Choice (mouse) / Direction (FEF) class.

**Ensemble prediction.** Same-class pairs (TI–TI, TD–TD) more correlated than mixed pairs (TI–TD).
""")

code(r"""
import os, sys, pickle, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.stats import wilcoxon
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
ROOT = os.path.abspath('.')
while not os.path.isdir(os.path.join(ROOT, 'core')): ROOT = os.path.dirname(ROOT)   # repo root, wherever this notebook sits
if ROOT not in sys.path: sys.path.insert(0, ROOT)
import analysis.ti_td_noise_corr as NC
# ── Plot style (as in Figure_3_analysis_plots.ipynb) ───────────────────────
rcParams['font.family']       = 'Arial'
rcParams['axes.spines.right'] = False
rcParams['axes.spines.top']   = False
rcParams['axes.labelsize']    = 7
rcParams['xtick.labelsize']   = 7
rcParams['ytick.labelsize']   = 7
rcParams['figure.dpi']        = 800
PAIR_COL = {'TI–TI': '#333333', 'TI–TD': '#D9B44A', 'TD–TD': '#A0A0A0'}
PAIRS3 = ['TI–TI', 'TI–TD', 'TD–TD']
SPECIES = {'mouse': 'Mouse PPC', 'fef': 'Macaque FEF'}
NEAR = {'mouse': 20, 'fef': 100}      # "near" pairs: < 20 px between ROI centres / < 100 um along the probe
fig_dir = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/figures/ti_td_noise_corr/'
os.makedirs(fig_dir, exist_ok=True)
pstr = lambda p: '***' if p < .001 else ('**' if p < .01 else ('*' if p < .05 else f'p={p:.2f}'))
""")

code(r"""
P, MATS = {}, {}
for sp in SPECIES:
    P[sp] = NC.build(sp)                                   # cached; computes from the saved base fits if missing
    with open(os.path.join(NC.CACHE, f'{sp}_matrices.pkl'), 'rb') as f: MATS[sp] = pickle.load(f)
    p = P[sp]
    print(f'{SPECIES[sp]}: {p.unit.nunique()} sessions/probes, {p.animal.nunique()} animals, {len(p):,} pairs | ' +
          ', '.join(f'{k} {int((p.pair == k).sum()):,}' for k in PAIRS3) +
          f' | trials per session median {p.groupby("unit").n_trials.first().median():.0f} | distance known for {p.dist.notna().mean()*100:.0f}% of pairs')
""")

md(r"""
## 1. What the raw data look like: one population's residual-correlation matrix
Neurons are sorted TI → Int → TD and, inside each class, by snCCGP. Each pixel is the noise correlation of one pair
(frame-level). An ensemble shows up as a warm block on the diagonal; two ensembles as two warm blocks with a cooler
off-diagonal block between them.
""")

code(r"""
def example_unit(sp):
    n = {k: min((m['cls'] == 'TI').sum(), (m['cls'] == 'TD').sum()) for k, m in MATS[sp].items()}
    return max(n, key=n.get)

fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.2))
for ax, sp in zip(axes, SPECIES):
    u = example_unit(sp); m = MATS[sp][u]
    order = np.lexsort((-m['snCCGP'], pd.Categorical(m['cls'], ['TI', 'Int', 'TD']).codes))
    R = m['r_frame'][np.ix_(order, order)].copy(); np.fill_diagonal(R, np.nan)
    v = np.nanpercentile(np.abs(R), 97)
    im = ax.imshow(R, cmap='RdBu_r', vmin=-v, vmax=v, interpolation='nearest')
    edges = np.cumsum([(m['cls'] == c).sum() for c in ('TI', 'Int', 'TD')])
    for e in edges[:-1]: ax.axhline(e - .5, color='k', lw=.5); ax.axvline(e - .5, color='k', lw=.5)
    mids = np.r_[0, edges[:-1]] + np.diff(np.r_[0, edges]) / 2
    ax.set_xticks(mids); ax.set_xticklabels(['TI', 'Int', 'TD']); ax.set_yticks(mids); ax.set_yticklabels(['TI', 'Int', 'TD'])
    ax.set_title(f'{SPECIES[sp]}\n{u}', fontsize=6)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.ax.tick_params(labelsize=5); cb.set_label('noise corr.', fontsize=6)
fig.tight_layout()
plt.savefig(fig_dir + 'example_matrices.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

md(r"""
## 2. Every pair: distribution of noise correlations by pair type
Pooled over all sessions / probes. Curves shifted to the right = more positively correlated pairs.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(4.4, 1.8))
for ax, sp in zip(axes, SPECIES):
    p = P[sp]; lo, hi = np.nanpercentile(p.r_frame, [1, 99])
    for k in PAIRS3:
        v = np.sort(p.loc[p.pair == k, 'r_frame'].dropna().values)
        ax.plot(v, np.linspace(0, 1, len(v)), color=PAIR_COL[k], lw=1, label=f'{k} (median {np.median(v):+.3f})')
    ax.axvline(0, color='#555555', lw=.6, ls=':'); ax.set_xlim(lo, hi)
    ax.set_xlabel('Noise correlation (frame-level)'); ax.set_title(SPECIES[sp], fontsize=7); ax.legend(fontsize=4.5, frameon=False, loc='lower right')
axes[0].set_ylabel('Cumulative fraction of pairs')
fig.tight_layout()
plt.savefig(fig_dir + 'pair_distributions.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

md(r"""
## 3. Per session / probe: mean noise correlation of each pair type
One dot = one session (mouse) or one probe (FEF) with at least `MIN_N` neurons of each class. Statistics are across
sessions/probes (Wilcoxon signed-rank). **Ensemble index** = mean of the two same-class types − the mixed type.
""")

code(r"""
MIN_N = {'mouse': 5, 'fef': 3}

def session_means(p, col, sp, max_near=None):
    q = p[p.pair.isin(PAIRS3)]
    if max_near is not None: q = q[~(q.dist < max_near)]
    ncls = pd.concat([p[['unit', 'neuron_i', 'cls_i']].set_axis(['unit', 'n', 'c'], axis=1),
                      p[['unit', 'neuron_j', 'cls_j']].set_axis(['unit', 'n', 'c'], axis=1)]).drop_duplicates().groupby(['unit', 'c']).size().unstack(fill_value=0)
    ok = ncls.index[(ncls.get('TI', 0) >= MIN_N[sp]) & (ncls.get('TD', 0) >= MIN_N[sp])]
    s = q[q.unit.isin(ok)].groupby(['unit', 'animal', 'pair'])[col].mean().unstack('pair').dropna().reset_index()
    s['index'] = (s['TI–TI'] + s['TD–TD']) / 2 - s['TI–TD']
    return s

SESS = {}
for col, lab in (('r_frame', 'frame-level'), ('r_trial', 'trial-level')):
    fig, axes = plt.subplots(1, 2, figsize=(3.6, 1.7)); rng = np.random.default_rng(1)
    for ax, sp in zip(axes, SPECIES):
        s = SESS[(sp, col)] = session_means(P[sp], col, sp)
        for xi, k in enumerate(PAIRS3):
            v = s[k].values
            ax.bar(xi, v.mean(), yerr=v.std() / np.sqrt(len(v)), width=0.6, color=PAIR_COL[k], alpha=0.85,
                   error_kw=dict(elinewidth=1, capsize=3, ecolor='#333333'), zorder=2)
            ax.scatter(xi + rng.uniform(-.14, .14, len(v)), v, color='#222222', s=5, alpha=0.45, zorder=3)
        top = np.nanmax(s[PAIRS3].values)
        for (a, b), h in (((0, 1), 1.08), ((1, 2), 1.2)):
            pv = wilcoxon(s[PAIRS3[a]], s[PAIRS3[b]])[1]
            ax.plot([a, a, b, b], [top * h, top * (h + .02), top * (h + .02), top * h], lw=.7, color='k')
            ax.text((a + b) / 2, top * (h + .02), pstr(pv), ha='center', va='bottom', fontsize=5)
        ax.axhline(0, color='#555555', lw=.6, ls='--'); ax.set_xticks(range(3)); ax.set_xticklabels(PAIRS3, fontsize=6)
        ax.set_title(f'{SPECIES[sp]} (n={len(s)})', fontsize=7)
        print(f'{SPECIES[sp]} [{lab}] n={len(s)}: ' + '  '.join(f'{k} {s[k].mean():+.4f}' for k in PAIRS3) +
              f' | TI–TI > TI–TD in {np.mean(s["TI–TI"] > s["TI–TD"])*100:.0f}% (p={wilcoxon(s["TI–TI"], s["TI–TD"])[1]:.1e})' +
              f' | TD–TD > TI–TD in {np.mean(s["TD–TD"] > s["TI–TD"])*100:.0f}% (p={wilcoxon(s["TD–TD"], s["TI–TD"])[1]:.1e})' +
              f' | ensemble index {s["index"].mean():+.4f}, >0 in {np.mean(s["index"] > 0)*100:.0f}% (p={wilcoxon(s["index"])[1]:.1e})' +
              f' | TI–TI > TD–TD p={wilcoxon(s["TI–TI"], s["TD–TD"])[1]:.1e}')
        print('     per animal (ensemble index): ' + ', '.join(f'{a} {g["index"].mean():+.4f} (n={len(g)})' for a, g in s.groupby('animal')))
    axes[0].set_ylabel(f'Noise correlation\n({lab})')
    fig.tight_layout()
    plt.savefig(fig_dir + f'session_bars_{col}.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.show()
""")

md(r"""
## 4. No class cuts: noise correlation against the snCCGP of both neurons
All labelled neurons (TI, Int, TD) are binned into five snCCGP quantiles; each cell is the mean noise correlation of pairs
whose two neurons fall in those bins (each pair's session mean removed first, so sessions with globally high correlations
do not dominate). One ensemble = one hot corner (high × high). Two ensembles = two hot corners (high × high and low × low)
with a cold off-diagonal corner.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(4.4, 2.0))
for ax, sp in zip(axes, SPECIES):
    p = P[sp].copy(); p['r'] = p.r_frame - p.groupby('unit').r_frame.transform('mean')
    edges = np.quantile(np.r_[p.snCCGP_i, p.snCCGP_j], np.linspace(0, 1, 6)); edges[-1] += 1e-9
    bi, bj = np.digitize(p.snCCGP_i, edges) - 1, np.digitize(p.snCCGP_j, edges) - 1
    lo, hi = np.minimum(bi, bj), np.maximum(bi, bj)
    G = p.groupby([lo, hi]).r.mean().unstack(); G = G.combine_first(G.T).values
    v = np.nanmax(np.abs(G)); im = ax.imshow(G, cmap='RdBu_r', vmin=-v, vmax=v, origin='lower')
    ticks = [f'{a:.2f}–{b:.2f}' for a, b in zip(edges[:-1], edges[1:])]
    ax.set_xticks(range(5)); ax.set_xticklabels(ticks, rotation=90, fontsize=4.5); ax.set_yticks(range(5)); ax.set_yticklabels(ticks, fontsize=4.5)
    ax.set_xlabel('snCCGP, neuron 1'); ax.set_ylabel('snCCGP, neuron 2'); ax.set_title(SPECIES[sp], fontsize=7)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.ax.tick_params(labelsize=5); cb.set_label('noise corr. − session mean', fontsize=5.5)
    print(f'{SPECIES[sp]}: low×low {G[0,0]:+.4f} | low×high {G[0,4]:+.4f} | high×high {G[4,4]:+.4f}')
fig.tight_layout()
plt.savefig(fig_dir + 'snccgp_bin_heatmap.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

md(r"""
## 5. Is it just shared tuning? Noise correlation at matched tuning similarity
Two neurons with similar tuning are known to have higher noise correlations whatever class they belong to, and two TI
neurons are, by construction, similarly tuned. `r_signal` is the correlation of the two neurons' *model-predicted* rates —
their tuning similarity. If TI–TI pairs sit above TI–TD pairs **at the same tuning similarity**, the class structure is
more than shared tuning.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(4.4, 1.8))
for ax, sp in zip(axes, SPECIES):
    p = P[sp][P[sp].pair.isin(PAIRS3)].dropna(subset=['r_signal', 'r_frame'])
    edges = np.quantile(p.r_signal, np.linspace(0, 1, 7 if sp == 'mouse' else 5))
    for k in PAIRS3:
        q = p[p.pair == k]; b = np.clip(np.digitize(q.r_signal, edges) - 1, 0, len(edges) - 2); g = q.groupby(b)
        ax.errorbar(g.r_signal.mean(), g.r_frame.mean(), yerr=g.r_frame.sem(), color=PAIR_COL[k], lw=1, marker='o', ms=2, label=k)
    ax.axhline(0, color='#555555', lw=.6, ls='--'); ax.set_xlabel('Tuning similarity (signal corr.)'); ax.set_title(SPECIES[sp], fontsize=7)
    print(f'{SPECIES[sp]}: mean tuning similarity ' + '  '.join(f'{k} {p.loc[p.pair == k, "r_signal"].mean():+.3f}' for k in PAIRS3))
axes[0].set_ylabel('Noise correlation (frame-level)'); axes[0].legend(fontsize=5, frameon=False)
fig.tight_layout()
plt.savefig(fig_dir + 'noise_vs_signal.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

md(r"""
## 6. Controls
**(a) Regression, per session/probe.** `r_frame ~ same-class TI + same-class TD + tuning similarity + mean base FDE +
mean log rate + distance`, reference = TI–TD pairs. The two same-class coefficients are what remains of the class effect
once tuning similarity, how well-driven the neurons are, their activity level and their distance are accounted for; they
are then tested across sessions/probes.

**(b) Near pairs removed.** Neighbouring ROIs share neuropil (mouse) and neighbouring units on a probe can share
mis-sorted spikes (FEF), both of which fake a positive correlation. Section 3 is recomputed without near pairs.

**(c) Held-out frames only**, where the base model cannot have overfitted.

**(d) Label shuffle.** Class labels are permuted among the labelled neurons of each population (500×); the ensemble index
of the real labels is compared with that null.
""")

code(r"""
for sp in SPECIES:
    p = P[sp][P[sp].pair.isin(PAIRS3)].copy()
    p['titi'], p['tdtd'] = (p.pair == 'TI–TI').astype(float), (p.pair == 'TD–TD').astype(float)
    p['fde_m'], p['lrate'] = (p.fde_i + p.fde_j) / 2, np.log10(np.sqrt(p.rate_i * p.rate_j) + 1e-6)
    has_d = p.dist.notna().mean() > .9
    f = 'r_frame ~ titi + tdtd + r_signal + fde_m + lrate' + (' + dist' if has_d else '')
    ok = SESS[(sp, 'r_frame')].unit
    co = pd.DataFrame([smf.ols(f, g.dropna(subset=['r_frame', 'r_signal'] + (['dist'] if has_d else []))).fit().params
                       for u, g in p[p.unit.isin(ok)].groupby('unit') if g.titi.sum() >= 3 and g.tdtd.sum() >= 3])
    print(f'\n{SPECIES[sp]} (a) regression, n={len(co)} sessions/probes' + ('' if has_d else '  [distance unavailable]'))
    for c, lab in (('titi', 'TI–TI vs TI–TD'), ('tdtd', 'TD–TD vs TI–TD'), ('r_signal', 'tuning similarity')):
        print(f'   {lab:18s} coef {co[c].mean():+.4f} ± {co[c].sem():.4f} | >0 in {np.mean(co[c] > 0)*100:.0f}% | p={wilcoxon(co[c])[1]:.1e}')
    for lab, s in (('(b) near pairs removed', session_means(P[sp], 'r_frame', sp, max_near=NEAR[sp])),
                   ('(c) held-out frames only', session_means(P[sp], 'r_frame_test', sp))):
        if len(s) < 6: print(f'{SPECIES[sp]} {lab}: too few sessions'); continue
        print(f'{SPECIES[sp]} {lab}: ' + '  '.join(f'{k} {s[k].mean():+.4f}' for k in PAIRS3) +
              f' | TI–TI>TI–TD p={wilcoxon(s["TI–TI"], s["TI–TD"])[1]:.1e} | TD–TD>TI–TD p={wilcoxon(s["TD–TD"], s["TI–TD"])[1]:.1e} | index {s["index"].mean():+.4f} p={wilcoxon(s["index"])[1]:.1e}')
""")

code(r"""
def index_from_matrix(R, cls):
    ti, td = np.where(cls == 'TI')[0], np.where(cls == 'TD')[0]
    same = lambda a: R[np.ix_(a, a)][np.triu_indices(len(a), 1)].mean()
    return (same(ti) + same(td)) / 2 - R[np.ix_(ti, td)].mean()

fig, axes = plt.subplots(1, 2, figsize=(4.0, 1.6)); rng = np.random.default_rng(0)
for ax, sp in zip(axes, SPECIES):
    units = list(SESS[(sp, 'r_frame')].unit)
    real = np.mean([index_from_matrix(MATS[sp][u]['r_frame'], MATS[sp][u]['cls']) for u in units])
    null = np.array([np.mean([index_from_matrix(MATS[sp][u]['r_frame'], rng.permutation(MATS[sp][u]['cls'])) for u in units]) for _ in range(500)])
    ax.hist(null, bins=30, color='#BBBBBB'); ax.axvline(real, color='#C0392B', lw=1.2)
    ax.set_xlabel('Ensemble index (mean over sessions)'); ax.set_title(SPECIES[sp], fontsize=7)
    print(f'{SPECIES[sp]} (d) label shuffle: real {real:+.4f} | null {null.mean():+.4f} ± {null.std():.4f} | p = {(np.sum(null >= real) + 1) / 501:.3f}')
axes[0].set_ylabel('Shuffles')
fig.tight_layout()
plt.savefig(fig_dir + 'label_shuffle_null.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

md(r"""
## 7. Pair-weighted test (every pair counts once)
Section 3 gives every session/probe one vote, so a probe with three TI–TI pairs weighs as much as one with three hundred —
costly in FEF, where most probes hold a handful of labelled units. Here each pair's population mean is removed, all pairs
are pooled, and the same-class excess (TI–TI − TI–TD, TD–TD − TI–TD) is compared with a label-shuffle null (labels
permuted within each population, which respects the fact that pairs sharing a neuron are not independent).
""")

code(r"""
rng = np.random.default_rng(0)
def pooled_excess(M, shuffle=False):
    s = {k: [] for k in PAIRS3}
    for u, m in M.items():
        cls = rng.permutation(m['cls']) if shuffle else m['cls']; R = m['r_frame']
        mu = np.nanmean(R[np.triu_indices(len(cls), 1)]); ti, td = np.where(cls == 'TI')[0], np.where(cls == 'TD')[0]
        for k, a in (('TI–TI', ti), ('TD–TD', td)):
            if len(a) > 1: s[k].append(R[np.ix_(a, a)][np.triu_indices(len(a), 1)] - mu)
        if len(ti) and len(td): s['TI–TD'].append(R[np.ix_(ti, td)].ravel() - mu)
    s = {k: np.nanmean(np.concatenate(v)) for k, v in s.items()}
    return s['TI–TI'] - s['TI–TD'], s['TD–TD'] - s['TI–TD']

GROUPS = [('Mouse PPC, all 7 mice', MATS['mouse'], 200), ('Macaque FEF, both monkeys', MATS['fef'], 1000),
          ('Macaque FEF, monkey S', {k: v for k, v in MATS['fef'].items() if not k.startswith('Ya_')}, 1000),
          ('Macaque FEF, monkey Y', {k: v for k, v in MATS['fef'].items() if k.startswith('Ya_')}, 1000)]
for name, M, n in GROUPS:
    real = pooled_excess(M); null = np.array([pooled_excess(M, True) for _ in range(n)])
    for i, lab in enumerate(('TI–TI − TI–TD', 'TD–TD − TI–TD')):
        print(f'{name:28s} {lab}: {real[i]:+.4f} | shuffle {null[:, i].mean():+.4f} ± {null[:, i].std():.4f} | p = {(np.sum(null[:, i] >= real[i]) + 1) / (n + 1):.3f}')
""")

md(r"""
## 8. Do opposite-preference neurons cancel the same-class correlation?
A TI class contains neurons that prefer the left side and neurons that prefer the right side (mouse: choice; FEF: movement
hemifield). If the ensemble is side-specific, averaging all TI–TI pairs mixes strongly correlated same-side pairs with
uncorrelated opposite-side pairs and dilutes the effect — worst where a population holds only a handful of TI neurons.

Here noise correlations are computed **inside each context**, and each neuron's preferred side in that context is the sign
of its d′ between the two sides — mouse: trial-mean activity by choice; FEF: the **movement-locked** spike counts by
hemifield, i.e. the data snCCGP was computed on. (A whole-trial d′ was tried first in FEF and mislabelled ~30 % of units
because it mixes the visual response to the target with the movement response; with the movement-locked definition 99 % of
TI units keep their side across tasks and ~0 % of TD units do.) A pair is *same-side* when the two neurons prefer the same side in
that context, *opposite-side* otherwise. One dot = one session / probe with at least three pairs of every kind.
""")

code(r"""
CTX = {sp: NC.build_ctx(sp) for sp in SPECIES}
fig, axes = plt.subplots(1, 2, figsize=(4.6, 1.8)); rng = np.random.default_rng(2)
for ax, sp in zip(axes, SPECIES):
    t = CTX[sp][CTX[sp].pair.isin(PAIRS3)].dropna(subset=['sel_i', 'sel_j', 'r_frame'])
    n = pd.concat([t[['unit', 'neuron_i', 'cls_i', 'ctx', 'sel_i']].set_axis(['unit', 'n', 'cls', 'ctx', 'sel'], axis=1),
                   t[['unit', 'neuron_j', 'cls_j', 'ctx', 'sel_j']].set_axis(['unit', 'n', 'cls', 'ctx', 'sel'], axis=1)]).drop_duplicates(['unit', 'n', 'ctx'])
    w = n.pivot_table(index=['unit', 'n', 'cls'], columns='ctx', values='sel').dropna().reset_index()
    print(f'{SPECIES[sp]}: neurons keeping their preferred side across contexts — ' +
          ', '.join(f'{c} {np.mean(np.sign(g[1]) == np.sign(g[2]))*100:.0f}%' for c, g in w.groupby('cls')) +
          " | mean |d'| " + ', '.join(f'{c} {g.sel.abs().mean():.2f}' for c, g in n.groupby('cls')))
    g = t.groupby(['unit', 'pair', 'same_side']).r_frame.agg(['mean', 'count']).unstack(['pair', 'same_side'])
    m = g['mean'][(g['count'] >= 3).all(axis=1)]
    for xi, k in enumerate(PAIRS3):
        for dx, ss, a in ((-.2, True, .9), (.2, False, .35)):
            v = m[(k, ss)].values
            ax.bar(xi + dx, v.mean(), yerr=v.std() / np.sqrt(len(v)), width=.36, color=PAIR_COL[k], alpha=a,
                   error_kw=dict(elinewidth=.8, capsize=2, ecolor='#333333'), zorder=2)
            ax.scatter(xi + dx + rng.uniform(-.08, .08, len(v)), v, color='#222222', s=3, alpha=.35, zorder=3)
        print(f'   {k}: same-side {m[(k, True)].mean():+.4f} vs opposite-side {m[(k, False)].mean():+.4f} | same > opposite in '
              f'{np.mean(m[(k, True)] > m[(k, False)])*100:.0f}% of {len(m)} (p={wilcoxon(m[(k, True)], m[(k, False)])[1]:.1e})')
    for ss, lab in ((True, 'same-side pairs only'), (False, 'opposite-side pairs only')):
        print(f'   {lab}: TI–TI vs TI–TD p={wilcoxon(m[("TI–TI", ss)], m[("TI–TD", ss)])[1]:.1e} (TI–TI higher in {np.mean(m[("TI–TI", ss)] > m[("TI–TD", ss)])*100:.0f}%) | '
              f'TD–TD vs TI–TD p={wilcoxon(m[("TD–TD", ss)], m[("TI–TD", ss)])[1]:.1e} (TD–TD higher in {np.mean(m[("TD–TD", ss)] > m[("TI–TD", ss)])*100:.0f}%)')
    ax.axhline(0, color='#555555', lw=.6, ls='--'); ax.set_xticks(range(3)); ax.set_xticklabels(PAIRS3, fontsize=6)
    ax.set_title(f'{SPECIES[sp]} (n={len(m)})   dark = same side, light = opposite', fontsize=5.5)
axes[0].set_ylabel('Noise correlation\n(frame-level, within context)')
fig.tight_layout()
plt.savefig(fig_dir + 'same_vs_opposite_side.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

md(r"""
**Pair-weighted version for FEF** (every pair counts once, population-and-context mean removed, labels shuffled within
each probe): is the TI–TI excess over TI–TD larger among same-side pairs than among opposite-side pairs?
""")

code(r"""
rng = np.random.default_rng(0)
for sp, n_perm in (('fef', 1000), ('mouse', 100)):
    t = CTX[sp].dropna(subset=['sel_i', 'sel_j', 'r_frame']).copy()
    t['r'] = t.r_frame - t.groupby(['unit', 'ctx']).r_frame.transform('mean')
    ki, kj = t.unit + '_' + t.neuron_i.astype(str), t.unit + '_' + t.neuron_j.astype(str)
    neu = pd.concat([pd.DataFrame({'unit': t.unit, 'k': ki, 'cls': t.cls_i}), pd.DataFrame({'unit': t.unit, 'k': kj, 'cls': t.cls_j})]).drop_duplicates('k').reset_index(drop=True)
    code_ = pd.Series(np.arange(len(neu)), index=neu.k); I, J = code_[ki].values, code_[kj].values
    groups = [g.index.values for _, g in neu.groupby('unit')]; r = t.r.values
    def stat(cls, mask):
        a, b = cls[I], cls[J]; mix = ((a == 'TI') & (b == 'TD')) | ((a == 'TD') & (b == 'TI'))
        return r[(a == 'TI') & (b == 'TI') & mask].mean() - r[mix & mask].mean(), r[(a == 'TD') & (b == 'TD') & mask].mean() - r[mix & mask].mean()
    for lab, mask in (('same-side pairs', t.same_side.values), ('opposite-side pairs', ~t.same_side.values)):
        real = stat(neu.cls.values, mask); null = []
        for _ in range(n_perm):
            c = neu.cls.values.copy()
            for g in groups: c[g] = rng.permutation(c[g])
            null.append(stat(c, mask))
        null = np.array(null)
        print(f'{SPECIES[sp]:12s} {lab:20s} TI–TI − TI–TD {real[0]:+.4f} (p={(np.sum(null[:, 0] >= real[0]) + 1) / (n_perm + 1):.3f}) | '
              f'TD–TD − TI–TD {real[1]:+.4f} (p={(np.sum(null[:, 1] >= real[1]) + 1) / (n_perm + 1):.3f})')
""")

md(r"""
## 9. Noise, or un-modelled signal? The same-side excess across the trial
If the base model misfits the time course of the choice / direction signal, the leftover signal makes same-side residuals
positively correlated and opposite-side residuals negatively correlated, in proportion to tuning strength — which would
mimic a side-specific TI ensemble. The decisive check is a moment when the neurons carry **no side information**: in FEF
the 200 ms before the target appears (window 0); in the mouse the first and last sixths of the trial. Genuine coupling
should already be there; a signal artefact should appear only when side information does.

Black = same-side TI–TI minus same-side TI–TD (the class effect). Dashed = same-side minus opposite-side TI–TI.
Grey bars = how much side information the TI neurons carry in that window (d′).
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(4.8, 1.9))
for ax, sp in zip(axes, SPECIES):
    E = NC.build_epoch(sp); g = E.groupby(['unit', 'win', 'pair', 'same']).r.mean().unstack(['pair', 'same'])
    d_cls = (g[('TI–TI', True)] - g[('TI–TD', True)]).unstack('win'); d_side = (g[('TI–TI', True)] - g[('TI–TI', False)]).unstack('win')
    info = E.groupby(['unit', 'win']).side_info_TI.mean().groupby('win').mean()
    ax2 = ax.twinx(); ax2.bar(info.index, info.values, color='#DDDDDD', width=.8, zorder=0); ax2.set_ylim(0, max(info.max() * 3, .1))
    ax2.tick_params(labelsize=5); ax2.set_ylabel("TI side information (d′)", fontsize=5.5, color='#888888'); ax2.spines['right'].set_visible(True)
    ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    ax.errorbar(d_cls.columns, d_cls.mean(), yerr=d_cls.sem(), color='k', lw=1, marker='o', ms=2.5, label='TI–TI − TI–TD (same side)')
    ax.errorbar(d_side.columns, d_side.mean(), yerr=d_side.sem(), color='k', lw=.8, ls='--', marker='s', ms=2, label='TI–TI same − opposite')
    ax.axhline(0, color='#555555', lw=.6, ls=':'); ax.set_xlabel('Window of the trial (early → late)'); ax.set_title(SPECIES[sp], fontsize=7)
    print(f'{SPECIES[sp]}: class effect per window — ' + '  '.join(f'w{w}: {d_cls[w].mean():+.4f} ({np.mean(d_cls[w].dropna() > 0)*100:.0f}%, p={wilcoxon(d_cls[w].dropna())[1]:.1e}, side info {info[w]:.2f})' for w in d_cls))
    print(f'      opposite-side TI–TI vs same-side TI–TD baseline, per window: ' + '  '.join(f'w{w}: {g[("TI–TI", False)].unstack("win")[w].mean():+.4f} / {g[("TI–TD", False)].unstack("win")[w].mean():+.4f}' for w in d_cls))
axes[0].set_ylabel('Difference in noise correlation'); axes[0].legend(fontsize=4.5, frameon=False, loc='upper left')
fig.tight_layout()
plt.savefig(fig_dir + 'class_effect_across_trial.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
nbf.write(nb, OUT)
print('wrote', OUT)
