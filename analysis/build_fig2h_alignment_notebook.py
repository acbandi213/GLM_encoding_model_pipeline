"""Generate analysis/notebooks/Figure_2h_tuning_alignment_axis.ipynb — the mouse
PPC decoding-vs-index curves (Fig 2h) redrawn on a TUNING-ALIGNMENT axis, so
mouse and macaque FEF sit on the same x-axis (Akhil, 2026-09-09).

    python analysis/build_fig2h_alignment_notebook.py
    jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=14400 analysis/notebooks/Figure_2h_tuning_alignment_axis.ipynb
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'analysis', 'notebooks', 'Figure_2h_tuning_alignment_axis.ipynb')
cells = []


def md(src):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': src.splitlines(keepends=True)})


def code(src):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                  'source': src.splitlines(keepends=True)})


md(r"""# Mouse PPC decoding along a tuning-alignment axis (Figure 2h on the FEF's x-axis)

**Why.** In macaque FEF the decoding-vs-index curve is flat on the FDE-based
|CPI| and a straight line on a tuning-alignment index (the DGI). In mouse PPC
the two indices were never separated: the paper's Figure 2h uses |CPI|. To
put the two species on one axis, this notebook computes for every PPC neuron
a **model-free choice-alignment index** — the correlation, across the visual
and audio contexts, of the neuron's choice-selectivity time course in the
decision window — with the same split-half noise correction and reliability
floor as the FEF DGI, and redraws the decoding curves on it.

**Why model-free.** The unisensory GLM's choice predictors (`choice_spatial`)
are shared across contexts with no context × choice term, so a *model*-based
alignment index would be +1 for every neuron by construction. In FEF the
model-based and model-free indices agree (ρ = 0.72), so the model-free one is
the common currency.

**Index.** For each context c ∈ {visual, audio}, correct trials only (as the
paper's choice decoder), d_c(t) = mean_R(t) − mean_L(t) over the 105 frames
of the decision window (concatenated epochs 0–60, 75–105, 105–150 → frames
0–105). Split trials in random halves within choice × context, 25 splits:
reliability ρ_c = corr(d_c^A, d_c^B); cross = mean of the four opposite-half
cross-context correlations; DGI = cross / √(ρ_vis ρ_aud), Fisher-z averaged.
Usable = both reliabilities ≥ 0.2. Task-dependence TDI = (1 − DGI)/2, clipped
to [0, 1]: 0 = identical choice selectivity in both contexts, 0.5 unrelated,
1 reversed.

**Decoding.** The paper's decoder (StandardScaler + LinearSVC, balanced;
features = mean normalized activity over frames 0–105 for choice on correct
trials, frames 105–150 for outcome on all trials; stratified 5-fold within,
train-one-context/test-other across). Units binned into deciles of TDI
(pooled quantile edges) — and, for comparison, into the paper's equal-width
|CPI| bins — every bin decoded with exactly 10 units per session, 3 draws.
Plots in the requested layout: **Within | Across as separate panels, one line
per decoding type.**""")

code(r"""import os, sys, pickle, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.stats import pearsonr, spearmanr, linregress
import statsmodels.formula.api as smf
from joblib import Parallel, delayed
warnings.filterwarnings('ignore')
ROOT = os.path.abspath(os.path.join('..', '..'))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
from core.session_pipeline import BASE_DATA_PATH
rcParams.update({'font.family': 'Arial', 'font.size': 7, 'axes.spines.right': False, 'axes.spines.top': False,
                 'axes.labelsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'figure.dpi': 150, 'savefig.dpi': 800, 'svg.fonttype': 'none'})
RESP_THRESHOLD = 0.1
EPOCHS_FR = [(0, 60), (75, 105), (105, 150)]; CHOICE_FR = (0, 105); OUTCOME_FR = (105, 150)
N_SPLITS, REL_FLOOR, N_PER, N_DRAWS = 25, 0.2, 10, 3
fig_dir = os.path.join(ROOT, 'figures', 'fig2h_alignment') + os.sep; os.makedirs(fig_dir, exist_ok=True)
CACHE = os.path.join(BASE_DATA_PATH, '_alignment_axis_cache'); os.makedirs(CACHE, exist_ok=True)
FEF_TI_TD = '/Volumes/Akhil Data/Akhil/FEF_Data/model_results_v2/TI_TD'
def save(fig, name):
    fig.savefig(fig_dir + name + '.svg', bbox_inches='tight', facecolor='white'); fig.savefig(fig_dir + name + '.png', bbox_inches='tight', facecolor='white', dpi=300)
PPC_AVC = {
    'IS-2-1L': ['2025-03-10', '2025-03-11', '2025-03-12', '2025-03-13', '2025-03-20', '2025-03-26', '2025-04-02', '2025-04-04', '2025-04-08', '2025-04-09', '2025-05-05', '2025-05-28', '2025-05-30', '2025-11-20'],
    'IS-3-1R': ['2024-12-23', '2024-12-24'],
    'JP-2-1L': ['2025-08-19', '2025-08-26', '2025-09-16', '2025-09-17', '2025-09-19', '2025-09-22'],
    'KA-1-00': ['2025-12-16', '2026-01-08'],
    'KA-2-00': ['2026-01-08', '2026-01-13', '2026-01-14'],
    'KO-5-1L': ['2026-03-05', '2026-03-06', '2026-03-12', '2026-03-13', '2026-03-24', '2026-03-30', '2026-04-06', '2026-04-27'],
    'KO-6-00': ['2026-03-12', '2026-03-23', '2026-03-25', '2026-03-30'],
}
print('setup ok; registry', sum(len(v) for v in PPC_AVC.values()), 'sessions')""")

md(r"""## Load the GLM per-neuron table (FDE, |CPI|) and the trialized data""")
code(r"""rows = []
for mouse, dates in PPC_AVC.items():
    for date in dates:
        p = os.path.join(BASE_DATA_PATH, mouse, date, 'GLM_uni_results', 'GLM_uni_full.pkl')
        if not os.path.exists(p): continue
        with open(p, 'rb') as f: R = pickle.load(f)
        n = len(R['test_frac_dev'])
        rows.append(pd.DataFrame({'session_id': f'{mouse}_{date}', 'mouse_ID': mouse, 'date': date, 'neuron_idx': np.arange(n), 'test_frac_dev': R['test_frac_dev'],
                                  'frac_dev_visual': R['test_frac_dev_per_ctx'].get(1, np.zeros(n)), 'frac_dev_audio': R['test_frac_dev_per_ctx'].get(2, np.zeros(n))}))
df = pd.concat(rows, ignore_index=True)
tot = df.frac_dev_visual + df.frac_dev_audio
df['vis_aud_ci'] = np.where(tot > 0, (df.frac_dev_visual - df.frac_dev_audio) / tot, np.nan)
df['is_responsive'] = df.test_frac_dev > RESP_THRESHOLD
print(f'{df.session_id.nunique()} sessions, {len(df):,} neurons, responsive {df.is_responsive.mean():.1%}')

with open(os.path.join(ROOT, '..', 'data', 'AVC_data_normalized.pkl'), 'rb') as f:
    avc = pickle.load(f)
AVC = {f"{s['mouse_id']}_{s['date']}": s for s in avc}
keep = [sid for sid in df.session_id.unique() if sid in AVC and AVC[sid]['normalized_activity'].shape[2] == (df.session_id == sid).sum()]
print(f'{len(keep)} sessions with matching neuron counts')
df = df[df.session_id.isin(keep)].reset_index(drop=True)""")

md(r"""## The choice-alignment index (model-free DGI for a binary variable)""")
code(r"""def concat_epochs(A):
    return np.concatenate([A[:, s:e, :] for s, e in EPOCHS_FR], axis=1)

def fisher_mean(rs):
    z = np.arctanh(np.clip(np.asarray(rs), -0.999999, 0.999999)); return np.tanh(np.nanmean(z, axis=0))

def corr_over_frames(a, b):
    ac = a - a.mean(0); bc = b - b.mean(0); den = np.sqrt((ac**2).sum(0) * (bc**2).sum(0))
    return np.where(den > 1e-12, (ac * bc).sum(0) / np.maximum(den, 1e-12), np.nan)

def alignment_index(sid, seed=0):
    s = AVC[sid]; A = concat_epochs(s['normalized_activity'])[:, CHOICE_FR[0]:CHOICE_FR[1], :].astype(np.float32); T = s['task_df']
    rng = np.random.default_rng(seed); halves = {}
    for c in (1, 2):
        m = (T['context'].values == c) & (T['outcome'].values == 1) & np.isin(T['choice'].values, [0, 1])
        iR = np.flatnonzero(m & (T['choice'].values == 1)); iL = np.flatnonzero(m & (T['choice'].values == 0))
        if len(iR) < 4 or len(iL) < 4: return None
        dA, dB = [], []
        for k in range(N_SPLITS):
            pR, pL = rng.permutation(iR), rng.permutation(iL)
            hR, hL = len(pR) // 2, len(pL) // 2
            dA.append(A[pR[:hR]].mean(0) - A[pL[:hL]].mean(0)); dB.append(A[pR[hR:]].mean(0) - A[pL[hL:]].mean(0))
        halves[c] = (dA, dB)
    N = A.shape[2]; rel, cross = {}, []
    for c in (1, 2):
        rel[c] = fisher_mean([corr_over_frames(a, b) for a, b in zip(*halves[c])])
    for k in range(N_SPLITS):
        for a in halves[1]:
            for b in halves[2]:
                cross.append(corr_over_frames(a[k], b[k]))
    cross = fisher_mean(cross)
    with np.errstate(invalid='ignore', divide='ignore'):
        dgi = cross / np.sqrt(np.clip(rel[1], 1e-9, None) * np.clip(rel[2], 1e-9, None))
    return pd.DataFrame({'session_id': sid, 'neuron_idx': np.arange(N), 'rel_visual': rel[1], 'rel_audio': rel[2], 'cross': cross, 'dgi_choice': dgi})

f = os.path.join(CACHE, 'choice_alignment.csv')
if os.path.exists(f): AL = pd.read_csv(f)
else:
    AL = pd.concat([r for r in (alignment_index(sid) for sid in keep) if r is not None], ignore_index=True); AL.to_csv(f, index=False)
df = df.merge(AL, on=['session_id', 'neuron_idx'], how='left')
df['usable'] = (df.rel_visual >= REL_FLOOR) & (df.rel_audio >= REL_FLOOR) & np.isfinite(df.dgi_choice)
df['tdi'] = np.clip((1 - df.dgi_choice) / 2, 0, 1)
u = df[df.usable & df.is_responsive]
print(f'usable (reliability >= {REL_FLOOR} in both contexts): {df.usable.sum():,} of {len(df):,}; usable & responsive: {len(u):,}')
print(f'choice DGI among usable & responsive: median {u.dgi_choice.median():+.2f}; frac < 0 (reversed): {(u.dgi_choice < 0).mean():.1%}; frac > 0.8: {(u.dgi_choice > .8).mean():.1%}')
print(f'usable & responsive per session: median {u.groupby("session_id").size().median():.0f}')
uc = u[np.isfinite(u.vis_aud_ci)]; rho, p = spearmanr(uc.vis_aud_ci.abs(), uc.tdi); print(f'Spearman(|CPI|, TDI) among usable & responsive: rho={rho:.3f} p={p:.1e} (n={len(uc)})')""")

code(r"""fig, axs = plt.subplots(1, 3, figsize=(6.6, 1.7), dpi=150)
ax = axs[0]; ax.hist(u.dgi_choice.clip(-1.5, 1.5), bins=40, range=(-1.5, 1.5), color='#BBBBBB', edgecolor='none'); ax.axvline(0, color='k', lw=.6)
ax.set_xlabel('Choice DGI (corrected)'); ax.set_ylabel('Neurons'); ax.set_title(f'usable & responsive n={len(u):,}', fontsize=6)
ax = axs[1]; ax.hexbin(uc.vis_aud_ci.abs(), uc.tdi, gridsize=30, bins='log', cmap='Greys', mincnt=1); ax.set_xlabel('|CPI|'); ax.set_ylabel('TDI = (1 − DGI)/2'); ax.set_title(f'ρ = {rho:.2f}', fontsize=6)
ax = axs[2]
resp = df[df.is_responsive]
cls = pd.cut(resp.vis_aud_ci.abs(), [-.01, .1, .8, 1.01], labels=['CI |CPI|<0.1', 'Int', 'CD |CPI|>0.8'])
for i, c_ in enumerate(cls.cat.categories):
    sub = resp[cls == c_]; ax.bar(i, sub.usable.mean(), color=['#333333', '#888888', '#BBBBBB'][i], width=.6); ax.text(i, sub.usable.mean() + .02, f'n={len(sub):,}', ha='center', fontsize=5)
ax.set_xticks(range(3)); ax.set_xticklabels(cls.cat.categories, fontsize=5.5); ax.set_ylabel('Fraction with reliable\nchoice selectivity in BOTH contexts'); ax.set_ylim(0, 1)
plt.tight_layout(); save(fig, 'choice_alignment_index'); plt.show()
for c_ in cls.cat.categories:
    sub = resp[cls == c_]; su = sub[sub.usable]
    print(f'{c_:14s} n={len(sub):6,}  reliably choice-selective in BOTH contexts: {sub.usable.mean():.1%}; of those, reversed (DGI < 0): {(su.dgi_choice < 0).mean():.1%}, aligned (DGI > 0.8): {(su.dgi_choice > .8).mean():.1%}')
print('Read: if the CD class (|CPI| > 0.8) were silent in one context it would fail the reliability floor there. The fractions above say how much of it')
print('actually carries choice selectivity in both contexts — i.e. how much of the mouse CD class is a REMAPPED class like FEF\'s TD, not an absent one.')""")

md(r"""## Decoding along the two axes""")
code(r"""from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
TARGETS = {'choice': ('Choice', 0.5), 'outcome': ('Outcome', 0.5)}

def session_features(sid):
    s = AVC[sid]; A = concat_epochs(s['normalized_activity']); T = s['task_df']
    ctx = T['context'].values.astype(int); out = {}
    m = np.isin(ctx, [1, 2]) & (T['outcome'].values == 1) & np.isin(T['choice'].values, [0, 1])
    out['choice'] = (A[m, CHOICE_FR[0]:CHOICE_FR[1], :].mean(1), T['choice'].values[m].astype(int), ctx[m])
    m = np.isin(ctx, [1, 2]) & np.isin(T['outcome'].values, [0, 1])
    out['outcome'] = (A[m, OUTCOME_FR[0]:OUTCOME_FR[1], :].mean(1), T['outcome'].values[m].astype(int), ctx[m])
    return out
FEAT = {sid: session_features(sid) for sid in keep}; print('features built for', len(FEAT), 'sessions')

def _clf(): return Pipeline([('scaler', StandardScaler()), ('svm', LinearSVC(C=1.0, class_weight='balanced', dual=False, max_iter=5000))])
def decode_xy(X, y, ctx, seed=42, min_per=8):
    Xs, ys = {}, {}
    for c in (1, 2):
        m = ctx == c; yy = y[m]
        if len(np.unique(yy)) < 2 or np.bincount(yy).min() < min_per: return None
        Xs[c], ys[c] = X[m], yy
    res = {f'within_{c}': float(cross_val_score(_clf(), Xs[c], ys[c], cv=StratifiedKFold(5, shuffle=True, random_state=seed)).mean()) for c in (1, 2)}
    res['across_12'] = float(_clf().fit(Xs[1], ys[1]).score(Xs[2], ys[2])); res['across_21'] = float(_clf().fit(Xs[2], ys[2]).score(Xs[1], ys[1]))
    res['within_acc'] = .5 * (res['within_1'] + res['within_2']); res['across_acc'] = .5 * (res['across_12'] + res['across_21']); return res

def bin_job(sid, b, xmid, feats_by_target):
    rows = []
    for target, draws in feats_by_target.items():
        accs = [decode_xy(X, y, c, seed=42 + i) for i, (X, y, c) in enumerate(draws)]; accs = [a for a in accs if a is not None]
        if accs: rows.append({**{k: float(np.mean([a[k] for a in accs])) for k in accs[0]}, 'session_id': sid, 'bin': b, 'x': xmid, 'target': target})
    return rows

def continuum(units, index_col, tag, equal_width=False):
    f = os.path.join(CACHE, f'decode_continuum_{tag}.csv')
    if os.path.exists(f): return pd.read_csv(f)
    # equal-width bins for |CPI| (the paper's design); RANK-based deciles for the tuning index,
    # which piles up at exactly 0 (perfectly aligned after noise correction) so value quantiles collapse
    if equal_width: b = pd.cut(units[index_col], np.linspace(-1e-6, 1 + 1e-6, 11), labels=False, include_lowest=True)
    else: b = pd.qcut(units[index_col].rank(method='first'), 10, labels=False)
    uu = units.assign(b=b); rng = np.random.default_rng(0); jobs = []
    for (sid, b), g in uu.groupby(['session_id', 'b']):
        if len(g) < N_PER: continue
        cols_draws = [rng.choice(g.neuron_idx.values.astype(int), N_PER, replace=False) for _ in range(N_DRAWS)]
        feats = {t: [(FEAT[sid][t][0][:, c], FEAT[sid][t][1], FEAT[sid][t][2]) for c in cols_draws] for t in TARGETS}
        jobs.append((sid, int(b), float(g[index_col].mean()), feats))
    out = Parallel(n_jobs=8)(delayed(bin_job)(*j) for j in jobs)
    res = pd.DataFrame([r for rows in out for r in rows]); res.to_csv(f, index=False); return res

resp = df[df.is_responsive & np.isfinite(df.vis_aud_ci)].assign(abs_cpi=lambda d: d.vis_aud_ci.abs())
CONT = {'tdi':     ('Task dependence from the choice DGI  (1 − DGI)/2', continuum(u, 'tdi', 'tdi')),
        'abs_cpi': ('|CPI|  (the paper\'s Figure 2h axis)',              continuum(resp, 'abs_cpi', 'abs_cpi', equal_width=True))}
for k, (lab, r) in CONT.items():
    r['diff'] = r.within_acc - r.across_acc
    print(f'{lab}: {len(r)} rows; sessions per bin (choice): {r[r.target=="choice"].groupby("bin").session_id.nunique().tolist()}')""")

code(r"""TCOL = {'choice': '#E41A1C', 'outcome': '#1B9E77'}
def plot_continuum(r, label, tag, figsize=(3.9, 1.55)):
    fig, axs = plt.subplots(1, 2, figsize=figsize, dpi=150, sharey=True); rows = []
    for ax, col, ttl in zip(axs, ('within_acc', 'across_acc'), ('Within context', 'Across context')):
        for t in TARGETS:
            d = r[r.target == t]; g = d.groupby('bin').agg(x=('x', 'mean'), m=(col, 'mean'), s=(col, 'sem'))
            ax.fill_between(g.x, g.m - g.s, g.m + g.s, alpha=.18, color=TCOL[t]); ax.plot(g.x, g.m, color=TCOL[t], marker='o', ms=2.8, lw=1.3)
            sl, ic, rr, pp, _ = linregress(d.x, d[col]); ax.plot([0, 1], [ic, ic + sl], color=TCOL[t], lw=.8, ls='--', alpha=.9, label=f'{TARGETS[t][0]}  r = {rr:+.2f}')
            q = smf.ols(f'{col} ~ x + I(x**2)', data=d).fit()
            rows.append(dict(index=tag, target=TARGETS[t][0], measure=ttl.split()[0].lower(), r=round(rr, 3), p=f'{pp:.1e}', slope_0_to_1=round(sl, 3), p_quadratic=f'{q.pvalues["I(x ** 2)"]:.2f}', n=len(d)))
        ax.axhline(.5, color='k', ls=':', lw=.6); ax.set_title(ttl, fontsize=7); ax.set_xlim(0, 1); ax.set_xlabel('0 = invariant  →  1 = dependent'); ax.legend(frameon=False, fontsize=4.5, loc='lower left')
    for t in TARGETS:
        d = r[r.target == t]; sl, ic, rr, pp, _ = linregress(d.x, d['diff']); q = smf.ols('diff ~ x + I(x**2)', data=d).fit()
        rows.append(dict(index=tag, target=TARGETS[t][0], measure='within − across', r=round(rr, 3), p=f'{pp:.1e}', slope_0_to_1=round(sl, 3), p_quadratic=f'{q.pvalues["I(x ** 2)"]:.2f}', n=len(d)))
    axs[0].set_ylabel('Decoding accuracy'); axs[0].set_ylim(0.3, 1); fig.suptitle('Mouse PPC — ' + label, fontsize=7, y=1.04); plt.tight_layout(); return fig, pd.DataFrame(rows)
stats = []
for tag, (label, r) in CONT.items():
    fig, st = plot_continuum(r, label, tag); save(fig, f'mouse_continuum_{tag}'); plt.show(); stats.append(st)
STATS = pd.concat(stats, ignore_index=True); STATS.to_csv(os.path.join(CACHE, 'continuum_stats.csv'), index=False); print(STATS.to_string(index=False))""")

md(r"""## Two species on one axis

Mouse PPC choice decoding and macaque FEF hemifield decoding (model-free DGI
axis, from `FEF_TI_TD_model_DGI.ipynb`), both against task-dependence from
the tuning-alignment index, both binary with chance 0.5, both with 10 units
per session per bin.""")
code(r"""fef = {}
for tag, nm in (('tdi_free', 'FEF hemifield, model-free DGI axis'), ('tdi', 'FEF hemifield, model DGI axis')):
    p = os.path.join(FEF_TI_TD, f'decode_continuum_{tag}.csv')
    if os.path.exists(p):
        r = pd.read_csv(p); fef[nm] = r[r.target == 'hemifield']
mouse = CONT['tdi'][1]; mouse = mouse[mouse.target == 'choice']
SER = [('Mouse PPC choice, choice-DGI axis', mouse, '#E41A1C')] + [(nm, r, c) for (nm, r), c in zip(fef.items(), ('#377EB8', '#9ecae1'))]
fig, axs = plt.subplots(1, 2, figsize=(4.2, 1.6), dpi=150, sharey=True)
for ax, col, ttl in zip(axs, ('within_acc', 'across_acc'), ('Within context / task', 'Across context / task')):
    for nm, r, c in SER:
        g = r.groupby('bin').agg(x=('x', 'mean'), m=(col, 'mean'), s=(col, 'sem')); ax.fill_between(g.x, g.m - g.s, g.m + g.s, alpha=.15, color=c); ax.plot(g.x, g.m, color=c, marker='o', ms=2.6, lw=1.2, label=nm)
    ax.axhline(.5, color='k', ls=':', lw=.6); ax.set_title(ttl, fontsize=7); ax.set_xlim(0, 1); ax.set_xlabel('Task dependence  (1 − DGI)/2')
axs[0].set_ylabel('Decoding accuracy'); axs[0].set_ylim(0.3, 1); axs[1].legend(frameon=False, fontsize=4.5, loc='upper right'); plt.tight_layout(); save(fig, 'two_species_one_axis'); plt.show()
for nm, r, c in SER:
    sl, ic, rr, pp, _ = linregress(r.x, r.across_acc); print(f'{nm:40s} across-task: r = {rr:+.2f}, slope {sl:+.2f}, x range [{r.x.min():.2f}, {r.x.max():.2f}]')""")

md(r"""# Point 3 in the mouse: is it alignment or fit quality that predicts transfer?

Three tests, all on the same units and decoder.

**1. The 2 × 2.** Neurons crossed by CPI class (|CPI| < 0.1 "CI" vs > 0.8
"CD") and alignment class (choice DGI > 0.8 aligned vs < 0 reversed).
Across-context choice decoding from each cell, unit-count matched within
session, with a random control of the same size. The off-diagonal cells carry
the argument: CPI-invariant-but-reversed should transfer below chance;
CPI-dependent-but-aligned should transfer well.

**2. Example neurons** from those two off-diagonal cells: choice PSTHs per
context.

**4. Decomposing the |CPI| slope.** The paper's |CPI| curve does fall
(r = −0.43 above). Split responsive neurons into those with reliable choice
selectivity in both contexts and those without (silent or unstructured in at
least one), and redraw the |CPI| curve for each. If the slope is carried by
the unreliable units, CPI worked in the mouse because one-context silence is
a special case of misalignment, which the alignment axis subsumes.""")

code(r"""# ── 1. the 2x2 ─────────────────────────────────────────────────────────────
base = df[df.is_responsive & df.usable & np.isfinite(df.vis_aud_ci)].copy()
base['cpi_cls'] = np.where(base.vis_aud_ci.abs() < 0.1, 'CI', np.where(base.vis_aud_ci.abs() > 0.8, 'CD', 'Int'))
base['al_cls']  = np.where(base.dgi_choice > 0.8, 'aligned', np.where(base.dgi_choice < 0, 'reversed', 'mid'))
CELLS = [('CI', 'aligned'), ('CI', 'reversed'), ('CD', 'aligned'), ('CD', 'reversed')]
print(pd.crosstab(base.cpi_cls, base.al_cls).reindex(index=['CI', 'Int', 'CD'], columns=['aligned', 'mid', 'reversed']))
MIN_CELL, DRAWS = 6, 5

def cell_job(sid, pops, X, y, ctx, n):
    rows = []
    for name, draws in pops.items():
        accs = [decode_xy(X[:, c], y, ctx, seed=42 + i) for i, c in enumerate(draws)]; accs = [a for a in accs if a is not None]
        if accs: rows.append({**{k: float(np.mean([a[k] for a in accs])) for k in accs[0]}, 'session_id': sid, 'pop': name, 'n': int(n)})
    return rows

f = os.path.join(CACHE, 'decode_2x2.csv')
if os.path.exists(f): R22 = pd.read_csv(f)
else:
    rng = np.random.default_rng(0); jobs = []
    for sid, g in base.groupby('session_id'):
        idx = {c: g[(g.cpi_cls == c[0]) & (g.al_cls == c[1])].neuron_idx.values.astype(int) for c in CELLS}
        n = min(len(v) for v in idx.values())
        if n < MIN_CELL: continue
        pops = {f'{a}-{b}': [v if len(v) == n else rng.choice(v, n, replace=False) for _ in range(DRAWS)] for (a, b), v in idx.items()}
        pops['random'] = [rng.choice(g.neuron_idx.values.astype(int), n, replace=False) for _ in range(DRAWS)]
        X, y, ctx = FEAT[sid]['choice']; jobs.append((sid, pops, X, y, ctx, n))
    out = Parallel(n_jobs=8)(delayed(cell_job)(*j) for j in jobs)
    R22 = pd.DataFrame([r for rows in out for r in rows]); R22.to_csv(f, index=False)
print(f'{R22.session_id.nunique()} sessions with >= {MIN_CELL} units in every cell; matched n median {R22.groupby("session_id").n.first().median():.0f}')

POPS = ['CI-aligned', 'CI-reversed', 'CD-aligned', 'CD-reversed', 'random']; PC = {'CI-aligned': '#1a1a1a', 'CI-reversed': '#7a7a7a', 'CD-aligned': '#4d4d4d', 'CD-reversed': '#b3b3b3', 'random': '#D9B44A'}
fig, axs = plt.subplots(1, 2, figsize=(4.4, 1.7), dpi=150, sharey=True); rng = np.random.default_rng(0); W = R22.pivot(index='session_id', columns='pop', values='across_acc').dropna(); Wn = R22.pivot(index='session_id', columns='pop', values='within_acc').dropna()
POPS = [p_ for p_ in POPS if p_ in W.columns]; print('populations decoded:', POPS, '| sessions with all cells:', len(W))
for ax, col, ttl, P in zip(axs, ('within_acc', 'across_acc'), ('Within context', 'Across context'), (Wn, W)):
    for i, pop in enumerate(POPS):
        v = P[pop].values; ax.bar(i, v.mean(), width=.65, color=PC[pop], yerr=v.std(ddof=1) / np.sqrt(len(v)), error_kw=dict(elinewidth=.8, capsize=2), zorder=2)
        ax.scatter(i + rng.uniform(-.12, .12, len(v)), v, s=5, color='#222222', alpha=.5, lw=0, zorder=3)
    ax.axhline(.5, color='k', ls='--', lw=.7); ax.set_xticks(range(len(POPS))); ax.set_xticklabels([p_.replace('-', '\n') for p_ in POPS], fontsize=5.5); ax.set_title(ttl, fontsize=7)
axs[0].set_ylabel('Choice decoding accuracy'); axs[0].set_ylim(0.2, 1); fig.suptitle('Mouse PPC — CPI class × alignment class, unit-count matched', fontsize=7, y=1.04); plt.tight_layout(); save(fig, 'mouse_2x2_decoding'); plt.show()
from scipy.stats import wilcoxon
print(f'across-context, n = {len(W)} sessions:')
for pop in POPS: print(f'  {pop:12s} {W[pop].mean():.3f} ± {W[pop].sem():.3f}   vs chance p = {wilcoxon(W[pop] - .5).pvalue:.1e}')
for a, b in (('CI-aligned', 'CI-reversed'), ('CD-aligned', 'CD-reversed'), ('CI-aligned', 'CD-aligned'), ('CI-reversed', 'CD-reversed'), ('CD-aligned', 'random'), ('CI-reversed', 'random')):
    print(f'  {a:12s} vs {b:12s}: {W[a].mean():.3f} vs {W[b].mean():.3f}  p = {wilcoxon(W[a], W[b]).pvalue:.1e}')
print('within-context:'); [print(f'  {pop:12s} {Wn[pop].mean():.3f}') for pop in POPS]""")

code(r"""# ── 2. example neurons from the off-diagonal cells ──────────────────────────
CTX_COL = {1: '#EC008C', 2: '#27AAE1'}; CTX_NAME = {1: 'Visual', 2: 'Audio'}
def choice_psth(sid, u):
    s = AVC[sid]; A = concat_epochs(s['normalized_activity'])[:, :, u]; T = s['task_df']; out = {}
    for c in (1, 2):
        m = (T['context'].values == c) & (T['outcome'].values == 1)
        out[c] = {ch: (A[m & (T['choice'].values == ch)].mean(0), A[m & (T['choice'].values == ch)].std(0) / np.sqrt((m & (T['choice'].values == ch)).sum())) for ch in (0, 1)}
    return out
def plot_examples(rows, title):
    fig, axs = plt.subplots(len(rows), 2, figsize=(3.6, 1.25 * len(rows)), dpi=150, squeeze=False)
    for i, (_, r) in enumerate(rows.iterrows()):
        P = choice_psth(r.session_id, int(r.neuron_idx)); t = np.arange(len(P[1][1][0]))   # concatenated epochs = 135 frames
        for j, c in enumerate((1, 2)):
            ax = axs[i, j]
            for ch, ls, nm in ((1, '-', 'Right'), (0, '--', 'Left')):
                m, se = P[c][ch]; ax.plot(t, m, color=CTX_COL[c], ls=ls, lw=1, label=nm); ax.fill_between(t, m - se, m + se, color=CTX_COL[c], alpha=.2, lw=0)
            for x in (60, 90): ax.axvline(x, color='grey', lw=.5, ls=':')
            fde = r.frac_dev_visual if c == 1 else r.frac_dev_audio
            ax.set_title(f'{CTX_NAME[c]}  FDE = {fde:.2f}', color=CTX_COL[c], fontsize=6)
            if j == 0: ax.set_ylabel('Norm. activity', fontsize=6); ax.legend(frameon=False, fontsize=5)
            if i == len(rows) - 1: ax.set_xlabel('Frame (concatenated epochs)', fontsize=6)
        axs[i, 0].text(-0.35, 0.5, f'{r.session_id}\nu{int(r.neuron_idx)}\nCPI {r.vis_aud_ci:+.2f}\nDGI {r.dgi_choice:+.2f}', transform=axs[i, 0].transAxes, fontsize=5, va='center', ha='right')
    fig.suptitle(title, fontsize=7, y=1.0); plt.tight_layout(); return fig
ex_a = base[(base.cpi_cls == 'CI') & (base.dgi_choice < -0.5)].sort_values('test_frac_dev', ascending=False).drop_duplicates('session_id').head(3)
ex_b = base[(base.cpi_cls == 'CD') & (base.dgi_choice > 0.8)].sort_values('test_frac_dev', ascending=False).drop_duplicates('session_id').head(3)
fig = plot_examples(ex_a, 'CPI-invariant (|CPI| < 0.1) but REVERSED choice selectivity'); save(fig, 'mouse_examples_CI_reversed'); plt.show()
fig = plot_examples(ex_b, 'CPI-dependent (|CPI| > 0.8) but ALIGNED choice selectivity'); save(fig, 'mouse_examples_CD_aligned'); plt.show()
print('CI-but-reversed pool:', int(((base.cpi_cls == 'CI') & (base.dgi_choice < -0.5)).sum()), '| CD-but-aligned pool:', int(((base.cpi_cls == 'CD') & (base.dgi_choice > 0.8)).sum()))""")

code(r"""# ── 4. decomposing the |CPI| slope: reliable-in-both vs unreliable ───────────
resp_all = df[df.is_responsive & np.isfinite(df.vis_aud_ci)].assign(abs_cpi=lambda d: d.vis_aud_ci.abs())
rel = resp_all[resp_all.usable]; unrel = resp_all[~resp_all.usable]
SPLIT = {'reliable choice selectivity in both contexts': continuum(rel, 'abs_cpi', 'abs_cpi_reliable', equal_width=True),
         'unreliable in at least one context':           continuum(unrel, 'abs_cpi', 'abs_cpi_unreliable', equal_width=True)}
edges = np.linspace(0, 1, 11); occ = resp_all.groupby(pd.cut(resp_all.abs_cpi, edges, include_lowest=True, labels=False)).usable.agg(['mean', 'size'])
fig, axs = plt.subplots(1, 3, figsize=(6.2, 1.6), dpi=150)
for ax, col, ttl in zip(axs[:2], ('within_acc', 'across_acc'), ('Within context', 'Across context')):
    for (lab, r), c in zip(SPLIT.items(), ('#1a1a1a', '#b3b3b3')):
        d = r[r.target == 'choice']; g = d.groupby('bin').agg(x=('x', 'mean'), m=(col, 'mean'), s=(col, 'sem'))
        ax.fill_between(g.x, g.m - g.s, g.m + g.s, alpha=.18, color=c); ax.plot(g.x, g.m, color=c, marker='o', ms=2.8, lw=1.3)
        sl, ic, rr, pp, _ = linregress(d.x, d[col]); ax.plot([0, 1], [ic, ic + sl], color=c, lw=.8, ls='--', label=f'{lab}  r = {rr:+.2f}')
        print(f'{ttl:15s} {lab:48s} r = {rr:+.3f}  slope = {sl:+.3f}  p = {pp:.1e}  (session×bin n = {len(d)})')
    ax.axhline(.5, color='k', ls=':', lw=.6); ax.set_xlim(0, 1); ax.set_ylim(0.3, 1); ax.set_title(ttl, fontsize=7); ax.set_xlabel('|CPI|'); ax.legend(frameon=False, fontsize=4.2, loc='lower left')
axs[0].set_ylabel('Choice decoding accuracy')
ax = axs[2]; cent = 0.5 * (edges[1:] + edges[:-1]); ax.bar(cent, 1 - occ['mean'].values, width=.09, color='#b3b3b3'); ax.set_xlabel('|CPI|'); ax.set_ylabel('Fraction unreliable\nin ≥ 1 context'); ax.set_ylim(0, 1)
for x_, n_ in zip(cent, occ['size'].values): ax.text(x_, 0.02, f'{n_}', ha='center', fontsize=4, rotation=90, color='white')
plt.tight_layout(); save(fig, 'mouse_cpi_slope_decomposed'); plt.show()
print('fraction unreliable per |CPI| bin:', np.round(1 - occ['mean'].values, 2).tolist())
for lab, r in SPLIT.items(): print(f'{lab}: sessions per bin (choice) {r[r.target=="choice"].groupby("bin").session_id.nunique().tolist()}')""")

md(r"""**Reading.** In the 2 × 2, if CI-reversed sits below chance and CD-aligned
transfers as well as CI-aligned, the CPI label is not what predicted
transfer — alignment was. In the decomposition, if the reliable subpopulation
shows a flat |CPI| curve while the unreliable one carries the slope, the
paper's Figure 2h was right because one-context silence is one way to be
misaligned; the alignment axis contains that case and the reversed case the
CPI misses.""")

nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
with open(OUT, 'w') as f: json.dump(nb, f, indent=1)
print('wrote', OUT, f'({len(cells)} cells)')
