"""Builds analysis/reviewer_checks/stage4_rotation.ipynb (Stage 4 of the reviewer checks: rotation surrogate for the index distribution).

    python analysis/reviewer_checks/build_stage4.py
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=14400 analysis/reviewer_checks/stage4_rotation.ipynb
"""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))

md(r"""# Reviewer checks · Stage 4 — do real neurons sit closer to the shared and task-specific axes than random mixing predicts?

**Question (reviewer 4).** Would a population with the same geometry but random single-unit mixing produce the same index distribution and
the same TI / TD subset effects? If yes, the TI / TD tails say nothing about single neurons beyond the population geometry.

**How.** Per session, the choice (mouse) or direction (macaque) neurons' decision-window activity is **z-scored within each task** (so that
units are on one scale before mixing) and multiplied by a random orthogonal matrix `Q` (Haar; the same `Q` for both tasks). That keeps all
pairwise distances, both tasks' coding directions and their alignment, and every readout of the whole population; it destroys which neuron
is which. The rotated "units" then go through the paper's own code (`sandbox._index_job`, `classify`, `_three_job`; `stage4_lib.py`).

* **Reference = the real neurons on the same input** (`Q` = identity, per-task z-scored activity). This is the index on recentred activity
  (Stage 1 §4: 78 % / 88 % of the paper's TD labels kept); the paper's own raw-activity index is printed alongside.
* **Surrogate 1:** `Q` Haar over all neurons, 50 rotations per session.
* **Surrogate 2:** a Haar rotation inside the 3-D subspace spanned by the two tasks' choice coding directions and the task axis, identity
  elsewhere, 50 rotations (tail fractions only).

**Mode: full** (10 trial splits × 2 directions, 5 draws per subset, 20 % tails cut over sessions per split and half; v5 data: mouse −2 to −1 s
before turn onset, macaque ±50 ms around movement onset). Runtime ≈ 2 s per rotation of every session, so no reduced design was needed.""")

code(r"""import os, sys, time, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import wilcoxon, kurtosis
from joblib import Parallel
warnings.filterwarnings('ignore')
ROOT = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + '/paper_figures')
OUT = os.path.join(ROOT, 'analysis', 'reviewer_checks'); TAB = os.path.join(OUT, 'tables', ''); FIG = os.path.join(OUT, 'figures', '')
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 40)
from analysis.sandbox import sandbox as sb
from analysis.reviewer_checks import stage4_lib as R4
from windows import PAPER_WINDOW
MOUSE, FEF = 'Mouse PPC — choice', 'Macaque FEF — hemifield'
S = sb.settings(mode='full', window=PAPER_WINDOW, sn_method='fast', sn_weights=None, gate=None, index='snCCGP', rule=('bins', {MOUSE: 2, FEF: 1}),
                n_bins={MOUSE: 10, FEF: 5}, norm='zctx', axis='meandiff', min_units=6, n_per_bin={MOUSE: 10, FEF: 6})
sb.init(os.path.join(FIG, 'stage4_sandbox_setup', ''), window=PAPER_WINDOW)
LP = sb.label_table(S, verbose=False)               # the paper's labels (raw-activity index), for context
N_ROT = 50
def wsr(a, b=None):
    a = np.asarray(a, float); d = a if b is None else a - np.asarray(b, float); d = d[np.isfinite(d)]
    return float(wilcoxon(d).pvalue) if len(d) >= 5 and np.any(d != 0) else np.nan""")

code(r"""t0 = time.time(); IDX, TP = {}, {}
with Parallel(n_jobs=-1) as par:
    L, C3 = R4.run('none', 0, S, sb.SESS_OF, sb.SID_IX, par); IDX[('none', 0)] = L[L.half == 'all'][['dataset', 'sid', 'col', 'snCCGP']]; TP[('none', 0)] = C3
    for kind in ('full', 'sub3'):
        for r in range(N_ROT):
            L, C3 = R4.run(kind, r, S, sb.SESS_OF, sb.SID_IX, par, three=(kind == 'full'))
            IDX[(kind, r)] = L[L.half == 'all'][['dataset', 'sid', 'col', 'snCCGP']]
            if C3 is not None: TP[(kind, r)] = C3
print(f'{1 + 2 * N_ROT} runs in {time.time() - t0:.0f} s')
pd.concat([v.assign(kind=k, rot=r) for (k, r), v in IDX.items()]).to_parquet(TAB + 'stage4_index_all_rotations.parquet')
pd.concat([v.assign(kind=k, rot=r) for (k, r), v in TP.items()]).to_csv(TAB + 'stage4_three_point_rotations.csv', index=False, float_format='%.17g')""")

md(r"""## 3 · The index distribution: real neurons vs rotated units

Cuts = the real neurons' 20 % tails on this input (pooled over sessions, per species), so the real tail fractions are 0.20 by construction and
the question is how much of the distribution rotated units put beyond the same cuts. Empirical P = the share of rotations at least as far
from the surrogate mean as the real value (two-sided), (k + 1) / (n + 1).""")
code(r"""def stats(v, lo, hi):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return dict(frac_TI_tail=np.mean(v >= hi), frac_TD_tail=np.mean(v <= lo), frac_tails=np.mean((v >= hi) | (v <= lo)), frac_below_05=np.mean(v < .5),
                sd=v.std(), excess_kurtosis=kurtosis(v), p05=np.percentile(v, 5), p95=np.percentile(v, 95))
rows, CUTS = [], {}
for name in (MOUSE, FEF):
    real = IDX[('none', 0)]; real = real[real.dataset == name].snCCGP; lo, hi = real.quantile(.2), real.quantile(.8); CUTS[name] = (lo, hi)
    R = stats(real, lo, hi); paper = LP[(LP.dataset == name) & (LP.half == 'all')].snCCGP
    rows.append(dict(dataset=sb.SHORT[name], source='paper index (raw activity), own cuts', n=len(paper), **stats(paper, paper.quantile(.2), paper.quantile(.8))))
    rows.append(dict(dataset=sb.SHORT[name], source='real neurons (per-task z-scored)', n=len(real), **R))
    for kind, lab in (('full', 'rotation, all neurons'), ('sub3', 'rotation, 3-D coding/task subspace')):
        Ss = pd.DataFrame([stats(IDX[(kind, r)].query('dataset == @name').snCCGP, lo, hi) for r in range(N_ROT)])
        row = dict(dataset=sb.SHORT[name], source=f'{lab}: mean of {N_ROT}', n=len(real), **Ss.mean().to_dict()); rows.append(row)
        rows.append(dict(dataset=sb.SHORT[name], source=f'{lab}: 2.5th pct', **Ss.quantile(.025).to_dict()))
        rows.append(dict(dataset=sb.SHORT[name], source=f'{lab}: 97.5th pct', **Ss.quantile(.975).to_dict()))
        rows.append(dict(dataset=sb.SHORT[name], source=f'{lab}: empirical P (real vs surrogate)',
                         **{k: (1 + int((np.abs(Ss[k] - Ss[k].mean()) >= abs(R[k] - Ss[k].mean())).sum())) / (1 + N_ROT) for k in Ss.columns}))
ST4 = pd.DataFrame(rows); ST4.to_csv(TAB + 'stage4_distribution_stats.csv', index=False, float_format='%.17g')
print(f'mode: full · {N_ROT} rotations per surrogate · cuts (TD <=, TI >=): ' + ', '.join(f'{sb.SHORT[n]} {lo:.3f} / {hi:.3f}' for n, (lo, hi) in CUTS.items()))
print(ST4.round(4).to_string(index=False))""")
code(r"""fig, axs = plt.subplots(2, 2, figsize=(5.6, 3.8), sharex=True); bins = np.arange(.1, 1.0001, .02); ctr = .5 * (bins[1:] + bins[:-1])
for j, (kind, lab) in enumerate((('full', 'rotation, all neurons'), ('sub3', 'rotation, 3-D subspace'))):
    for i, name in enumerate((MOUSE, FEF)):
        ax = axs[i, j]; real = IDX[('none', 0)].query('dataset == @name').snCCGP
        H = np.array([np.histogram(IDX[(kind, r)].query('dataset == @name').snCCGP, bins, density=True)[0] for r in range(N_ROT)])
        ax.fill_between(ctr, np.percentile(H, 2.5, 0), np.percentile(H, 97.5, 0), color='#BBBBBB', alpha=.6, lw=0, label=f'{lab} (95 % band)')
        ax.plot(ctr, H.mean(0), color='#777777', lw=.8)
        ax.step(ctr, np.histogram(real, bins, density=True)[0], where='mid', color='#1E86B5' if i == 0 else '#C0392B', lw=1, label='real neurons')
        for v in CUTS[name]: ax.axvline(v, color='k', ls=':', lw=.6)
        ax.set_title(f'{sb.SHORT[name]} · {lab}', fontsize=7); ax.tick_params(labelsize=6); ax.legend(frameon=False, fontsize=5, loc='upper left')
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
        if j == 0: ax.set_ylabel('density', fontsize=7)
        if i == 1: ax.set_xlabel('cross-task generalization index', fontsize=7)
plt.tight_layout(); plt.savefig(FIG + 'stage4_index_hist_real_vs_rotated.png', dpi=200, facecolor='white'); plt.savefig(FIG + 'stage4_index_hist_real_vs_rotated.svg', facecolor='white'); plt.show()""")

md(r"""## 4 · TI-only / random / TD-only on rotated units

The three-point readout (Figure 4h, n) run on the rotated units, with rotated-unit labels from the other trial half — same code, same splits
and draws. If fixed random loadings also give reliable labels, TI > random > TD should hold on surrogates too; the question is by how much.""")
code(r"""def tp_summary(C):
    out = {}
    for name, d in C.groupby('dataset', sort=False):
        W = d.pivot(index='sid', columns='pop', values='across_cd').dropna()
        out[name] = dict(n=len(W), TD=W.TD.mean(), random=W.random.mean(), TI=W.TI.mean(), d_TI_random=(W.TI - W.random).mean(), d_TD_random=(W.TD - W.random).mean(),
                         P_TI_random=wsr(W.TI, W.random), P_TD_random=wsr(W.TD, W.random), ordered=bool((W.TI.mean() > W.random.mean()) and (W.random.mean() > W.TD.mean())))
    return out
REAL = tp_summary(TP[('none', 0)]); SUR = [tp_summary(TP[('full', r)]) for r in range(N_ROT)]
rows = []
for name in (MOUSE, FEF):
    sh = sb.SHORT[name]; s = pd.DataFrame([x[name] for x in SUR]); rr = REAL[name]
    rows.append(dict(dataset=sh, source='real neurons (per-task z-scored input)', **rr))
    rows.append(dict(dataset=sh, source=f'rotation, all neurons: mean of {N_ROT}', **s.drop(columns='ordered').mean().to_dict(), ordered=f"{int(s.ordered.sum())}/{N_ROT}"))
    rows.append(dict(dataset=sh, source='rotation: 2.5th pct', **s.drop(columns='ordered').quantile(.025).to_dict()))
    rows.append(dict(dataset=sh, source='rotation: 97.5th pct', **s.drop(columns='ordered').quantile(.975).to_dict()))
    rows.append(dict(dataset=sh, source='rotations with P_TI_random < 0.05 / P_TD_random < 0.05', P_TI_random=float((s.P_TI_random < .05).mean()), P_TD_random=float((s.P_TD_random < .05).mean())))
    rows.append(dict(dataset=sh, source='empirical P, real vs rotation (two-sided)', **{k: (1 + int((np.abs(s[k] - s[k].mean()) >= abs(rr[k] - s[k].mean())).sum())) / (1 + N_ROT)
                                                                                    for k in ('TD', 'random', 'TI', 'd_TI_random', 'd_TD_random')}))
TPS = pd.DataFrame(rows); TPS.to_csv(TAB + 'stage4_three_point_real_vs_rotated.csv', index=False, float_format='%.17g')
print('mode: full'); print(TPS.round(4).to_string(index=False))""")
code(r"""fig, axs = plt.subplots(1, 2, figsize=(5.0, 2.2), sharey=True); POP = {'TD': '#111111', 'random': '#D9B449', 'TI': '#1E86B5'}
for ax, name in zip(axs, (MOUSE, FEF)):
    s = pd.DataFrame([x[name] for x in SUR]); rr = REAL[name]
    for i, p in enumerate(('TD', 'random', 'TI')):
        ax.violinplot(s[p], positions=[i + .18], widths=.3, showextrema=False)
        ax.plot(i - .18, rr[p], 'o', color=POP[p], ms=5)
    ax.axhline(.5, color='k', ls='--', lw=.6); ax.set_xticks(range(3)); ax.set_xticklabels(['TD only', 'random', 'TI only'], fontsize=6)
    ax.set_title(f'{sb.SHORT[name]}: real (dots) vs {N_ROT} rotations (violins)', fontsize=6.5); ax.tick_params(labelsize=6)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
axs[0].set_ylabel('across-task accuracy', fontsize=7)
plt.tight_layout(); plt.savefig(FIG + 'stage4_three_point_real_vs_rotated.png', dpi=200, facecolor='white'); plt.savefig(FIG + 'stage4_three_point_real_vs_rotated.svg', facecolor='white'); plt.show()""")

nb['cells'] = C; nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, os.path.join(HERE, 'stage4_rotation.ipynb')); print('written', os.path.join(HERE, 'stage4_rotation.ipynb'))
