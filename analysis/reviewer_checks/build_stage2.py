"""Builds analysis/reviewer_checks/stage2_strength.ipynb (Stage 2 of the reviewer checks: consistency versus signal strength).

    python analysis/reviewer_checks/build_stage2.py
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=28800 analysis/reviewer_checks/stage2_strength.ipynb
"""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))

md(r"""# Reviewer checks · Stage 2 — consistency across tasks, or signal strength?

**Question (reviewer 2).** Does the cross-task generalization index measure whether a neuron's choice code is *consistent* across tasks, or
only how *strong* it is? A weakly tuned neuron has an index near 0.5 whatever its consistency, so the TD tail could simply collect weak
neurons and the TI tail strong ones.

**How.** Five analyses, all at the **full** setting on the v5 data (mouse −2 to −1 s before turn onset, macaque ±50 ms around movement onset),
labels `066f0f72`, readouts as Figure 4 (`ed8664c1`):

1. a per-neuron transfer ratio that divides out within-task strength;
2. TI-only / TD-only readouts against random sets matched to them in best-task accuracy (new sandbox flag `match='wmax5'`; the TI, TD and
   random draws themselves are the paper's);
3. the three-point and the removal with 10, 20 and 30 % tails;
4. the split-half reliability of the index against a label-shuffle null;
5. the retained fraction (across − 0.5) / (within − 0.5) per session.

Session = unit (macaque probes pooled within a session); two-sided Wilcoxon signed-rank, exact P.""")

code(r"""import os, sys, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import wilcoxon, spearmanr
from joblib import Parallel, delayed
warnings.filterwarnings('ignore')
ROOT = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + '/paper_figures')
OUT = os.path.join(ROOT, 'analysis', 'reviewer_checks'); TAB = os.path.join(OUT, 'tables', ''); FIG = os.path.join(OUT, 'figures', '')
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 40)
from analysis.sandbox import sandbox as sb
import analysis.sn_ccgp as sn
from windows import PAPER_WINDOW
MOUSE, FEF = 'Mouse PPC — choice', 'Macaque FEF — hemifield'
def settings(k=None, n_bins=None, match=None):
    k = k or {MOUSE: 2, FEF: 1}; n_bins = n_bins or {MOUSE: 10, FEF: 5}
    return sb.settings(mode='full', window=PAPER_WINDOW, sn_method='fast', sn_weights=None, gate=None, index='snCCGP', rule=('bins', k), n_bins=n_bins,
                       norm='zctx', axis='meandiff', min_units=6, match=match, n_per_bin={MOUSE: 10, FEF: 6})
def wsr(a, b=None):
    a = np.asarray(a, float); d = a if b is None else a - np.asarray(b, float); d = d[np.isfinite(d)]
    return (float(wilcoxon(d).pvalue), len(d)) if len(d) >= 5 and np.any(d != 0) else (np.nan, len(d))
sb.init(os.path.join(FIG, 'stage2_sandbox_setup', ''), window=PAPER_WINDOW)
S0 = settings(); L = sb.label_table(S0, verbose=False); LA = L[L.half == 'all'].copy()
print('labels', sb.shash(S0, sb.LABEL_KEYS), '· readouts', sb.shash(S0, sb.DEC_KEYS), '· mode full')""")

md(r"""## 1 · Per-neuron transfer ratio

ratio = (index − 0.5) / (within-task accuracy − 0.5) for neurons with within-task accuracy ≥ 0.55: the share of a neuron's own within-task
signal that survives the task change (1 = all of it, 0 = none, < 0 = reversed). If the index only tracked strength, the ratio would be flat
across the index classes. Displayed clipped to [−1.5, 1.5].""")
code(r"""rows, per = [], []
for name, d in LA.groupby('dataset', sort=False):
    k = d[d.sn_within >= .55].copy(); k['ratio'] = (k.snCCGP - .5) / (k.sn_within - .5)
    LA.loc[k.index, 'ratio'] = k.ratio
    ps = [(spearmanr(g.ratio, g.sn_within).correlation, spearmanr(g.snCCGP, g.sn_within).correlation, spearmanr(gg.snCCGP, gg.sn_within).correlation)
          for (_, g), (_, gg) in zip(k.groupby('sid'), d[d.sid.isin(k.sid.unique())].groupby('sid')) if len(g) >= 10]
    rows.append(dict(dataset=sb.SHORT[name], n_neurons=len(d), n_kept=len(k), frac_kept=len(k) / len(d), n_clipped=int((k.ratio.abs() > 1.5).sum()),
                     ratio_median=k.ratio.median(), **{f'ratio_median_{c}': k[k.cls == c].ratio.median() for c in ('TD', 'Int', 'TI')},
                     rho_ratio_within_pooled=spearmanr(k.ratio, k.sn_within).correlation, rho_ratio_within_session_median=np.median([p[0] for p in ps]),
                     rho_index_within_pooled_kept=spearmanr(k.snCCGP, k.sn_within).correlation, rho_index_within_session_median_kept=np.median([p[1] for p in ps]),
                     rho_index_within_pooled_all=spearmanr(d.snCCGP, d.sn_within).correlation, rho_index_within_session_median_all=np.median([p[2] for p in ps]),
                     n_sessions=len(ps)))
RT = pd.DataFrame(rows); RT.to_csv(TAB + 'stage2_ratio.csv', index=False, float_format='%.17g'); print(RT.round(3).T.to_string())
LA[['dataset', 'sid', 'col', 'snCCGP', 'sn_within', 'wmax', 'cls', 'ratio']].to_csv(TAB + 'stage2_ratio_neurons.csv', index=False, float_format='%.17g')""")
code(r"""CLS = {'TD': '#111111', 'Int': '#BBBBBB', 'TI': '#1E86B5'}
fig, axs = plt.subplots(2, 2, figsize=(5.4, 3.8))
for i, (name, d) in enumerate(LA.groupby('dataset', sort=False)):
    b1 = np.arange(.1, 1.0001, .025)
    axs[i, 0].hist([d[d.cls == c].snCCGP.clip(.1, 1) for c in CLS], bins=b1, stacked=True, color=list(CLS.values()), alpha=.8, label=list(CLS))
    axs[i, 0].set_xlabel('cross-task generalization index', fontsize=7); axs[i, 0].axvline(.5, color='k', ls=':', lw=.6)
    k = d[np.isfinite(d.ratio)]; b2 = np.arange(-1.5, 1.5001, .1)
    axs[i, 1].hist([k[k.cls == c].ratio.clip(-1.5, 1.5) for c in CLS], bins=b2, stacked=True, color=list(CLS.values()), alpha=.8)
    axs[i, 1].set_xlabel('(index − .5) / (within − .5)', fontsize=7); axs[i, 1].axvline(0, color='k', ls=':', lw=.6); axs[i, 1].axvline(1, color='k', ls=':', lw=.6)
    axs[i, 0].set_title(f'{sb.SHORT[name]} · all choice neurons (n = {len(d):,})', fontsize=7); axs[i, 1].set_title(f'{sb.SHORT[name]} · within ≥ 0.55 (n = {len(k):,})', fontsize=7)
    for a in axs[i]: a.set_ylabel('neurons', fontsize=7); a.tick_params(labelsize=6); [a.spines[s].set_visible(False) for s in ('top', 'right')]
axs[0, 0].legend(frameon=False, fontsize=6)
plt.tight_layout(); plt.savefig(FIG + 'stage2_ratio_hist.png', dpi=200, facecolor='white'); plt.savefig(FIG + 'stage2_ratio_hist.svg', facecolor='white'); plt.show()""")

md(r"""## 2 · Strength-matched three-point

Per session, split direction and draw: the paper's TI-only, TD-only and random draws (Figure 4h, n), plus two new random draws — one with
exactly the same number of neurons in each quintile of best-task accuracy (`wmax`, quintiles within the session's choice neurons on the
label half) as the TI draw (`random_mTI`), one matched to the TD draw (`random_mTD`). Labels and `wmax` from one trial half, readout on the other.""")
code(r"""SM = settings(match='wmax5'); print('readouts', sb.shash(SM, sb.DEC_KEYS))
T = sb.run_cached(sb._three_job, 's5_three_point', SM, L)
C = T.groupby(['dataset', 'sid', 'pop'], as_index=False)[['within_cd', 'across_cd', 'wmax_mean']].mean()
rows = []
for name, d in C.groupby('dataset', sort=False):
    for y in ('across_cd', 'within_cd', 'wmax_mean'):
        W = d.pivot(index='sid', columns='pop', values=y).dropna()
        r = dict(dataset=sb.SHORT[name], measure=y, n=len(W), **{p: W[p].mean() for p in ('TD', 'random_mTD', 'random', 'random_mTI', 'TI')})
        for a, b in (('TI', 'random_mTI'), ('TD', 'random_mTD'), ('TI', 'random'), ('TD', 'random')):
            r[f'd_{a}_{b}'] = (W[a] - W[b]).mean(); r[f'P_{a}_{b}'] = wsr(W[a], W[b])[0]; r[f'n_{a}_gt_{b}'] = f'{int((W[a] > W[b]).sum())}/{len(W)}'
        rows.append(r)
SMT = pd.DataFrame(rows); SMT.to_csv(TAB + 'stage2_strength_matched.csv', index=False, float_format='%.17g')
print('mode: full'); print(SMT.round(4).T.to_string())""")
code(r"""POPS = [('TD', 'TD only', '#111111'), ('random_mTD', 'random,\nTD-matched', '#8C7A3A'), ('random', 'random', '#D9B449'), ('random_mTI', 'random,\nTI-matched', '#8FB8CC'), ('TI', 'TI only', '#1E86B5')]
fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.2), sharey=True)
for ax, (name, d) in zip(axs, C.groupby('dataset', sort=False)):
    W = d.pivot(index='sid', columns='pop', values='across_cd').dropna()[[p for p, _, _ in POPS]]
    for _, r in W.iterrows(): ax.plot(range(5), r.values, color='#DDDDDD', lw=.4, zorder=0)
    for x, (p, lab, c) in enumerate(POPS): ax.errorbar(x, W[p].mean(), yerr=W[p].sem(), fmt='o', color=c, ms=4)
    ax.axhline(.5, color='k', ls='--', lw=.6); ax.set_xticks(range(5)); ax.set_xticklabels([l for _, l, _ in POPS], fontsize=5.5)
    ax.set_title(f'{sb.SHORT[name]} (n = {len(W)} sessions)', fontsize=7); ax.tick_params(labelsize=6); [ax.spines[s].set_visible(False) for s in ('top', 'right')]
axs[0].set_ylabel('across-task accuracy', fontsize=7); axs[0].set_ylim(0, 1.02)
plt.tight_layout(); plt.savefig(FIG + 'stage2_strength_matched_three_point.png', dpi=200, facecolor='white'); plt.savefig(FIG + 'stage2_strength_matched_three_point.svg', facecolor='white'); plt.show()""")

md(r"""## 3 · Tail size: 10, 20 and 30 %

The index cut into 10 equal-count bins in **both** species (the paper uses 10 bins for the mouse and 5 for the macaque; 2 of 10 = 1 of 5),
TD = lowest k bins, TI = highest k bins, k = 1, 2, 3. Each tail size has its own label table; readouts as Figure 4h, n and ED 5.""")
code(r"""rows = []
for k in (1, 2, 3):
    S = settings(k={MOUSE: k, FEF: k}, n_bins={MOUSE: 10, FEF: 10}); Lk = sb.label_table(S, verbose=False)
    C3 = sb.three_point(Lk, S); St = sb.lesion_stats(sb.lesions(Lk, S))
    for name, d in C3.groupby('dataset', sort=False):
        W = d.pivot(index='sid', columns='pop', values='across_cd').dropna(); sh = sb.SHORT[name]
        r = dict(tail=f'{10 * k} %', dataset=sh, labels=sb.shash(S, sb.LABEL_KEYS), n_three_point=len(W), TD=W.TD.mean(), random=W.random.mean(), TI=W.TI.mean(),
                 P_TI_random=wsr(W.TI, W.random)[0], P_TD_random=wsr(W.TD, W.random)[0])
        for les in ('− TI', '− TD'):
            x = St[(St.species == sh) & (St.variable == 'across') & (St.lesion == les)].iloc[0]
            r[f'removal{les.replace("− ", "_")}_vs_random'] = x.vs_random; r[f'P_removal{les.replace("− ", "_")}'] = x.p; r['n_removal'] = x.n_sessions
        rows.append(r)
TS = pd.DataFrame(rows); TS.to_csv(TAB + 'stage2_tail_size.csv', index=False, float_format='%.17g')
print('mode: full · across-task accuracy; removal = Δ across-task accuracy minus the size-matched random removal'); print(TS.round(4).to_string(index=False))""")

md(r"""## 4 · Split-half reliability of the index

The index of every choice neuron on the two halves of each of the paper's 10 interleaved trial splits (label table `066f0f72`); Spearman
between halves within each session (sessions with ≥ 10 neurons), median over sessions, mean over splits; pooled over sessions as well
(the ED 8b quantity for the networks). Null: choice labels shuffled within each task, halves re-drawn, the index recomputed on both halves,
100 shuffles (same estimator, same code path, `sn._decode_matrix`).""")
code(r"""def split_rho(Lx):
    out = []
    for (name, seed), d in Lx[Lx.seed >= 0].groupby(['dataset', 'seed']):
        A = d[d.half == 'A'].set_index(['sid', 'col']).snCCGP; B = d[d.half == 'B'].set_index(['sid', 'col']).snCCGP.reindex(A.index)
        ok = np.isfinite(A) & np.isfinite(B); A, B = A[ok], B[ok]
        per = [spearmanr(A.xs(s, level='sid'), B.xs(s, level='sid')).correlation for s in A.index.get_level_values('sid').unique() if len(A.xs(s, level='sid')) >= 10]
        out.append(dict(dataset=name, seed=seed, rho_session_median=np.median(per), rho_pooled=spearmanr(A, B).correlation, n_sessions=len(per)))
    return pd.DataFrame(out)
OBS = split_rho(L).groupby('dataset', sort=False).mean(numeric_only=True).drop(columns='seed')
def null_job(name, sid, X, y0, ctx, g, six, n_shuf):
    # self-contained (joblib workers do not see sb.init): one session, every shuffle
    import numpy as np, pandas as pd, analysis.sn_ccgp as sn
    from analysis.sandbox.sandbox import make_halves
    out = []
    for rep in range(n_shuf):
        rng = np.random.default_rng([11, rep, six]); y = y0.copy()
        for c in (1, 2): m = np.flatnonzero(ctx == c); y[m] = y[rng.permutation(m)]
        A, B = make_halves(y, ctx, seed=int(rng.integers(1 << 30)))
        out += [pd.DataFrame(dict(dataset=name, sid=sid, seed=rep, half=h, col=g, snCCGP=sn._summarise(sn._decode_matrix(X[m], y[m], ctx[m], method='fast'))['snCCGP']))
                for h, m in (('A', A), ('B', B))]
    return out
N_SHUF = 100
out = Parallel(n_jobs=-1)(delayed(null_job)(n, s, np.asarray(e['X'][:, e['group']], float), e['y'], e['ctx'], np.asarray(e['group'], int), sb.SID_IX[n][s], N_SHUF)
                          for n in sb.SESS_OF for s, e in sb.SESS_OF[n].items())
NUL = split_rho(pd.concat([x for xx in out for x in xx], ignore_index=True))
rows = []
for name in sb.SESS_OF:
    o = OBS.loc[name]; nn = NUL[NUL.dataset == name]
    rows.append(dict(dataset=sb.SHORT[name], n_sessions=int(o.n_sessions), rho_session_median=o.rho_session_median, rho_pooled=o.rho_pooled,
                     spearman_brown_session=2 * o.rho_session_median / (1 + o.rho_session_median),
                     null_mean=nn.rho_session_median.mean(), null_95=nn.rho_session_median.quantile(.95), null_max=nn.rho_session_median.max(),
                     P_empirical=(1 + (nn.rho_session_median >= o.rho_session_median).sum()) / (1 + len(nn)),
                     null_pooled_mean=nn.rho_pooled.mean(), null_pooled_95=nn.rho_pooled.quantile(.95), n_shuffles=len(nn)))
REL = pd.DataFrame(rows); REL.to_csv(TAB + 'stage2_split_half_reliability.csv', index=False, float_format='%.17g'); print('mode: full (10 splits; 100 shuffles)'); print(REL.round(4).to_string(index=False))""")

md(r"""## 5 · Retained fraction per session (the number for the main text)

(across − 0.5) / (within − 0.5) of the TD-only, random and TI-only populations of Figure 4h, n (`ed8664c1`), per session; Wilcoxon TI vs random
and TD vs random. Also with sessions whose population's within-task accuracy is < 0.55 left out (the ratio is unstable near 0.5).""")
code(r"""C0 = sb.three_point(L, S0); rows = []
for name, d in C0.groupby('dataset', sort=False):
    W = d.pivot(index='sid', columns='pop', values=['within_cd', 'across_cd']).dropna(); R = (W.across_cd - .5) / (W.within_cd - .5)
    for filt in ('all sessions', 'within ≥ 0.55'):
        RR = R if filt == 'all sessions' else R[(W.within_cd >= .55).all(1)]
        rows.append(dict(dataset=sb.SHORT[name], sessions=filt, n=len(RR), **{f'{p}_mean': RR[p].mean() for p in ('TD', 'random', 'TI')},
                         **{f'{p}_median': RR[p].median() for p in ('TD', 'random', 'TI')},
                         P_TI_random=wsr(RR.TI, RR.random)[0], P_TD_random=wsr(RR.TD, RR.random)[0], P_TI_TD=wsr(RR.TI, RR.TD)[0]))
RF = pd.DataFrame(rows); RF.to_csv(TAB + 'stage2_retained_fraction.csv', index=False, float_format='%.17g'); print('mode: full'); print(RF.round(4).to_string(index=False))""")

nb['cells'] = C; nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, os.path.join(HERE, 'stage2_strength.ipynb')); print('written', os.path.join(HERE, 'stage2_strength.ipynb'))
