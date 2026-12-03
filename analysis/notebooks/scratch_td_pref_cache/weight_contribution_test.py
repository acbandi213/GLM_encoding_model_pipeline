"""Per-neuron 'contribution to across-task decoding' from a population decoder trained in one task and tested in the other.
CD decoder: contribution c_i = d1_i * d2_i (unit-norm class-mean differences per task, z-scored within task) -> sums to the cosine.
Logistic decoder (L2): lw_i = w1_i * d2_i + w2_i * d1_i (train-task weight x test-task selectivity).
Reliability across trial halves, agreement with snCCGP, and whether label-half 'opposers' still oppose on the other half."""
import os, sys, runpy, numpy as np, pandas as pd
ROOT = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
fig_dir = ROOT + '/figures/scratch/Fig4_td_preferred_task/'
G = runpy.run_path(ROOT + '/analysis/paper/setup_population.py', init_globals={'fig_dir': fig_dir})
globals().update({k: v for k, v in G.items() if not k.startswith('__')})
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from td_pref_test import OUT
from sklearn.linear_model import LogisticRegression
from joblib import Parallel, delayed
pd.set_option('display.width', 250)

def per_half(X, y, ctx):
    Z = zctx(X, ctx); d, w = {}, {}
    for c in (1, 2):
        m = ctx == c; dd = Z[m][y[m] == 1].mean(0) - Z[m][y[m] == 0].mean(0); d[c] = dd / (np.linalg.norm(dd) or 1)
        w[c] = LogisticRegression(C=0.1, max_iter=2000).fit(Z[m], y[m]).coef_[0]; w[c] = w[c] / (np.linalg.norm(w[c]) or 1)
    M = sn._decode_matrix(X.astype(float), y, ctx, method='fast')
    return dict(d1=d[1], d2=d[2], c_cd=d[1] * d[2], w1=w[1], w2=w[2], c_lr=w[1] * d[2] + w[2] * d[1], w_both=np.abs(w[1]) + np.abs(w[2]),
                snCCGP=np.nanmean([M['1_2'], M['2_1']], 0), wmax=np.fmax(M['1_1'], M['2_2']))

def job(name, sid):
    e = SESS_OF[name][sid]; g = np.asarray(e['group'], int); X = e['X'][:, g]; y = e['y'].astype(int); ctx = e['ctx'].astype(int)
    A, B = make_halves(y, ctx); out = {}
    for h, m in (('A', A), ('B', B)):
        try: out[h] = per_half(X[m], y[m], ctx[m])
        except Exception as ex: return []
    rows = pd.DataFrame({'dataset': name, 'sid': sid, 'col': g, **{f'{k}_{h}': v[k] for h, v in out.items() for k in v}})
    return [rows]
T = pd.concat([r for rr in Parallel(n_jobs=-1)(delayed(job)(n, s) for n in SESS_OF for s in SESS_OF[n]) for r in rr], ignore_index=True)
T.to_csv(os.path.join(OUT, 'weight_contribution.csv'), index=False)
from scipy.stats import spearmanr
print('=== per-session rank correlations (median over sessions) ===')
rows = []
for (name, sid), d in T.groupby(['dataset', 'sid']):
    if len(d) < 12: continue
    r = lambda a, b: spearmanr(d[a], d[b]).correlation
    rows.append(dict(dataset=name.split(' — ')[0], sid=sid, n=len(d),
                     rel_snCCGP=r('snCCGP_A', 'snCCGP_B'), rel_c_cd=r('c_cd_A', 'c_cd_B'), rel_c_lr=r('c_lr_A', 'c_lr_B'), rel_w1=r('w1_A', 'w1_B'), rel_d1=r('d1_A', 'd1_B'),
                     c_cd_vs_snCCGP=r('c_cd_A', 'snCCGP_A'), c_lr_vs_snCCGP=r('c_lr_A', 'snCCGP_A'), c_lr_vs_c_cd=r('c_lr_A', 'c_cd_A'), wboth_vs_snCCGP=r('w_both_A', 'snCCGP_A')))
R = pd.DataFrame(rows); print(R.groupby('dataset').median(numeric_only=True).round(3).T)
print('\n=== bottom quartile by each index on half A: what do those neurons do on half B? (pooled per species) ===')
for name, d in T.groupby('dataset'):
    for idx in ('snCCGP', 'c_cd', 'c_lr'):
        lo = d[f'{idx}_A'] <= d[f'{idx}_A'].quantile(.25); hi = d[f'{idx}_A'] >= d[f'{idx}_A'].quantile(.75); mid = ~lo & ~hi
        f = lambda m: f"c_cd_B {d.c_cd_B[m].mean():+.4f}  (oppose: {(d.c_cd_B[m] < 0).mean():.2f})  snCCGP_B {d.snCCGP_B[m].mean():.3f}  wmax_B {d.wmax_B[m].mean():.3f}"
        print(f"{name.split(' — ')[0]:12s} by {idx:7s}: TD-tail -> {f(lo)} | Int -> {f(mid)} | TI-tail -> {f(hi)}")
    print(f"{name.split(' — ')[0]:12s} share of all neurons with c_cd < 0 on half A: {(d.c_cd_A < 0).mean():.2f}; on both halves: {((d.c_cd_A < 0) & (d.c_cd_B < 0)).mean():.2f} (independent-noise expectation {(d.c_cd_A < 0).mean() * (d.c_cd_B < 0).mean():.2f})")
