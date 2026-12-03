"""Census of candidate 'choice-selective' gates for the snCCGP population, and the Fig4 three-point under two tuning gates."""
import os, sys, runpy, numpy as np, pandas as pd
ROOT = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
fig_dir = ROOT + '/figures/scratch/Fig4_td_preferred_task/'
G = runpy.run_path(ROOT + '/analysis/paper/setup_population.py', init_globals={'fig_dir': fig_dir})
globals().update({k: v for k, v in G.items() if not k.startswith('__')})
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from td_pref_test import cd_decode_ctx, OUT, SEEDS, DIRS, COMP_NORM, SID_IX
from joblib import Parallel, delayed
pd.set_option('display.width', 250)
N_PERM = 200

# ── (A) all-trial per-neuron accuracies + shuffle null + GLM choice ΔFDE ──
def census(name, sid):
    e = SESS_OF[name][sid]; g = np.asarray(e['group'], int); X = e['X'][:, g].astype(float); y = e['y'].astype(int); ctx = e['ctx'].astype(int)
    M = sn._decode_matrix(X, y, ctx, method='fast'); wmax = np.fmax(M['1_1'], M['2_2'])
    rng = np.random.default_rng(SID_IX[name][sid]); null = np.zeros((N_PERM, len(g)))
    for p in range(N_PERM):
        yp = y.copy()
        for c in (1, 2): m = np.flatnonzero(ctx == c); yp[m] = yp[rng.permutation(m)]
        Mp = sn._decode_matrix(X, yp, ctx, method='fast'); null[p] = np.fmax(Mp['1_1'], Mp['2_2'])
    pval = (1 + (null >= wmax[None]).sum(0)) / (1 + N_PERM)
    A, B = make_halves(y, ctx); MA = sn._decode_matrix(X[A], y[A], ctx[A], method='fast'); MB = sn._decode_matrix(X[B], y[B], ctx[B], method='fast')
    return pd.DataFrame(dict(dataset=name, sid=sid, col=g, w1=M['1_1'], w2=M['2_2'], wmax=wmax, p_shuffle=pval, null95=np.quantile(null, .95, axis=0),
                             snCCGP=np.nanmean([M['1_2'], M['2_1']], 0), wmaxA=np.fmax(MA['1_1'], MA['2_2']), wmaxB=np.fmax(MB['1_1'], MB['2_2']),
                             ccgpA=np.nanmean([MA['1_2'], MA['2_1']], 0), ccgpB=np.nanmean([MB['1_2'], MB['2_1']], 0), n_trials=len(y)))
_cf = os.path.join(OUT, 'gate_census.csv')
C = pd.read_csv(_cf) if os.path.exists(_cf) else pd.concat(Parallel(n_jobs=-1)(delayed(census)(n, s) for n in SESS_OF for s in SESS_OF[n]), ignore_index=True)
# GLM choice ΔFDE
mg = mdf[mdf.is_choice].copy(); mg['delta_choice'] = mg[['delta_choice_spatial', 'delta_turn_onset']].clip(lower=0).sum(1); mg = mg[['session_id', 'neuron_idx', 'delta_choice']].rename(columns={'session_id': 'sid', 'neuron_idx': 'col'}); mg['dataset'] = 'Mouse PPC — choice'
C = C.drop(columns=['delta_choice'], errors='ignore').merge(mg, on=['dataset', 'sid', 'col'], how='left')
C.to_csv(os.path.join(OUT, 'gate_census.csv'), index=False)

GATES = {'none': lambda d: np.ones(len(d), bool), 'wmax>=0.55': lambda d: d.wmax >= .55, 'wmax>=0.60': lambda d: d.wmax >= .60,
         'shuffle p<0.05': lambda d: d.p_shuffle < .05, 'both halves wmax>=0.55': lambda d: (d.wmaxA >= .55) & (d.wmaxB >= .55)}
print('=== gate census (all trials) ===')
rows = []
for name, d in C.groupby('dataset', sort=False):
    for gname, f in GATES.items():
        k = np.asarray(f(d), bool); dd = d[k]; per = dd.groupby('sid').size().reindex(d.sid.unique()).fillna(0)
        lo, hi = dd.snCCGP.quantile(.25), dd.snCCGP.quantile(.75); td = dd[dd.snCCGP <= lo]
        tdA, tdB = dd.ccgpA <= dd.ccgpA.quantile(.25), dd.ccgpB <= dd.ccgpB.quantile(.25)
        rows.append(dict(dataset=name.split(' — ')[0], gate=gname, n=len(dd), pct_kept=100 * k.mean(), sess_min=int(per.min()), sess_median=int(per.median()), sess_ge15=int((per >= 15).sum()),
                         TD_cut=lo, TI_cut=hi, TD_frac_flip=((td.snCCGP < .5) & (np.fmin(td.w1, td.w2) >= .55)).mean(), TD_frac_onetask=((np.fmax(td.w1, td.w2) >= .55) & (np.fmin(td.w1, td.w2) < .55)).mean(),
                         TD_frac_untuned=(np.fmax(td.w1, td.w2) < .55).mean(), TD_wmax=td.wmax.mean(), r_index_halves=np.corrcoef(dd.ccgpA, dd.ccgpB)[0, 1], TD_agree_halves=(tdA & tdB).sum() / max(tdA.sum(), 1)))
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, 'gate_census_summary.csv'), index=False); print(R.round(3).to_string(index=False))
m = C[C.dataset.str.startswith('Mouse')]
print('\nmouse: GLM choice ΔFDE vs wmax, spearman r =', round(spearmanr(m.delta_choice, m.wmax, nan_policy='omit').correlation, 3),
      '| wmax>=0.55 among top-half ΔFDE:', round((m[m.delta_choice >= m.delta_choice.median()].wmax >= .55).mean(), 3), ' bottom half:', round((m[m.delta_choice < m.delta_choice.median()].wmax >= .55).mean(), 3))
print('shuffle null 95th pct of wmax (median over neurons):', C.groupby('dataset').null95.median().round(3).to_dict())

# ── (B) Fig4 three-point with the gate applied on the LABEL half before the quartiles ──
def three_point_gated(name, sid, seed, thr, n_draws=N_DRAWS_CLS):
    e = SESS_OF[name][sid]; g = np.asarray(e['group'], int); A, B = make_halves(e['y'], e['ctx'], seed=seed); rows = []
    rng = np.random.default_rng(11_000_003 + 1_009 * seed + SID_IX[name][sid] + int(thr * 100))
    for lh, dh in DIRS:
        ml, md = (A, B) if lh == 'A' else (B, A)
        M = sn._decode_matrix(e['X'][ml][:, g].astype(float), e['y'][ml].astype(int), e['ctx'][ml].astype(int), method='fast')
        rows.append(dict(dataset=name, sid=sid, seed=seed, dir=f'{lh}>{dh}', col=g, wmax=np.fmax(M['1_1'], M['2_2']), snCCGP=np.nanmean([M['1_2'], M['2_1']], 0)))
    return rows
def run_gate(thr):
    lab = pd.concat([pd.DataFrame(r) for rr in Parallel(n_jobs=-1)(delayed(three_point_gated)(n, s, sd, thr) for n in SESS_OF for s in SESS_OF[n] for sd in SEEDS) for r in rr], ignore_index=True)
    lab = lab[np.isfinite(lab.snCCGP) & (lab.wmax >= thr)].copy(); lab['cls'] = 'Int'
    for (name, seed, d), gg in lab.groupby(['dataset', 'seed', 'dir']):   # pooled quartiles per species / split / half, among gated neurons
        hi, lo = gg.snCCGP.quantile(.75), gg.snCCGP.quantile(.25); lab.loc[gg.index, 'cls'] = np.where(gg.snCCGP >= hi, 'TI', np.where(gg.snCCGP <= lo, 'TD', 'Int'))
    def dec(name, sid, seed):
        e = SESS_OF[name][sid]; A, B = make_halves(e['y'], e['ctx'], seed=seed); out = []
        rng = np.random.default_rng(12_000_003 + 1_009 * seed + SID_IX[name][sid] + int(thr * 100))
        for lh, dh in DIRS:
            md = B if lh == 'A' else A; L = lab[(lab.dataset == name) & (lab.sid == sid) & (lab.seed == seed) & (lab.dir == f'{lh}>{dh}')]
            gg = L.col.values; ti = L[L.cls == 'TI'].col.values; td = L[L.cls == 'TD'].col.values; n = min(len(ti), len(td))
            if n < MIN_UNITS: continue
            Xd, yd, cd = prep(e['X'][md], e['ctx'][md], COMP_NORM), e['y'][md], e['ctx'][md]
            for pop, pool in (('TI', ti), ('TD', td), ('random', gg)):
                draws = [pool if len(pool) == n else rng.choice(pool, n, replace=False) for _ in range(N_DRAWS_CLS)]
                res = _mean_res([cd_decode_ctx(Xd[:, d_], yd, cd, seed=42 + i) for i, d_ in enumerate(draws)])
                if res: out.append(dict(dataset=name, sid=sid, seed=seed, dir=f'{lh}>{dh}', pop=pop, n_units=n, n_gated=len(gg), within=.5 * (res['within_1'] + res['within_2']), across=.5 * (res['across_1to2'] + res['across_2to1']), **res))
        return out
    D = pd.DataFrame([r for rr in Parallel(n_jobs=-1)(delayed(dec)(n, s, sd) for n in SESS_OF for s in SESS_OF[n] for sd in SEEDS) for r in rr])
    D['gate'] = f'wmax>={thr}'; return D
D = pd.concat([run_gate(t) for t in (0.55, 0.60)], ignore_index=True); D.to_csv(os.path.join(OUT, 'gate_three_point.csv'), index=False)
PS = D.groupby(['gate', 'dataset', 'sid', 'pop'])[['within', 'across', 'within_1', 'within_2', 'n_units', 'n_gated']].mean().reset_index(); PS.to_csv(os.path.join(OUT, 'gate_three_point_sessions.csv'), index=False)
print('\n=== Fig4 three-point with the tuning gate applied on the label half before the quartiles (per-session means) ===')
print(PS.groupby(['gate', 'dataset', 'pop'])[['within', 'across', 'within_1', 'within_2', 'n_units', 'n_gated']].mean().round(3))
print(PS.groupby(['gate', 'dataset']).sid.nunique())
for (gt, name), d in PS.groupby(['gate', 'dataset']):
    W = d.pivot(index='sid', columns='pop', values='within').dropna(); Wa = d.pivot(index='sid', columns='pop', values='across').dropna()
    print(f'{gt} {name}: within TD-random {(W.TD - W.random).mean():+.3f} p={wsr(W.TD, W.random):.2g} | TI-random {(W.TI - W.random).mean():+.3f} p={wsr(W.TI, W.random):.2g} || across TD-random {(Wa.TD - Wa.random).mean():+.3f} p={wsr(Wa.TD, Wa.random):.2g} | TI-random {(Wa.TI - Wa.random).mean():+.3f} p={wsr(Wa.TI, Wa.random):.2g}  n={len(W)}')
