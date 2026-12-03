"""Test: does within-task decoding from TD-only neurons recover when each TD neuron is decoded in the task it prefers?
Same splits / labels / decoder as Fig4_composition; preferred task defined on the LABEL half, decoding on the OTHER half."""
import os, sys, runpy, numpy as np, pandas as pd
ROOT = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
fig_dir = ROOT + '/figures/scratch/Fig4_td_preferred_task/'
os.makedirs(fig_dir, exist_ok=True)
G = runpy.run_path(ROOT + '/analysis/paper/setup_population.py', init_globals={'fig_dir': fig_dir})
globals().update({k: v for k, v in G.items() if not k.startswith('__')})
from joblib import Parallel, delayed
OUT = os.path.join(ROOT, 'analysis', 'notebooks', 'scratch_td_pref_cache'); os.makedirs(OUT, exist_ok=True)
COMP_NORM = 'zctx'; SEEDS = list(range(10)); DIRS = (('A', 'B'), ('B', 'A')); GATE = 0.55
SID_IX = {name: {sid: i for i, sid in enumerate(S)} for name, S in SESS_OF.items()}

def labels(name, seed):
    tag = 'mouse' if 'Mouse' in name else 'fef'
    return pd.read_csv(os.path.join(CACHE, f'comp_labels_{tag}_interleaved_s{seed}.csv'))

def cd_decode_ctx(X, y, ctx, min_per=MIN_PER, seed=42):
    """Fig4 CD decoder, but every entry of the 2x2 matrix reported separately."""
    Xs, ys = {}, {}
    for c in (1, 2):
        m = ctx == c; yy = y[m]
        if len(np.unique(yy)) < 2 or np.bincount(yy).min() < min_per: return None
        Xs[c], ys[c] = X[m], yy
    def fit(Xt, yt):
        cd = Xt[yt == 1].mean(0) - Xt[yt == 0].mean(0); n = np.linalg.norm(cd)
        if n == 0: return None
        cd = cd / n; pr = Xt @ cd; thr = .5 * (pr[yt == 1].mean() + pr[yt == 0].mean()); return cd, thr
    def score(model, Xe, ye):
        cd, thr = model; return float(((Xe @ cd > thr).astype(int) == ye).mean())
    out = {}
    for c in (1, 2):
        acc = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xs[c], ys[c]):
            mdl = fit(Xs[c][tr], ys[c][tr])
            if mdl is not None: acc.append(score(mdl, Xs[c][te], ys[c][te]))
        if not acc: return None
        out[f'within_{c}'] = float(np.mean(acc))
    m1, m2 = fit(Xs[1], ys[1]), fit(Xs[2], ys[2])
    if m1 is None or m2 is None: return None
    out['across_1to2'] = score(m1, Xs[2], ys[2]); out['across_2to1'] = score(m2, Xs[1], ys[1]); out['cos'] = float(m1[0] @ m2[0])
    return out

def job(name, sid, seed, n_draws=N_DRAWS_CLS):
    e = SESS_OF[name][sid]; g = np.asarray(e['group'], int); A, B = make_halves(e['y'], e['ctx'], seed=seed)
    L = labels(name, seed); L = L[L.sid == sid]
    neur, dec = [], []
    rng = np.random.default_rng(7_000_003 + 1_009 * seed + SID_IX[name][sid])
    for lh, dh in DIRS:
        ml, md = (A, B) if lh == 'A' else (B, A)
        M = sn._decode_matrix(e['X'][ml][:, g].astype(float), e['y'][ml].astype(int), e['ctx'][ml].astype(int), method='fast')
        Md = sn._decode_matrix(e['X'][md][:, g].astype(float), e['y'][md].astype(int), e['ctx'][md].astype(int), method='fast')
        cl = L[L.half == lh].set_index('col').cls
        w1, w2, x12, x21 = M['1_1'], M['2_2'], M['1_2'], M['2_1']
        pref = np.where(w1 >= w2, 1, 2)
        for i, c in enumerate(g):
            neur.append(dict(dataset=name, sid=sid, seed=seed, dir=f'{lh}>{dh}', col=int(c), cls=cl.get(c, 'nan'), w1=w1[i], w2=w2[i], x12=x12[i], x21=x21[i],
                             snCCGP=np.nanmean([x12[i], x21[i]]), pref=int(pref[i]),
                             w1_dec=Md['1_1'][i], w2_dec=Md['2_2'][i], pref_dec=int(1 if Md['1_1'][i] >= Md['2_2'][i] else 2)))
        Xd, yd, cd = prep(e['X'][md], e['ctx'][md], COMP_NORM), e['y'][md], e['ctx'][md]
        ti = np.array([c for c in g if cl.get(c) == 'TI'], int); td = np.array([c for c in g if cl.get(c) == 'TD'], int)
        pref_of = dict(zip(g, pref))
        def run(pop, pool, n, c_pref, extra):
            draws = [pool if len(pool) == n else rng.choice(pool, n, replace=False) for _ in range(n_draws)]
            res = _mean_res([cd_decode_ctx(Xd[:, d_], yd, cd, seed=42 + i) for i, d_ in enumerate(draws)])
            if res is None: return
            row = dict(dataset=name, sid=sid, seed=seed, dir=f'{lh}>{dh}', pop=pop, n_units=n, c_pref=c_pref, **extra, **res)
            if c_pref:
                o = 3 - c_pref
                row.update(acc_pref=res[f'within_{c_pref}'], acc_nonpref=res[f'within_{o}'], across_pref_to_non=res[f'across_{c_pref}to{o}'], across_non_to_pref=res[f'across_{o}to{c_pref}'])
            dec.append(row)
        # (1) the current Fig4 three-point, decomposed by context
        n = min(len(ti), len(td))
        if n >= MIN_UNITS:
            for pop, pool in (('TI', ti), ('TD', td), ('random', g)): run(pop, pool, n, 0, dict(analysis='current'))
        # (2) preferred-task three-point: neurons that prefer context c, decoded in c (and in the other context, and across)
        for c in (1, 2):
            td_c = np.array([u for u in td if pref_of[u] == c], int); ti_c = np.array([u for u in ti if pref_of[u] == c], int)
            n_c = min(len(td_c), len(ti_c))
            if n_c < MIN_UNITS: continue
            for pop, pool in (('TD_pref', td_c), ('TI_pref', ti_c), ('TD_any', td), ('TI_any', ti), ('random', g)):
                run(pop, pool, n_c, c, dict(analysis='pref', n_td_c=len(td_c), n_ti_c=len(ti_c), n_td=len(td), n_ti=len(ti)))
    return neur, dec

if __name__ == '__main__':
    jobs = [(name, sid, seed) for name in SESS_OF for sid in SESS_OF[name] for seed in SEEDS]
    res = Parallel(n_jobs=-1, verbose=5)(delayed(job)(*j) for j in jobs)
    NEUR = pd.DataFrame([r for n_, d_ in res for r in n_]); DEC = pd.DataFrame([r for n_, d_ in res for r in d_])
    NEUR.to_csv(os.path.join(OUT, 'neurons.csv'), index=False); DEC.to_csv(os.path.join(OUT, 'decoding.csv'), index=False)
    print('neurons', NEUR.shape, 'decoding rows', DEC.shape)
