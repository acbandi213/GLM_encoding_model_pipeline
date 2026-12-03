"""Multi-session run of the pilot read-out on the selected Tseng PPC sessions (results/selected_sessions.csv).

Same read-out as pilot.py, with the paper's pooling: TI / TD = top / bottom 2 of 10 equal-count snCCGP bins pooled over all sessions
within each (condition, split seed, half), as sandbox.classify does per dataset. Sessions with fewer than 6 TI or TD neurons on a label
half drop out of that split's decoding (sandbox min_units).

Conditions: window (-2,-1) and (-3,-2) s before the choice point x drop 0 / 20 trials after each rule switch.

Usage:  python3 multi.py            (all conditions, writes results/multi/*.csv)
"""
from __future__ import annotations
import os, sys, time, numpy as np, pandas as pd
from joblib import Parallel, delayed
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pilot

OUT = os.path.join(HERE, 'results', 'multi'); FEAT = os.path.join(HERE, 'results', 'features')
CONDITIONS = [((-2.0, -1.0), 0), ((-2.0, -1.0), 20), ((-3.0, -2.0), 0), ((-3.0, -2.0), 20)]
N_SPLITS, N_DRAWS, N_SHUFFLE, MIN_UNITS, GATE = 10, 5, 200, 6, 0.05
cname = lambda w, d: f'w{w[0]:+.0f}{w[1]:+.0f}_drop{d}'


def session_features(sid):
    """Features for every condition, cached as npz (X, y, ctx, cue)."""
    os.makedirs(FEAT, exist_ok=True)
    todo = [(w, d) for w, d in CONDITIONS if not os.path.exists(os.path.join(FEAT, f'{sid}_{cname(w, d)}.npz'))]
    if todo:
        S = pilot.load_session(os.path.join(HERE, 'data', 'sessions', f'{sid}.nwb'))
        for w, d in todo:
            F = pilot.features(S, w, drop_after_switch=d)
            np.savez_compressed(os.path.join(FEAT, f'{sid}_{cname(w, d)}.npz'), X=F['X'], y=F['y'], ctx=F['ctx'], cue=F['cue'], rows=F['rows'])
    return sid


def load(sid, w, d):
    z = np.load(os.path.join(FEAT, f'{sid}_{cname(w, d)}.npz'))
    X = z['X']; good = np.isfinite(X).all(0) & (X.std(0) > 0)
    return X[:, good], z['y'], z['ctx'], z['cue']


def index_job(sid, w, d):
    """Per-neuron index on all trials (seed -1) and on both halves of every split."""
    X, y, ctx, cue = load(sid, w, d); rows = []
    L = pilot.neuron_index(X, y, ctx, n_shuffle=N_SHUFFLE, seed=99)
    C = pilot.cue_index(X, cue, ctx)
    rows.append(L.assign(col=np.arange(X.shape[1]), seed=-1, half='all', cue_snCCGP=C.cue_snCCGP.to_numpy()))
    for s in range(N_SPLITS):
        A, B = pilot.make_halves(y, ctx, seed=s)
        for h, m in (('A', A), ('B', B)):
            rows.append(pilot.neuron_index(X[m], y[m], ctx[m], n_shuffle=N_SHUFFLE, seed=1000 * s + (h == 'B')).assign(col=np.arange(X.shape[1]), seed=s, half=h))
    T = pd.concat(rows, ignore_index=True); T['sid'] = sid
    # session descriptors
    r = [np.corrcoef(cue[ctx == c], y[ctx == c])[0, 1] for c in (1, 2)]
    info = dict(sid=sid, n_neurons=X.shape[1], n_trials=len(y), n_A=int((ctx == 1).sum()), n_B=int((ctx == 2).sum()),
                follow_A=r[0], follow_B=-r[1], follow_min=min(r[0], -r[1]))
    return T, info


def classify_pooled(L):
    """Shuffle gate, then 10 equal-count bins pooled over sessions within each (seed, half)."""
    L = L.copy(); L['kept'] = (L.p_shuffle < GATE) & np.isfinite(L.snCCGP); L['cls'] = 'out'
    for (seed, h), dd in L[L.kept].groupby(['seed', 'half']):
        b = pd.qcut(dd.snCCGP.rank(method='first'), pilot.N_BINS, labels=False).astype(int) + 1
        L.loc[dd.index, 'cls'] = np.where(b > pilot.N_BINS - pilot.K_TAIL, 'TI', np.where(b <= pilot.K_TAIL, 'TD', 'Int'))
        L.loc[dd.index, 'cut_lo'] = dd.snCCGP[b <= pilot.K_TAIL].max(); L.loc[dd.index, 'cut_hi'] = dd.snCCGP[b > pilot.N_BINS - pilot.K_TAIL].min()
    return L


def decode_job(sid, w, d, Ls):
    """Ls = this session's classified label rows (seeds >= 0). Size-matched TI / TD / random-gated populations, both directions."""
    X, y, ctx, cue = load(sid, w, d); R = []
    for s in range(N_SPLITS):
        A, B = pilot.make_halves(y, ctx, seed=s); H = {'A': A, 'B': B}
        for lh, dh in (('A', 'B'), ('B', 'A')):
            L = Ls[(Ls.seed == s) & (Ls.half == lh)].sort_values('col')
            m = H[dh]; Z = pilot.zctx(X[m], ctx[m])
            ti = L.col[L.cls == 'TI'].to_numpy(); td = L.col[L.cls == 'TD'].to_numpy(); kept = L.col[L.cls != 'out'].to_numpy()
            k = min(len(ti), len(td))
            if k < MIN_UNITS: continue
            rng = np.random.default_rng([s, lh == 'A', 7])
            for pop, pool in (('TI', ti), ('TD', td), ('random', kept)):
                for dr in range(N_DRAWS):
                    r = pilot.cd_decode(Z[:, rng.choice(pool, k, replace=False)], y[m], ctx[m], seed=dr)
                    if r: R.append(dict(sid=sid, seed=s, dir=f'{lh}>{dh}', pop=pop, draw=dr, k=k, **r))
            r = pilot.cd_decode(Z[:, kept], y[m], ctx[m])
            if r: R.append(dict(sid=sid, seed=s, dir=f'{lh}>{dh}', pop='all gated', draw=0, k=len(kept), **r))
    return pd.DataFrame(R)


def main(n_jobs=4):
    os.makedirs(OUT, exist_ok=True)
    sel = pd.read_csv(os.path.join(HERE, 'results', 'selected_sessions.csv'))
    sids = [s for s in sel.sid if os.path.exists(os.path.join(HERE, 'data', 'sessions', f'{s}.nwb'))]
    print(f'{len(sids)} of {len(sel)} sessions on disk', flush=True)
    t0 = time.time(); Parallel(n_jobs=n_jobs)(delayed(session_features)(s) for s in sids); print(f'features {time.time() - t0:.0f} s', flush=True)
    for w, d in CONDITIONS:
        c = cname(w, d); t0 = time.time()
        out = Parallel(n_jobs=n_jobs)(delayed(index_job)(s, w, d) for s in sids)
        L = classify_pooled(pd.concat([o[0] for o in out], ignore_index=True)); I = pd.DataFrame([o[1] for o in out])
        R = pd.concat(Parallel(n_jobs=n_jobs)(delayed(decode_job)(s, w, d, L[(L.sid == s) & (L.seed >= 0)]) for s in sids), ignore_index=True)
        L.to_csv(os.path.join(OUT, f'labels_{c}.csv.gz'), index=False); I.to_csv(os.path.join(OUT, f'sessions_{c}.csv'), index=False)
        R.to_csv(os.path.join(OUT, f'decoding_{c}.csv'), index=False)
        a = R.groupby(['sid', 'pop'])[['within', 'across']].mean().groupby('pop').mean().round(3)
        print(f'{c}: {time.time() - t0:.0f} s, {R.sid.nunique()} sessions decoded\n{a}', flush=True)


if __name__ == '__main__':
    main()
