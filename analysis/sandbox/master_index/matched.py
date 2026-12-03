"""SANDBOX DRAFT — the two recomputes the master-index figure needs from session data (local copy: cache/sessions.pkl, from dump_sessions.py).

1. Trial-matched index. Every session is cut to the SAME number of trials K in each (task x choice) cell, N_REP random draws;
   the index (paper decoder: sn._decode_matrix, method 'fast') is averaged over draws. Sessions with a cell below K are dropped.
   Each draw also takes a second, disjoint K-trial set where a session has >= 2K trials per cell, for the reliability of a K-trial index.
   -> results/matched_neurons.csv
2. Composition vs decoding with shared cuts, in the paper's non-circular design (sandbox._nc_job 'neuron_split'): index from one trial
   half (cached Figure 4 label table), shared cuts on the species-balanced pool of that half, % TI / % TD counted on one half of the
   session's neurons, across-task accuracy decoded from the other neurons on the other trial half.
   -> results/link_sessions.csv

Run:  python analysis/sandbox/master_index/matched.py
"""
import os, sys, pickle
import numpy as np, pandas as pd
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import analysis.sn_ccgp as sn
from analysis.sandbox import sandbox as sb
from master_index import LABELS, MOUSE, FEF, Q_TD, Q_TI, MIN_NEURONS, RES_DIR, wquantile

N_REP = 50                 # random K-trial draws per session
K_PCTL = 10                # K = this percentile of the mouse sessions' smallest (task x choice) cell
N_SPLITS, NC_SPLITS = 10, 10   # trial splits (as cached) and neuron splits per trial split (the paper's 'full' setting)
DEC = dict(axis='meandiff', norm='zctx', metric='plain')   # the paper's population decoder (sandbox.cd_decode)


def cells(e):
    c2 = np.unique(e['ctx'])[1]; return 2 * (e['ctx'] == c2).astype(int) + e['y']


def index_of(X, y, ctx):
    M = sn._decode_matrix(np.asarray(X, float), y, ctx, method='fast'); r = sn._summarise(M)
    return r['snCCGP'], np.fmax(M['1_1'], M['2_2'])


def matched_job(name, sid, e, K, six):
    cid = cells(e); n_min = int(np.bincount(cid, minlength=4).min())
    if n_min < K: return None
    rng = np.random.default_rng([11, six]); two = n_min >= 2 * K; xs, ws, xb = [], [], []
    for _ in range(N_REP):
        perm = [rng.permutation(np.flatnonzero(cid == k)) for k in range(4)]
        a = np.sort(np.concatenate([p[:K] for p in perm])); x, w = index_of(e['X'][a], e['y'][a], e['ctx'][a]); xs.append(x); ws.append(w)
        if two:
            b = np.sort(np.concatenate([p[K:2 * K] for p in perm])); xb.append(index_of(e['X'][b], e['y'][b], e['ctx'][b])[0])
    return pd.DataFrame(dict(dataset=name, sid=sid, col=e['col'], animal=e['animal'], n_min_cell=n_min, x_matched=np.mean(xs, 0), wmax_matched=np.mean(ws, 0),
                             x_first=xs[0], x_second=xb[0] if two else np.nan))


def link_job(name, sid, e, six, Ls, cuts):
    """One session: for every trial split and direction, % TI / % TD on half of the neurons vs decoding from the other half."""
    rows = []; pos = {c: i for i, c in enumerate(e['col'])}
    if len(e['col']) < 2 * MIN_NEURONS: return rows
    for seed in range(N_SPLITS):
        A, B = sb.make_halves(e['y'], e['ctx'], seed=seed, mode='interleaved'); rng = np.random.default_rng([3, seed, six])
        for lh, m in (('A', B), ('B', A)):                          # labels from half lh, decoding on the other half's trials m
            x = Ls[(Ls.seed == seed) & (Ls.half == lh)].set_index('col').snCCGP; lo, hi = cuts[(seed, lh)]
            Xd = sb.zctx(e['X'][m], e['ctx'][m]); yd, cd = e['y'][m], e['ctx'][m]
            for s in range(NC_SPLITS):
                perm = rng.permutation(e['col']); P, Q = perm[: len(perm) // 2], perm[len(perm) // 2:]
                for pc, dc in ((P, Q), (Q, P)):
                    r = sb.cd_decode(Xd[:, [pos[c] for c in dc]], yd, cd, DEC, seed=42)
                    if r is None: continue
                    xv = x.reindex(pc).dropna()
                    rows.append(dict(dataset=name, sid=sid, animal=e['animal'], seed=seed, half=lh, pct_TI=100 * np.mean(xv >= hi), pct_TD=100 * np.mean(xv <= lo), mean_x=xv.mean(),
                                     within_cd=r['within_cd'], across_cd=r['across_cd']))
    return rows


def main():
    with open(os.path.join(HERE, 'cache', 'sessions.pkl'), 'rb') as f: SESS = pickle.load(f)
    nmin = {name: {sid: int(np.bincount(cells(e), minlength=4).min()) for sid, e in S.items()} for name, S in SESS.items()}
    K = int(np.percentile(list(nmin[MOUSE].values()), K_PCTL))
    for name in SESS: print(f'{name}: smallest (task x choice) cell per session, min / median / max = {min(nmin[name].values())} / {int(np.median(list(nmin[name].values())))} / {max(nmin[name].values())}')
    print(f'K = {K} trials per (task x choice) cell ({4 * K} trials per session), {N_REP} draws')

    jobs = [(name, sid, e, K, i) for name, S in SESS.items() for i, (sid, e) in enumerate(S.items())]
    out = [o for o in Parallel(n_jobs=-1)(delayed(matched_job)(*j) for j in jobs) if o is not None]
    M = pd.concat(out, ignore_index=True); M['K'] = K; M.to_csv(RES_DIR + 'matched_neurons.csv', index=False)
    for name, d in M.groupby('dataset'):
        r = d.x_first.corr(d.x_second); print(f'{name}: {d.sid.nunique()} of {len(SESS[name])} sessions kept, {len(d):,} neurons; split-half r of one K-trial index = {r:.3f} ({d.x_second.notna().sum():,} neurons with 2K trials)')

    L = pd.read_csv(LABELS); L = L[L.half != 'all']
    cuts = {}
    for (seed, h), d in L.groupby(['seed', 'half']):
        w = 1.0 / d.groupby('dataset').snCCGP.transform('size'); cuts[(seed, h)] = (wquantile(d.snCCGP, w, Q_TD), wquantile(d.snCCGP, w, Q_TI))
    jobs = [(name, sid, e, i, L[(L.dataset == name) & (L.sid == sid)], cuts) for name, S in SESS.items() for i, (sid, e) in enumerate(S.items())]
    rows = [r for rr in Parallel(n_jobs=-1)(delayed(link_job)(*j) for j in jobs) for r in rr]
    T = pd.DataFrame(rows).groupby(['dataset', 'sid', 'animal'], as_index=False)[['pct_TI', 'pct_TD', 'mean_x', 'within_cd', 'across_cd']].mean()
    T.to_csv(RES_DIR + 'link_sessions.csv', index=False); print('link table:', T.groupby('dataset').size().to_dict(), 'sessions')


if __name__ == '__main__':
    main()
