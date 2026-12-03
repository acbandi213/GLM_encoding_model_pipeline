"""Compute for the Extended Data figure "RNN robustness and the roles of TI and TD units" (ED_RNN_robustness.ipynb).

Every panel writes its result to multitask_ti_td/ed_cache/<panel>.pkl; the notebook only reads the cache. The trained networks are
reused; nothing is retrained. Definitions are those of the main RNN figure (paper_figures/figure_rnn.ipynb):
    choice label   hemifield of the network's own response (q1 features, errors included, no-go trials left out)
    window         the pair's primary window: last 300 ms before go ('pre') when both tasks carry the choice then, else 100-400 ms
                   after go ('resp')
    index          analysis/sn_ccgp.py fast single-unit estimator (threshold fit in one task, scored in the other, both directions)
    choice units   active units with within-task accuracy >= 0.55 in either task (q1 `group`)
    exclusion      a network is left out of every pair containing a task it performs below 0.90 (Yang et al. 2019's criterion,
                   applied per network-task combination: applied per network it would remove 9 of 10 ReLU networks, all for DNMS)
    TI / TD        top / bottom 20 % of the index pooled over all pairs and the networks that perform both tasks
    held-out       labels from one interleaved half of the trials (make_halves seed 0), decoding on the other, both directions
                   averaged (pair_heldout.py)

    python -m multitask_ti_td.ed_compute <panel> [<panel> ...]      panels: a b c d f g h i k l m j traj   (or 'cpu', 'gpu', 'all')
"""
from __future__ import annotations

import itertools
import json
import os
import pickle
import sys
import time
import zlib

import numpy as np
import pandas as pd

from . import q1 as Q
from . import pair_heldout as PH

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from analysis import sn_ccgp as sn                                      # noqa: E402
from analysis.reuse_separation.lib import decoders as DEC              # noqa: E402
from ti_td_network_model.analysis import make_halves, zctx, cd_decode  # noqa: E402

CACHE = os.path.join(HERE, 'ed_cache')
RUN, RUN_SP = 'q1_relu_shared', 'q1_softplus_shared'
TYPES = ['same operation', 'different operation', 'spatial vs abstract', 'reversed mapping']
ANALOG = {'mouse': ('Go Mod1', 'Go Mod2'), 'macaque': ('Sac', 'Pursuit')}
N_JOBS = 8
MIN_N = PH.MIN_N                       # 6: smallest size-matched population
MIN_PER = 10                           # smallest trials per (task x choice) condition for the XOR decoder
MIN_PERF = 0.90                        # network-task exclusion (Yang et al. 2019); the main figure uses the same rule


def ok_fn(run, thr=MIN_PERF):
    tp = Q.task_perf(run)
    return lambda s, a, b: tp[(int(s), a)] >= thr and tp[(int(s), b)] >= thr


def role(t, typ):
    # which task of a changed-response pair a task is: 'anti' / 'pro' (reversed mapping), 'abstract' / 'spatial' (spatial vs abstract)
    if typ == 'reversed mapping':
        return 'anti' if Q.MAPPING[t] == 'anti' else 'pro'
    if typ == 'spatial vs abstract':
        return 'abstract' if Q.MAPPING[t] == 'abstract' else 'spatial'
    return 'task 1 or 2'


def save(name, obj):
    os.makedirs(CACHE, exist_ok=True)
    with open(os.path.join(CACHE, f'{name}.pkl'), 'wb') as f:
        pickle.dump(obj, f)
    print(f'  -> ed_cache/{name}.pkl', flush=True)


def load(name):
    with open(os.path.join(CACHE, f'{name}.pkl'), 'rb') as f:
        return pickle.load(f)


def pairs_of(names):
    return list(itertools.combinations(names, 2))


def unit_table(run, thr=MIN_PERF):
    """Choice units of every (pair, network) with the network-exclusion rule, pair type and TI / Int / TD (whole-session index)."""
    ok = ok_fn(run, thr)
    P = pd.read_parquet(os.path.join(Q.OUT, run, 'pairs.parquet')); P = P[P.primary]
    P = P[[ok(s, a, b) for s, a, b in zip(P.seed, P.task_a, P.task_b)]].copy()
    P['type'] = [Q.relation(a, b, 'shared') for a, b in zip(P.task_a, P.task_b)]
    U = pd.read_parquet(os.path.join(Q.OUT, run, 'units.parquet'))
    U = U.merge(P[['task_a', 'task_b', 'window', 'seed', 'type']], on=['task_a', 'task_b', 'window', 'seed']); U = U[U.group].copy()
    lo, hi = U.snCCGP.quantile(.2), U.snCCGP.quantile(.8)
    U['cls_ti'] = np.where(U.snCCGP >= hi, 'TI', np.where(U.snCCGP <= lo, 'TD', 'Int'))
    return U, P, (float(lo), float(hi))


_F = {}
def feats(run=RUN):
    if run not in _F:
        _F[run] = Q.load_features(run)
    return _F[run]


def sub_feats(F, a, b):
    return {key: F[key] for key in F if key.split('|')[0] in (a, b)}


# ═══ a · task performance ═══════════════════════════════════════════════════════════════════════════════════════════════
def panel_a():
    rows = []
    for act, run in (('ReLU', RUN), ('Softplus', RUN_SP)):
        d = pd.read_csv(os.path.join(HERE, 'results', 'phase0', run, 'perf.csv')); d['act'] = act; rows.append(d)
    cfg = json.load(open(os.path.join(HERE, 'runs', RUN, 'config.json')))
    perf = pd.concat(rows, ignore_index=True); drop = {}
    for act, run in (('ReLU', RUN), ('Softplus', RUN_SP)):
        F = feats(run); names = list(F['names']); seeds = list(F['seeds']); n_all = len(pairs_of(names)) * len(seeds)
        kept = {thr: sum(ok_fn(run, thr)(s, a, b) for a, b in pairs_of(names) for s in seeds) for thr in (Q.MIN_TASK_PERF, MIN_PERF)}
        drop[act] = dict(combos=perf[(perf.act == act) & (perf.perf < MIN_PERF)][['seed', 'task', 'perf']].to_dict('records'),
                         pair_rows=n_all, kept_090=kept[MIN_PERF], kept_080=kept[Q.MIN_TASK_PERF])
    save('a', dict(perf=perf, criterion=cfg['criterion'], min_task_perf=MIN_PERF, dropped=drop))


# ═══ b · split-half reliability of the index, with a label-shuffle null ═════════════════════════════════════════════════
def _b_keys():
    U, P, _ = unit_table(RUN); seeds = list(feats()['seeds'])
    keys = []
    for (a, b, s), g in U.groupby(['task_a', 'task_b', 'seed']):
        keys.append((a, b, seeds.index(int(s)), int(s), g.unit.to_numpy(), g.type.iloc[0], g.within_1.to_numpy(), g.cls_ti.to_numpy()))
    return keys


def _sign(X, y, ctx, c):
    m = ctx == c
    return np.sign(X[m & (y == 1)].mean(0) - X[m & (y == 0)].mean(0))


def _b_job(rep, keys):
    F = feats(); rng = np.random.default_rng([int(rep) + 1000, 5]); hA, hB = [], []; ex = {k_: [] for k_ in ('s1A', 's1B', 's2A', 's2B')}
    for a, b, k, s, units, t, w1, cls in keys:
        X, y, ctx = Q.session(F, a, b, Q.primary_window(a, b), k)
        if rep >= 0:                                                    # null: choice labels shuffled within each task
            y = y.copy()
            for c in (1, 2):
                m = ctx == c; y[m] = rng.permutation(y[m])
        A, B = make_halves(y, ctx, seed=0)
        for H, out, tag in ((A, hA, 'A'), (B, hB, 'B')):
            Xh = X[H][:, units]
            out.append(np.asarray(sn._summarise(sn._decode_matrix(Xh, y[H], ctx[H], method='fast'))['snCCGP']))
            if rep < 0:                                                 # preference sign in each task, per half
                ex['s1' + tag].append(_sign(Xh, y[H], ctx[H], 1)); ex['s2' + tag].append(_sign(Xh, y[H], ctx[H], 2))
    hA, hB = np.concatenate(hA), np.concatenate(hB)
    if rep < 0:
        return hA, hB, {k_: np.concatenate(v) for k_, v in ex.items()}
    from scipy.stats import spearmanr
    ok = np.isfinite(hA) & np.isfinite(hB)
    return float(spearmanr(hA[ok], hB[ok])[0])


def panel_b(n_null=100):
    from joblib import Parallel, delayed
    keys = _b_keys(); t0 = time.time()
    hA, hB, ex = _b_job(-1, keys)
    meta = pd.DataFrame([(a, b, s, t, u, w, c) for a, b, k, s, units, t, w1, cls in keys for u, w, c in zip(units, w1, cls)],
                        columns=['task_a', 'task_b', 'seed', 'type', 'unit', 'within_1', 'cls_ti'])
    for k_, v in ex.items():
        meta[k_] = v
    null = Parallel(n_jobs=N_JOBS)(delayed(_b_job)(r, keys) for r in range(n_null))
    save('b', dict(hA=hA, hB=hB, meta=meta, null_r=np.array(null)))
    print(f'b: {len(hA):,} unit-pairs, {n_null} null reps in {time.time() - t0:.0f}s', flush=True)


# ═══ held-out labels (shared by c, f, i) ════════════════════════════════════════════════════════════════════════════════
def heldout_labels(run=RUN):
    """pair_heldout._label_pass for every pair: label-half index and group per (network, direction). Cached."""
    path = os.path.join(CACHE, f'labels90_{run}.pkl')
    if os.path.exists(path):
        return load(f'labels90_{run}')
    from joblib import Parallel, delayed
    F = feats(run); names = list(F['names']); seeds = list(F['seeds']); prs = pairs_of(names); ok = ok_fn(run)
    keep = {p: [k for k, s in enumerate(seeds) if ok(s, p[0], p[1])] for p in prs}
    L = Parallel(n_jobs=N_JOBS)(delayed(PH._label_pass)(sub_feats(F, a, b), a, b, keep[(a, b)]) for a, b in prs)
    out = dict(pairs=prs, labels=L, seeds=seeds)
    save(f'labels90_{run}', out)
    return out


def heldout_cuts(L, prop):
    cuts = {}
    L = [LL for LL in L if LL]
    for d in (0, 1):
        v = np.concatenate([l['idx'][l['group']] for LL in L for l in LL if l['dir'] == d])
        cuts[d] = (float(np.quantile(v, prop)), float(np.quantile(v, 1 - prop)))
    return cuts


# ═══ c · threshold sweep (TI-only minus TD-only, size-matched, held-out) ════════════════════════════════════════════════
def heldout_table(run, prop):
    """pair_heldout's decode pass on the 0.90-excluded labels -> one row per (pair, network) (both directions averaged)."""
    from joblib import Parallel, delayed
    H = heldout_labels(run); F = feats(run); cuts = heldout_cuts(H['labels'], prop)
    rows = Parallel(n_jobs=N_JOBS)(delayed(PH._decode_pass)(sub_feats(F, a, b), a, b, L, cuts, H['seeds'])
                                   for (a, b), L in zip(H['pairs'], H['labels']) if L)
    T = pd.DataFrame([r for R in rows for r in R])
    T = T.groupby(['task_a', 'task_b', 'seed']).mean(numeric_only=True).drop(columns='dir').reset_index()
    T['type'] = [Q.relation(a, b, 'shared') for a, b in zip(T.task_a, T.task_b)]
    return T, cuts


def panel_c(props=(0.10, 0.20, 0.30)):
    out = {}
    for prop in props:
        t0 = time.time(); T, cuts = heldout_table(RUN, prop)
        out[prop] = dict(table=T, cuts=cuts)
        print(f'c: tails {prop:.0%} cuts {cuts} in {time.time() - t0:.0f}s', flush=True)
    save('c', out)


# ═══ d / e · Softplus tables ════════════════════════════════════════════════════════════════════════════════════════════
def panel_d():
    U, P, cuts = unit_table(RUN_SP)
    H, _ = heldout_table(RUN_SP, .2)
    pct = U.groupby(['seed', 'task_a', 'task_b', 'type']).cls_ti.agg(TI=lambda s: 100 * (s == 'TI').mean(), TD=lambda s: 100 * (s == 'TD').mean()).reset_index()
    save('d', dict(pct=pct, heldout=H, cuts=cuts))


# ═══ f · 20-unit decoders within each category ══════════════════════════════════════════════════════════════════════════
def _f_job(Fp, a, b, labels, cuts, seeds, n_sub=50, size=20):
    w = Q.primary_window(a, b); rows = []
    for lab in labels:
        k, d = lab['k'], lab['dir']
        X, y, ctx = Q.session(Fp, a, b, w, k)
        A, B = make_halves(y, ctx, seed=0); Dh = B if d == 0 else A
        Z = zctx(X[Dh], ctx[Dh]); yd, cd = y[Dh], ctx[Dh]
        g = np.flatnonzero(lab['group']); v = lab['idx'][g]; lo, hi = cuts[d]
        if len(g) < size:
            continue
        rng = np.random.default_rng([int(seeds[k]), d, 11])
        acc = []
        for i in range(n_sub):
            r = cd_decode(Z[:, rng.choice(g, size, replace=False)], yd, cd, seed=100 + i)
            if r is not None:
                acc.append(r['across_cd'])
        rows.append(dict(task_a=a, task_b=b, seed=int(seeds[k]), dir=d, n_group=len(g), pct_TI=100 * np.mean(v >= hi),
                         pct_TD=100 * np.mean(v <= lo), across20=float(np.mean(acc)) if acc else np.nan))
    return rows


def panel_f():
    from joblib import Parallel, delayed
    H = heldout_labels(); F = feats(); cuts = heldout_cuts(H['labels'], .2); t0 = time.time()
    rows = Parallel(n_jobs=N_JOBS)(delayed(_f_job)(sub_feats(F, a, b), a, b, L, cuts, H['seeds']) for (a, b), L in zip(H['pairs'], H['labels']))
    T = pd.DataFrame([r for R in rows for r in R]).groupby(['task_a', 'task_b', 'seed']).mean(numeric_only=True).drop(columns='dir').reset_index()
    T['type'] = [Q.relation(a, b, 'shared') for a, b in zip(T.task_a, T.task_b)]
    # pairs share units and tasks, so (pair, network) rows are not independent: fit the slope inside each network and test the
    # 10 network slopes against zero (Wilcoxon), as for every other panel
    import statsmodels.formula.api as smf
    from scipy.stats import wilcoxon
    fits = {}
    for t in TYPES:
        g = T[T.type == t].dropna(subset=['across20', 'pct_TI'])
        per = pd.DataFrame([dict(seed=s, slope=np.polyfit(gs.pct_TI, gs.across20, 1)[0], intercept=np.polyfit(gs.pct_TI, gs.across20, 1)[1], n=len(gs))
                            for s, gs in g.groupby('seed') if len(gs) >= 5 and gs.pct_TI.nunique() > 2])
        fits[t] = dict(per_net=per, slope=float(per.slope.mean()), sem=float(per.slope.sem()), intercept=float(per.intercept.mean()),
                       p=float(wilcoxon(per.slope, method='exact').pvalue), n_rows=len(g), n_nets=len(per))
    g = T.dropna(subset=['across20', 'pct_TI'])
    per = pd.DataFrame([dict(seed=s, slope=float(smf.ols('across20 ~ pct_TI + C(type)', gs).fit().params['pct_TI'])) for s, gs in g.groupby('seed')])
    fits['pooled'] = dict(per_net=per, slope=float(per.slope.mean()), sem=float(per.slope.sem()), p=float(wilcoxon(per.slope, method='exact').pvalue), n_rows=len(g), n_nets=len(per))
    save('f', dict(table=T, fits=fits, cuts=cuts))
    print(f'f: {len(T)} rows in {time.time() - t0:.0f}s', flush=True)


# ═══ g · noise-matched analog pairs ═════════════════════════════════════════════════════════════════════════════════════
def _noisy(F, a, b, kk, rep=0):
    """Independent Gaussian noise on every unit and trial: kk x the unit's within-condition SD (task x choice), per network."""
    w = Q.primary_window(a, b); Fn = dict(sub_feats(F, a, b))
    if kk == 0:
        return Fn
    Xa, Xb = F[f'{a}|{w}'].astype(np.float32), F[f'{b}|{w}'].astype(np.float32)
    ya, yb = F[f'{a}|y'], F[f'{b}|y']; rng = np.random.default_rng([int(round(kk * 1000)), rep, 3])
    na, nb = np.empty_like(Xa), np.empty_like(Xb)
    for k in range(Xa.shape[0]):
        var = [X[k][yy[k] == c].var(0) for X, yy in ((Xa, ya), (Xb, yb)) for c in (0, 1) if (yy[k] == c).sum() > 1]
        sd = np.sqrt(np.mean(var, 0))
        na[k] = Xa[k] + kk * sd * rng.standard_normal(Xa[k].shape)
        nb[k] = Xb[k] + kk * sd * rng.standard_normal(Xb[k].shape)
    Fn[f'{a}|{w}'], Fn[f'{b}|{w}'] = na, nb
    return Fn


def _g_level(F, a, b, keep, seeds, kk):
    Fn = _noisy(F, a, b, kk)
    L = PH._label_pass(Fn, a, b, keep)
    cuts = heldout_cuts([L], .2)                                         # the 20 % rule inside the noisy condition (pooled over networks)
    T = pd.DataFrame(PH._decode_pass(Fn, a, b, L, cuts, seeds))
    T = T.groupby('seed').mean(numeric_only=True).reset_index(); T['sigma'] = kk
    return T


# the paper's data three-point (Figure 4 h, n; full setting) that panel g calibrates against: sandbox hash 447cc4c5 = legacy mouse window
# 'fig3f', ed8664c1 = the -2 to -1 s window used from v5 (see panel_g_retarget)
REF_THREE_POINT = {'fig3f': '447cc4c5', 'pre_2_1': 'ed8664c1'}

def _three_point_data(window='fig3f'):
    ref = pd.read_csv(os.path.join(ROOT, 'analysis', 'sandbox', 'cache', REF_THREE_POINT[window], 's5_three_point.csv'))
    ref = ref.groupby(['dataset', 'sid', 'pop']).across_cd.mean().groupby(['dataset', 'pop']).mean()
    return {'mouse': {p: float(ref['Mouse PPC — choice', p]) for p in ('TD', 'random', 'TI')},
            'macaque': {p: float(ref['Macaque FEF — hemifield', p]) for p in ('TD', 'random', 'TI')}}

def _g_fit(v):
    # best noise level against the data values, from the stored sweep table (no network is run)
    m = v['table'].groupby('sigma')[['TD_across', 'random_across', 'TI_across']].mean(); fine = np.linspace(0, v['kmax'], 201)
    curves = {p: np.interp(fine, m.index.values, m[f'{p}_across'].values) for p in ('TD', 'random', 'TI')}
    sse = sum((curves[p] - v['data'][p]) ** 2 for p in ('TD', 'random', 'TI'))
    v.update(best_sigma=float(fine[np.argmin(sse)]), best_sse=float(sse.min()),
             best_level=float(v['levels'][np.argmin([sum((m.loc[l, f'{p}_across'] - v['data'][p]) ** 2 for p in ('TD', 'random', 'TI')) for l in v['levels']])]))
    return v

def panel_g_retarget(window):
    """Panel g against the data three-point of another mouse window: the network noise sweep (ed_cache/g.pkl) is reused unchanged; only
    the data values and the best-fitting noise level change. Saved as ed_cache/g_<window>.pkl."""
    out = load('g'); data = _three_point_data(window)
    for sp in ('mouse', 'macaque'):
        out[sp] = _g_fit(dict(out[sp], data=data[sp]))
    out['data_source'] = f'analysis/sandbox/cache/{REF_THREE_POINT[window]}/s5_three_point.csv (paper Figure 4 three-point, full setting, mouse window {window}; session means)'
    save(f'g_{window}', out)


def panel_g(n_levels=6, target_within=0.75):
    F = feats(); seeds = list(F['seeds']); out = {}
    data = _three_point_data('fig3f')
    for sp, (a, b) in ANALOG.items():
        keep = Q.ok_seeds(RUN, a, b, seeds); t0 = time.time()
        # coarse grid to find the noise at which within-task decoding of the full choice population falls to ~0.75
        coarse = [0, 1, 2, 4, 8, 16, 32, 64]; cw = []
        for kk in coarse:
            cw.append(float(_g_level(F, a, b, keep, seeds, kk).within.mean()))
            if cw[-1] < target_within - .03:
                break
        cg = np.array(coarse[:len(cw)]); cw = np.array(cw)
        j = int(np.argmax(cw < target_within)) if (cw < target_within).any() else len(cw) - 1
        kmax = float(np.exp(np.interp(target_within, cw[[j, j - 1]], np.log(np.maximum(cg[[j, j - 1]], .5))))) if j > 0 else float(cg[j])
        levels = np.round(np.linspace(0, kmax, n_levels), 2)
        T = pd.concat([_g_level(F, a, b, keep, seeds, kk) for kk in levels], ignore_index=True)
        m = T.groupby('sigma')[['TD_across', 'random_across', 'TI_across']].mean()
        fine = np.linspace(0, kmax, 201)
        curves = {p: np.interp(fine, m.index.values, m[f'{p}_across'].values) for p in ('TD', 'random', 'TI')}
        sse = sum((curves[p] - data[sp][p]) ** 2 for p in ('TD', 'random', 'TI'))
        out[sp] = dict(pair=(a, b), table=T, levels=levels, coarse=dict(sigma=cg, within=cw), kmax=kmax, data=data[sp],
                       best_sigma=float(fine[np.argmin(sse)]), best_sse=float(sse.min()),
                       best_level=float(levels[np.argmin([sum((m.loc[l, f'{p}_across'] - data[sp][p]) ** 2 for p in ('TD', 'random', 'TI')) for l in levels])]))
        print(f'g {sp}: kmax {kmax:.2f}, best sigma {out[sp]["best_sigma"]:.2f} ({time.time() - t0:.0f}s)', flush=True)
    out['data_source'] = 'analysis/sandbox/cache/447cc4c5/s5_three_point.csv (paper Figure 5 three-point, full setting; session means)'
    save('g', out)


# ═══ g (right) · the pursuit-output dial ══════════════════════════════════════════════════════════════════════════════════
DIAL_G = (0.0, 0.25, 0.5, 0.75, 1.0)

def panel_g_dial(window, prefix='pd_relu_partial_g', name='g_dial'):
    """Sac vs Pursuit in networks whose pursuit answer is split between the shared eye ring (share g) and its own ring (1 - g); the 27
    Fig. 5 tasks, trained by runs/launch_dial27.sh. Read from the stored measured read-out (paper_link monkey_like: FEF trial counts,
    noise calibrated per g on FEF within-task accuracy, 20 % tails pooled over the networks of a g); no network is run. Data values are
    those of panel g (same window). Saved as ed_cache/<name>.pkl."""
    rows, k = [], {}
    for g in DIAL_G:
        run = f'{prefix}{int(round(g * 100)):03d}'
        D = pd.read_parquet(os.path.join(HERE, 'results', 'paper_link', f'{run}__monkey_like', 'decode.parquet'))
        D = D[D['mode'] == 'interleaved']
        m = D.groupby(['seed', 'set']).across_cd.mean().unstack(); w = D[D.set == 'full'].groupby('seed').within_cd.mean()
        rows.append(pd.DataFrame(dict(g=g, seed=m.index, within=w.reindex(m.index).values, full_across=m['full'].values,
                                      TD_across=m['TD'].values, random_across=m['random'].values, TI_across=m['TI'].values)))
        M = pd.read_parquet(os.path.join(Q.OUT, run, 'measured.parquet')); k[g] = float(M[M.row == 'FEF'].obs_k.iloc[0])
    T = pd.concat(rows, ignore_index=True)
    data = _three_point_data(window)['macaque']
    m = T.groupby('g')[['TD_across', 'random_across', 'TI_across']].mean(); fine = np.linspace(0, 1, 401)
    curves = {p: np.interp(fine, m.index.values, m[f'{p}_across'].values) for p in ('TD', 'random', 'TI')}
    sse = sum((curves[p] - data[p]) ** 2 for p in ('TD', 'random', 'TI'))
    # g at which each curve equals the data value (first crossing on the fine grid; nan if never within 0.01)
    match = {p: (float(fine[np.argmin(np.abs(curves[p] - data[p]))]) if np.min(np.abs(curves[p] - data[p])) < .01 else np.nan) for p in curves}
    save(name, dict(table=T, runs=prefix, obs_k=k, data=data, best_g=float(fine[np.argmin(sse)]), best_sse=float(sse.min()), match_g=match,
                    data_source=f'analysis/sandbox/cache/{REF_THREE_POINT[window]}/s5_three_point.csv (as panel g, window {window})'))


# ═══ h · silencing and behaviour (follow-up Q1 tables) ══════════════════════════════════════════════════════════════════
def panel_h():
    L = pd.read_parquet(os.path.join(Q.OUT, RUN, 'followup', 'q1_lesion_perf.parquet')); ok = ok_fn(RUN)
    L = L[[ok(s, a, b) for s, a, b in zip(L.seed, L.task_a, L.task_b)]]
    base = L[L.cond == 'intact'].set_index(['task_a', 'task_b', 'seed'])[['perf_a', 'perf_b']]
    S = L[L.cond.isin(['TI_n', 'TD_n', 'random_n'])].groupby(['task_a', 'task_b', 'seed', 'cond'])[['perf_a', 'perf_b', 'n_removed']].mean().reset_index()
    S = S.join(base, on=['task_a', 'task_b', 'seed'], rsuffix='_intact')
    S['d_a'] = S.perf_a - S.perf_a_intact; S['d_b'] = S.perf_b - S.perf_b_intact; S['d_mean'] = (S.d_a + S.d_b) / 2
    S['type'] = [Q.relation(a, b, 'shared') for a, b in zip(S.task_a, S.task_b)]
    save('h', dict(table=S, source='results/q1/q1_relu_shared/followup/q1_lesion_perf.parquet (followup_q1.py: silencing, 200 trials per task, 4 random draws)'))


# ═══ i · removal and decoding: within, across, XOR ══════════════════════════════════════════════════════════════════════
def _i_job(Fp, a, b, labels, cuts, seeds, n_cls=5, n_rand=10, n_xor=5):
    w = Q.primary_window(a, b); rows = []
    for lab in labels:
        k, d = lab['k'], lab['dir']
        X, y, ctx = Q.session(Fp, a, b, w, k)
        A, B = make_halves(y, ctx, seed=0); Dh = B if d == 0 else A
        Xd, yd, cd = X[Dh], y[Dh], ctx[Dh]
        cond = DEC.conditions(yd, cd); mmin = int(np.bincount(cond, minlength=4).min())
        g = np.flatnonzero(lab['group']); v = lab['idx'][g]; lo, hi = cuts[d]
        ti, td = g[v >= hi], g[v <= lo]; n = min(len(ti), len(td))
        if n < MIN_N or mmin < MIN_PER or len(g) - n < MIN_N:
            continue
        Zc, Zp = zctx(Xd, cd), DEC.zpool(Xd)
        rng = np.random.default_rng([int(seeds[k]), d, 23])
        idx = DEC.balanced_index(cond, mmin, rng, n_xor)

        def measure(cols, i):
            r = cd_decode(Zc[:, cols], yd, cd, seed=42 + i)
            xor = float(np.nanmean(DEC.within_dichotomies(DEC.gather(Zp, idx, cols), dich=('xor',))['xor']))
            return (r['within_cd'], r['across_cd'], xor) if r is not None else (np.nan, np.nan, xor)

        full = np.array(measure(g, 0))
        res = {}
        for name, pool, nd in (('-TI', ti, n_cls), ('-TD', td, n_cls), ('-random', g, n_rand)):
            res[name] = np.nanmean([measure(np.setdiff1d(g, rng.choice(pool, n, replace=False)), i) for i in range(nd)], 0) - full
        row = dict(task_a=a, task_b=b, seed=int(seeds[k]), dir=d, n_removed=n, n_group=len(g),
                   full_within=full[0], full_across=full[1], full_xor=full[2])
        for name, r in res.items():
            for j, m in enumerate(('within', 'across', 'xor')):
                row[f'{name}_{m}'] = r[j]
        rows.append(row)
    return rows


def panel_i():
    from joblib import Parallel, delayed
    H = heldout_labels(); F = feats(); cuts = heldout_cuts(H['labels'], .2); t0 = time.time()
    rows = Parallel(n_jobs=N_JOBS)(delayed(_i_job)(sub_feats(F, a, b), a, b, L, cuts, H['seeds']) for (a, b), L in zip(H['pairs'], H['labels']))
    T = pd.DataFrame([r for R in rows for r in R]).groupby(['task_a', 'task_b', 'seed']).mean(numeric_only=True).drop(columns='dir').reset_index()
    T['type'] = [Q.relation(a, b, 'shared') for a, b in zip(T.task_a, T.task_b)]
    save('i', dict(table=T, cuts=cuts))
    print(f'i: {len(T)} rows in {time.time() - t0:.0f}s', flush=True)


# ═══ k · stimulus vs response coding in the reversed-mapping pairs ══════════════════════════════════════════════════════
def stimulus_sides(run=RUN, n_trials=480, seed=11):
    """Replays the trial parameters of q1.features (same generator and order) -> per task the stimulus hemifield of every kept
    trial: the cue's side for single-stimulus tasks (Anti: opposite to the response), else the correct target's side."""
    from .train import RUNS, load_nets
    from .tasks import hemifield
    _, bat, cfg, _ = load_nets(os.path.join(RUNS, run), device='cpu')
    rng = np.random.default_rng([seed, 17]); F = feats(run); out = {}
    for t in bat.names:
        P = bat.sample(rng, n_trials * (2 if t in Q.NOGO else 1), task=t, test=True)
        keep = np.flatnonzero(P['respond'])
        truth = hemifield(P['resp_dir'][keep]); assert np.array_equal(truth, F[f'{t}|truth']), t
        out[t] = hemifield(np.asarray(P['meta']['stim_dir'])[keep]) if 'stim_dir' in P['meta'] else truth
    return out


def _auc_sel(X, lab):
    from scipy.stats import rankdata
    r = rankdata(X, axis=0); n1 = lab.sum(); n0 = len(lab) - n1
    auc = (r[lab == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)
    return np.abs(auc - .5) * 2


def panel_k():
    U, P, cuts = unit_table(RUN); F = feats(); seeds = list(F['seeds']); S = stimulus_sides(); rows = []
    R = U[U.type == 'reversed mapping']
    for (a, b, s), g in R.groupby(['task_a', 'task_b', 'seed']):
        k = seeds.index(int(s)); X, y, ctx = Q.session(F, a, b, Q.primary_window(a, b), k)
        stim = np.concatenate([S[a], S[b]]); Xg = X[:, g.unit.to_numpy()]
        rows.append(pd.DataFrame(dict(task_a=a, task_b=b, seed=int(s), unit=g.unit.to_numpy(), cls=g.cls_ti.to_numpy(),
                                      stim_sel=_auc_sel(Xg, stim), resp_sel=_auc_sel(Xg, y),
                                      stim_resp_agree=float(np.mean(stim == y)))))
    T = pd.concat(rows, ignore_index=True)
    save('k', dict(table=T, cuts=cuts))
    print(f'k: {len(T):,} unit-pairs, {T.groupby(["task_a", "task_b"]).ngroups} pairs', flush=True)


# ═══ l · rule-input weights ═════════════════════════════════════════════════════════════════════════════════════════════
def _weights(run=RUN):
    from .train import RUNS, load_nets
    from .tasks import N_IN_RINGS, N_RING
    net, bat, cfg, _ = load_nets(os.path.join(RUNS, run), device='cpu')
    rule0 = 1 + N_IN_RINGS * N_RING
    return dict(W_in=net.W_in.detach().numpy(), W_rec=net.W_rec.detach().numpy(), seeds=list(net.seeds),
                rule_col={t: rule0 + i for i, t in enumerate(bat.names)})


def panel_l():
    U, P, cuts = unit_table(RUN); W = _weights(); rows = []
    for (a, b, s), g in U.groupby(['task_a', 'task_b', 'seed']):
        k = W['seeds'].index(int(s)); u = g.unit.to_numpy()
        diff = np.abs(W['W_in'][k, u, W['rule_col'][a]] - W['W_in'][k, u, W['rule_col'][b]])
        rows.append(pd.DataFrame(dict(task_a=a, task_b=b, seed=int(s), unit=u, cls=g.cls_ti.to_numpy(), type=g.type.iloc[0], rule_diff=diff)))
    save('l', dict(table=pd.concat(rows, ignore_index=True)))


# ═══ m · recurrent connectivity onto TI and TD units ════════════════════════════════════════════════════════════════════
FIVE = ['TI same', 'TI opp', 'TD same', 'TD opp', 'control']


def _m_values(M, cls, pref, rng, n_perm=0):
    """M (n, n) W_rec among the pair's choice units (row = target, column = source, diagonal NaN). Returns {target class: [5]}, the
    mean over targets of each target's mean input weight from the five source sets; with n_perm, the same for permuted labels."""
    n = len(cls); Mz = np.nan_to_num(M); V = (~np.isnan(M)).astype(float)

    def one(c, with_ctl=True):
        out = {}
        src = np.stack([(c == 'TI') & (pref > 0), (c == 'TI') & (pref < 0), (c == 'TD') & (pref > 0), (c == 'TD') & (pref < 0)], 1).astype(float)
        num, den = Mz @ src, V @ src                                     # (n, 4): summed weight / count from each (class, sign) set
        with np.errstate(invalid='ignore', divide='ignore'):
            mean = num / den
        for tc in ('TI', 'TD'):
            tg = np.flatnonzero(c == tc)
            if len(tg) == 0:
                out[tc] = np.full(5, np.nan); continue
            same = pref[tg] > 0
            ti_s = np.where(same, mean[tg, 0], mean[tg, 1]); ti_o = np.where(same, mean[tg, 1], mean[tg, 0])
            td_s = np.where(same, mean[tg, 2], mean[tg, 3]); td_o = np.where(same, mean[tg, 3], mean[tg, 2])
            ctl = [np.nan]
            for i in (tg if with_ctl else []):                                                 # control: random choice units, n = size of the target's class
                pool = np.setdiff1d(np.arange(n), [i]); ctl.append(np.nanmean(M[i, rng.choice(pool, min(len(tg), len(pool)), replace=False)]))
            out[tc] = np.array([np.nanmean(ti_s), np.nanmean(ti_o), np.nanmean(td_s), np.nanmean(td_o), np.nanmean(ctl)])
        return out

    obs = one(cls)
    perms = [one(rng.permutation(cls), with_ctl=False) for _ in range(n_perm)]   # control does not depend on the labels
    return obs, perms


def _m_job(Wk, items, seed, n_perm):
    rng = np.random.default_rng([seed, 41]); res = []
    for a, b, u, cls, pref in items:
        M = Wk[np.ix_(u, u)].astype(float); np.fill_diagonal(M, np.nan)
        obs, perms = _m_values(M, cls, pref, rng, n_perm)
        res.append((a, b, obs, np.stack([[p['TI'], p['TD']] for p in perms]) if perms else None))
    return seed, res


def panel_m(n_perm=1000):
    from joblib import Parallel, delayed
    U, P, cuts = unit_table(RUN); W = _weights(); t0 = time.time()
    U = U[np.sign(U.d1) != 0]
    jobs = []
    for s, gs in U.groupby('seed'):
        items = [(a, b, g.unit.to_numpy(), g.cls_ti.to_numpy(), np.sign(g.d1.to_numpy())) for (a, b), g in gs.groupby(['task_a', 'task_b'])]
        jobs.append((W['W_rec'][W['seeds'].index(int(s))], items, int(s)))
    res = Parallel(n_jobs=N_JOBS)(delayed(_m_job)(Wk, items, s, n_perm) for Wk, items, s in jobs)
    rows, null = [], {}
    for s, R in res:
        for a, b, obs, perm in R:
            for tc in ('TI', 'TD'):
                rows.append(dict(seed=s, task_a=a, task_b=b, target=tc, **dict(zip(FIVE, obs[tc]))))
        P_ = np.stack([perm for _, _, _, perm in R])                     # (pairs, n_perm, 2, 5)
        null[s] = np.nanmean(P_, 0)                                      # network mean over pairs, per permutation
    T = pd.DataFrame(rows); T['type'] = [Q.relation(a, b, 'shared') for a, b in zip(T.task_a, T.task_b)]
    nullnet = np.nanmean(np.stack([null[s] for s in sorted(null)]), 0)  # mean over networks, per permutation (n_perm, 2, 5)
    save('m', dict(table=T, null=nullnet, n_perm=n_perm))
    print(f'm: {len(T)} rows, {n_perm} permutations in {time.time() - t0:.0f}s', flush=True)


# ═══ GPU: time-resolved activity for j, features at training checkpoints ════════════════════════════════════════════════
J_BIN, J_PRE, J_POST, J_TRIALS = 5, 75, 25, 240          # 100-ms bins from 1.5 s before go to 0.5 s after it


def _simulate(net, bat, cfg, device, t, n, seed, binned=False):
    import torch
    from .train import run_trials
    from .tasks import hemifield, popvec, ring_slice, GRACE
    rng = np.random.default_rng([seed, 17, bat.names.index(t)])
    P = bat.sample(rng, n * (2 if t in Q.NOGO else 1), task=t, test=True)
    keep = np.flatnonzero(P['respond'])
    P = {k: (v[keep] if k != 'meta' else {m: a_[keep] for m, a_ in v.items()}) for k, v in P.items()}
    r0, T = int(P['resp_on'][0]), int(P['T'][0]); nb = (J_PRE + J_POST) // J_BIN
    Xw = {w: [] for w in Q.WINDOWS}; Y, XB = [], []
    for s in range(0, len(keep), 80):
        sub = {k: (v[s:s + 80] if k != 'meta' else None) for k, v in P.items()}
        with torch.no_grad():
            Z, R = run_trials(net, bat, sub, device, noise=True, keep_rates=True, sigma_in=cfg['sigma_in'], chunk=80)
        for w, (a, b) in Q.WINDOWS.items():
            Xw[w].append(R[:, :, r0 + a:r0 + b].mean(2).astype(np.float16))
        ring = Z[:, :, r0 + GRACE:T, ring_slice(int(P['resp_ring'][0]))].mean(2)
        Y.append(hemifield(popvec(ring)).astype(np.int8))
        if binned:
            B = np.full((R.shape[0], R.shape[1], nb, R.shape[3]), np.nan, np.float16)
            for i in range(nb):
                t0, t1 = r0 - J_PRE + i * J_BIN, r0 - J_PRE + (i + 1) * J_BIN
                if t0 >= 0 and t1 <= R.shape[2]:
                    B[:, :, i] = R[:, :, t0:t1].mean(2)
            XB.append(B)
        del Z, R
        if device == 'mps':
            torch.mps.empty_cache()
    out = {f'{t}|{w}': np.concatenate(Xw[w], 1) for w in Q.WINDOWS}
    out[f'{t}|y'] = np.concatenate(Y, 1)
    epochs = dict(go=r0, fix_off=int(P['fix_off'][0]), ev_on=np.asarray(P['ev_on'][0]).tolist(), ev_off=np.asarray(P['ev_off'][0]).tolist(),
                  n_ev=int(np.asarray(P['n_ev'])[0]) if 'n_ev' in P else None)
    if binned:
        out[f'{t}|bins'] = np.concatenate(XB, 1)
    return out, epochs


def gpu_j(device='mps'):
    from .train import RUNS, load_nets
    net, bat, cfg, _ = load_nets(os.path.join(RUNS, RUN), device=device); t0 = time.time()
    d = os.path.join(CACHE, 'j_rates'); os.makedirs(d, exist_ok=True); ep = {}
    for t in bat.names:
        out, ep[t] = _simulate(net, bat, cfg, device, t, J_TRIALS, seed=23, binned=True)
        np.savez(os.path.join(d, f'{t.replace(" ", "_")}.npz'), bins=out[f'{t}|bins'], **{w: out[f'{t}|{w}'] for w in Q.WINDOWS}, y=out[f'{t}|y'])
        print(f'  j {t}: {out[f"{t}|bins"].shape} ({time.time() - t0:.0f}s)', flush=True)
    save('j_epochs', dict(epochs=ep, bin_ms=J_BIN * 20, pre_steps=J_PRE, post_steps=J_POST))


def gpu_traj(device='mps', iters=(1000, 2000, 5000, 10000, 20000)):
    from .train import RUNS, load_nets
    for it in iters:
        path = os.path.join(CACHE, f'traj_feat_{it}.npz')
        if os.path.exists(path):
            continue
        net, bat, cfg, cks = load_nets(os.path.join(RUNS, RUN), tag=f'ckpt_{it:06d}', device=device); t0 = time.time(); out = {}
        for t in bat.names:
            o, _ = _simulate(net, bat, cfg, device, t, 480, seed=11)
            out.update(o)
        prov = np.stack([np.asarray(c['prov_perf']) for c in cks])
        np.savez(path, names=np.array(bat.names), seeds=np.array(net.seeds), prov_perf=prov, **out)
        print(f'  traj {it}: {time.time() - t0:.0f}s, noise-free perf {prov.mean():.3f}', flush=True)
        del net


# ═══ j · task-identity decoding over time (TI vs TD subsets) ════════════════════════════════════════════════════════════
def _cv_md(X, lab, subsets, n_folds=5, seed=0):
    """5-fold CV mean-difference decoder for every unit subset at once. X (trials, units), subsets (S, n). -> (S,) accuracy."""
    rng = np.random.default_rng(seed); fold = np.empty(len(lab), int)
    for c in (0, 1):
        ii = np.flatnonzero(lab == c); fold[ii] = rng.permutation(np.arange(len(ii)) % n_folds)
    acc = np.zeros(len(subsets))
    for f in range(n_folds):
        tr, te = fold != f, fold == f
        Xs = X[:, subsets]                                               # (trials, S, n)
        mu0, mu1 = Xs[tr & (lab == 0)].mean(0), Xs[tr & (lab == 1)].mean(0)
        w = mu1 - mu0; thr = (w * (mu0 + mu1) / 2).sum(-1)
        pred = (np.einsum('tsn,sn->ts', Xs[te], w) > thr).astype(int)
        acc += (pred == lab[te][:, None]).mean(0) * te.sum()
    return acc / len(lab)


def panel_j(n_per_type=10, n_sub=100, size=5):
    U, P, cuts = unit_table(RUN); g = load('g'); kk = g['macaque']['best_sigma']; ep = load('j_epochs')
    d = os.path.join(CACHE, 'j_rates'); seeds = list(feats()['seeds'])
    rng = np.random.default_rng(7); chosen = []
    allp = pairs_of(list(feats()['names']))
    for t in TYPES:
        cand = [p for p in allp if Q.relation(p[0], p[1], 'shared') == t]
        chosen += [cand[i] for i in rng.choice(len(cand), min(n_per_type, len(cand)), replace=False)]
    R = {}
    load_t = lambda t: R[t] if t in R else R.setdefault(t, dict(np.load(os.path.join(d, f'{t.replace(" ", "_")}.npz'))))
    rows = []; t0 = time.time()
    for a, b in chosen:
        A, B = load_t(a), load_t(b); w = Q.primary_window(a, b)
        for s in seeds:
            u = U[(U.task_a == a) & (U.task_b == b) & (U.seed == s)]
            if not len(u):
                continue
            k = seeds.index(s); ti, td = u.unit[u.cls_ti == 'TI'].to_numpy(), u.unit[u.cls_ti == 'TD'].to_numpy()
            if len(ti) < size or len(td) < size:
                continue
            # noise: kk x each unit's within-condition SD in the readout window (as panel g), independent per bin and trial
            Xa, Xb = A[w][k].astype(float), B[w][k].astype(float); ya, yb = A['y'][k], B['y'][k]
            sd = np.sqrt(np.mean([X[yy == c].var(0) for X, yy in ((Xa, ya), (Xb, yb)) for c in (0, 1) if (yy == c).sum() > 1], 0))
            ba, bb = A['bins'][k].astype(float), B['bins'][k].astype(float)              # (trials, bins, N)
            nr = np.random.default_rng([s, zlib.crc32(f'{a}|{b}'.encode())])
            Xall = np.concatenate([ba, bb], 0); Xall = Xall + kk * sd * nr.standard_normal(Xall.shape)
            lab = np.concatenate([np.zeros(len(ba), int), np.ones(len(bb), int)])
            sub = {c: np.stack([nr.choice(pool, size, replace=False) for _ in range(n_sub)]) for c, pool in (('TI', ti), ('TD', td))}
            for i in range(Xall.shape[1]):
                Xi = Xall[:, i]
                if np.isnan(Xi).any():
                    continue
                Xi = (Xi - Xi.mean(0)) / np.where(Xi.std(0) > 0, Xi.std(0), 1)       # label-agnostic z-score per bin
                for c in ('TI', 'TD'):
                    rows.append(dict(task_a=a, task_b=b, seed=s, cls=c, bin=i, acc=float(_cv_md(Xi, lab, sub[c], seed=i).mean())))
    T = pd.DataFrame(rows); T['type'] = [Q.relation(a, b, 'shared') for a, b in zip(T.task_a, T.task_b)]
    save('j', dict(table=T, pairs=chosen, sigma=kk, epochs=ep))
    print(f'j: {T[["task_a", "task_b"]].drop_duplicates().shape[0]} pairs, {len(T)} rows in {time.time() - t0:.0f}s', flush=True)


# ═══ training trajectory ════════════════════════════════════════════════════════════════════════════════════════════════
def _traj_job(Fp, a, b, ks):
    w = Q.primary_window(a, b); out = []
    for k in ks:
        X, y, ctx = Q.session(Fp, a, b, w, k)
        if len(np.unique(y[ctx == 1])) < 2 or len(np.unique(y[ctx == 2])) < 2:
            continue
        r = sn._summarise(sn._decode_matrix(X, y, ctx, method='fast'))
        active = (X[ctx == 1].mean(0) > 1e-4) | (X[ctx == 2].mean(0) > 1e-4)
        g = active & np.isfinite(r['snCCGP']) & (np.fmax(r['sn_within_1'], r['sn_within_2']) >= Q.GROUP_MIN)
        out.append((k, np.asarray(r['snCCGP'])[g]))
    return a, b, out


def panel_traj(iters=(1000, 2000, 5000, 10000, 20000)):
    from joblib import Parallel, delayed
    _, _, cuts = unit_table(RUN); lo, hi = cuts; rows, perf = [], {}
    for it in iters:
        z = np.load(os.path.join(CACHE, f'traj_feat_{it}.npz')); F = {k: z[k] for k in z.files}
        names = list(F['names']); seeds = list(F['seeds']); perf[it] = F['prov_perf']; pp = F['prov_perf']
        # exclusion at each checkpoint: a network leaves a pair if its noise-free performance on either task is < 0.90 there
        okk = lambda k, a, b: pp[k][names.index(a)] >= MIN_PERF and pp[k][names.index(b)] >= MIN_PERF
        res = Parallel(n_jobs=N_JOBS)(delayed(_traj_job)(sub_feats(F, a, b), a, b, [k for k in range(len(seeds)) if okk(k, a, b)])
                                      for a, b in pairs_of(names))
        for a, b, out in res:
            for k, v in out:
                if len(v):
                    rows.append(dict(iter=it, task_a=a, task_b=b, seed=seeds[k], n_group=len(v), pct_TI=100 * np.mean(v >= hi), pct_TD=100 * np.mean(v <= lo),
                                     perf_a=float(F['prov_perf'][k][names.index(a)]), perf_b=float(F['prov_perf'][k][names.index(b)])))
        print(f'traj {it}: done', flush=True)
    T = pd.DataFrame(rows); T['type'] = [Q.relation(a, b, 'shared') for a, b in zip(T.task_a, T.task_b)]
    save('traj', dict(table=T, cuts=cuts, prov_perf=perf, names=names))


# ═══ silencing: TI, TD, Int and random choice units, on the pair's own tasks and (for the panel-j pairs) on all 27 tasks ═══
def _silence_conditions(Up, seeds, K, N, rng, n_rand):
    from .followup_q1 import _mask
    by = {s: g for s, g in Up.groupby('seed')}
    pools = {c: [] for c in ('TI', 'TD', 'Int', 'all')}
    for s in seeds:
        g = by.get(s)
        for c in pools:
            pools[c].append(np.array([], int) if g is None else (g.unit.to_numpy() if c == 'all' else g.unit[g.cls_ti == c].to_numpy()))
    n = [min(len(a), len(b)) for a, b in zip(pools['TI'], pools['TD'])]
    pick = lambda c, k: rng.choice(pools[c][k], n[k], replace=False) if n[k] >= MIN_N and len(pools[c][k]) >= n[k] else None
    out = [('intact', 0, np.ones((K, N), np.float32))]
    for c, nd in (('TI', 1), ('TD', 1), ('Int', n_rand), ('all', n_rand)):
        for d in range(nd):
            out.append((f'{"random" if c == "all" else c}_n', d, _mask(K, N, [pick(c, k) for k in range(K)])))
    return out, n


def panel_silence(device='mps', n_rand=4, n_trials=200):
    import torch
    from .followup_q1 import Runner
    U, P, cuts = unit_table(RUN); R = Runner(RUN, device=device, M=4, n_trials=n_trials); K, N, seeds = R.K, R.N, R.seeds
    names = R.bat.names; jp = set(map(tuple, load('j')['pairs'])); parts = os.path.join(CACHE, 'silence_parts'); os.makedirs(parts, exist_ok=True)
    Ug = {k: g for k, g in U.groupby(['task_a', 'task_b'])}; t0 = time.time()
    for i, (a, b) in enumerate(pairs_of(names)):
        pf = os.path.join(parts, f'{i:03d}.parquet')
        if os.path.exists(pf) or (a, b) not in Ug:
            continue
        Up = Ug[(a, b)]; rng = np.random.default_rng([i, 2027])
        conds, n = _silence_conditions(Up, seeds, K, N, rng, n_rand)
        tasks = names if (a, b) in jp else [a, b]; rows = []
        for t in tasks:
            vals = np.concatenate([R.perf(t, [c[2] for c in conds[s:s + R.M]], torch_seed=s) for s in range(0, len(conds), R.M)])
            for j, (c, d, m) in enumerate(conds):
                for k, s in enumerate(seeds):
                    if s in Up.seed.values and n[k] >= MIN_N:
                        rows.append(dict(task_a=a, task_b=b, seed=s, cond=c, draw=d, task=t, own=t in (a, b), n_removed=n[k], perf=float(vals[j, k])))
        pd.DataFrame(rows).to_parquet(pf)
        if i % 20 == 0:
            print(f'  silence {i + 1}/351 {a} vs {b}: {time.time() - t0:.0f}s, MPS {torch.mps.driver_allocated_memory() / 1e9 if R.dev.type == "mps" else 0:.1f} GB', flush=True)
    T = pd.concat([pd.read_parquet(os.path.join(parts, f)) for f in sorted(os.listdir(parts)) if f.endswith('.parquet')], ignore_index=True)
    T = T.groupby(['task_a', 'task_b', 'seed', 'cond', 'task', 'own'], as_index=False)[['perf', 'n_removed']].mean()
    base = T[T.cond == 'intact'].set_index(['task_a', 'task_b', 'seed', 'task']).perf
    T['d_perf'] = T.perf.values - base.reindex(pd.MultiIndex.from_frame(T[['task_a', 'task_b', 'seed', 'task']])).values
    T['type'] = [Q.relation(a, b, 'shared') for a, b in zip(T.task_a, T.task_b)]
    T['role'] = [role(t, ty) if own else 'other task' for t, ty, own in zip(T.task, T.type, T.own)]
    save('silence', dict(table=T, cuts=cuts, all27_pairs=sorted(jp), n_trials=n_trials, n_rand=n_rand))
    print(f'silence: {len(T)} rows in {time.time() - t0:.0f}s', flush=True)


PANELS = dict(a=panel_a, b=panel_b, c=panel_c, d=panel_d, f=panel_f, g=panel_g, h=panel_h, i=panel_i, k=panel_k, l=panel_l, m=panel_m,
              gpu_j=gpu_j, gpu_traj=gpu_traj, j=panel_j, traj=panel_traj, silence=panel_silence)
GROUPS = dict(cpu=['a', 'd', 'h', 'k', 'l', 'g', 'c', 'f', 'i', 'b', 'm'], gpu=['gpu_j', 'gpu_traj'], post=['j', 'traj'])

if __name__ == '__main__':
    todo = [p for a in sys.argv[1:] for p in (GROUPS.get(a) or ([*GROUPS['cpu'], *GROUPS['gpu'], *GROUPS['post']] if a == 'all' else [a]))]
    for p in todo:
        t0 = time.time(); print(f'== {p}', flush=True); PANELS[p](); print(f'== {p} done in {time.time() - t0:.0f}s', flush=True)
