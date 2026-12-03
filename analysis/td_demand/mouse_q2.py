"""TD-demand Q2: mouse uni pair (visual task vs audio task) vs ICG conflict pair (visual rule vs audio rule on incongruent trials), same
neurons, same day; the congruent conflict-block trials (CG pair: visual rule vs audio rule, cues agree) are the control.

Everything comes from analysis/paper/setup_switch.py (run unchanged with runpy; its pairs_table.csv goes to the cache folder):
session pairs E, the raw same-day recordings PAIRS, the whole-mouse Figure 4 index IDXM. Figure S5 cuts = 20 % tails of IDXM.

Definitions (fixed in PREDICTIONS.md before running):
    neurons      'main' = Figure S5 dual-task choice neurons (choice in uni AND conflict, E[sid]['cols'], 698);
                 'robust' = priming choice neurons (choice in uni, 1,361)
    pairs        uni = uni block contexts 1 / 2; icg = conflict block, incongruent trials, rule 1 / 2, ALL trials (wrong-cue included);
                 cg = conflict block, congruent trials, rule 1 / 2. Label = the mouse's choice.
    matched n    per session pair one count per (task x choice) cell = the smallest uni cell (uni is the bottleneck in every pair);
                 every pair is subsampled to it, N_DRAWS draws. Class fractions and medians are computed PER DRAW (one single-
                 subsample estimate, the same noise in every pair) and then averaged; the per-neuron index averaged over draws is
                 kept only for scatters and class means. (Averaging the index over draws first would make ICG / CG far less
                 noisy than uni, which has no spare trials: shuffle floor 22-26 % vs 44 % at these counts.)
    floor        per draw: labels shuffled within task, one subsample, fraction past the cut; averaged over N_DRAWS
    labels A     uni class = Figure S5 class (all uni trials, 20 % tails); A2 = cross-fit: uni split in halves (stratified by task x
                 choice), class from half A (20 % tails pooled over the 9 pairs), uni half B / ICG / CG scored at half B's count
    labels B     each pair its own single-subsample index at the matched count: fixed Figure S5 cuts (% TD / % TI per draw, and
                 per neuron P(TD) = pTD_<pair>) and each pair's own 20 % tail within the session pair (overlapTD_<a>_<b>, chance 0.2)
    coding       setup_switch.binding_xy on ICG trials: choice coding with the visual cue side held fixed vs visual-cue coding with the
                 choice held fixed (signed by the uni preference)

    coder_cf     the cue / choice-side label cross-fitted: label on one half of the ICG trials, ICG index on the other half

    python -m analysis.td_demand.mouse_q2 [main|robust|crossfit|coder_cf|all]     -> {BASE_DATA_PATH}/_td_demand_cache/q2_<name>.pkl
"""
from __future__ import annotations

import os
import pickle
import runpy
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from core.session_pipeline import BASE_DATA_PATH        # noqa: E402
import analysis.sn_ccgp as sn                          # noqa: E402

CACHE = os.path.join(BASE_DATA_PATH, '_td_demand_cache')
TAIL = 0.20
N_DRAWS = 100
N_SPLITS, N_SPLIT_DRAWS = 50, 20
PAIR_NAMES = ('uni', 'icg', 'cg')
SEED = 2026


def save(name, obj):
    os.makedirs(CACHE, exist_ok=True)
    with open(os.path.join(CACHE, f'{name}.pkl'), 'wb') as f:
        pickle.dump(obj, f)
    print(f'  -> {os.path.join(CACHE, name + ".pkl")}', flush=True)


def load(name):
    with open(os.path.join(CACHE, f'{name}.pkl'), 'rb') as f:
        return pickle.load(f)


_G = {}
def setup():
    """setup_switch.py namespace (run once, unchanged) and the Figure S5 cuts (TD, TI)."""
    if not _G:
        out = os.path.join(CACHE, 'setup_switch_out', ''); os.makedirs(out, exist_ok=True)
        G = runpy.run_path(os.path.join(ROOT, 'analysis', 'paper', 'setup_switch.py'), init_globals={'fig_dir': out})
        v = G['IDXM'][(G['IDXM'].half == 'all') & np.isfinite(G['IDXM'].snCCGP)]
        _G.update(G=G, cuts=(float(v.snCCGP.quantile(TAIL)), float(v.snCCGP.quantile(1 - TAIL))))
    return _G['G'], _G['cuts']


def session_data(G, sid, neurons='main'):
    e, raw = G['E'][sid], G['PAIRS'][sid]
    cols = e['cols'] if neurons == 'main' else np.flatnonzero(raw['choice_prim'])
    p, c = raw['prim'], raw['conf']
    mp = np.isin(p['context'], [1, 2]); icg = c['is_conflict'].astype(bool)
    f = lambda X, m: X[m][:, cols].astype(np.float64)
    D = {'uni': (f(p['X'], mp), p['choice'][mp].astype(int), p['context'][mp].astype(int)),
         'icg': (f(c['X'], icg), c['choice'][icg].astype(int), c['rule'][icg].astype(int)),
         'cg': (f(c['X'], ~icg), c['choice'][~icg].astype(int), c['rule'][~icg].astype(int))}
    beh = dict(uni_acc=float(p['outcome'][mp].mean()), icg_acc=float(c['outcome'][icg].mean()), cg_acc=float(c['outcome'][~icg].mean()),
               **{f'p_vis_rule{r}': float(np.mean(c['choice'][icg & (c['rule'] == r)] == c['vis_side'][icg & (c['rule'] == r)])) for r in (1, 2)})
    beh['switch'] = beh['p_vis_rule1'] - beh['p_vis_rule2']
    extra = dict(vis=c['vis_side'][icg].astype(int), oc_icg=c['outcome'][icg].astype(int))
    return cols, D, beh, extra


def cells(y, ctx):
    return [int(((ctx == t) & (y == v)).sum()) for t in (1, 2) for v in (0, 1)]


def subsample(y, ctx, n, rng):
    return np.sort(np.concatenate([rng.choice(np.flatnonzero((ctx == t) & (y == v)), n, replace=False) for t in (1, 2) for v in (0, 1)]))


def index(X, y, ctx):
    r = sn._summarise(sn._decode_matrix(X, y, ctx, method='fast'))
    return np.asarray(r['snCCGP']), np.asarray(r['sn_within_1']), np.asarray(r['sn_within_2'])


def draws_index(X, y, ctx, n, rng, n_draws, shuffle=False):
    """(n_draws, neurons) index and within accuracies, one subsample of n trials per (task x choice) cell per draw; shuffle =
    choice labels permuted within task before each draw (the floor)."""
    I, W1, W2 = [], [], []
    for _ in range(n_draws):
        yy = shuffled(y, ctx, rng) if shuffle else y
        s = subsample(yy, ctx, n, rng); a, b, c = index(X[s], yy[s], ctx[s]); I.append(a); W1.append(b); W2.append(c)
    return np.array(I), np.array(W1), np.array(W2)


def avg_index(X, y, ctx, n, rng, n_draws):
    I, W1, W2 = draws_index(X, y, ctx, n, rng, n_draws)
    return np.nanmean(I, 0), np.nanmean(W1, 0), np.nanmean(W2, 0)


def shuffled(y, ctx, rng):
    y = y.copy()
    for t in (1, 2):
        m = ctx == t; y[m] = rng.permutation(y[m])
    return y


def classify(v, cuts):
    lo, hi = cuts
    return np.where(v >= hi, 'TI', np.where(v <= lo, 'TD', 'Int'))


def cond_means(D):
    """Per neuron mean and SEM of activity for left / right choices in every (pair, task) condition, for example-neuron plots."""
    out = {}
    for name, (X, y, ctx) in D.items():
        for t in (1, 2):
            for v in (0, 1):
                m = (ctx == t) & (y == v)
                out[(name, t, v)] = (X[m].mean(0), X[m].std(0) / np.sqrt(max(m.sum(), 1)), int(m.sum()))
    return out


# ═══ main: the three pairs at the matched count, floors, labels A (uni classes) and B (own classes), coding ═════════════
def run_main(neurons='main'):
    G, cuts = setup(); rows, nets, means = [], [], {}
    for sid in G['E']:
        e = G['E'][sid]; cols, D, beh, ex = session_data(G, sid, neurons)
        n = min(cells(*D['uni'][1:]))
        rng = np.random.default_rng([SEED, len(rows), len(cols)])
        dr = {k: draws_index(*D[k], n, rng, N_DRAWS) for k in PAIR_NAMES}
        res = {k: tuple(np.nanmean(a, 0) for a in v) for k, v in dr.items()}
        full = {k: index(*D[k]) for k in PAIR_NAMES}                     # all trials (Figure S5 c uses these for uni and ICG)
        null = {k: draws_index(*D[k], n, rng, N_DRAWS, shuffle=True)[0] for k in PAIR_NAMES}
        if neurons == 'main':
            ucls = np.asarray(classify(e['idx'], cuts), dtype=object); ucls[~np.isfinite(e['idx'])] = 'Int'
            sgn = e['sgn']
        else:
            iu = full['uni'][0]; ucls = np.asarray(classify(iu, cuts), dtype=object); ucls[~np.isfinite(iu)] = 'Int'
            X, y, ctx = D['uni']; w1, w2 = full['uni'][1], full['uni'][2]; pref = np.where(np.nan_to_num(w1) >= np.nan_to_num(w2), 1, 2)
            sgn = np.array([np.sign(X[(ctx == pc) & (y == 1), j].mean() - X[(ctx == pc) & (y == 0), j].mean()) for j, pc in enumerate(pref)]); sgn[sgn == 0] = 1
        Xi, yi, ri = D['icg']
        bx, by = G['binding_xy'](Xi, yi, ex['vis'], ri, np.ones(len(yi), bool), sgn, min_per=3)
        d = pd.DataFrame(dict(pair=sid, mouse=e['mouse'], neuron=np.arange(len(cols)), col=cols, uni_cls=ucls, n_cell=n,
                              choice_code=bx, cue_code=by))
        for k in PAIR_NAMES:
            I = dr[k][0]
            d[f'idx_{k}'] = res[k][0]; d[f'within_{k}'] = 0.5 * (res[k][1] + res[k][2]); d[f'full_{k}'] = full[k][0]
            d[f'pTD_{k}'] = np.mean(I <= cuts[0], 0); d[f'pTI_{k}'] = np.mean(I >= cuts[1], 0)   # P(class) in one matched estimate
        rows.append(d)
        net = dict(pair=sid, mouse=e['mouse'], n_neurons=len(cols), n_cell=n, **beh)
        for k in PAIR_NAMES:
            I, nl = dr[k][0], null[k]                                       # (N_DRAWS, neurons)
            net[f'TD_{k}'] = float(np.mean(I <= cuts[0])); net[f'TI_{k}'] = float(np.mean(I >= cuts[1]))
            net[f'median_{k}'] = float(np.mean(np.nanmedian(I, 1))); net[f'within_{k}'] = float(np.nanmean(0.5 * (dr[k][1] + dr[k][2])))
            net[f'floor_TD_{k}'] = float(np.mean(nl <= cuts[0])); net[f'floor_TI_{k}'] = float(np.mean(nl >= cuts[1]))
            net[f'floor_median_{k}'] = float(np.mean(np.nanmedian(nl, 1)))
        # labels B, own tails: per draw, each pair's bottom 20 % within this session pair -> P(ICG-TD | uni-TD) etc. (chance 0.2)
        ov = {}
        for a, b in (('uni', 'icg'), ('uni', 'cg'), ('cg', 'icg')):
            v = []
            for j in range(N_DRAWS):
                ta = dr[a][0][j] <= np.nanquantile(dr[a][0][j], TAIL); tb = dr[b][0][j] <= np.nanquantile(dr[b][0][j], TAIL)
                if ta.sum():
                    v.append(np.mean(tb[ta]))
            net[f'overlapTD_{a}_{b}'] = float(np.mean(v)) if v else np.nan
        nets.append(net)
        means[sid] = cond_means(D)
        print(f'  {sid}: {len(cols)} neurons, n = {n}/cell, median uni {np.nanmedian(res["uni"][0]):.3f} icg {np.nanmedian(res["icg"][0]):.3f} '
              f'cg {np.nanmedian(res["cg"][0]):.3f}', flush=True)
    U = pd.concat(rows, ignore_index=True)
    U['coder'] = np.where(np.abs(U.cue_code) > np.abs(U.choice_code), 'cue side', 'choice side')
    U.loc[~(np.isfinite(U.cue_code) & np.isfinite(U.choice_code)), 'coder'] = 'n/a'
    save(f'q2_{neurons}', dict(units=U, sessions=pd.DataFrame(nets), cuts=cuts, means=means if neurons == 'main' else None))
    return U


# ═══ A2: cross-fit uni labels (label on one half of the uni trials, score everything at the other half's count) ══════════
def halves(y, ctx, rng):
    A = np.zeros(len(y), bool)
    for t in (1, 2):
        for v in (0, 1):
            idx = np.flatnonzero((ctx == t) & (y == v)); rng.shuffle(idx); A[idx[: len(idx) // 2]] = True
    return A, ~A


def run_crossfit():
    G, cuts = setup(); S = {sid: session_data(G, sid)[1] for sid in G['E']}; rows = []
    for split in range(N_SPLITS):
        rng = np.random.default_rng([SEED, 7, split]); lab, res = {}, {}
        for sid, D in S.items():
            X, y, ctx = D['uni']; A, B = halves(y, ctx, rng)
            lab[sid] = index(X[A], y[A], ctx[A])[0]
            nB = min(cells(y[B], ctx[B]))
            res[sid] = dict(n_half=nB, uni_B=avg_index(X[B], y[B], ctx[B], nB, rng, 1)[0],
                            **{k: avg_index(*D[k], nB, rng, N_SPLIT_DRAWS)[0] for k in ('icg', 'cg')})
        v = np.concatenate([lab[s] for s in S]); v = v[np.isfinite(v)]
        lo, hi = np.quantile(v, TAIL), np.quantile(v, 1 - TAIL)
        for sid in S:
            cl = np.where(lab[sid] >= hi, 'TI', np.where(lab[sid] <= lo, 'TD', 'Int'))
            for c in ('TI', 'Int', 'TD'):
                m = cl == c
                rows.append(dict(split=split, pair=sid, mouse=G['E'][sid]['mouse'], cls=c, n=int(m.sum()), n_half=res[sid]['n_half'],
                                 uni_A=float(np.nanmean(lab[sid][m])) if m.any() else np.nan,
                                 **{k: float(np.nanmean(res[sid][k][m])) if m.any() else np.nan for k in ('uni_B', 'icg', 'cg')}))
        if split % 10 == 0:
            print(f'  split {split}', flush=True)
    save('q2_crossfit', dict(table=pd.DataFrame(rows), n_splits=N_SPLITS))


# ═══ coder cross-fit: cue- vs choice-side label from one half of the ICG trials, ICG index on the other half ═════════════
def run_coder_cf(n_splits=20, n_draws=20):
    """The cue / choice-side label and the ICG index come from the same trials in run_main (a neuron with a weak choice signal by
    chance gets both labels). Here: label on ICG half A (stratified by rule x choice x visual side), ICG index on half B and the CG
    index, both at n = min(uni count, half-B smallest cell) per (task x choice) cell, one-subsample estimates (per-draw fractions)."""
    G, cuts = setup(); rows = []
    for sid in G['E']:
        e = G['E'][sid]; cols, D, beh, ex = session_data(G, sid)
        Xi, yi, ri = D['icg']; vis = ex['vis']
        for split in range(n_splits):
            rng = np.random.default_rng([SEED, 9, split, len(cols)])
            A = np.zeros(len(yi), bool)
            for r in (1, 2):
                for v in (0, 1):
                    for vs in (0, 1):
                        idx = np.flatnonzero((ri == r) & (yi == v) & (vis == vs)); rng.shuffle(idx); A[idx[: len(idx) // 2]] = True
            B = ~A
            bx, by = G['binding_xy'](Xi[A], yi[A], vis[A], ri[A], np.ones(A.sum(), bool), e['sgn'], min_per=2)
            coder = np.where(np.abs(by) > np.abs(bx), 'cue side', 'choice side'); coder[~(np.isfinite(bx) & np.isfinite(by))] = 'n/a'
            n = min(min(cells(*D['uni'][1:])), min(cells(yi[B], ri[B])))
            Ib = draws_index(Xi[B], yi[B], ri[B], n, rng, n_draws)[0]; Ic = draws_index(*D['cg'], n, rng, n_draws)[0]
            for cd in ('cue side', 'choice side'):
                m = coder == cd
                if m.any():
                    rows.append(dict(pair=sid, mouse=e['mouse'], split=split, coder=cd, n_neurons=int(m.sum()), n_cell=n,
                                     idx_icg=float(np.nanmean(Ib[:, m])), idx_cg=float(np.nanmean(Ic[:, m])),
                                     TD_icg=float(np.mean(Ib[:, m] <= cuts[0])), TD_cg=float(np.mean(Ic[:, m] <= cuts[0]))))
    save('q2_coder_cf', dict(table=pd.DataFrame(rows), cuts=cuts))


if __name__ == '__main__':
    what = sys.argv[1:] or ['all']
    steps = ['main', 'robust', 'crossfit', 'coder_cf'] if 'all' in what else what
    for s in steps:
        t0 = time.time()
        if s in ('main', 'robust'):
            run_main(s)
        elif s == 'coder_cf':
            run_coder_cf()
        else:
            run_crossfit()
        print(f'{s}: {time.time() - t0:.0f}s', flush=True)
