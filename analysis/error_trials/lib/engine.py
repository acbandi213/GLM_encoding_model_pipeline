"""Train a turn decoder on correct trials, test it on error trials (Phases 2-4).

One unit = one of the paper's 10 interleaved trial splits x one direction: TI / TD labels and tuning strength from the
label half, every decoder trained and tested on the other (decode) half. Readers (same n = min(n_TI, n_TD) >= 6 neurons):
TI, TD, random (choice class), tuning-matched to TI and to TD (nearest neighbour without replacement on label-half mean
|d'|, a0_tuning.nn_match), and all choice neurons. Decoder: the paper's coding-direction rule (decoders.cd_rule), features
z-scored within task over the decode-half trials (the paper's zctx).

For each task X, reader draw and N_REP balanced subsamples of X's correct trials (equal numbers of left and right turns):
  within, correct   5-fold CV inside the subsample                      -> prediction for each held-out correct trial
  within, error     fit on the whole subsample -> every error trial of X
  across, correct / error   the same fit -> every correct / error trial of the other task Y
Every prediction is scored against the TURN. Per trial the unit returns s = sum and c = number of predictions; trials are
pooled over units afterwards, so an error trial contributes whenever it falls in a decode half.

Per neuron (Phase 4), decode half, within task: selectivity = mean(turn R) - mean(turn L) on correct and on error trials.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from analysis.error_trials.lib import paths as P, trials as TR
from analysis.nulls_labelfree import reuse
from analysis.nulls_labelfree.a0_tuning import nn_match
from analysis.reuse_separation.lib import data as RSD, decoders as D, labels as RSL

COMP_DIRS = (('A', 'B'), ('B', 'A'))
_ONE = {}


def _session(sid):
    if _ONE.get('key') != sid:
        _ONE.clear(); _ONE.update(key=sid, e=RSD.load('mouse', sid, cache=False))
    return _ONE['e']


def draw_readers(rng, lab, n_group, n_draws=P.N_DRAWS):
    """{reader: (draws, n) positions in the group}, n = min(n_TI, n_TD); {} if n < MIN_UNITS."""
    ti, td, st = lab['ti'], lab['td'], lab['strength']
    n = min(len(ti), len(td))
    if n < P.MIN_UNITS:
        return {}
    valid = np.flatnonzero(np.isfinite(st))
    pick = lambda pool: pool[None] if len(pool) == n else np.stack([rng.choice(pool, n, replace=False) for _ in range(n_draws)])
    out = {'TI': pick(ti), 'TD': pick(td), 'random': np.stack([rng.choice(n_group, n, replace=False) for _ in range(n_draws)])}
    for cls, full in (('TI', ti), ('TD', td)):
        pool = np.setdiff1d(valid, full)
        if len(pool) >= n:
            out[f'match{cls}'] = np.stack([nn_match(out[cls][i % len(out[cls])], pool, st, rng) for i in range(n_draws)])
    out['all'] = np.arange(n_group)[None]
    return out


def _fit(Xb):
    """Xb (R, 2, k, n): turn L / R x k trials -> weights (R, n), threshold (R,), ok (R,)."""
    mu = Xb.mean(2)
    return D.cd_rule(mu[:, 1], mu[:, 0])


def _score(acc_s, acc_c, Z, trials, turn, w, thr, ok):
    """Add, for each trial, the number of the R fits that predict its turn."""
    if not len(trials):
        return
    pred = (Z[trials] @ w.T > thr[None, :]).astype(int)                   # (trials, R)
    hit = (pred == turn[trials][:, None]) & ok[None, :]
    acc_s[trials] += hit.sum(1); acc_c[trials] += ok.sum()


def correct_only_labels(e, g, ml, seed, lh, ns):
    """Control 4: snCCGP, classes and tuning strength of the label half from its CORRECT trials only; classes by the same
    numeric cuts as the standard labels of that split and half."""
    from analysis.nulls_labelfree.surrogate import task_stats
    L = RSL.label_table('mouse', 'interleaved', seed); L = L[L.half == lh]
    hi, lo = L[L.cls == 'TI'].snCCGP.min(), L[L.cls == 'TD'].snCCGP.max()
    k = ml & (np.asarray(e['oc']) > 0)
    X, y, c = e['X'][k][:, g], np.asarray(e['y'])[k], np.asarray(e['ctx'])[k]
    cc, ww = ns['snccgp'](X, y, c)
    d1, d2 = task_stats(X, y, c == 1)['d'], task_stats(X, y, c == 2)['d']
    cls = np.where(~np.isfinite(cc), 'none', np.where(cc >= hi, 'TI', np.where(cc <= lo, 'TD', 'Int')))
    return dict(snCCGP=cc, cls=cls, strength=np.where(np.isfinite(cc), .5 * (np.abs(d1) + np.abs(d2)), np.nan),
                ti=np.flatnonzero(cls == 'TI'), td=np.flatnonzero(cls == 'TD'))


def _switch_sampler(rng, pools, since, err, n_rep):
    """Controls 2 and 3: correct trials resampled so that their distribution of a covariate (`since`: trials since the last
    task switch, or running speed in the decode window; 10 quantile bins) matches the error trials'. Returns (R, 2, k) trial positions or None."""
    if len(err) == 0:
        return None
    allx = np.concatenate(pools + [err])
    edges = np.unique(np.quantile(since[allx], np.linspace(0, 1, 11)))
    b = lambda i: np.clip(np.searchsorted(edges, since[i], side='right') - 1, 0, max(len(edges) - 2, 0))
    p_err = np.bincount(b(err), minlength=len(edges)) / len(err)
    W = []
    for c in pools:
        cnt = np.bincount(b(c), minlength=len(edges))
        W.append(p_err[b(c)] / np.maximum(cnt[b(c)], 1))
    k = min(int((w > 0).sum()) for w in W) // 2
    if k < P.MIN_CORRECT:
        return None
    return np.stack([np.stack([rng.choice(c, k, replace=False, p=w / w.sum()) for c, w in zip(pools, W)]) for _ in range(n_rep)])


def unit(sid, sid_index, seed, di, n_draws=P.N_DRAWS, n_rep=P.N_REP, variant='main'):
    e = _session(sid); T = TR.table(e)
    g = np.asarray(e['group'], int)
    ns = reuse.function_namespace()
    A, B = ns['make_halves'](e['y'], e['ctx'], seed=seed, mode='interleaved')
    lh, dh = COMP_DIRS[di]
    m = A if dh == 'A' else B
    lab = correct_only_labels(e, g, ~m, seed, lh, ns) if variant == 'correct_labels' else RSL.session_labels('mouse', sid, 'interleaved', seed, len(g))[lh]
    since = (np.load(P.scratch('speed', f'{sid}.npy')) if variant == 'speed' else T.since_switch.to_numpy())[np.flatnonzero(m)]
    rng = np.random.default_rng([P.SEED, sid_index, seed, di])
    readers = draw_readers(rng, lab, len(g), n_draws)
    idx = np.flatnonzero(m)                                               # decode-half trials (positions in the session)
    task, turn, correct = T.task.to_numpy()[idx], T.turn.to_numpy()[idx], T.correct.to_numpy()[idx]
    Z = ns['zctx'](e['X'][idx][:, g], task)                               # per-task z-score, label-agnostic
    nT = len(idx)
    rows = []
    for name, sets in readers.items():
        S = {k: np.zeros(nT) for k in ('within', 'across')}; C = {k: np.zeros(nT) for k in ('within', 'across')}
        for cols in sets:
            Zr = Z[:, cols]
            for x in (1, 2):
                cx = [np.flatnonzero((task == x) & correct & (turn == s)) for s in (0, 1)]
                k = min(len(cx[0]), len(cx[1]))
                if k < P.MIN_CORRECT:
                    continue
                if variant in ('switch', 'speed'):
                    sub = _switch_sampler(rng, cx, since, np.flatnonzero((task == x) & ~correct), n_rep)
                    if sub is None:
                        continue
                    k = sub.shape[2]
                else:
                    sub = np.stack([np.stack([rng.permutation(c)[:k] for c in cx]) for _ in range(n_rep)])   # (R, 2, k) trial positions
                Xb = Zr[sub]                                              # (R, 2, k, n)
                fold = np.arange(k) % D.N_FOLDS
                for f in range(D.N_FOLDS):                                # held-out correct trials of task x
                    te = fold == f
                    w, thr, ok = _fit(Xb[:, :, ~te])
                    for s in (0, 1):
                        proj = np.einsum('rkn,rn->rk', Xb[:, s][:, te], w) > thr[:, None]
                        hit = (proj == bool(s)) & ok[:, None]
                        np.add.at(S['within'], sub[:, s][:, te], hit); np.add.at(C['within'], sub[:, s][:, te], np.broadcast_to(ok[:, None], hit.shape))
                w, thr, ok = _fit(Xb)
                _score(S['within'], C['within'], Zr, np.flatnonzero((task == x) & ~correct), turn, w, thr, ok)
                _score(S['across'], C['across'], Zr, np.flatnonzero(task != x), turn, w, thr, ok)
        for mode in ('within', 'across'):
            k = C[mode] > 0
            rows.append(pd.DataFrame(dict(trial=idx[k], reader=name, mode=mode, s=S[mode][k], c=C[mode][k])))
    R = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=['trial', 'reader', 'mode', 's', 'c'])
    R['seed'] = seed; R['dir'] = f'{lh}>{dh}'
    # per neuron: turn selectivity on correct and on error trials, within task (z-scored units)
    neur = []
    for x in (1, 2):
        sel = {}
        for nm, ok_ in (('cor', correct), ('err', ~correct)):
            i0, i1 = np.flatnonzero((task == x) & ok_ & (turn == 0)), np.flatnonzero((task == x) & ok_ & (turn == 1))
            sel[nm] = Z[i1].mean(0) - Z[i0].mean(0) if min(len(i0), len(i1)) >= 2 else np.full(len(g), np.nan)
            sel['n_' + nm] = min(len(i0), len(i1))
        neur.append(pd.DataFrame(dict(sid=sid, pos=np.arange(len(g)), task=x, seed=seed, dir=f'{lh}>{dh}', sel_cor=sel['cor'], sel_err=sel['err'],
                                      n_err_side=sel['n_err'], snCCGP_label=lab['snCCGP'], cls_label=lab['cls'], strength=lab['strength'])))
    return R, pd.concat(neur, ignore_index=True), (readers['TI'].shape[1] if readers else 0)


def session_job(sid, n_draws=P.N_DRAWS, n_jobs=P.N_JOBS, overwrite=False, store='main', variant='main'):
    """All 20 units of one session (parallel inside the session). Returns (per-trial table pooled over units, per-neuron
    table, seconds). Per trial and reader: frac = fraction of predictions that equal the turn."""
    ft, fn = P.scratch(store, f'{sid}_trials.parquet'), P.scratch(store, f'{sid}_neurons.parquet')
    if os.path.exists(ft) and os.path.exists(fn) and not overwrite:
        return pd.read_parquet(ft), pd.read_parquet(fn), 0.0
    from joblib import Parallel, delayed
    t0 = time.time()
    ix = RSD.sessions('mouse').index(sid)
    jobs = [(seed, di) for _, seed in P.SPLITS for di in (0, 1)]
    out = Parallel(n_jobs=n_jobs, backend='loky')(delayed(unit)(sid, ix, s, d, n_draws, P.N_REP, variant) for s, d in jobs)
    R = pd.concat([o[0] for o in out], ignore_index=True)
    e = _session(sid); T = TR.table(e)
    G = R.groupby(['trial', 'reader', 'mode'], as_index=False).agg(s=('s', 'sum'), c=('c', 'sum'), n_units=('seed', 'size'))
    G['frac'] = G.s / G.c
    G = G.merge(T, on='trial'); G.insert(0, 'sid', sid); G.insert(1, 'animal', e['animal'])
    G['n_reader'] = int(np.median([o[2] for o in out if o[2]])) if any(o[2] for o in out) else 0
    N = pd.concat([o[1] for o in out], ignore_index=True)
    N.insert(1, 'col', np.asarray(e['cand'])[np.asarray(e['group'], int)][N.pos.to_numpy()]); N.insert(1, 'animal', e['animal'])
    G.to_parquet(ft); N.to_parquet(fn)
    return G, N, time.time() - t0


def accuracies(G):
    """Per session x task-of-the-test-trials x reader x mode: turn accuracy on correct and on error trials, each the mean
    of the two turn sides (balanced), the action index, and the trial counts."""
    rows = []
    for (sid, animal, task, reader, mode), d in G.groupby(['sid', 'animal', 'task', 'reader', 'mode']):
        r = dict(sid=sid, animal=animal, task=P.TASK[task], reader=reader, mode=mode, n_reader=int(d.n_reader.iloc[0]))
        for nm, k in (('correct', d.correct), ('error', ~d.correct)):
            side = d[k].groupby('turn').frac.agg(['mean', 'size']).reindex([0, 1])
            side['size'] = side['size'].fillna(0)                          # a turn side with no trials
            r[f'acc_{nm}'] = float(side['mean'].mean()) if side['size'].min() >= (P.MIN_ERR_SIDE if nm == 'error' else 1) else np.nan
            r[f'n_{nm}'] = int(k.sum()); r[f'n_{nm}_min_side'] = int(np.nan_to_num(side['size'].min()))
        r['acc_error_vs_cue'] = 1 - r['acc_error']
        den = r['acc_correct'] - .5
        r['action_index'] = (r['acc_error'] - .5) / den if den > .02 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


# ═══ Phase 5: FEF analog ═════════════════════════════════════════════════════════════════════════════════════════════
def _bal_acc(pred, y):
    return .5 * ((pred[y == 1] == 1).mean() + (pred[y == 0] == 0).mean())


def fef_unit(sid, sid_index, seed, di, n_draws=P.N_DRAWS):
    """Direction (hemifield) reader trained on saccade-task trials of the decode half; accuracy on held-out saccade trials
    (5-fold) and on pursuit trials. One row per reader (mean over draws)."""
    e = RSD.load('fef', sid, cache=False); g = np.asarray(e['group'], int)
    ns = reuse.function_namespace()
    A, B = ns['make_halves'](e['y'], e['ctx'], seed=seed, mode='interleaved')
    lh, dh = COMP_DIRS[di]
    lab = RSL.session_labels('fef', sid, 'interleaved', seed, len(g))[lh]
    idx = np.flatnonzero(A if dh == 'A' else B)
    y, c = np.asarray(e['y'])[idx], np.asarray(e['ctx'])[idx]
    if min(np.bincount(y[c == 1], minlength=2).min(), np.bincount(y[c == 2], minlength=2).min()) < P.MIN_CORRECT:
        return []
    rng = np.random.default_rng([P.SEED, 1, sid_index, seed, di])
    readers = draw_readers(rng, lab, len(g), n_draws)
    Z = ns['zctx'](e['X'][idx][:, g], c)
    s_, p_ = np.flatnonzero(c == 1), np.flatnonzero(c == 2)
    fold = np.empty(len(s_), int)
    for k in (0, 1):
        i = np.flatnonzero(y[s_] == k); fold[rng.permutation(i)] = np.arange(len(i)) % D.N_FOLDS
    rows = []
    for name, sets in readers.items():
        a_s, a_p = [], []
        for cols in sets:
            Zs, Zp = Z[s_][:, cols], Z[p_][:, cols]
            fit = lambda X, yy: D.cd_rule(X[yy == 1].mean(0), X[yy == 0].mean(0))
            pred = np.zeros(len(s_), int)
            for f in range(D.N_FOLDS):
                w, thr, _ = fit(Zs[fold != f], y[s_][fold != f]); pred[fold == f] = Zs[fold == f] @ w > thr
            w, thr, _ = fit(Zs, y[s_])
            a_s.append(_bal_acc(pred, y[s_])); a_p.append(_bal_acc((Zp @ w > thr).astype(int), y[p_]))
        rows.append(dict(sid=sid, animal=e['animal'], seed=seed, dir=f'{lh}>{dh}', reader=name, n_reader=sets.shape[1],
                         acc_saccade=float(np.mean(a_s)), acc_pursuit=float(np.mean(a_p))))
    return rows
