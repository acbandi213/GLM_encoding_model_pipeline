"""Q5 — time-resolved Task / XOR / Choice decoding and latencies.

Time bases (built once per session into ~/scratch/reuse_separation/timeres/<tag>/<sid>.npz, candidate neurons only):

  mouse  raw dF/F at 15 Hz, 5-frame windows stepped by 3 frames (the Fig. 2 convention: +-2-frame smoothing, step 3)
         segment 0  stimulus-onset-locked, -2..+2 s   (prestim/stim_locked_windows.npz; onset = maze position 50 in both tasks)
         segment 1  turn-locked: the 3 s before ITI start (~0.3 s after the turn) and the first 1 s of the ITI
                    (the `choice` and `iti` blocks of neural_activity_windows_dff.npz)
         Raw dF/F, not the previous-trial-baseline-subtracted signal of the decode window: subtracting the previous
         trial's last second would remove a tonic task signal, which is what this analysis looks for.
  FEF    spike counts in 100-ms windows (four 25-ms bins, the width of the paper's decode window) stepped by 25 ms
         segment 0  target-onset-locked, -400..+600 ms  (lib/fef_target.py)
         segment 1  movement-onset-locked, -400..+400 ms (epochs_binned, the paper's file)

Per session and (split, direction), on the decode half, responses are z-scored per neuron and window; neuron sets
TI / TD / random / context (n = min(n_TI, n_TD), N_DRAWS_T draws, each on its own balanced four-condition trial draw)
and the full group. Curves: acc_task, acc_xor, acc_choice (5-fold, all four conditions), task_heldout (task decoder
trained on the early block / time half of each task, tested on the late one — the drift control).

Latency null: 200 label shuffles (task labels permuted within choice for Task-in-TD; choice labels permuted within
task for Choice-in-full-group). One shuffle = one permutation of the labels over ALL trials of the session, which is then
used in every split and direction, so the shuffled curve is averaged over splits exactly as the observed one is (the
splits share trials; permuting independently per split would shrink the null and inflate significance).
The observed and null curves are saved; lib/stats.cluster_latency turns them into a latency.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from analysis.nulls_labelfree import reuse
from analysis.reuse_separation.lib import data, decoders as D, geometry as G, labels as LB, paths as P

TR_DIR = os.path.join(P.SCRATCH, 'timeres')
N_DRAWS_T, N_DRAWS_FULL, N_SHUFFLE = 10, 3, 200
SETS_T = ('TI', 'TD', 'random', 'context')
FEF_WIN_BINS = 4                                     # 100 ms
N_FOLDS_MIN = 5                                      # a shuffle needs at least one trial per fold and condition


def _centres(n_frames, half=2, step=3):
    return np.arange(half, n_frames - half, step)


def _win_mean(F, centres, half=2):
    return np.stack([F[:, c - half:c + half + 1].mean(1) for c in centres], axis=1)


# ═══ builders ════════════════════════════════════════════════════════════════════════════════════════════════════════
def build_mouse(sid, overwrite=False):
    f = os.path.join(TR_DIR, 'mouse', f'{sid}.npz')
    if os.path.exists(f) and not overwrite:
        return f
    e = data.load('mouse', sid, cache=False)
    rows, cand = e['trial_row'], e['cand']
    z, sl = data.mouse_stim_locked(sid)
    A = z['dff'][rows][:, :, cand]                                               # (trials, 61, n) stimulus-locked
    mouse, date = sid.split('_', 1)
    w = np.load(os.path.join(P.MOUSE_DATA, mouse, date, 'neural_activity_windows_dff.npz'))
    B = np.concatenate([w['choice'][rows][:, :, cand], w['iti'][rows][:, :15, cand]], axis=1).astype(np.float32)   # (trials, 60, n)
    # alignment check of the two files: the trial-start-locked `baseline` block equals the stim-locked frames at trial start
    so = e['frames_to_stim']; chk = []
    for k in np.flatnonzero((so >= 5) & (so <= 25))[:40]:
        a = z['dff'][rows[k], data.SL_PRE - so[k]:data.SL_PRE - so[k] + 5][:, cand]; b = w['baseline'][rows[k], 0:5][:, cand]
        if np.isfinite(a).all():
            chk.append(np.abs(a - b).max())
    cA, cB = _centres(A.shape[1]), _centres(B.shape[1])
    Xt = np.concatenate([_win_mean(A, cA), _win_mean(B, cB)], axis=1).astype(np.float32)
    t = np.r_[(cA - data.SL_PRE) / 15.0, (cB - 45) / 15.0]
    seg = np.r_[np.zeros(len(cA), int), np.ones(len(cB), int)]
    ok = np.isfinite(Xt).all((1, 2))
    os.makedirs(os.path.dirname(f), exist_ok=True)
    np.savez(f, Xt=np.nan_to_num(Xt), t=t, seg=seg, ok=ok, align_check=float(np.max(chk)) if chk else np.nan)
    return f


def build_fef(sid, overwrite=False):
    from analysis.reuse_separation.lib import fef_target as FT
    from fef import config as C
    f = os.path.join(TR_DIR, 'fef', f'{sid}.npz')
    if os.path.exists(f) and not overwrite:
        return f
    e = data.load('fef', sid, cache=False)
    rows, cand = e['rows'], e['cand']
    targ, move = [], []
    for probe in e['probes']:
        sess, hemi = probe.rsplit('_', 1)
        key = (sess if sess.startswith('Ya_') else f'kendra_scrappy_{sess}') + f'_{hemi}'
        targ.append(FT.load(key)[0][rows])
        move.append(np.load(os.path.join(C.RESULTS_DIR, 'epochs_binned', f'{key}.npz'), allow_pickle=True)['counts_move_binned'][rows])
    targ = np.concatenate(targ, 1)[:, cand].astype(np.float32); move = np.concatenate(move, 1)[:, cand].astype(np.float32)
    assert (move >= 0).all(), f'{sid}: movement-locked bins missing on a pipeline trial'
    assert np.array_equal(move[:, :, 14:18].sum(2), e['X']), f'{sid}: movement-locked bins != decode-window counts'

    def slide(Bn, edges):
        k = FEF_WIN_BINS
        cs = np.cumsum(np.concatenate([np.zeros(Bn.shape[:2] + (1,), np.float32), Bn], 2), 2)
        W = (cs[:, :, k:] - cs[:, :, :-k]).transpose(0, 2, 1)                     # (trials, windows, units)
        return W, edges[:-k] + (edges[k] - edges[0]) / 2
    Wt, tt = slide(targ, FT.EDGES_MS); Wm, tm = slide(move, np.arange(-400.0, 425.0, 25.0))
    os.makedirs(os.path.dirname(f), exist_ok=True)
    np.savez(f, Xt=np.concatenate([Wt, Wm], 1).astype(np.float32), t=np.r_[tt, tm] / 1e3,
             seg=np.r_[np.zeros(len(tt), int), np.ones(len(tm), int)], ok=np.ones(len(rows), bool), align_check=0.0)
    return f


def load(tag, sid):
    z = np.load(os.path.join(TR_DIR, tag, f'{sid}.npz'))
    return {k: z[k] for k in z.files}


# ═══ decoding ════════════════════════════════════════════════════════════════════════════════════════════════════════
def gather_t(Z3, idx, cols):
    """Z3 (trials, W, n_all) -> (D, W, 4, m, n)."""
    cols = np.asarray(cols, int)
    if cols.ndim == 1:
        X = Z3[:, :, cols][idx]
    else:
        X = Z3[idx[..., None, None], np.arange(Z3.shape[1])[None, None, None, :, None], cols[:, None, None, None, :]]
    return np.moveaxis(X, 3, 1)


def _z3(X3):
    mu = X3.mean(0); sd = X3.std(0); sd[sd == 0] = 1.0
    return ((X3 - mu) / sd).astype(np.float32)


def shuffled_conditions(y, c, which, rng, n_shuffle):
    """(n_shuffle, n_trials) condition labels with the task label permuted within choice ('task') or the choice label
    permuted within task ('choice'), over all trials of the session."""
    out = np.empty((n_shuffle, len(y)), int)
    for s in range(n_shuffle):
        y2, c2 = y.copy(), c.copy()
        if which == 'task':
            for k in (0, 1):
                i = np.flatnonzero(y == k); c2[i] = c[rng.permutation(i)]
        else:
            for k in (1, 2):
                i = np.flatnonzero(c == k); y2[i] = y[rng.permutation(i)]
        out[s] = D.conditions(y2, c2)
    return out


def session_job(tag, sid, n_shuffle=N_SHUFFLE, splits=None, overwrite=False):
    f = P.scratch('timeres_out', tag, f'{sid}.parquet'); fn = f.replace('.parquet', '_null.npz')
    if os.path.exists(f) and os.path.exists(fn) and not overwrite:
        return pd.read_parquet(f)
    t0 = time.time()
    ns = reuse.function_namespace()
    e = data.load(tag, sid); pools = data.pools(e); g = pools['group']; order = data.sessions(tag)
    TR = load(tag, sid); X3, tt, seg, ok = TR['Xt'], TR['t'], TR['seg'], TR['ok'].astype(bool)
    W = len(tt)
    acc = {}                                                    # (set, metric) -> list of (W,) curves, one per (split, dir)
    null = {('TD', 'task'): [], ('full', 'choice'): []}         # -> list over (split, dir) of (S, W)
    prng = np.random.default_rng([20261002, G.TAG_CODE[tag], order.index(sid), 6])
    perm = {which: shuffled_conditions(e['y'], e['ctx'], which, prng, n_shuffle) for which in ('task', 'choice')}
    for mode, seed in (P.SPLITS if splits is None else splits):
        A, B = ns['make_halves'](e['y'], e['ctx'], seed=seed, mode=mode)
        lab = LB.session_labels(tag, sid, mode, seed, len(g))
        for di, (lh, dh) in enumerate((('A', 'B'), ('B', 'A'))):
            m = (A if dh == 'A' else B) & ok
            y, c = e['y'][m], e['ctx'][m]; cond = D.conditions(y, c)
            mmin = int(np.bincount(cond, minlength=4).min())
            if mmin < P.MIN_PER:
                continue
            Z3 = _z3(X3[m])
            tcell, _ = G.time_cells(c, e['tsec'][m], e['block'][m])
            tmin = int(np.bincount(tcell[tcell >= 0], minlength=4).min())
            rng = np.random.default_rng([20261002, G.TAG_CODE[tag], order.index(sid), seed, di, 5])
            sets, _ = G._draw_sets(rng, lab[lh], g, pools, N_DRAWS_T)
            sets = {k: v for k, v in sets.items() if k in SETS_T + ('full',)}
            for name, cols in sets.items():
                nd = N_DRAWS_T if cols.ndim == 2 else N_DRAWS_FULL
                w = D.within_dichotomies(gather_t(Z3, D.balanced_index(cond, mmin, rng, nd), cols))
                for k, v in w.items():
                    acc.setdefault((name, f'acc_{k}'), []).append(np.nanmean(v, 0))
                if tmin >= P.MIN_PER:
                    th = D.ccgp(gather_t(Z3, D.balanced_index(tcell, tmin, rng, nd), cols), ('task',))['task']
                    acc.setdefault((name, 'task_heldout'), []).append(np.nanmean(th, 0))
            for (name, which), store in null.items():
                if name not in sets or n_shuffle == 0:
                    continue
                cols = sets[name]; nd = N_DRAWS_T if cols.ndim == 2 else N_DRAWS_FULL
                srng = np.random.default_rng([20261002, G.TAG_CODE[tag], order.index(sid), seed, di, 7, 0 if which == 'task' else 1])
                out = np.full((n_shuffle, W), np.nan, np.float32)
                for s in range(n_shuffle):
                    cs = perm[which][s][m]
                    ms = int(np.bincount(cs, minlength=4).min())
                    if ms < N_FOLDS_MIN:
                        continue
                    v = D.within_dichotomies(gather_t(Z3, D.balanced_index(cs, ms, srng, nd), cols), (which,))[which]
                    out[s] = np.nanmean(v, 0)
                store.append(out)
    rows = []
    for (name, metric), curves in acc.items():
        mu = np.mean(curves, 0)
        for wi in range(W):
            rows.append(dict(tag=tag, sid=sid, animal=e['animal'], set=name, metric=metric, w=wi, t=float(tt[wi]), seg=int(seg[wi]),
                             value=float(mu[wi]), n_rows=len(curves)))
    T = pd.DataFrame(rows)
    T['job_seconds'] = time.time() - t0
    np.savez(fn, t=tt, seg=seg, **{f'null_{a}_{b}': (np.nanmean(v, 0) if v else np.zeros((0, W), np.float32)) for (a, b), v in null.items()},
             seconds=time.time() - t0)
    T.to_parquet(f)
    return T


def load_null(tag, sid):
    z = np.load(P.scratch('timeres_out', tag, f'{sid}_null.npz'))
    return {k: z[k] for k in z.files}


def run(tags=('mouse', 'fef'), sids=None, n_jobs=P.N_JOBS, **kw):
    from joblib import Parallel, delayed
    jobs = [(t, s) for t in tags for s in (data.sessions(t) if sids is None else sids[t])]
    t0 = time.time()
    out = Parallel(n_jobs=min(n_jobs, len(jobs)), backend='loky')(delayed(session_job)(t, s, **kw) for t, s in jobs)
    out = [o for o in out if len(o)]
    return (pd.concat(out, ignore_index=True) if out else pd.DataFrame()), time.time() - t0
