"""Task-type decoding in the sensory period: TD vs size-matched TI vs random neurons of the whole population.

One unit = one of the paper's 10 interleaved trial splits x one direction: TI / TD classes from the label half, decoding on
the other half. Neuron sets, all of size n = min(n_TI, n_TD) of that label half (at least MIN_N), N_DRAWS draws:

    TD, TI          the class (drawn when it has more than n neurons)
    random_pop      n neurons drawn from ALL task-responsive neurons of the session (the candidate matrix: mouse FDE > 0.10,
                    FEF FDE > 0.05 and spike-sorting QC), choice / direction neurons included
    random_choice   n neurons drawn from the choice / direction group (reference, as in the earlier runs)

Decoder: the pipeline's coding-direction rule (decoders.cd_rule), task 1 vs task 2, on balanced task x turn (hemifield)
cells so that the task decoder cannot use a choice imbalance; features z-scored over the decode-half trials (pooled, not
per task); 5-fold cross-validation; N_REP balanced trial subsamples per neuron draw. Where a session has >= 2 blocks of
each task the same sets are also decoded with block-held-out cross-validation (engine._block).

Sensory windows (all from arrays that are already local):
    mouse  'sensory'       the stored stimulus epoch, trial frames 15:60 (1-4 s after trial start; stimulus onset is at
                           frame 10 on the median trial), pipeline response, restricted to trials whose ITI starts at frame
                           75 or later, so the window ends at least 1 s before ITI start (ITI start is ~0.3 s after the turn)
           'sensory_all'   the same window, every trial (the 2026-10-03 configuration)
    FEF    'sensory'       +50..+100 ms after target onset, pursuit trials restricted to those whose pursuit starts at
                           100 ms or later, so no trial has moved inside the window (saccades come > 0.7 s later)
           'target50_150'  +50..+150 ms after target onset, every trial (the 2026-10-03 configuration; pursuit has
                           started inside this window on most Monkey S trials)
           'pre_target'    -100..0 ms before target onset (the pipeline's baseline window), every trial: no stimulus and
                           no movement in either task. The interval from trial start to target onset differs between
                           tasks (Monkey S: saccade median 550 ms, pursuit 1,024 ms, ranges do not overlap)
           'pre_target_matched'  the same window, only trials whose trial-start-to-target interval lies in the range
                           shared by the two tasks (2nd percentile of pursuit to 98th of saccade); feasible in Monkey Y

Checkpoint: ~/scratch/task_ccgp/sensory/<tag>/<sid>.parquet
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from analysis.task_ccgp.lib import paths as P, trials as TR, decode as DC, engine as E
from analysis.nulls_labelfree import reuse
from analysis.reuse_separation.lib import data as RSD, decoders as D, labels as RSL

MIN_N = 3                 # the size rule of the 2026-10-03 size-matched run (taskdec.MIN_MATCHED)
SETS = ('TI', 'TD', 'random_pop', 'random_choice')
ITI_MIN_FRAME = 75        # mouse: the window (frames 15:60) ends >= 1 s before ITI start
PURSUIT_MIN_MS = 100.0    # FEF: pursuit onset not before the end of the +50..+100 ms window
DEFAULT_WINDOWS = ('sensory', 'sensory_all', 'target50_150')   # the first run; later windows go to their own store
_ONE = {}


def build_fef_windows(sid, overwrite=False):
    """+50..+100 ms and +50..+150 ms after target onset (candidate units, pipeline trials) from the local 25-ms bins."""
    f = P.scratch('cache', 'fef_sensory', f'{sid}.npz')
    if os.path.exists(f) and not overwrite:
        return f
    from analysis.reuse_separation.lib import fef_target as FT
    e = RSD.load('fef', sid, cache=False)
    B = []
    for probe in e['probes']:
        sess, hemi = str(probe).rsplit('_', 1)
        B.append(FT.load((sess if sess.startswith('Ya_') else f'kendra_scrappy_{sess}') + f'_{hemi}')[0][e['rows']])
    B = np.concatenate(B, 1)[:, e['cand']].astype(np.float32)                  # (trials, candidates, 40 bins of 25 ms from -400 ms)
    b = lambda ms: int((ms - FT.WIN_MS[0]) / FT.BIN_MS)
    X100, X150 = B[:, :, b(50):b(100)].sum(2), B[:, :, b(50):b(150)].sum(2)
    ref = np.load(os.path.join(P.STORE, 'epochs', 'fef', f'{sid}.npz'))['Xstim']
    assert np.array_equal(X150, ref), f'{sid}: +50..+150 ms bins != the stored stimulus epoch'
    np.savez(f, X100=X100, X150=X150, latency_ms=(e['move_onset_ms'] - e['target_on_ms']).astype(np.float32))
    return f


def _session(tag, sid):
    if _ONE.get('key') != (tag, sid):
        _ONE.clear()
        e = RSD.load(tag, sid, cache=False); every = np.ones(len(e['y']), bool)
        if tag == 'mouse':
            X = np.load(os.path.join(P.STORE, 'epochs', 'mouse', f'{sid}.npz'))['Xstim']
            clean = TR.mouse_meta(sid)['iti_start'].to_numpy(float) >= ITI_MIN_FRAME
            W = [('sensory', X, clean), ('sensory_all', X, every)]
        else:
            z = np.load(build_fef_windows(sid))
            clean = (e['ctx'] == 1) | (z['latency_ms'] >= PURSUIT_MIN_MS)
            t = e['target_on_ms']; c = e['ctx']
            common = (t >= np.nanpercentile(t[c == 2], 2)) & (t <= np.nanpercentile(t[c == 1], 98))
            W = [('sensory', z['X100'], clean), ('target50_150', z['X150'], every), ('pre_target', e['Xpre'], every),
                 ('pre_target_matched', e['Xpre'], common)]
        _ONE.update(key=(tag, sid), e=e, W=W)
    return _ONE


def unit(tag, sid, sid_index, seed, di, n_draws=P.N_DRAWS, n_rep=P.N_REP, windows=None):
    S = _session(tag, sid); e = S['e']; g = np.asarray(e['group'], int); n_cand = e['X'].shape[1]
    A, B = reuse.function_namespace()['make_halves'](e['y'], e['ctx'], seed=seed, mode='interleaved')
    lh, dh = P.COMP_DIRS[di]
    dec = A if dh == 'A' else B
    lab = RSL.session_labels(tag, sid, 'interleaved', seed, len(g))[lh]
    ti, td = lab['ti'], lab['td']; n = min(len(ti), len(td))
    if n < MIN_N:
        return []
    rng = np.random.default_rng([P.SEED, 7, P.TAG_CODE[tag], sid_index, seed, di])
    pick = lambda pool: np.stack([pool if len(pool) == n else rng.choice(pool, n, replace=False) for _ in range(n_draws)])
    sets = {'TI': g[pick(ti)], 'TD': g[pick(td)],
            'random_pop': np.stack([rng.choice(n_cand, n, replace=False) for _ in range(n_draws)]),
            'random_choice': g[np.stack([rng.choice(len(g), n, replace=False) for _ in range(n_draws)])]}
    cr = {k: np.repeat(v, n_rep, axis=0) for k, v in sets.items()}
    y, ctx, blk, t = e['y'], e['ctx'], e['block'], e['tsec']
    rows = []
    for win, X, ok in S['W']:
        if win not in (DEFAULT_WINDOWS if windows is None else windows):
            continue
        ki = np.flatnonzero(dec & ok); cond = D.conditions(y[ki], ctx[ki]); m = int(np.bincount(cond, minlength=4).min())
        if m < P.MIN_PER:
            continue
        Z = E._z(X[ki]); pairs = DC.heldout_pairs(cond, ctx[ki], blk[ki], t[ki], 4, P.MIN_BLOCK, P.MIN_PER)
        for name, c in cr.items():
            Xb = DC.gather(Z, DC.balanced(cond, 4, m, rng, len(c)), c)
            w = D.within_dichotomies(Xb, ('task', 'choice'))
            q = dict(acc_task=w['task'], acc_choice=w['choice'])
            if pairs:
                q['acc_task_blk'] = E._block(Z, cond, 4, pairs, c, rng, DC.mouse_split)['task_heldout']
            rows.append(dict(tag=tag, sid=sid, animal=e['animal'], seed=seed, dir=f'{lh}>{dh}', window=win, set=name, n=n, m=m,
                             n_trials=len(ki), n_pairs=len(pairs), n_cand=n_cand, n_group=len(g), **E._mean(q)))
    return rows


def session_job(tag, sid, n_draws=P.N_DRAWS, n_rep=P.N_REP, n_jobs=P.N_JOBS, overwrite=False, store='sensory', windows=None):
    f = P.scratch(store, tag, f'{sid}.parquet')
    if os.path.exists(f) and not overwrite:
        return pd.read_parquet(f), 0.0
    from joblib import Parallel, delayed
    t0 = time.time()
    if tag == 'fef':
        build_fef_windows(sid)
    ix = RSD.sessions(tag).index(sid)
    jobs = [(seed, di) for _, seed in P.SPLITS for di in (0, 1)]
    out = Parallel(n_jobs=n_jobs, backend='loky')(delayed(unit)(tag, sid, ix, s, d, n_draws, n_rep, windows) for s, d in jobs)
    S = pd.DataFrame([r for o in out for r in o])
    S.to_parquet(f)
    return S, time.time() - t0


def session_means(S):
    key = ['tag', 'sid', 'animal', 'window', 'set']
    M = S.groupby(key, as_index=False)[[c for c in ('acc_task', 'acc_choice', 'acc_task_blk', 'n', 'm', 'n_trials', 'n_pairs', 'n_cand', 'n_group') if c in S]].mean()
    return M.merge(S.groupby(key, as_index=False).size().rename(columns={'size': 'n_units'}), on=key)
