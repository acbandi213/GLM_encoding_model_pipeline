"""Read the Stage 1 networks with the data's trial counts (2026-10-19).

The networks were read with 200 trials per task x choice cell; a mouse session has a median of ~50 (34 in its smallest cell) and a
FEF session 150 (saccade) / 375 (pursuit). With fewer trials the per-unit index is noisier, so weakly tuned units reach the tails by
chance, as in the data (mouse TD tail: within-task single-unit accuracy 0.55 in the data vs 0.64 in the 200-trial networks).

Per network: a fresh session with N_PER_CELL trials per cell (same generator as tails20 / analysis.generate_session), the per-unit
index, 20 % tails pooled over the 10 networks of a type, then decoding, behaviour (silencing) and checks exactly as tails20.
Output: results_trialmatch/<pair>/<cond>/seed<k>/ and results_trialmatch/tables/. Nothing is retrained.

    python -m ti_td_network_model.trialmatch run --n-jobs 18
    python -m ti_td_network_model.trialmatch aggregate
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'results_v2')
OUT = os.path.join(HERE, 'results_measured')          # trial-matched + measurement noise; results_trialmatch/ = trial-matched only (OBS_K = 0)
N_PER_CELL = {'mouse_like': 50, 'monkey_like': 150, 'monkey_like_twohead': 150}
PAIRS = ('mouse_like', 'monkey_like', 'monkey_like_twohead')
FOLDER = {'monkey_like_twohead': '_monkey_like_v2.1_twohead'}            # v2.1 separate saccade / pursuit outputs (Figure panel e)
PROP = 0.20
# measurement noise (2026-10-19): independent Gaussian noise added to every unit's decision-window rate on every trial, SD = OBS_K x the
# unit's within-condition SD. OBS_K per pair is calibrated (calibrate_obs) ONLY so the median single-unit within-task accuracy of active
# units matches the data's (mouse 0.589, FEF 0.562; data_tails20/labels_all.csv); no decoding result enters the calibration.
DATA_WITHIN = {'mouse_like': 0.589, 'monkey_like': 0.562}
OBS_K = {'mouse_like': 1.94, 'monkey_like': 3.25, 'monkey_like_twohead': 3.25}          # calibrate_obs, 2026-10-19 (0 = trial-matched only, results_trialmatch/)


def add_obs_noise(X, y, ctx, k, seed):
    if not k:
        return X
    R = X.copy()
    for c in np.unique(ctx):
        for v in (0, 1):
            m = (ctx == c) & (y == v)
            if m.any():
                R[m] -= X[m].mean(0)
    sd = R.std(0)
    return X + k * sd[None, :] * np.random.default_rng([seed, 99]).standard_normal(X.shape)


def median_within(pair, k, seeds=range(10)):
    from . import analysis as A
    from .train import load_checkpoint
    from analysis import sn_ccgp as sn
    out = []
    for s in seeds:
        model, task, ck = load_checkpoint(os.path.join(SRC, pair, 'unconstrained', f'seed{s}', 'model.pt')); cfg = ck['cfg']
        sess = A.generate_session(model, task, n_per_cell=N_PER_CELL[pair], seed=cfg['seed'] + 1000)
        X = add_obs_noise(sess['X'], sess['y'], sess['ctx'], k, cfg['seed'])
        r = sn._summarise(sn._decode_matrix(X, sess['y'], sess['ctx'], method='fast'))
        out.append(np.asarray(r['sn_within'])[sess['mean_rate'] > 1e-4])
    return float(np.nanmedian(np.concatenate(out)))


def calibrate_obs(pair, lo=0.0, hi=4.0, tol=0.003):
    for _ in range(12):
        mid = 0.5 * (lo + hi); m = median_within(pair, mid)
        print(f'  {pair} k={mid:.3f} median within {m:.3f} (target {DATA_WITHIN[pair]})', flush=True)
        if abs(m - DATA_WITHIN[pair]) < tol:
            return mid
        lo, hi = (mid, hi) if m > DATA_WITHIN[pair] else (lo, mid)
    return mid


def conditions():
    for pair in PAIRS:
        root = os.path.join(SRC, FOLDER.get(pair, pair))
        for cond in sorted(os.listdir(root)):
            dirs = [os.path.join(root, cond, f'seed{s}') for s in range(10)]
            dirs = [d for d in dirs if os.path.exists(os.path.join(d, 'model.pt'))]
            if len(dirs) == 10:
                yield pair, cond, dirs


def _index(pair, src, out):
    from . import analysis as A
    from .train import load_checkpoint
    os.makedirs(out, exist_ok=True)
    model, task, ck = load_checkpoint(os.path.join(src, 'model.pt')); cfg = ck['cfg']
    try:
        sess = A.generate_session(model, task, n_per_cell=N_PER_CELL[pair], seed=cfg['seed'] + 1000, context_on=cfg['context_on'], masked_loss=cfg['masked_loss'])
    except IndexError:          # v2.1 two-head checkpoints cannot run on today's (shared-head) task code: subsample their stored session
        z = A.load_session(src); rng = np.random.default_rng([cfg['seed'], 1000]); cond = 2 * (z['ctx'] - 1) + z['side']
        keep = np.sort(np.concatenate([rng.choice(np.flatnonzero(cond == c), N_PER_CELL[pair], replace=False) for c in range(4)]))
        sess = {k: (v[keep] if getattr(v, 'ndim', 0) and len(v) == len(cond) else v) for k, v in z.items()}
    sess['X'] = add_obs_noise(sess['X'], sess['y'], sess['ctx'], OBS_K[pair], cfg['seed'])
    np.savez(os.path.join(out, 'session.npz'), **{k: v for k, v in sess.items() if k != 'traces'})
    I = A.unit_index(sess, ck['pool'], pref=ck.get('pref'), gmul=ck.get('gmul')); I['seed'] = cfg['seed']
    I.to_parquet(os.path.join(out, 'index_raw.parquet'))


def _decode(src, out, cuts):
    from . import analysis as A
    from .train import load_checkpoint
    model, task, ck = load_checkpoint(os.path.join(src, 'model.pt')); cfg = ck['cfg']
    I = A.apply_cuts(pd.read_parquet(os.path.join(out, 'index_raw.parquet')), cuts); I.to_parquet(os.path.join(out, 'index.parquet'))
    sess = A.load_session(out)
    Dd = A.decode_job(sess, I, cfg['seed']); Dd['seed'] = cfg['seed']; Dd.to_parquet(os.path.join(out, 'decode.parquet'))
    try:
        Bh = A.behavior_job(model, task, I, cfg)
    except IndexError:                     # two-head checkpoints: today's task code has the shared head; decoding only
        Bh = pd.DataFrame(dict(test=[], level=[], acc=[]))
    Bh['seed'] = cfg['seed']; Bh.to_parquet(os.path.join(out, 'behavior.parquet'))
    mc = A.manipulation_check(I, cfg['composition'])
    mc.update(seed=cfg['seed'], acc=float(sess['correct'].mean()), n_per_cell=int(len(sess['y']) // 4))
    mc.update(A.step_transfer(sess, np.flatnonzero(I[I.half == 'all'].set_index('unit').group.to_numpy())))
    pd.DataFrame([mc]).to_parquet(os.path.join(out, 'check.parquet'))


def run(n_jobs):
    from . import analysis as A
    jobs = [(pair, d, os.path.join(OUT, pair, cond, os.path.basename(d))) for pair, cond, dirs in conditions() for d in dirs]
    Parallel(n_jobs=n_jobs, verbose=2)(delayed(_index)(p, s, o) for p, s, o in jobs if not os.path.exists(os.path.join(o, 'index_raw.parquet')))
    todo = []
    for pair, cond, dirs in conditions():
        outs = [os.path.join(OUT, pair, cond, os.path.basename(d)) for d in dirs]
        cuts = A.pooled_cuts([pd.read_parquet(os.path.join(o, 'index_raw.parquet')) for o in outs], prop_ti=PROP, prop_td=PROP)
        cuts.to_parquet(os.path.join(OUT, pair, cond, 'cuts.parquet'))
        todo += [(s, o, cuts) for s, o in zip(dirs, outs) if not os.path.exists(os.path.join(o, 'check.parquet'))]
    Parallel(n_jobs=n_jobs, verbose=2)(delayed(_decode)(s, o, c) for s, o, c in todo)


def aggregate():
    os.makedirs(os.path.join(OUT, 'tables'), exist_ok=True)
    rows = {k: [] for k in ('decode', 'behavior', 'check', 'index')}
    for pair, cond, dirs in conditions():
        for d in dirs:
            o = os.path.join(OUT, pair, cond, os.path.basename(d))
            if not os.path.exists(os.path.join(o, 'check.parquet')):
                continue
            meta = dict(pair=pair, condition=cond, seed=int(os.path.basename(d)[4:]))
            for k in rows:
                T = pd.read_parquet(os.path.join(o, f'{k}.parquet'))
                rows[k].append((T[T.half == 'all'] if k == 'index' else T).assign(**meta))
    for k, v in rows.items():
        if v:
            pd.concat(v, ignore_index=True).to_csv(os.path.join(OUT, 'tables', f'{k}.csv'), index=False); print('aggregate', k)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['run', 'aggregate']); p.add_argument('--n-jobs', type=int, default=18)
    a = p.parse_args()
    run(a.n_jobs) if a.stage == 'run' else aggregate()
