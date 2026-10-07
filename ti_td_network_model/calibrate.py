"""Input-noise calibration: train unconstrained networks over a noise grid, report accuracy per task.

python -m ti_td_network_model.calibrate            -> results/calibration/noise_pilot.csv
The config values of input_noise are then set by hand from this table (documented in SUMMARY.md).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .train import train_one

HERE = os.path.dirname(os.path.abspath(__file__))
GRID = {'mouse_like': [(3.0, 3.0), (3.5, 3.5), (4.0, 4.0), (4.5, 4.5), (5.0, 5.0), (6.0, 6.0)],   # cue now 1000 ms: grid re-run 2026-10-07
        'monkey_like': [(3.0, 1.0), (4.0, 1.5), (5.0, 2.0), (6.0, 2.5), (8.0, 3.0), (10.0, 4.0)]}


def job(pair, noise, seed, n_iters):
    ck = train_one(dict(task_pair=pair, composition='unconstrained', task_kw=dict(input_noise=list(noise)),
                        n_iters=n_iters, seed=seed, threads=1), None, save=False)
    f = ck['final']
    return dict(pair=pair, noise_t1=noise[0], noise_t2=noise[1], seed=seed, acc=f['acc'], acc_t1=f['acc_t1'], acc_t2=f['acc_t2'],
                task_loss=f['task_loss'], offhead=f['offhead'], iters_to_criterion=f['iters_to_criterion'], seconds=f['seconds'])


def main(n_iters=1500, seeds=(0, 1), n_jobs=20, out=None, pairs=('mouse_like', 'monkey_like'), tag='noise_pilot'):
    jobs = [(p, nz, s) for p, g in GRID.items() if p in pairs for nz in g for s in seeds]
    rows = Parallel(n_jobs=n_jobs)(delayed(job)(p, nz, s, n_iters) for p, nz, s in jobs)
    T = pd.DataFrame(rows)
    out = out or os.path.join(HERE, 'results', 'calibration'); os.makedirs(out, exist_ok=True)
    T.to_csv(os.path.join(out, f'{tag}.csv'), index=False)
    print(T.groupby(['pair', 'noise_t1', 'noise_t2'])[['acc', 'acc_t1', 'acc_t2', 'offhead', 'seconds']].mean().round(3))
    return T




# ═══ lambda pilot ═══════════════════════════════════════════════════════════════════════════════════════════════════
LAMBDA_GRID = [0.1, 0.3, 1.0, 3.0, 10.0]


def lambda_pilot(n_iters=2000, seeds=(0, 1, 2), device='mps', out=None, compositions=('mix', 'td_only'), pairs=('mouse_like', 'monkey_like')):
    """Train mix and TD-only networks over a lambda grid (both pairs), index them with the data pipeline and run the
    manipulation check. Writes results/calibration/lambda_pilot.csv (one row per network) and the learning histories."""
    import yaml
    from .train import train_condition
    from . import analysis as A
    out = out or os.path.join(HERE, 'results', 'calibration'); os.makedirs(out, exist_ok=True)
    f_csv = os.path.join(out, 'lambda_pilot.csv'); f_hist = os.path.join(out, 'lambda_pilot_history.csv')
    rows = pd.read_csv(f_csv).to_dict('records') if os.path.exists(f_csv) else []
    hist = [pd.read_csv(f_hist)] if os.path.exists(f_hist) else []
    for pair in pairs:
        base = yaml.safe_load(open(os.path.join(HERE, 'configs', f'base_{pair}.yaml')))
        for comp in compositions:
            f_ti = {'mix': 0.5, 'td_only': 0.0, 'ti_only': 1.0}[comp]
            for lam in LAMBDA_GRID:
                name = f'{comp}_lam{lam:g}'
                dirs = [os.path.join(out, 'lambda_pilot', pair, name, f'seed{s}') for s in seeds]
                cfg = dict(base, composition=comp, f_ti=f_ti, lam=lam, n_iters=n_iters, device=device, threads=4, condition=f'{pair}/{name}')
                cks = train_condition(cfg, list(seeds), dirs, verbose=True)
                Is = [A.index_network(d) for d in dirs]
                cuts = A.pooled_cuts(Is)
                for d, ck, I in zip(dirs, cks, Is):
                    I = A.apply_cuts(I, cuts); mc = A.manipulation_check(I, comp)
                    a = I[(I.half == 'all') & I.group]
                    mc.update(pair=pair, composition=comp, lam=lam, seed=ck['cfg']['seed'], **{k: v for k, v in ck['final'].items() if k != 'seconds'},
                              frac_group=float(I[I.half == 'all'].group.mean()),
                              frac_td_pool_below_045=float((a[a.pool == 0].snCCGP < 0.45).mean()) if (a.pool == 0).any() else np.nan,
                              seconds=ck['final']['seconds'])
                    rows.append(mc)
                    hist.append(pd.DataFrame(ck['history']).assign(pair=pair, composition=comp, lam=lam, seed=ck['cfg']['seed']))
                pd.DataFrame(rows).to_csv(f_csv, index=False)
                pd.concat(hist).to_csv(f_hist, index=False)
                print(pd.DataFrame(rows).tail(len(seeds))[['pair', 'composition', 'lam', 'seed', 'acc', 'constraint', 'median_TI_pool', 'median_TD_pool', 'passed']].to_string(), flush=True)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('what', choices=['noise', 'lambda']); ap.add_argument('--iters', type=int, default=None)
    ap.add_argument('--pairs', nargs='*', default=['mouse_like', 'monkey_like']); ap.add_argument('--device', default='mps')
    ap.add_argument('--n-jobs', type=int, default=12); ap.add_argument('--tag', default='noise_pilot')
    a = ap.parse_args()
    if a.what == 'lambda':
        lambda_pilot(n_iters=a.iters or 2000, device=a.device, pairs=tuple(a.pairs))
    else:
        main(n_iters=a.iters or 1500, pairs=tuple(a.pairs), n_jobs=a.n_jobs, tag=a.tag)
