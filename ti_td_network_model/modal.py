"""Mouse-like networks with modality-biased input (2026-10-19): does the data's mouse TD profile (tuning LOST in the other task,
not reversed) appear when units receive mostly one modality's cue?

Config = configs/base_mouse_like.yaml + the v2 overrides (grid_v2.yaml `overrides_all`) + modal_bias in {0.5, 0.8, 1.0} on the
cue channels [[vis_L, vis_R], [aud_L, aud_R]]; every unit keeps the context, go and recurrent inputs. Free (unconstrained) networks
only, 10 seeds, then the Stage 1 read-out at the paper's 20 % tails (tails20) into results_modal/.

    python -m ti_td_network_model.modal train --device mps
    python -m ti_td_network_model.modal decode --n-jobs 18
    python -m ti_td_network_model.modal aggregate
"""
from __future__ import annotations

import argparse
import copy
import os

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results_modal')
BIASES = (0.5, 0.8, 1.0)
SEEDS = list(range(10))
PAIR = 'mouse_like'


def cond_name(b):
    return f'unconstrained_modal{int(round(100 * b))}'


def config(b):
    base = yaml.safe_load(open(os.path.join(HERE, 'configs', f'base_{PAIR}.yaml')))
    base.update(yaml.safe_load(open(os.path.join(HERE, 'configs', 'grid_v2.yaml')))['overrides_all'])
    c = copy.deepcopy(base)
    c.update(composition='unconstrained', f_ti=None, lam=0.0, condition=cond_name(b), modal_bias=float(b), modal_channels=[[0, 1], [2, 3]])
    return c


def net_dir(b, s):
    return os.path.join(OUT, PAIR, cond_name(b), f'seed{s}')


def stage_train(device):
    from .train import train_condition
    for b in BIASES:
        dirs = [net_dir(b, s) for s in SEEDS]
        todo = [(s, d) for s, d in zip(SEEDS, dirs) if not os.path.exists(os.path.join(d, 'model.pt'))]
        if not todo:
            continue
        for _, d in todo:
            os.makedirs(d, exist_ok=True)
        cfg = dict(config(b), device=device, threads=1)
        cks = train_condition(cfg, [s for s, _ in todo], [d for _, d in todo], verbose=False)
        print(f'{cond_name(b)}: acc {np.mean([k["final"]["acc"] for k in cks]):.3f}', flush=True)


def _index(d):
    from . import analysis as A
    A.index_network(d)


def _decode(d, cuts):
    from . import tails20 as T
    T._one(d, d, cuts)                       # labels / decode / behaviour / check written next to the network


def stage_decode(n_jobs):
    from . import analysis as A
    dirs = [net_dir(b, s) for b in BIASES for s in SEEDS if os.path.exists(os.path.join(net_dir(b, s), 'model.pt'))]
    Parallel(n_jobs=n_jobs, verbose=2)(delayed(_index)(d) for d in dirs if not os.path.exists(os.path.join(d, 'index.parquet')))
    todo = []
    for b in BIASES:
        ds = [net_dir(b, s) for s in SEEDS if os.path.exists(os.path.join(net_dir(b, s), 'index.parquet'))]
        cuts = A.pooled_cuts([pd.read_parquet(os.path.join(d, 'index.parquet')) for d in ds], prop_ti=0.2, prop_td=0.2)
        cuts.to_parquet(os.path.join(OUT, PAIR, cond_name(b), 'cuts.parquet'))
        todo += [(d, cuts) for d in ds if not os.path.exists(os.path.join(d, 'check.parquet'))]
    Parallel(n_jobs=n_jobs, verbose=2)(delayed(_decode)(d, c) for d, c in todo)


def stage_aggregate():
    os.makedirs(os.path.join(OUT, 'tables'), exist_ok=True)
    rows = {k: [] for k in ('decode', 'behavior', 'check', 'index')}
    for b in BIASES:
        for s in SEEDS:
            d = net_dir(b, s)
            if not os.path.exists(os.path.join(d, 'check.parquet')):
                continue
            meta = dict(pair=PAIR, condition=cond_name(b), composition='unconstrained', seed=s, modal_bias=b)
            for k in rows:
                T = pd.read_parquet(os.path.join(d, f'{k}.parquet'))
                rows[k].append((T[T.half == 'all'] if k == 'index' else T).assign(**meta))
    for k, v in rows.items():
        if v:
            pd.concat(v, ignore_index=True).to_csv(os.path.join(OUT, 'tables', f'{k}.csv'), index=False)
            print('aggregate', k)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['train', 'decode', 'aggregate'])
    p.add_argument('--device', default='mps')
    p.add_argument('--n-jobs', type=int, default=18)
    a = p.parse_args()
    {'train': lambda: stage_train(a.device), 'decode': lambda: stage_decode(a.n_jobs), 'aggregate': stage_aggregate}[a.stage]()
