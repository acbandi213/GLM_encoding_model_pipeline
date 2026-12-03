"""Re-label the Stage 1 v2 / v3 networks with the paper's TI / TD definition (top / bottom 20 % of the cross-task
generalization index, pooled over the networks of one condition) and re-run decoding, behaviour and the checks.

Nothing is retrained and nothing in results_v2/ is written: per-network outputs go to results_tails20/<pair>/<cond>/seed<k>/
(index.parquet with the new labels, decode / behavior / check.parquet), tables to results_tails20/tables/.

    python -m ti_td_network_model.tails20 decode --n-jobs 12
    python -m ti_td_network_model.tails20 aggregate
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'results_v2')
OUT = os.path.join(HERE, 'results_tails20')
PROP = 0.20
# (results pair folder, pair label written to the tables)
PAIRS = (('mouse_like', 'mouse_like'), ('monkey_like', 'monkey_like'), ('_monkey_like_v2.1_twohead', 'monkey_like_twohead'))


def conditions():
    for folder, pair in PAIRS:
        root = os.path.join(SRC, folder)
        for cond in sorted(os.listdir(root)):
            seeds = sorted(d for d in os.listdir(os.path.join(root, cond)) if d.startswith('seed'))
            dirs = [os.path.join(root, cond, s) for s in seeds if os.path.exists(os.path.join(root, cond, s, 'index.parquet'))]
            if dirs:
                yield folder, pair, cond, dirs


def _one(src_dir, out_dir, cuts):
    from . import analysis as A
    from .train import load_checkpoint
    os.makedirs(out_dir, exist_ok=True)
    model, task, ck = load_checkpoint(os.path.join(src_dir, 'model.pt'))
    cfg = ck['cfg']
    I = A.apply_cuts(pd.read_parquet(os.path.join(src_dir, 'index.parquet')), cuts)
    I.to_parquet(os.path.join(out_dir, 'index.parquet'))
    sess = A.load_session(src_dir)
    Dd = A.decode_job(sess, I, cfg['seed']); Dd['seed'] = cfg['seed']
    Dd.to_parquet(os.path.join(out_dir, 'decode.parquet'))
    try:
        Bh = A.behavior_job(model, task, I, cfg)
    except IndexError:            # v2.1 two-head monkey checkpoints: today's task code has the shared eye head; decoding only
        Bh = pd.DataFrame(dict(test=[], level=[], acc=[]))
    Bh['seed'] = cfg['seed']
    Bh.to_parquet(os.path.join(out_dir, 'behavior.parquet'))
    mc = A.manipulation_check(I, cfg['composition'])
    mc.update(seed=cfg['seed'], acc=float(sess['correct'].mean()), prop=PROP)
    mc.update(A.step_transfer(sess, np.flatnonzero(I[I.half == 'all'].set_index('unit').group.to_numpy())))
    pd.DataFrame([mc]).to_parquet(os.path.join(out_dir, 'check.parquet'))
    return out_dir


def stage_decode(n_jobs, redo=False):
    from . import analysis as A
    todo = []
    for folder, pair, cond, dirs in conditions():
        cuts = A.pooled_cuts([pd.read_parquet(os.path.join(d, 'index.parquet')) for d in dirs], prop_ti=PROP, prop_td=PROP)
        od = os.path.join(OUT, pair, cond); os.makedirs(od, exist_ok=True)
        cuts.to_parquet(os.path.join(od, 'cuts.parquet'))
        for d in dirs:
            o = os.path.join(od, os.path.basename(d))
            if redo or not os.path.exists(os.path.join(o, 'check.parquet')):
                todo.append((d, o, cuts))
    print(f'decode: {len(todo)} networks', flush=True)
    Parallel(n_jobs=n_jobs, verbose=5)(delayed(_one)(d, o, c) for d, o, c in todo)


def stage_aggregate():
    import torch
    os.makedirs(os.path.join(OUT, 'tables'), exist_ok=True)
    rows = {k: [] for k in ('decode', 'behavior', 'check', 'index')}
    for folder, pair, cond, dirs in conditions():
        for d in dirs:
            o = os.path.join(OUT, pair, cond, os.path.basename(d))
            if not os.path.exists(os.path.join(o, 'check.parquet')):
                continue
            ck = torch.load(os.path.join(d, 'model.pt'), map_location='cpu', weights_only=False)
            c = ck['cfg']
            meta = dict(pair=pair, condition=cond, composition=c['composition'], seed=c['seed'],
                        f_ti=c['f_ti'] if c.get('f_ti') is not None else np.nan)
            for k in rows:
                T = pd.read_parquet(os.path.join(o, f'{k}.parquet'))
                if k == 'index':
                    T = T[T.half == 'all']
                rows[k].append(T.assign(**meta))
    for k, v in rows.items():
        if v:
            T = pd.concat(v, ignore_index=True)
            T.to_csv(os.path.join(OUT, 'tables', f'{k}.csv'), index=False)
            print(f'aggregate: {k} {T.shape}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['decode', 'aggregate'])
    p.add_argument('--n-jobs', type=int, default=12)
    p.add_argument('--redo', action='store_true')
    a = p.parse_args()
    stage_decode(a.n_jobs, a.redo) if a.stage == 'decode' else stage_aggregate()
