"""Decode the lambda-pilot networks (results/calibration/lambda_pilot/<pair>/<condition>/seed<k>) with the data pipeline
and draw the two per-network overview plots on them (tag _pilot). Preliminary: 3 seeds, 2000 iterations."""
from __future__ import annotations

import glob
import os

import pandas as pd
from joblib import Parallel, delayed

from . import analysis as A
from .figures import fig_performance_by_task, fig_within_across_xor, RES

PIL = os.path.join(RES, 'calibration', 'lambda_pilot')


def _decode(d, cuts):
    if not os.path.exists(os.path.join(d, 'decode.parquet')):
        A.decode_network(d, cuts)
    return d


def main(n_jobs=8):
    todo = []
    for cdir in sorted(glob.glob(os.path.join(PIL, '*', '*'))):
        dirs = [d for d in sorted(glob.glob(os.path.join(cdir, 'seed*'))) if os.path.exists(os.path.join(d, 'index.parquet'))]
        if not dirs:
            continue
        cuts = A.pooled_cuts([pd.read_parquet(os.path.join(d, 'index.parquet')) for d in dirs])
        todo += [(d, cuts) for d in dirs]
    Parallel(n_jobs=n_jobs, verbose=5)(delayed(_decode)(d, c) for d, c in todo)
    P, S = [], []
    for d, _ in todo:
        pair, cond = d.split(os.sep)[-3], d.split(os.sep)[-2]
        comp = 'ti_only' if cond.startswith('ti_only') else 'td_only' if cond.startswith('td_only') else 'mix'
        lam = float(cond.split('lam')[1])
        meta = dict(pair=pair, condition=cond, composition=comp, lam=lam)
        c = pd.read_parquet(os.path.join(d, 'check.parquet')).assign(**meta); P.append(c)
        dd = pd.read_parquet(os.path.join(d, 'decode.parquet')); dd = dd[dd.set == 'full']
        S.append(dd.groupby('seed', as_index=False)[['within_cd', 'across_cd', 'acc_xor', 'acc_task', 'acc_choice']].mean().assign(**meta))
    P, S = pd.concat(P, ignore_index=True), pd.concat(S, ignore_index=True)
    P.to_csv(os.path.join(RES, 'calibration', 'lambda_pilot_check.csv'), index=False)
    S.to_csv(os.path.join(RES, 'calibration', 'lambda_pilot_decode_full.csv'), index=False)
    note = ' — PILOT networks (3 seeds, 2000 iterations)'
    fig_performance_by_task(P, '_pilot', note); fig_within_across_xor(S, '_pilot', note)
    pd.set_option('display.width', 250)
    print(P.groupby(['pair', 'condition'])[['acc_t1', 'acc_t2', 'median_TI_pool', 'median_TD_pool']].mean().round(3).to_string())
    print(S.groupby(['pair', 'condition'])[['within_cd', 'across_cd', 'acc_xor', 'acc_task']].mean().round(3).to_string())


if __name__ == '__main__':
    main()
