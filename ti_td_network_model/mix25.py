"""Add the mix 25/75 type (f_TI = 0.25: 50 TI / 150 TD units) everywhere the supplementary trade-off panel needs it (2026-10-19).

1. Stage 1: grid_v2.yaml `mix25` (same base configs, lambda 1, 10 seeds per pair) -> results_v2/<pair>/mix25_lam1/
2. per-unit index (run_all index) and the 20 % read-out (tails20 decode / aggregate)
3. Stage 2 frozen protocol: pro / anti and task-bound anti, both pairs -> results_stage2/<task>/frozen/mix25_lam1/
4. tables for the new networks only (the existing Stage 2 tables are not rebuilt): results_stage2/tables/final_mix25.csv,
   shattering_per_network_mix25.csv

    python -m ti_td_network_model.mix25
"""
from __future__ import annotations

import os
import subprocess
import sys

import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
COND = 'mix25_lam1'
TASKS = ('mouse_proanti', 'monkey_proanti', 'mouse_taskanti', 'monkey_taskanti')
ENV = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')


def sh(*args):
    print('$', ' '.join(args), flush=True)
    subprocess.run([sys.executable, '-m', *args], check=True, cwd=os.path.dirname(HERE), env=ENV)


def main():
    rv2 = ['--grid', 'grid_v2.yaml', '--results', 'results_v2', '--only', COND]
    sh('ti_td_network_model.run_all', 'train', *rv2, '--device', 'mps')
    sh('ti_td_network_model.run_all', 'index', *rv2, '--n-jobs', '18')
    sh('ti_td_network_model.tails20', 'decode', '--n-jobs', '18')
    sh('ti_td_network_model.tails20', 'aggregate')
    for t in TASKS:
        sh('ti_td_network_model.stage2', '--task', t, '--protocol', 'frozen', '--conditions', COND)
    from .stage2_analysis import STAGE1_OF
    from .shattering import network_sd
    Fn, SD = [], []
    for t in TASKS:
        for s in range(10):
            d = os.path.join(HERE, 'results_stage2', t, 'frozen', COND, f'seed{s}')
            ck = torch.load(os.path.join(d, 'model.pt'), map_location='cpu', weights_only=False)
            meta = dict(task=t, pair=STAGE1_OF[t], protocol='frozen', condition=COND, composition=ck['cfg']['composition'], seed=s)
            Fn.append(pd.DataFrame([ck['final']]).assign(**meta))
            if t.endswith('proanti'):
                T = network_sd(d)
                SD.append(dict(pair=STAGE1_OF[t], protocol='frozen', condition=COND, seed=s, sd8=T.acc.mean(),
                               frac_above_075=(T.acc > 0.75).mean(), sd8_no_task=T[T.corr_task == 0].acc.mean(), n_group=T.n_group.iloc[0]))
    tab = os.path.join(HERE, 'results_stage2', 'tables')
    pd.concat(Fn, ignore_index=True).to_csv(os.path.join(tab, 'final_mix25.csv'), index=False)
    pd.DataFrame(SD).to_csv(os.path.join(tab, 'shattering_per_network_mix25.csv'), index=False)
    print('done')


if __name__ == '__main__':
    main()
