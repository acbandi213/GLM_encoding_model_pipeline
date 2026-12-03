"""Figure S5 e on networks: is the choice code of TI / TD units stable across a rule switch?

Stage 1 networks run zero-shot on the audio-visual conflict task (tasks_stage2.MouseConflict: both cues on every trial, the
context channel = rule, +1 follow visual / -1 follow audio). Only incongruent trials (the cues disagree), as in the data's conflict
trials, so the choice under one rule is the opposite of the choice the other cue would give. TI / TD labels are the unisensory
20 % tails (results_tails20 index, half = 'all'), as the data's Figure S5 c labels come from the unisensory blocks.

For size-matched TI-only and TD-only populations (n = min(n_TI, n_TD), N_DRAW draws) the paper's cd_decode with context = rule:
within = choice decoded within a rule (cross-validated), across = decoder fit under one rule applied to the other, both directions.
python -m ti_td_network_model.rule_switch
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch

from . import analysis as A
from .tasks_stage2 import MouseConflict, MonkeyConflict
from .train import load_checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))
SRC, LAB = os.path.join(HERE, 'results_v2'), os.path.join(HERE, 'results_tails20')
N_PER_CELL, N_DRAW = 150, 10


@torch.no_grad()
def conflict_session(model, task1, pair, seed):
    if pair == 'mouse_like':
        t = MouseConflict(input_noise=task1.input_noise, context_gain=task1.context_gain)
    else:
        t = MonkeyConflict(input_noise=task1.input_noise, context_gain=task1.context_gain)
    rng = np.random.default_rng([seed, 4242])
    d = t.balanced(N_PER_CELL, rng)
    R, Y = model(torch.as_tensor(d['inputs']), noise=True)
    R, Y = R.numpy(), Y.numpy()
    y = t.choice(Y, d['task']).astype(int)
    keep = d['congruent'] == 0
    return dict(X=R[keep][:, t.decision_window].mean(1), y=y[keep], rule=(d['task'][keep] + 1).astype(int),
                correct=(y == d['side'])[keep])


def network(pair, cond, seed, lab=LAB, obs_k=0.0):
    """obs_k = measurement noise (trialmatch.add_obs_noise) applied to the conflict session, as for the labels' read-out."""
    from .trialmatch import add_obs_noise
    model, task1, ck = load_checkpoint(os.path.join(SRC, pair, cond, f'seed{seed}', 'model.pt'))
    s = conflict_session(model, task1, pair, seed)
    s['X'] = add_obs_noise(s['X'], s['y'], s['rule'], obs_k, seed)
    I = pd.read_parquet(os.path.join(lab, pair, cond, f'seed{seed}', 'index.parquet'))
    cls = I[I.half == 'all'].set_index('unit').sort_index().cls.to_numpy()
    ti, td = np.flatnonzero(cls == 'TI'), np.flatnonzero(cls == 'TD')
    n = min(len(ti), len(td)); rng = np.random.default_rng([seed, 5])
    Z = A.zctx(s['X'], s['rule'])
    rows = []
    for name, pool in (('TI', ti), ('TD', td)):
        if n < A.MIN_UNITS:
            continue
        res = [A.cd_decode(Z[:, rng.choice(pool, n, replace=False)], s['y'], s['rule'], seed=42 + k) for k in range(N_DRAW)]
        r = A._mean_res(res) or {}
        rows.append(dict(pair=pair, condition=cond, seed=seed, pop=name, n_units=n, within=r.get('within_cd', np.nan),
                         across=r.get('across_cd', np.nan), acc_conflict=float(s['correct'].mean())))
    return rows


def main(conds=('unconstrained', 'mix75_lam1', 'graded_lam1'), lab=LAB, obs_k=None):
    rows = []
    for pair in ('mouse_like', 'monkey_like'):
        for cond in conds:
            for sd in range(10):
                if os.path.exists(os.path.join(lab, pair, cond, f'seed{sd}', 'index.parquet')):
                    rows += network(pair, cond, sd, lab, (obs_k or {}).get(pair, 0.0))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(lab, 'tables', 'rule_switch.csv'), index=False)
    print(T.groupby(['pair', 'condition', 'pop'])[['within', 'across', 'acc_conflict']].agg(['mean', 'sem']).round(3).to_string())


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'measured':
        from .trialmatch import OUT, OBS_K
        main(lab=OUT, obs_k=OBS_K)
    else:
        main()
