"""Circuit dissection of the free networks (Yang et al. 2019, Fig. 5 style; 2026-10-19): where do TI / Int / TD units get their input,
context and output weights, and how are the classes wired to each other?

Per unit (group units; labels = the measured read-out's 20 % tails; preference and dominant task from the NOISE-FREE session, i.e. the
unit's true tuning):
    pref       sign of the choice d' in the unit's dominant task (+1 right)
    dom        dominant task = the task with the larger squared d' (1 = visual / saccade, 2 = auditory / pursuit)
    cue inputs aligned to pref: mouse  vis = W[vis_R] - W[vis_L], aud = W[aud_R] - W[aud_L]
                                monkey pos = W[target_position], vel = W[target_velocity]   (both signed +1 = rightward)
               and expressed as 'own' (the dominant task's cue) / 'other' (the other task's cue)
    context    W[context] x (+1 if dom = 1 else -1): positive = the context input switches the unit ON in its own task
               (the context channel is +1 in task 1, -1 in task 2)
    output     W_out[choice head] x pref (mouse: 'choice'; monkey: the shared 'eye_direction' head)
Recurrent block matrix: mean W_rec[target, source] for every (target class, source class, same / opposite preference).
    python -m ti_td_network_model.dissect
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC, LAB = os.path.join(HERE, 'results_v2'), os.path.join(HERE, 'results_measured')
CUES = {'mouse_like': {1: lambda W: W[:, 1] - W[:, 0], 2: lambda W: W[:, 3] - W[:, 2]},
        'monkey_like': {1: lambda W: W[:, 1], 2: lambda W: W[:, 2]}}
CTX_COL = {'mouse_like': 5, 'monkey_like': 3}
OUT_ROW = {'mouse_like': 0, 'monkey_like': 0}


def network(pair, cond, seed):
    from .ftv import dprime2
    ck = torch.load(os.path.join(SRC, pair, cond, f'seed{seed}', 'model.pt'), map_location='cpu', weights_only=False)
    sd = ck['state_dict']; Win, Wrec, Wout = sd['W_in'].numpy(), sd['W_rec'].numpy(), sd['W_out'].numpy()
    z = np.load(os.path.join(SRC, pair, cond, f'seed{seed}', 'session.npz'))               # noise-free, 200 trials / cell
    q1, d1 = dprime2(z['X'], z['y'], z['ctx'], 1); q2, d2 = dprime2(z['X'], z['y'], z['ctx'], 2)
    I = pd.read_parquet(os.path.join(LAB, pair, cond, f'seed{seed}', 'index.parquet'))
    a = I[I.half == 'all'].set_index('unit').sort_index()
    g = np.flatnonzero(a.group.to_numpy() & np.isfinite(a.snCCGP.to_numpy()) & np.isfinite(d1) & np.isfinite(d2))
    dom = np.where(q1 >= q2, 1, 2); pref = np.sign(np.where(dom == 1, d1, d2)); pref[pref == 0] = 1
    cue = {t: CUES[pair][t](Win) for t in (1, 2)}
    own = np.where(dom == 1, cue[1], cue[2]) * pref; other = np.where(dom == 1, cue[2], cue[1]) * pref
    ctx = Win[:, CTX_COL[pair]] * np.where(dom == 1, 1, -1)
    out = Wout[OUT_ROW[pair]] * pref
    units = pd.DataFrame(dict(pair=pair, condition=cond, seed=seed, unit=g, cls=a.cls.to_numpy()[g], dom=dom[g], pref=pref[g],
                              d1=d1[g], d2=d2[g], ftv_d=((q1 - q2) / np.where(q1 + q2 > 0, q1 + q2, np.nan))[g],
                              in_own=own[g], in_other=other[g], ctx=ctx[g], out=out[g], ctx_abs=np.abs(Win[g, CTX_COL[pair]])))
    rows = []
    cls = a.cls.to_numpy()
    for tc in ('TI', 'Int', 'TD'):
        for sc in ('TI', 'Int', 'TD'):
            T, S = g[cls[g] == tc], g[cls[g] == sc]
            if not len(T) or not len(S):
                continue
            W = Wrec[np.ix_(T, S)]; same = pref[T][:, None] == pref[S][None, :]
            if tc == sc:
                np.fill_diagonal(W, np.nan) if len(T) == len(S) else None
            rows.append(dict(pair=pair, condition=cond, seed=seed, target=tc, source=sc,
                             same=float(np.nanmean(np.where(same, W, np.nan))), opp=float(np.nanmean(np.where(~same, W, np.nan)))))
    return units, pd.DataFrame(rows)


def main(conds=('unconstrained',)):
    U, B = [], []
    for pair in ('mouse_like', 'monkey_like'):
        for cond in conds:
            for s in range(10):
                if os.path.exists(os.path.join(LAB, pair, cond, f'seed{s}', 'index.parquet')):
                    u, b = network(pair, cond, s); U.append(u); B.append(b)
    U, B = pd.concat(U, ignore_index=True), pd.concat(B, ignore_index=True)
    U.to_csv(os.path.join(LAB, 'tables', 'dissect_units.csv'), index=False); B.to_csv(os.path.join(LAB, 'tables', 'dissect_recurrent.csv'), index=False)
    pd.set_option('display.width', 200)
    per_net = U.groupby(['pair', 'seed', 'cls'])[['in_own', 'in_other', 'ctx', 'ctx_abs', 'out']].mean()
    print(per_net.groupby(['pair', 'cls']).mean().round(3).to_string())
    print(B.groupby(['pair', 'target', 'source'])[['same', 'opp']].mean().round(4).to_string())


if __name__ == '__main__':
    main()
