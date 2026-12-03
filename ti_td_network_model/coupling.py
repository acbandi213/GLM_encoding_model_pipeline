"""Figure 6 on networks: noise correlations AND recurrent weights between TI / TD units with the same or opposite choice
preference, plus a control set, with the paper's definitions (analysis/ti_td_noise_corr.five_table) carried over:

* labels  = the 20 % tails on the whole session (results_tails20/<pair>/<cond>/seed<k>/index.parquet, half = 'all');
* side    = sign of the unit's choice d' within the context (the data compute it per context the same way);
* noise r = Pearson r over trials of the decision-window rate with the (context x choice) mean removed, per context;
* control = as many Int group units as max(n_TI, n_TD) drawn at random (the data match control neurons on GLM FDE,
            which a network does not have);
* weight  = W_rec[target, partner], the input the target receives from the partner (a network-only measurement).

One row per target unit x context x measure. python -m ti_td_network_model.coupling
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC, LAB = os.path.join(HERE, 'results_v2'), os.path.join(HERE, 'results_tails20')
CATS = ('TI same', 'TI opp', 'TD same', 'TD opp', 'control')


def five(X, y, ctx, cls, W, seed=0):
    rng = np.random.default_rng(seed)
    ti, td, it = (np.flatnonzero(cls == c) for c in ('TI', 'TD', 'Int'))
    ctl = np.sort(rng.choice(it, min(len(it), max(len(ti), len(td))), replace=False))
    c_all = cls.astype(object).copy(); c_all[ctl] = 'CTL'
    rows = []
    for c in (1, 2):
        f = ctx == c
        Xc, yc = X[f], y[f]
        R = Xc.copy()
        for v in (0, 1):
            R[yc == v] -= Xc[yc == v].mean(0)
        sd = R.std(0); ok = sd > 0
        Z = np.full_like(R, np.nan); Z[:, ok] = (R[:, ok] - R[:, ok].mean(0)) / sd[ok]
        C = (np.nan_to_num(Z).T @ np.nan_to_num(Z)) / len(Z); C[~ok, :] = np.nan; C[:, ~ok] = np.nan
        np.fill_diagonal(C, np.nan)
        a, b = Xc[yc == 1], Xc[yc == 0]
        sg = np.sign((a.mean(0) - b.mean(0)) / np.sqrt(0.5 * (a.var(0) + b.var(0)) + 1e-12))
        for t in np.flatnonzero(np.isin(c_all, ['TI', 'TD'])):
            same = sg == sg[t]
            masks = {'TI same': (c_all == 'TI') & same, 'TI opp': (c_all == 'TI') & ~same,
                     'TD same': (c_all == 'TD') & same, 'TD opp': (c_all == 'TD') & ~same, 'control': c_all == 'CTL'}
            for meas, M in (('noise_corr', C), ('weight', W)):
                r = dict(ctx=c, unit=int(t), target_cls=c_all[t], measure=meas)
                for k, mk in masks.items():
                    mk = mk.copy(); mk[t] = False
                    v = M[t, mk]
                    r[k] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
                rows.append(r)
    return pd.DataFrame(rows)


def network(pair, cond, seed, lab=LAB):
    """lab = read-out root: results_tails20 (200 trials / cell, sessions in results_v2) or results_measured (trial-matched + measurement
    noise, session stored next to the labels)."""
    d = os.path.join(SRC, pair, cond, f'seed{seed}')
    o = os.path.join(lab, pair, cond, f'seed{seed}')
    z = np.load(os.path.join(o if os.path.exists(os.path.join(o, 'session.npz')) else d, 'session.npz'))
    I = pd.read_parquet(os.path.join(o, 'index.parquet'))
    a = I[I.half == 'all'].set_index('unit').sort_index()
    ck = torch.load(os.path.join(d, 'model.pt'), map_location='cpu', weights_only=False)
    W = ck['state_dict']['W_rec'].numpy() if 'state_dict' in ck else ck['model']['W_rec'].numpy()
    out = five(z['X'], z['y'], z['ctx'], a.cls.to_numpy(), W, seed=seed)
    return out.assign(pair=pair, condition=cond, seed=seed)


def main(conds=('unconstrained', 'mix75_lam1', 'graded_lam1', 'mix_lam1'), lab=LAB):
    rows = []
    for pair in ('mouse_like', 'monkey_like'):
        for cond in conds:
            for s in range(10):
                if os.path.exists(os.path.join(lab, pair, cond, f'seed{s}', 'index.parquet')):
                    rows.append(network(pair, cond, s, lab))
    T = pd.concat(rows, ignore_index=True)
    os.makedirs(os.path.join(lab, 'tables'), exist_ok=True)
    T.to_csv(os.path.join(lab, 'tables', 'coupling.csv'), index=False)
    print(T.groupby(['pair', 'condition', 'measure', 'target_cls'])[list(CATS)].mean().round(4).to_string())


if __name__ == '__main__':
    import sys
    main(lab=os.path.join(HERE, sys.argv[1]) if len(sys.argv) > 1 else LAB)
