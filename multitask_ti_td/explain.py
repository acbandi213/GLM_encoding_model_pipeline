"""Data for the Phase 0 explainer notebook (no plotting here).

    explosion_trace(act, l1_rate, ...)  max firing rate at every one of the first training steps, and the change in W_rec over
                                        the first few steps (shows why Yang's no-penalty setting blows up in our trainer)
    unit_responses(net, bat, task, ...) noise-free single-trial rates on the analysis trials of one task, with the trial table
"""
from __future__ import annotations

import numpy as np
import torch

from .train import full_config, build, cat_params, reshape_k, loss_k, run_trials
from .tasks import render


def explosion_trace(act='relu', l1_rate=0.0, init='diag', n_steps=40, seed=0, w_steps=5, threads=4):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    cfg = full_config(dict(act=act, l1_rate=l1_rate, init=init))
    bat, net = build(cfg, [seed])
    opt = torch.optim.Adam(net.parameters(), lr=cfg['lr'])
    rng = np.random.default_rng([seed, 2019])
    W0 = net.W_rec[0].detach().clone()
    maxr, meanr, loss, dW = [], [], [], None
    for it in range(1, n_steps + 1):
        P = cat_params([bat.sample(rng, cfg['batch'])])
        d = reshape_k(render(P, bat.n_rules, 'cpu', sigma_in=cfg['sigma_in'], alpha=net.alpha), 1)
        R, Z = net(d['inputs'])
        lk = loss_k(net, Z, R, d, cfg)
        opt.zero_grad(); lk.sum().backward()
        for p in net.parameters():
            p.grad.clamp_(-cfg['clip_value'], cfg['clip_value'])
        opt.step()
        maxr.append(float(R.max())); meanr.append(float(R.mean())); loss.append(float(lk))
        if it == w_steps:
            dW = (net.W_rec[0].detach() - W0).numpy()
    return dict(max_rate=np.array(maxr), mean_rate=np.array(meanr), loss=np.array(loss), dW=dW, w_steps=w_steps)


def unit_responses(net, bat, task, n=240, seed=3):
    """Analysis-setting trials of one task (fixed timing, grid directions), noise off. Returns rates (n, T, N) of network 0 and
    the trial parameters."""
    rng = np.random.default_rng([seed, 1])
    P = bat.sample(rng, n, task=task, test=True)
    _, R = run_trials(net, bat, P, 'cpu', noise=False, keep_rates=True, sigma_in=0.0, chunk=n)
    return R[0], P
