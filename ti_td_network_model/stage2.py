"""Stage 2: continue Stage 1 networks on a new task under three protocols.

    frozen       W_rec and b frozen; W_in (incl. the new rule column) and the readout trainable; no constraint
    constrained  everything trainable; the network's Stage 1 constraint stays on (pool / pref / gmul, labels = correct response side,
                 task = modality / movement); the unconstrained type has none
    released     everything trainable; no constraint for anyone

Stage 1 checkpoints are loaded into a batched model whose input layer is widened by the new channels (new columns start at 0, so at
iteration 0 every network behaves exactly as at the end of Stage 1). Training: Adam 1e-3, batch 128 over the task's training cells
(held-out cells never sampled), 2000 iterations; every 50 iterations the fixed validation set (all 8 cells, 64 trials each) gives
accuracy per cell, on trained cells, on held-out cells, pro / anti, and the constraint value. Criterion = 0.85 on trained cells, 3 in a row.

Output: <results>/<task>/<protocol>/<condition>/seed<k>/model.pt (+ history, final), same layout as Stage 1 so analysis.py works on it.
"""
from __future__ import annotations

import copy
import json
import os
import time

import numpy as np
import torch

from .model import BatchedRateRNN
from .tasks_stage2 import make_stage2_task, STAGE1_OF, HELD_OUT
from .train import load_checkpoint, task_loss_k, constraint_loss_k, _stack, full_config

PROTOCOLS = ('frozen', 'constrained', 'released')


def load_batched(src_dirs, n_inputs_new, n_outputs):
    """Stage 1 networks (one checkpoint dir per seed) -> one BatchedRateRNN with widened inputs; returns (model, cfgs)."""
    nets, cfgs = [], []
    for d in src_dirs:
        net, task, ck = load_checkpoint(os.path.join(d, 'model.pt')); nets.append(net); cfgs.append(ck['cfg'])
    c0 = cfgs[0]
    model = BatchedRateRNN(n_inputs_new, n_outputs, [c['seed'] for c in cfgs], n_units=c0['n_units'], tau_ms=c0['tau_ms'], dt_ms=c0['dt_ms'],
                           nonlin=c0['nonlin'], noise_sd=c0['noise_sd'], rec_gain=c0['rec_gain'],
                           f_ti=None if c0['composition'] == 'unconstrained' else c0['f_ti'], graded=c0.get('graded'),
                           modal_bias=c0.get('modal_bias', 0.0), modal_channels=c0.get('modal_channels'))
    with torch.no_grad():
        for k, net in enumerate(nets):
            n_old = net.W_in.shape[1]
            model.W_in[k].zero_(); model.W_in[k, :, :n_old].copy_(net.W_in)
            model.W_rec[k].copy_(net.W_rec); model.b[k].copy_(net.b); model.W_out[k].copy_(net.W_out); model.b_out[k].copy_(net.b_out)
            model.pool[k].copy_(net.pool); model.pref[k].copy_(net.pref); model.gmul[k].copy_(net.gmul)
    return model, cfgs


@torch.no_grad()
def evaluate_cells(model, task, val, window, cfg, constrained):
    model.eval()
    R, Y = model(val['inputs'])
    cl, _, _ = constraint_loss_k(R, val['task'], val['side'], model.pool, window, cfg['eps'], cfg['constraint_mode'], model.pref, cfg['d_target'],
                                 cfg['eps_var'], cfg['pin_baseline'], model.gmul) if constrained else (torch.zeros(model.K), None, None)
    out = []
    held = set(HELD_OUT[task.name]); Yc = Y.cpu().numpy()
    for k in range(model.K):
        tk, sk, ck = (val[q][k].cpu().numpy() for q in ('task', 'side', 'cell'))
        ok = task.choice(Yc[k], tk) == sk
        e = dict(acc_all=float(ok.mean()), constraint=float(cl[k]))
        for c in range(8):
            e[f'acc_cell{c}'] = float(ok[ck == c].mean())
        tr = np.isin(ck, list(task.train_cells)); ho = np.isin(ck, list(held))
        e.update(acc_trained=float(ok[tr].mean()), acc_heldout=float(ok[ho].mean()) if ho.any() else np.nan,
                 acc_pro=float(ok[ck % 2 == 0].mean()), acc_anti=float(ok[ck % 2 == 1].mean()))
        out.append(e)
    model.train()
    return out


def run_condition(task_name, protocol, src_dirs, out_dirs, n_iters=2000, batch=128, lr=1e-3, eval_every=50, device='mps', threads=4,
                  held_out=True, verbose=True, criterion=0.85, consecutive=3):
    torch.set_num_threads(threads)
    _, _, ck0 = load_checkpoint(os.path.join(src_dirs[0], 'model.pt')); cfg = full_config(ck0['cfg'])
    kw = dict(cfg['task_kw']); kw.pop('p_forward', None); kw.pop('shared_readout', None)
    if task_name.startswith('monkey'):
        kw.update(p_forward=cfg['task_kw'].get('p_forward', 0.5), shared_readout=cfg['task_kw'].get('shared_readout', True))
    task = make_stage2_task(task_name, held_out=held_out, **kw)
    model, cfgs = load_batched(src_dirs, task.n_inputs, task.n_outputs)
    K = model.K; dev = torch.device(device); model.to(dev)
    constrained = protocol == 'constrained' and cfg['composition'] != 'unconstrained'
    if protocol == 'frozen':
        model.W_rec.requires_grad_(False); model.b.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    window = task.decision_window
    tkw = dict(context_on=cfg['context_on'], masked_loss=cfg['masked_loss'])
    rng_val = np.random.default_rng([2026, 2, sum(map(ord, task_name))])
    full_task = make_stage2_task(task_name, held_out=False, **kw)
    val1 = full_task.balanced(64, rng_val, **tkw) if not task_name.endswith('taskanti') else task.balanced(128, rng_val, **tkw)
    val = {k: torch.as_tensor(np.stack([v] * K)).to(dev) for k, v in val1.items()}
    rngs = [np.random.default_rng([int(c['seed']), 20262]) for c in cfgs]
    hist = [[] for _ in range(K)]; crit = [None] * K; streak = [0] * K; t0 = time.time()
    per_cell = max(1, batch // len(task.train_cells))
    ev = evaluate_cells(model, full_task, val, window, cfg, constrained)
    for k, e in enumerate(ev):
        e.update(iter=0, trials=0, seconds=0.0); hist[k].append(e)
    for it in range(1, n_iters + 1):
        d = {k: torch.as_tensor(v).to(dev) for k, v in _stack([task.balanced(per_cell, r, **tkw) for r in rngs]).items()}
        R, Y = model(d['inputs'])
        tl = task_loss_k(Y, d['targets'], d['mask'])
        loss_k = tl + cfg['l2_rate'] * (R ** 2).mean((1, 2, 3)) + cfg['l2_weight'] * model.weight_l2()
        if constrained:
            cl, _, _ = constraint_loss_k(R, d['task'], d['side'], model.pool, window, cfg['eps'], cfg['constraint_mode'], model.pref, cfg['d_target'],
                                         cfg['eps_var'], cfg['pin_baseline'], model.gmul)
            loss_k = loss_k + cfg['lam'] * cl
        opt.zero_grad(); loss_k.sum().backward()
        if cfg['clip']:
            model.clip_per_network(cfg['clip'])
        opt.step()
        if it % eval_every == 0 or it == n_iters:
            ev = evaluate_cells(model, full_task, val, window, cfg, constrained)
            for k, e in enumerate(ev):
                e.update(iter=it, trials=it * per_cell * len(task.train_cells), seconds=time.time() - t0, train_task_loss=float(tl[k])); hist[k].append(e)
                streak[k] = streak[k] + 1 if e['acc_trained'] >= criterion else 0
                if crit[k] is None and streak[k] >= consecutive:
                    crit[k] = it - (consecutive - 1) * eval_every
            if verbose:
                m = lambda q: np.mean([x[q] for x in ev])
                print(f"{it:5d} [{task_name}/{protocol}/{cfg['composition']}] trained {m('acc_trained'):.3f} heldout {m('acc_heldout'):.3f} pro {m('acc_pro'):.3f} anti {m('acc_anti'):.3f} cons {m('constraint'):.3f} {time.time() - t0:.0f}s", flush=True)
    model.cpu()
    out = []
    for k, c in enumerate(cfgs):
        net = model.extract(k)
        final = dict(hist[k][-1]); final.update(trials_to_criterion=None if crit[k] is None else crit[k] * per_cell * len(task.train_cells), iters_to_criterion=crit[k])
        c2 = dict(c, stage=2, stage2_task=task_name, protocol=protocol, held_out=held_out, task_kw_stage2=task.describe(), stage1_dir=src_dirs[k], n_iters_stage2=n_iters)
        ck = dict(state_dict=net.state_dict(), cfg=c2, pool=net.pool.numpy(), pref=net.pref.numpy(), gmul=net.gmul.numpy(), history=hist[k], final=final, task=task.describe())
        os.makedirs(out_dirs[k], exist_ok=True)
        torch.save(ck, os.path.join(out_dirs[k], 'model.pt'))
        with open(os.path.join(out_dirs[k], 'summary.json'), 'w') as f:
            json.dump(dict(cfg={kk: (vv if not isinstance(vv, dict) else str(vv)) for kk, vv in c2.items()}, final=final), f, indent=1, default=str)
        out.append(ck)
    return out


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True); p.add_argument('--protocol', required=True, choices=PROTOCOLS)
    p.add_argument('--conditions', nargs='+', required=True); p.add_argument('--stage1', default='results_v2'); p.add_argument('--results', default='results_stage2')
    p.add_argument('--seeds', type=int, nargs='*', default=list(range(10))); p.add_argument('--iters', type=int, default=2000); p.add_argument('--device', default='mps')
    a = p.parse_args()
    here = os.path.dirname(os.path.abspath(__file__)); pair = STAGE1_OF[a.task]
    for cond in a.conditions:
        src = [os.path.join(here, a.stage1, pair, cond, f'seed{s}') for s in a.seeds]
        out = [os.path.join(here, a.results, a.task, a.protocol, cond, f'seed{s}') for s in a.seeds]
        if all(os.path.exists(os.path.join(o, 'model.pt')) for o in out):
            print('exists', a.task, a.protocol, cond); continue
        run_condition(a.task, a.protocol, src, out, n_iters=a.iters, device=a.device)
