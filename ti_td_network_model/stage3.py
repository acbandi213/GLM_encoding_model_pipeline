"""Stage 3 trainer: closed-loop episodes with the hidden state carried across trials and truncated BPTT.

python -m ti_td_network_model.stage3 --task mouse_feedback --protocol constrained --conditions unconstrained ... [--iters 500]

Per iteration: B episodes per network x n_trials trials. Trial by trial: build inputs with the feedback of the previous trial (from the
network's own response), run the trial from the carried state, accumulate the task loss (MSE on all outputs) and, under the constrained
protocol, the Stage 1 constraint on the decision window (task = rule for the mouse-like pair, movement for the monkey-like pair; labels =
correct response side). The graph is cut every `tbptt` trials (state detached). Evaluation every `eval_every` iterations on fixed
validation episodes: accuracy by trial since switch, overall, by rule, and learning curves. Output layout as Stage 2.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch

from .tasks_stage3 import STAGE3_TASKS, STAGE1_OF3
from .train import load_checkpoint, constraint_loss_k, full_config
from .stage2 import load_batched


def _stack_np(arrs):
    return torch.as_tensor(np.stack(arrs))


@torch.no_grad()
def run_episodes(model, task, specs, rngs, dev, cfg, noise_scale=1.0):
    """Closed-loop rollout without gradients; returns ok (K, E, n_trials) bool and response (K, E, n_trials)."""
    K = model.K; E, n_trials = specs[0]['rule'].shape
    x = None; fb = np.zeros((K, E), np.float32); ok = np.zeros((K, E, n_trials), bool)
    for t in range(n_trials):
        parts = [task.trial_inputs(specs[k], t, fb[k], rngs[k], noise_scale) for k in range(K)]
        u = _stack_np([p[0] for p in parts]).to(dev)
        R, Y, x = model(u, x0=x, return_state=True)
        Yc = Y.cpu().numpy()
        for k in range(K):
            resp = task.choice(Yc[k], specs[k]['task'][:, t]); correct = resp == specs[k]['side'][:, t]
            ok[k, :, t] = correct; fb[k] = np.where(correct, 1.0, -1.0)
    return ok


def switch_aligned(ok, rule, max_lag=12):
    """Accuracy by trials since the last rule switch (lag 0 = first trial of a block), per network: (K, max_lag)."""
    K, E, T = ok.shape; out = np.full((K, max_lag), np.nan)
    lag = np.zeros((E, T), int)
    for e in range(E):
        c = 0
        for t in range(T):
            c = 0 if (t > 0 and rule[e, t] != rule[e, t - 1]) else c + 1
            lag[e, t] = c
    for k in range(K):
        for L in range(max_lag):
            m = (lag == L) & (np.arange(T)[None, :] > 0)
            if m.any(): out[k, L] = ok[k][m].mean()
    return out


def run_condition(task_name, protocol, src_dirs, out_dirs, n_iters=500, n_ep=24, n_trials=32, tbptt=8, lr=1e-3, eval_every=25, device='mps',
                  threads=4, verbose=True, n_val=48, fb_mode='onset'):
    torch.set_num_threads(threads)
    _, _, ck0 = load_checkpoint(os.path.join(src_dirs[0], 'model.pt')); cfg = full_config(ck0['cfg'])
    kw = {k: v for k, v in cfg['task_kw'].items() if k in ('input_noise', 'context_gain')}
    if task_name.startswith('monkey'):
        kw.update(p_forward=cfg['task_kw'].get('p_forward', 0.5), shared_readout=cfg['task_kw'].get('shared_readout', True))
    task = STAGE3_TASKS[task_name](fb_mode=fb_mode, **kw)
    model, cfgs = load_batched(src_dirs, task.n_inputs, task.n_outputs)
    K = model.K; dev = torch.device(device); model.to(dev)
    constrained = protocol == 'constrained' and cfg['composition'] != 'unconstrained'
    if protocol == 'frozen':
        model.W_rec.requires_grad_(False); model.b.requires_grad_(False)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    window = task.decision_window
    rngs = [np.random.default_rng([int(c['seed']), 20263]) for c in cfgs]
    val_rng = np.random.default_rng([2026, 3, sum(map(ord, task_name))])
    val_specs = [task.episode(n_val, n_trials, val_rng) for _ in range(K)]
    val_rngs = [np.random.default_rng([99, k]) for k in range(K)]
    hist = [[] for _ in range(K)]; t0 = time.time()

    def evaluate(it):
        model.eval()
        ok = run_episodes(model, task, val_specs, [np.random.default_rng([99, k, it]) for k in range(K)], dev, cfg)
        model.train()
        for k in range(K):
            sa = switch_aligned(ok[k:k + 1], val_specs[k]['rule'])[0]
            e = dict(iter=it, trials=it * n_ep * n_trials, seconds=time.time() - t0, acc=float(ok[k].mean()),
                     acc_lag0=float(sa[0]), acc_lag1=float(sa[1]), acc_lag2=float(sa[2]), acc_lag3_5=float(np.nanmean(sa[3:6])), acc_lag6_11=float(np.nanmean(sa[6:12])),
                     **{f'lag{L}': float(sa[L]) for L in range(12)},
                     acc_rule0=float(ok[k][val_specs[k]['rule'] == 0].mean()), acc_rule1=float(ok[k][val_specs[k]['rule'] == 1].mean()))
            hist[k].append(e)
        if verbose:
            m = lambda q: np.mean([h[-1][q] for h in hist])
            print(f"{it:5d} [{task_name}/{protocol}/{cfg['composition']}] acc {m('acc'):.3f} lag0 {m('acc_lag0'):.3f} lag1 {m('acc_lag1'):.3f} lag2 {m('acc_lag2'):.3f} lag3-5 {m('acc_lag3_5'):.3f} lag6-11 {m('acc_lag6_11'):.3f} {time.time() - t0:.0f}s", flush=True)

    evaluate(0)
    for it in range(1, n_iters + 1):
        specs = [task.episode(n_ep, n_trials, r) for r in rngs]
        x = None; fb = np.zeros((K, n_ep), np.float32); loss_acc = 0.0
        for t in range(n_trials):
            parts = [task.trial_inputs(specs[k], t, fb[k], rngs[k]) for k in range(K)]
            u = _stack_np([p[0] for p in parts]).to(dev); tgt = _stack_np([p[1] for p in parts]).to(dev); msk = _stack_np([p[2] for p in parts]).to(dev)
            R, Y, x = model(u, x0=x, return_state=True)
            tl = ((Y - tgt) ** 2 * msk).sum((1, 2, 3)) / msk.sum((1, 2, 3))
            loss_k = tl + cfg['l2_rate'] * (R ** 2).mean((1, 2, 3))
            if constrained:
                tk = torch.as_tensor(np.stack([specs[k]['task'][:, t] for k in range(K)])).to(dev)
                sd = torch.as_tensor(np.stack([specs[k]['side'][:, t] for k in range(K)])).to(dev)
                cl, _, _ = constraint_loss_k(R, tk, sd, model.pool, window, cfg['eps'], cfg['constraint_mode'], model.pref, cfg['d_target'],
                                             cfg['eps_var'], cfg['pin_baseline'], model.gmul)
                loss_k = loss_k + cfg['lam'] * cl
            loss_acc = loss_acc + loss_k.sum() / n_trials
            Yc = Y.detach().cpu().numpy()
            for k in range(K):
                resp = task.choice(Yc[k], specs[k]['task'][:, t]); fb[k] = np.where(resp == specs[k]['side'][:, t], 1.0, -1.0)
            if (t + 1) % tbptt == 0 or t == n_trials - 1:
                loss_acc = loss_acc + cfg['l2_weight'] * model.weight_l2().sum() / (n_trials / tbptt)
                opt.zero_grad(); loss_acc.backward()
                if cfg['clip']:
                    model.clip_per_network(cfg['clip'])
                opt.step(); x = x.detach(); loss_acc = 0.0
        if it % eval_every == 0 or it == n_iters:
            evaluate(it)
    model.cpu()
    out = []
    for k, c in enumerate(cfgs):
        net = model.extract(k)
        final = dict(hist[k][-1])
        c3 = dict(c, stage=3, stage3_task=task_name, protocol=protocol, stage1_dir=src_dirs[k], n_iters_stage3=n_iters, n_ep=n_ep, n_trials=n_trials, tbptt=tbptt)
        ck = dict(state_dict=net.state_dict(), cfg=c3, pool=net.pool.numpy(), pref=net.pref.numpy(), gmul=net.gmul.numpy(), history=hist[k], final=final, task=task.describe())
        os.makedirs(out_dirs[k], exist_ok=True); torch.save(ck, os.path.join(out_dirs[k], 'model.pt'))
        with open(os.path.join(out_dirs[k], 'summary.json'), 'w') as f:
            json.dump(dict(final=final, protocol=protocol, task=task_name, composition=c['composition'], seed=c['seed']), f, indent=1, default=str)
        out.append(ck)
    return out


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True); p.add_argument('--protocol', required=True, choices=['frozen', 'constrained', 'released'])
    p.add_argument('--conditions', nargs='+', required=True); p.add_argument('--stage1', default='results_v2'); p.add_argument('--results', default='results_stage3')
    p.add_argument('--seeds', type=int, nargs='*', default=list(range(10))); p.add_argument('--iters', type=int, default=500); p.add_argument('--device', default='mps')
    p.add_argument('--fb-mode', default='onset', choices=['onset', 'tonic']); p.add_argument('--tbptt', type=int, default=8)
    a = p.parse_args()
    here = os.path.dirname(os.path.abspath(__file__)); pair = STAGE1_OF3[a.task]
    for cond in a.conditions:
        src = [os.path.join(here, a.stage1, pair, cond, f'seed{s}') for s in a.seeds]
        out = [os.path.join(here, a.results, a.task, a.protocol + ('' if a.fb_mode == 'onset' else '_tonic'), cond, f'seed{s}') for s in a.seeds]
        if all(os.path.exists(os.path.join(o, 'model.pt')) for o in out):
            print('exists', a.task, a.protocol, cond); continue
        run_condition(a.task, a.protocol, src, out, n_iters=a.iters, device=a.device, fb_mode=a.fb_mode, tbptt=a.tbptt)
