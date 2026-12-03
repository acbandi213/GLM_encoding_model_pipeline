"""Train one network from a config dict: task loss + lambda * TI / TD constraint, Adam + BPTT.

Constraint (per unit i, task t, over the batch): s_t = mean rate(right trials) - mean rate(left trials) in the window.
    TI units  (s_1 - s_2)^2 / (s_1^2 + s_2^2 + eps)        same choice tuning in both tasks
    TD units  relu(s_1 s_2) / (|s_1| |s_2| + eps)          no shared same-sign tuning (loss of tuning or reversal both allowed)
loss = task MSE (over scored entries) + lambda * mean constraint over constrained units + l2_rate * mean r^2 + l2_weight * ||W||^2.
Every batch holds all four (task x side) cells in equal numbers so s_t is defined for both tasks.

Labels for s_t are the correct side of the trial. The window is `decision_window` (default) or `postcue_window`
(constraint_window = 'postcue').

Learning is recorded every `eval_every` iterations on a fixed validation set (inputs and their noise fixed, private noise
fresh): task loss, constraint loss, accuracy per task, mean |unused head| (monkey-like). Trials seen = iterations x batch.
Trials to criterion = first evaluation at which accuracy >= `criterion` on `criterion_consecutive` consecutive evaluations.

Checkpoint (results/<pair>/<condition>/seed<k>/model.pt): state_dict, config, pool assignment, history, task description.
"""
from __future__ import annotations

import copy
import json
import os
import time

import numpy as np
import torch

from .model import build_model, BatchedRateRNN
from .tasks import make_task

DEFAULTS = dict(
    task_pair='mouse_like', task_kw=dict(input_noise=[1.0, 1.0], context_gain=1.0),
    composition='mix', f_ti=0.5, lam=1.0, constraint_window='decision', eps=1e-4,
    constraint_mode='pinned', d_target=1.5, eps_var=1e-4,          # v2: per-unit d' targets (TI: +d*,+d*; TD: +d*,-d*; sign = pref); 'ratio' = v1 penalties
    pin_baseline=True,                                              # v2.1: also pin the task main effect (equal window-mean rate in the two tasks, in SD units)
    n_units=200, tau_ms=100.0, dt_ms=20.0, nonlin='relu', noise_sd=0.1, rec_gain=1.0,
    context_on=True, masked_loss=False,
    n_iters=3000, batch=128, lr=1e-3, l2_rate=1e-4, l2_weight=1e-5, clip=1.0,
    eval_every=50, n_val=512, criterion=0.85, criterion_consecutive=3,
    seed=0, threads=1, device='cpu',
)


def full_config(cfg):
    c = copy.deepcopy(DEFAULTS); c.update(cfg)
    c['task_kw'] = dict(DEFAULTS['task_kw'], **cfg.get('task_kw', {}))
    return c


def dprime_terms(R, task, side, window, eps_var):
    """Per-unit signed d' in each task over the batch: (mean_R - mean_L) / sqrt(0.5 (var_R + var_L) + eps_var), and the task main
    effect b = (mean task 1 - mean task 2) / pooled within-side SD. Returns (d1, d2, b), each (N,)."""
    w = R[:, window, :].mean(1)                                               # (B, N)
    out, mus, vs = [], [], []
    for tk in (0, 1):
        a, b = w[(task == tk) & (side == 1)], w[(task == tk) & (side == 0)]
        v = 0.5 * (a.var(0, unbiased=False) + b.var(0, unbiased=False))
        out.append((a.mean(0) - b.mean(0)) / torch.sqrt(v + eps_var)); mus.append(0.5 * (a.mean(0) + b.mean(0))); vs.append(v)
    out.append((mus[0] - mus[1]) / torch.sqrt(0.5 * (vs[0] + vs[1]) + eps_var))
    return out


def pinned_penalty(d1, d2, pool, pref, d_target, b=None, gmul=None):
    """Per-unit penalty [(d1 - t1)^2 + (d2 - t2)^2 (+ b^2)] / (2 d*^2); t1 = pref d*, t2 = gmul t1 (TI gmul = +1, TD -1, graded in
    between); b = task main effect in SD units (v2.1: pinned to 0 for every constrained unit)."""
    t1 = pref.to(d1.dtype) * d_target
    t2 = t1 * gmul.to(d1.dtype) if gmul is not None else torch.where(pool == 1, t1, -t1)
    pen = (d1 - t1) ** 2 + (d2 - t2) ** 2
    if b is not None:
        pen = pen + b ** 2
    return pen / (2 * d_target ** 2)


def constraint_terms(R, task, side, pool, window, eps):
    """v1 ratio penalties per unit (N,): TI (s1-s2)^2/(s1^2+s2^2+eps), TD relu(s1 s2)/(|s1||s2|+eps). Returns (ti, td, s1, s2)."""
    w = R[:, window, :].mean(1)                                               # (B, N) window-mean rate
    s = []
    for t in (0, 1):
        m1 = (task == t) & (side == 1); m0 = (task == t) & (side == 0)
        s.append(w[m1].mean(0) - w[m0].mean(0))
    s1, s2 = s
    ti = (s1 - s2) ** 2 / (s1 ** 2 + s2 ** 2 + eps)
    td = torch.relu(s1 * s2) / (s1.abs() * s2.abs() + eps)
    return ti, td, s1, s2


def constraint_loss(R, task, side, pool, window, eps, mode='ratio', pref=None, d_target=1.5, eps_var=1e-4, pin_baseline=True, gmul=None):
    """Mean constraint over constrained units, plus the TI-pool and TD-pool means. mode 'pinned' (v2) or 'ratio' (v1)."""
    is_ti, is_td = pool == 1, pool == 0
    n = int(is_ti.sum() + is_td.sum())
    if n == 0:
        return R.new_zeros(()), R.new_zeros(()), R.new_zeros(())
    if mode == 'pinned':
        d1, d2, b = dprime_terms(R, task, side, window, eps_var)
        pen = pinned_penalty(d1, d2, pool, pref, d_target, b if pin_baseline else None, gmul)
        ti, td = pen, pen
    else:
        ti, td, _, _ = constraint_terms(R, task, side, pool, window, eps)
    tot = (ti[is_ti].sum() + td[is_td].sum()) / n
    return tot, (ti[is_ti].mean() if is_ti.any() else R.new_zeros(())), (td[is_td].mean() if is_td.any() else R.new_zeros(()))


def task_loss(Y, tgt, mask):
    return ((Y - tgt) ** 2 * mask).sum() / mask.sum()


def to_torch(d):
    return {k: torch.as_tensor(v) for k, v in d.items()}


@torch.no_grad()
def evaluate(model, task, data, window, eps, silence=None, noise=True, cfg_mode=None):
    cfg_mode = cfg_mode or dict(constraint_mode='ratio', d_target=1.5, eps_var=1e-4, pin_baseline=True)
    """Task loss, constraint loss, accuracy (overall and per task), off-head leak on a prepared data dict."""
    model.eval()
    d = to_torch(data)
    R, Y = model(d['inputs'], noise=noise, silence=silence)
    tl = task_loss(Y, d['targets'], d['mask']).item()
    cl, cti, ctd = constraint_loss(R, d['task'], d['side'], model.pool, window, eps, cfg_mode['constraint_mode'], model.pref, cfg_mode['d_target'], cfg_mode['eps_var'], cfg_mode.get('pin_baseline', True), model.gmul)
    Yn = Y.numpy(); ch = task.choice(Yn, data['task']); ok = ch == data['side']
    out = dict(task_loss=tl, constraint=cl.item(), constraint_ti=cti.item(), constraint_td=ctd.item(),
               acc=float(ok.mean()), acc_t1=float(ok[data['task'] == 0].mean()), acc_t2=float(ok[data['task'] == 1].mean()),
               offhead=float(task.offhead(Yn, data['task']).mean()), mean_rate=float(R.mean()))
    model.train()
    return out


def train_one(cfg, out_dir, verbose=False, save=True):
    cfg = full_config(cfg)
    torch.set_num_threads(int(cfg['threads']))
    torch.manual_seed(cfg['seed']); rng = np.random.default_rng([cfg['seed'], 20261007])
    task = make_task(cfg['task_pair'], **cfg['task_kw'])
    model = build_model(cfg, task.n_inputs, task.n_outputs)
    window = task.decision_window if cfg['constraint_window'] == 'decision' else task.postcue_window
    kw = dict(context_on=cfg['context_on'], masked_loss=cfg['masked_loss'])
    val = task.balanced(cfg['n_val'] // 4, np.random.default_rng([12345, sum(map(ord, cfg['task_pair']))]), **kw)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    hist = []; t0 = time.time(); crit_iter = None; streak = 0
    per_cell = cfg['batch'] // 4
    for it in range(1, cfg['n_iters'] + 1):
        d = to_torch(task.balanced(per_cell, rng, **kw))
        R, Y = model(d['inputs'])
        tl = task_loss(Y, d['targets'], d['mask'])
        cl, _, _ = constraint_loss(R, d['task'], d['side'], model.pool, window, cfg['eps'], cfg['constraint_mode'], model.pref, cfg['d_target'], cfg['eps_var'], cfg['pin_baseline'], model.gmul)
        loss = tl + cfg['lam'] * cl + cfg['l2_rate'] * (R ** 2).mean() + cfg['l2_weight'] * model.weight_l2()
        opt.zero_grad(); loss.backward()
        if cfg['clip']:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['clip'])
        opt.step()
        if it % cfg['eval_every'] == 0 or it == cfg['n_iters']:
            e = evaluate(model, task, val, window, cfg['eps'], cfg_mode=cfg)
            e.update(iter=it, trials=it * cfg['batch'], seconds=time.time() - t0, train_task_loss=tl.item(), train_constraint=cl.item())
            hist.append(e)
            streak = streak + 1 if e['acc'] >= cfg['criterion'] else 0
            if crit_iter is None and streak >= cfg['criterion_consecutive']:
                crit_iter = it - (cfg['criterion_consecutive'] - 1) * cfg['eval_every']
            if verbose:
                print(f"{it:5d} loss {loss.item():.4f} task {e['task_loss']:.4f} cons {e['constraint']:.4f} acc {e['acc']:.3f} "
                      f"({e['acc_t1']:.2f}/{e['acc_t2']:.2f}) off {e['offhead']:.3f} rate {e['mean_rate']:.3f} {e['seconds']:.0f}s", flush=True)
    final = evaluate(model, task, val, window, cfg['eps'], cfg_mode=cfg)
    final.update(trials_to_criterion=None if crit_iter is None else crit_iter * cfg['batch'], iters_to_criterion=crit_iter,
                 seconds=time.time() - t0)
    ck = dict(state_dict=model.state_dict(), cfg=cfg, pool=model.pool.numpy(), pref=model.pref.numpy(), gmul=model.gmul.numpy(), history=hist, final=final, task=task.describe())
    if save:
        os.makedirs(out_dir, exist_ok=True)
        torch.save(ck, os.path.join(out_dir, 'model.pt'))
        with open(os.path.join(out_dir, 'summary.json'), 'w') as f:
            json.dump(dict(cfg=cfg, final=final), f, indent=1)
    return ck


# ═══ batched (K networks at once) ═══════════════════════════════════════════════════════════════════════════════════
def constraint_terms_k(R, task, side, window, eps):
    """v1 ratio penalties. R (K, B, T, N), task / side (K, B) -> ti, td, s1, s2 each (K, N)."""
    w = R[:, :, window, :].mean(2)                                            # (K, B, N)
    s = []
    for t in (0, 1):
        m1 = ((task == t) & (side == 1)).to(w.dtype)[..., None]; m0 = ((task == t) & (side == 0)).to(w.dtype)[..., None]
        s.append((w * m1).sum(1) / m1.sum(1) - (w * m0).sum(1) / m0.sum(1))
    s1, s2 = s
    ti = (s1 - s2) ** 2 / (s1 ** 2 + s2 ** 2 + eps)
    td = torch.relu(s1 * s2) / (s1.abs() * s2.abs() + eps)
    return ti, td, s1, s2


def dprime_terms_k(R, task, side, window, eps_var):
    """Per-unit signed d' per task and the task main effect b, batched: R (K, B, T, N) -> (d1, d2, b) each (K, N)."""
    w = R[:, :, window, :].mean(2)                                            # (K, B, N)
    out, mus, vs = [], [], []
    for tk in (0, 1):
        m1 = ((task == tk) & (side == 1)).to(w.dtype)[..., None]; m0 = ((task == tk) & (side == 0)).to(w.dtype)[..., None]
        mu1 = (w * m1).sum(1) / m1.sum(1); mu0 = (w * m0).sum(1) / m0.sum(1)
        v1 = (((w - mu1[:, None]) ** 2) * m1).sum(1) / m1.sum(1); v0 = (((w - mu0[:, None]) ** 2) * m0).sum(1) / m0.sum(1)
        v = 0.5 * (v1 + v0)
        out.append((mu1 - mu0) / torch.sqrt(v + eps_var)); mus.append(0.5 * (mu1 + mu0)); vs.append(v)
    out.append((mus[0] - mus[1]) / torch.sqrt(0.5 * (vs[0] + vs[1]) + eps_var))
    return out


def constraint_loss_k(R, task, side, pool, window, eps, mode='ratio', pref=None, d_target=1.5, eps_var=1e-4, pin_baseline=True, gmul=None):
    """(K,) mean constraint over constrained units, plus the TI-pool and TD-pool means (K,) (NaN where the pool is empty)."""
    is_ti, is_td = (pool == 1).to(R.dtype), (pool == 0).to(R.dtype)
    if mode == 'pinned':
        d1, d2, b = dprime_terms_k(R, task, side, window, eps_var)
        pen = pinned_penalty(d1, d2, pool, pref, d_target, b if pin_baseline else None, gmul)
        ti, td = pen, pen
    else:
        ti, td, _, _ = constraint_terms_k(R, task, side, window, eps)
    n = is_ti.sum(1) + is_td.sum(1)
    tot = ((ti * is_ti).sum(1) + (td * is_td).sum(1)) / n.clamp(min=1)
    tot = torch.where(n > 0, tot, torch.zeros_like(tot))
    cti = (ti * is_ti).sum(1) / is_ti.sum(1); ctd = (td * is_td).sum(1) / is_td.sum(1)
    return tot, cti, ctd


def dprime_by_pool_k(R, task, side, pool, pref, window, eps_var):
    """Mean signed (pref-aligned) d' per task for the TI pool and the TD pool: dict of (K,) tensors, for the learning history."""
    d1, d2, b = dprime_terms_k(R, task, side, window, eps_var)
    sg = pref.to(R.dtype); out = {}
    for p, nm in ((1, 'ti'), (0, 'td')):
        m = (pool == p).to(R.dtype); n = m.sum(1).clamp(min=1)
        out[f'd1_{nm}'] = (d1 * sg * m).sum(1) / n; out[f'd2_{nm}'] = (d2 * sg * m).sum(1) / n; out[f'b_{nm}'] = (b.abs() * m).sum(1) / n
    return out


def task_loss_k(Y, tgt, mask):
    return ((Y - tgt) ** 2 * mask).sum((1, 2, 3)) / mask.sum((1, 2, 3))


def _stack(dicts):
    return {k: torch.as_tensor(np.stack([d[k] for d in dicts])) for k in dicts[0]}


@torch.no_grad()
def evaluate_k(model, task, data, window, eps, silence=None, noise=True, cfg=None):
    """Per-network metrics (lists of length K) on a prepared data dict (K, B, ...)."""
    cfg = cfg or dict(constraint_mode='ratio', d_target=1.5, eps_var=1e-4, pin_baseline=True)
    model.eval()
    R, Y = model(data['inputs'], noise=noise, silence=silence)
    tl = task_loss_k(Y, data['targets'], data['mask'])
    cl, cti, ctd = constraint_loss_k(R, data['task'], data['side'], model.pool, window, eps, cfg['constraint_mode'], model.pref, cfg['d_target'], cfg['eps_var'], cfg.get('pin_baseline', True), model.gmul)
    dp = {k: v.detach().cpu() for k, v in dprime_by_pool_k(R, data['task'], data['side'], model.pool, model.pref, window, cfg['eps_var']).items()}
    out = []
    tl, cl, cti, ctd, Y, R = (v.detach().cpu() for v in (tl, cl, cti, ctd, Y, R))
    for k in range(model.K):
        Yk = Y[k].numpy(); tk = data['task'][k].cpu().numpy(); sk = data['side'][k].cpu().numpy()
        ch = task.choice(Yk, tk); ok = ch == sk
        out.append(dict(task_loss=tl[k].item(), constraint=cl[k].item(), constraint_ti=cti[k].item(), constraint_td=ctd[k].item(),
                        acc=float(ok.mean()), acc_t1=float(ok[tk == 0].mean()), acc_t2=float(ok[tk == 1].mean()),
                        offhead=float(task.offhead(Yk, tk).mean()), mean_rate=float(R[k].mean()), **{q: v[k].item() for q, v in dp.items()}))
    model.train()
    return out


def train_condition(cfg, seeds, out_dirs=None, verbose=False, save=True):
    """Train len(seeds) networks of one condition together. Each gets its own trial stream and private noise; the loss is
    the sum over networks, gradients are clipped per network, Adam is element-wise, so every network trains exactly as
    it would alone. Writes one checkpoint per seed (same format as a single training run)."""
    cfg = full_config(cfg)
    torch.set_num_threads(int(cfg['threads']))
    torch.manual_seed(int(seeds[0]) * 1000 + 7)
    task = make_task(cfg['task_pair'], **cfg['task_kw'])
    f_ti = None if cfg.get('composition') == 'unconstrained' else cfg['f_ti']
    model = BatchedRateRNN(task.n_inputs, task.n_outputs, seeds, n_units=cfg['n_units'], tau_ms=cfg['tau_ms'], dt_ms=cfg['dt_ms'],
                           nonlin=cfg['nonlin'], noise_sd=cfg['noise_sd'], rec_gain=cfg['rec_gain'], f_ti=f_ti, graded=cfg.get('graded'),
                           modal_bias=cfg.get('modal_bias', 0.0), modal_channels=cfg.get('modal_channels'))
    K = model.K
    dev = torch.device(cfg['device']); model.to(dev)
    window = task.decision_window if cfg['constraint_window'] == 'decision' else task.postcue_window
    kw = dict(context_on=cfg['context_on'], masked_loss=cfg['masked_loss'])
    rngs = [np.random.default_rng([int(s), 20261007]) for s in seeds]
    val1 = task.balanced(cfg['n_val'] // 4, np.random.default_rng([12345, sum(map(ord, cfg['task_pair']))]), **kw)
    val = {k: v.to(dev) for k, v in _stack([val1] * K).items()}
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    hist = [[] for _ in range(K)]; t0 = time.time(); crit = [None] * K; streak = [0] * K
    per_cell = cfg['batch'] // 4
    for it in range(1, cfg['n_iters'] + 1):
        d = {k: v.to(dev) for k, v in _stack([task.balanced(per_cell, r, **kw) for r in rngs]).items()}
        R, Y = model(d['inputs'])
        tl = task_loss_k(Y, d['targets'], d['mask'])
        cl, _, _ = constraint_loss_k(R, d['task'], d['side'], model.pool, window, cfg['eps'], cfg['constraint_mode'], model.pref, cfg['d_target'], cfg['eps_var'], cfg['pin_baseline'], model.gmul)
        loss_k = tl + cfg['lam'] * cl + cfg['l2_rate'] * (R ** 2).mean((1, 2, 3)) + cfg['l2_weight'] * model.weight_l2()
        opt.zero_grad(); loss_k.sum().backward()
        if cfg['clip']:
            model.clip_per_network(cfg['clip'])
        opt.step()
        if it % cfg['eval_every'] == 0 or it == cfg['n_iters']:
            ev = evaluate_k(model, task, val, window, cfg['eps'], cfg=cfg)
            for k, e in enumerate(ev):
                e.update(iter=it, trials=it * cfg['batch'], seconds=time.time() - t0, train_task_loss=tl[k].item(), train_constraint=cl[k].item())
                hist[k].append(e)
                streak[k] = streak[k] + 1 if e['acc'] >= cfg['criterion'] else 0
                if crit[k] is None and streak[k] >= cfg['criterion_consecutive']:
                    crit[k] = it - (cfg['criterion_consecutive'] - 1) * cfg['eval_every']
            if verbose:
                e = ev[0]
                print(f"{it:5d} [{cfg.get('condition', '?')}] task {np.mean([x['task_loss'] for x in ev]):.4f} cons {np.mean([x['constraint'] for x in ev]):.4f} "
                      f"acc {np.mean([x['acc'] for x in ev]):.3f} ({np.mean([x['acc_t1'] for x in ev]):.2f}/{np.mean([x['acc_t2'] for x in ev]):.2f}) "
                      f"off {np.mean([x['offhead'] for x in ev]):.3f} d'TI {np.mean([x['d1_ti'] for x in ev]):.2f}/{np.mean([x['d2_ti'] for x in ev]):.2f} d'TD {np.mean([x['d1_td'] for x in ev]):.2f}/{np.mean([x['d2_td'] for x in ev]):.2f} |b| {np.mean([x['b_ti'] for x in ev]):.2f}/{np.mean([x['b_td'] for x in ev]):.2f} {time.time() - t0:.0f}s", flush=True)
    ev = evaluate_k(model, task, val, window, cfg['eps'], cfg=cfg)
    model.cpu()
    cks = []
    for k, s in enumerate(seeds):
        net = model.extract(k)
        final = dict(ev[k]); final.update(trials_to_criterion=None if crit[k] is None else crit[k] * cfg['batch'], iters_to_criterion=crit[k],
                                           seconds=time.time() - t0)
        c = dict(cfg, seed=int(s))
        ck = dict(state_dict=net.state_dict(), cfg=c, pool=net.pool.numpy(), pref=net.pref.numpy(), gmul=net.gmul.numpy(), history=hist[k], final=final, task=task.describe())
        if save and out_dirs is not None:
            os.makedirs(out_dirs[k], exist_ok=True)
            torch.save(ck, os.path.join(out_dirs[k], 'model.pt'))
            with open(os.path.join(out_dirs[k], 'summary.json'), 'w') as f:
                json.dump(dict(cfg=c, final=final), f, indent=1)
        cks.append(ck)
    return cks


def load_checkpoint(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    task = make_task(ck['cfg']['task_pair'], **ck['cfg']['task_kw'])
    sd = ck['state_dict']                                                          # sizes from the weights: Stage 2 checkpoints have extra input columns
    model = build_model(ck['cfg'], sd['W_in'].shape[1], sd['W_out'].shape[0])
    model.load_state_dict(sd, strict=False); model.eval()                          # v1 checkpoints have no pref / gmul buffers
    ck['cfg'] = full_config(ck['cfg'])
    return model, task, ck


if __name__ == '__main__':
    import argparse, yaml
    p = argparse.ArgumentParser(); p.add_argument('--config'); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default=None); p.add_argument('--iters', type=int, default=None); p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config)) if a.config else {}
    cfg.update(seed=a.seed, threads=a.threads)
    if a.iters: cfg['n_iters'] = a.iters
    train_one(cfg, a.out or 'results/_scratch', verbose=True, save=a.out is not None)
