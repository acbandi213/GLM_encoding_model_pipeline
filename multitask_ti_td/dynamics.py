"""Dynamics read-outs of the Fig. 5 networks in the style of Driscoll, Shenoy & Sussillo (2024, Nat Neurosci 27:1349):
state transplants, starting-state geometry, fixed points under rule-input interpolation. Nothing is retrained; every stage writes
multitask_ti_td/ed_cache/dyn/<stage>.pkl and the notebook only reads the cache.

Definitions follow ed_compute (main-figure networks, 0.90 network-task exclusion, TI / TD = 20 % tails of the whole-session index
pooled over pairs; labels come from the stored analysis trials, every simulation here uses fresh trials, so labels and tests never
share trials).

transplant   For a pair (A, B), both tasks carrying the choice before go: run a B trial (recipient) up to go, then replace the state of
             a unit set S with the state at go of a trial of the donor task (A, or B itself = within-task control) whose answer is
             on the OTHER side. From go on the stimulus input is blanked (fixation off, rule on), so only the internal state can
             set the answer. flip = fraction of recipient trials answered on the donor's side. S = all units, the pair's TI
             units, its TD units, or random choice units (n = min(n_TI, n_TD) >= 6; 4 draws). Gate: a network-task is used as a
             recipient only if, with the stimulus blanked and nothing transplanted, it still answers its own side on >= 90 % of
             trials.

    python -m multitask_ti_td.dynamics <stage> [run]        stages: transplant
"""
from __future__ import annotations

import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch

from . import ed_compute as ED
from . import q1 as Q
from .tasks import GRACE, N_RING, hemifield, popvec, render, resp_ring_rates
from .train import RUNS, load_nets

CACHE = os.path.join(ED.CACHE, 'dyn')
N_PER_TASK = 120                  # recipient / donor trials per task (balanced sides on the 12-direction grid)
N_RAND = 4
GATE = 0.90
torch.set_num_threads(8)


def save(name, obj):
    os.makedirs(CACHE, exist_ok=True)
    with open(os.path.join(CACHE, f'{name}.pkl'), 'wb') as f:
        pickle.dump(obj, f)
    print(f'  -> ed_cache/dyn/{name}.pkl', flush=True)


def load(name):
    with open(os.path.join(CACHE, f'{name}.pkl'), 'rb') as f:
        return pickle.load(f)


# ═══ simulation pieces ══════════════════════════════════════════════════════════════════════════════════════════════════
def trials(bat, t, n, seed):
    """n analysis-setting trials of task t (fixed timing), respond trials only."""
    rng = np.random.default_rng([seed, 31, bat.names.index(t)])
    P = bat.sample(rng, n, task=t, test=True)
    keep = np.flatnonzero(P['respond'])
    return {k: (v[keep] if k != 'meta' else {m: a[keep] for m, a in v.items()}) for k, v in P.items()}


def ring_channels(bat):
    """Index range of the stimulus-ring input channels (after the fixation channel)."""
    n_rings = getattr(bat, 'render_kw', {}).get('n_in_rings', 3)
    return slice(1, 1 + n_rings * N_RING)


@torch.no_grad()
def to_go(net, bat, cfg, P, seed):
    """Run trials up to the go cue (noise on). -> state at go (K, n, N), rendered inputs (n, T, I), go step."""
    torch.manual_seed(seed)
    d = render(P, bat.n_rules, 'cpu', sigma_in=cfg['sigma_in'], alpha=net.alpha, noise=True, **getattr(bat, 'render_kw', {}))
    go = int(P['resp_on'][0]); assert (P['resp_on'] == go).all()
    u = d['inputs'][None].expand(net.K, *d['inputs'].shape)
    R, _ = net(u[:, :, :go], noise=True)
    return R[:, :, -1], d['inputs'], go


@torch.no_grad()
def respond_from(net, bat, P, inputs, go, r0, seed):
    """Response epoch from state r0 (K, n, N) with the stimulus rings blanked. -> answer side (K, n) and side evidence (K, n)."""
    torch.manual_seed(seed)
    u = inputs[:, go:].clone()
    u[..., ring_channels(bat)] = 0.0
    u = u[None].expand(net.K, *u.shape)
    _, Z = net(u, noise=True, r0=r0, keep_rates=False)
    Z = Z.numpy()
    ring = resp_ring_rates(Z[:, :, GRACE:], P['resp_ring'][0], P['resp_share'][0]).mean(2)      # (K, n, 32)
    ang = popvec(ring)
    return hemifield(ang), np.cos(ang)


# ═══ transplant ═════════════════════════════════════════════════════════════════════════════════════════════════════════
def _masks(Up, seeds, N, rng):
    """Unit sets per condition: dict cond -> (K, N) 0/1, plus per-network n. Networks without enough TI / TD get an all-zero mask."""
    K = len(seeds); by = {s: g for s, g in Up.groupby('seed')}
    out = {'none': np.zeros((K, N), np.float32), 'all': np.ones((K, N), np.float32)}
    for c in ('TI', 'TD', *[f'random{d}' for d in range(N_RAND)]):
        out[c] = np.zeros((K, N), np.float32)
    n = np.zeros(K, int)
    for k, s in enumerate(seeds):
        g = by.get(s)
        if g is None:
            continue
        ti, td, grp = g.unit[g.cls_ti == 'TI'].to_numpy(), g.unit[g.cls_ti == 'TD'].to_numpy(), g.unit.to_numpy()
        n[k] = min(len(ti), len(td))
        if n[k] < ED.MIN_N:
            n[k] = 0; continue
        out['TI'][k, rng.choice(ti, n[k], replace=False)] = 1
        out['TD'][k, rng.choice(td, n[k], replace=False)] = 1
        for d in range(N_RAND):
            out[f'random{d}'][k, rng.choice(grp, n[k], replace=False)] = 1
    return out, n


def stage_transplant(run=ED.RUN):
    net, bat, cfg, _ = load_nets(os.path.join(RUNS, run), device='cpu'); net.eval()
    seeds = list(net.seeds); K, N = net.K, net.N
    U, Pt, cuts = ED.unit_table(run)
    Ug = {k: g for k, g in U.groupby(['task_a', 'task_b'])}
    tasks = [t for t in bat.names if t in Q.PRE_OK]
    t0 = time.time()
    # every task once: trials, state at go, own side; blanked self-response (the gate)
    S = {}
    for t in tasks:
        P = trials(bat, t, N_PER_TASK, seed=41)
        r_go, inp, go = to_go(net, bat, cfg, P, seed=1)
        side = hemifield(P['resp_dir'])
        ans, _ = respond_from(net, bat, P, inp, go, r_go, seed=2)
        S[t] = dict(P=P, r=r_go, inp=inp, go=go, side=side, self_acc=(ans == side[None]).mean(1))
    print(f'  states at go for {len(tasks)} tasks: {time.time() - t0:.0f}s', flush=True)
    gate = {(s, t): float(S[t]['self_acc'][k]) for t in tasks for k, s in enumerate(seeds)}
    rows = []
    pairs = [(a, b) for a, b in ED.pairs_of(bat.names) if a in tasks and b in tasks and (a, b) in Ug]
    for i, (a, b) in enumerate(pairs):
        rng = np.random.default_rng([i, 2028])
        masks, n = _masks(Ug[(a, b)], seeds, N, rng)
        typ = Q.relation(a, b, 'shared')
        for rec, don in ((b, a), (a, b)):
            R, ok_k = S[rec], [k for k, s in enumerate(seeds) if n[k] > 0 and gate[(s, rec)] >= GATE]
            if not ok_k:
                continue
            for src_name, src in (('across', S[don]), ('within', R)):
                # donor trial for each recipient trial: a random trial of the source task answered on the other side
                opp = [np.flatnonzero(src['side'] == 1 - s_) for s_ in R['side']]
                j = np.array([rng.choice(o) for o in opp])
                r_don = src['r'][:, j]
                for c, M in masks.items():
                    Mt = torch.as_tensor(M)[:, None, :]
                    r0 = R['r'] * (1 - Mt) + r_don * Mt
                    ans, ev = respond_from(net, bat, R['P'], R['inp'], R['go'], r0, seed=3)
                    don_side = 1 - R['side']
                    flip = (ans == don_side[None]).mean(1)
                    shift = (ev * np.where(don_side == 1, 1, -1)[None]).mean(1)     # evidence toward the donor's side, -1 .. 1
                    for k in ok_k:
                        rows.append(dict(task_a=a, task_b=b, type=typ, recipient=rec, donor=don, source=src_name,
                                         cond='random' if c.startswith('random') else c, draw=int(c[6:]) if c.startswith('random') else 0,
                                         seed=seeds[k], n=int(n[k]), flip=float(flip[k]), shift=float(shift[k])))
        if i % 20 == 0:
            print(f'  transplant {i + 1}/{len(pairs)} {a} vs {b}: {time.time() - t0:.0f}s', flush=True)
    T = pd.DataFrame(rows)
    T = T.groupby(['task_a', 'task_b', 'type', 'recipient', 'donor', 'source', 'cond', 'seed', 'n'], as_index=False)[['flip', 'shift']].mean()
    save(f'transplant_{run}', dict(table=T, gate=gate, cuts=cuts, n_per_task=N_PER_TASK, tasks=tasks))
    print(f'transplant: {len(T)} rows, {len(pairs)} pairs, {time.time() - t0:.0f}s', flush=True)


# ═══ starting state ═════════════════════════════════════════════════════════════════════════════════════════════════════
START_STEPS = 5                   # 100 ms: the pre-stimulus state is the mean over the last 5 steps before the first stimulus
EVOKED_STEPS = 5                  # the stimulus response is the change over the first 100 ms after onset


def _stim_key(P):
    m = P['meta']
    for k in ('stim_dir', 'stim1_dir'):
        if k in m:
            return np.round(np.rad2deg(m[k])).astype(int) % 360
    return m['right'].astype(int)                                       # T-maze: the cue side


@torch.no_grad()
def stage_start(run=ED.RUN):
    """Per task and network: the state just before the first stimulus (mean of the last 100 ms; for Pursuit, before go) and the
    stimulus-evoked change over the first 100 ms per stimulus condition. Per pair: Driscoll's two quantities, the distance between
    the two tasks' pre-stimulus states and the cosine between their evoked changes for the same stimulus condition, plus the share
    of the squared distance carried by the pair's TI / Int / TD units."""
    net, bat, cfg, _ = load_nets(os.path.join(RUNS, run), device='cpu'); net.eval()
    seeds = list(net.seeds); t0 = time.time(); S = {}
    for t in bat.names:
        P = trials(bat, t, N_PER_TASK if t not in Q.NOGO else 2 * N_PER_TASK, seed=43)
        on = int(P['resp_on'][0]) if t == 'Pursuit' else int(P['ev_on'][0, 0]); assert (P['ev_on'][:, 0] == P['ev_on'][0, 0]).all()
        torch.manual_seed(5)
        d = render(P, bat.n_rules, 'cpu', sigma_in=cfg['sigma_in'], alpha=net.alpha, noise=True, **getattr(bat, 'render_kw', {}))
        u = d['inputs'][None].expand(net.K, *d['inputs'].shape)
        R, _ = net(u[:, :, :on + EVOKED_STEPS], noise=True)
        R = R.numpy()
        pre = R[:, :, on - START_STEPS:on].mean(2)                       # (K, n, N)
        ev = R[:, :, on + EVOKED_STEPS - 1] - R[:, :, on - 1]
        key = _stim_key(P); ks = np.unique(key)
        S[t] = dict(pre=pre.mean(1), pre_sd=pre.std(1).mean(1), keys=ks, ev={int(c): ev[:, key == c].mean(1) for c in ks})
    print(f'  states for {len(bat.names)} tasks: {time.time() - t0:.0f}s', flush=True)
    U, Pt, cuts = ED.unit_table(run)
    Ug = {k: g for k, g in U.groupby(['task_a', 'task_b'])}
    rows = []
    for a, b in ED.pairs_of(bat.names):
        if (a, b) not in Ug:
            continue
        by = {s: g for s, g in Ug[(a, b)].groupby('seed')}
        common = np.intersect1d(S[a]['keys'], S[b]['keys']) if 'Pursuit' not in (a, b) else []
        for k, s in enumerate(seeds):
            g = by.get(s)
            if g is None:
                continue
            dv = S[a]['pre'][k] - S[b]['pre'][k]
            norm = np.sqrt((S[a]['pre'][k] ** 2 + S[b]['pre'][k] ** 2).sum() / 2)
            row = dict(task_a=a, task_b=b, type=Q.relation(a, b, 'shared'), seed=s, dist=float(np.linalg.norm(dv)),
                       dist_rel=float(np.linalg.norm(dv) / norm) if norm > 0 else np.nan)
            tot = (dv[g.unit.to_numpy()] ** 2).sum()
            for c in ('TI', 'Int', 'TD'):
                idx = g.unit[g.cls_ti == c].to_numpy()
                row[f'share_{c}'] = float((dv[idx] ** 2).sum() / tot) if tot > 0 else np.nan     # share of the choice units' distance
                row[f'frac_{c}'] = len(idx) / len(g)                                              # share expected from unit counts
            if len(common):
                cs = [np.dot(S[a]['ev'][c][k], S[b]['ev'][c][k]) / (np.linalg.norm(S[a]['ev'][c][k]) * np.linalg.norm(S[b]['ev'][c][k]) + 1e-12)
                      for c in common]
                row['ev_cos'] = float(np.mean(cs))
            rows.append(row)
    T = pd.DataFrame(rows)
    save(f'start_{run}', dict(table=T, cuts=cuts))
    print(f'start: {len(T)} rows, {time.time() - t0:.0f}s', flush=True)


# ═══ fixed points under rule-input interpolation ════════════════════════════════════════════════════════════════════════
ALPHAS = np.round(np.linspace(0, 1, 11), 2)
N_FP_TRIALS = 24                  # noise-free trials per task (2 per grid direction), balanced sides
FP_RELAX, FP_ITERS, FP_LR = 50, 1500, 1e-2


def const_input(bat, n_in, rule_w, fixation=1.0):
    """(n_in,) constant input: fixation, stimulus rings blank, rule units weighted by rule_w {task: weight}."""
    u = np.zeros(n_in, np.float32); u[0] = fixation
    r0 = ring_channels(bat).stop
    rm = getattr(bat, 'rule_map', list(range(len(bat.names))))
    for t, w in rule_w.items():
        u[r0 + rm[bat.names.index(t)]] += w
    return torch.as_tensor(u)


def _drive(net, u):
    """(K, I) or (I,) constant input -> W_in u + b, (K, 1, N)."""
    u = u if u.ndim == 2 else u[None].expand(net.K, -1)
    return (torch.einsum('ki,kni->kn', u, net.W_in) + net.b)[:, None, :]


def find_fp(net, c, r_init, relax=FP_RELAX, iters=FP_ITERS, lr=FP_LR):
    """Fixed points r* = f(W r* + c) near r_init (K, n, N): noise-free relaxation, then Adam on q = 0.5 |f(W r + c) - r|^2
    (per point). -> r* (K, n, N), q (K, n)."""
    W = net.W_rec.detach(); a = net.alpha
    with torch.no_grad():
        r = r_init.clone()
        for _ in range(relax):
            r = (1 - a) * r + a * net.f(torch.baddbmm(c, r, W.transpose(1, 2)))
    r = r.clone().requires_grad_(True)
    opt = torch.optim.Adam([r], lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, iters // 3, 0.1)
    for _ in range(iters):
        opt.zero_grad()
        q = 0.5 * ((net.f(torch.baddbmm(c, r, W.transpose(1, 2))) - r) ** 2).sum(-1)
        q.sum().backward(); opt.step(); sched.step()
    with torch.no_grad():
        r = r.clamp(min=0)
        q = 0.5 * ((net.f(torch.baddbmm(c, r, W.transpose(1, 2))) - r) ** 2).sum(-1)
    return r.detach(), q


@torch.no_grad()
def max_eig(net, c, r):
    """Largest |eigenvalue| of the one-step Jacobian (1 - a) I + a D W at each point r (K, n, N)."""
    W = net.W_rec.detach(); a = net.alpha
    pre = torch.baddbmm(c, r, W.transpose(1, 2))
    D = (pre > 0).float() if net.act == 'relu' else torch.sigmoid(pre)
    K, n, N = r.shape
    J = (1 - a) * torch.eye(N)[None, None] + a * D[..., None] * W[:, None]
    ev = torch.linalg.eigvals(J.reshape(K * n, N, N)).abs().max(-1).values
    return ev.reshape(K, n)


@torch.no_grad()
def answer_from(net, bat, rule_task, r0, n_steps=25):
    """Response epoch from r0 (K, n, N) with fixation off, rings blank, the rule of rule_task; noise-free. -> answer side (K, n)."""
    u = const_input(bat, net.n_inputs, {rule_task: 1.0}, fixation=0.0)
    K, n, _ = r0.shape
    _, Z = net(u[None, None, None].expand(K, n, n_steps, -1).contiguous(), noise=False, r0=r0, keep_rates=False)
    ring = Z.numpy()[:, :, GRACE:, 1:1 + N_RING].mean(2)
    return hemifield(popvec(ring))


def fp_key(P):
    """Stimulus condition used to pair the trials of two tasks (Driscoll et al. pair trials with the same stimulus): the direction
    of the stimulus present just before go if there is one (Go, Anti, DM: the first stimulus; Cat / Match: the test), else of the
    first stimulus (delay tasks); T-maze: the cue side."""
    m = P['meta']
    if 'right' in m:
        return m['right'].astype(int)
    k = 'stim2_dir' if ('stim2_dir' in m and 'coh' not in m) else ('stim_dir' if 'stim_dir' in m else 'stim1_dir')
    return np.round(np.rad2deg(m[k])).astype(int) % 360


@torch.no_grad()
def go_states(net, bat, t, seed=47):
    """One noise-free trial per stimulus condition of task t (DM tasks: a trial whose answer is the first stimulus, so the answer
    follows the key as in the Go tasks). -> state at go (K, n, N), pre-go input (n, I), answer side (n,), keys (n,)."""
    P = trials(bat, t, 96, seed)
    key = fp_key(P)
    ok = np.ones(len(key), bool) if 'coh' not in P['meta'] else P['meta']['coh'] > 0
    keep = np.array([np.flatnonzero(ok & (key == k))[0] for k in np.unique(key[ok])])
    P = {k_: (v[keep] if k_ != 'meta' else {m: a[keep] for m, a in v.items()}) for k_, v in P.items()}
    d = render(P, bat.n_rules, 'cpu', noise=False, alpha=net.alpha, **getattr(bat, 'render_kw', {}))
    go = int(P['resp_on'][0])
    R, _ = net(d['inputs'][None].expand(net.K, *d['inputs'].shape)[:, :, :go], noise=False)
    return R[:, :, -1].contiguous(), d['inputs'][:, go - 1].clone(), hemifield(P['resp_dir']), key[keep]


def _bridge(net, uA, uB, r_start, from_a=True):
    """Continuation of the fixed points reached from r_start along alpha, input (1 - alpha) uA + alpha uB per trial (n, I)
    (a -> b if from_a, else b -> a)."""
    al = ALPHAS if from_a else ALPHAS[::-1]
    fps, qs, eig = [], [], []
    r = r_start
    for x in al:
        u = (1 - x) * uA + x * uB                                                   # (n, I)
        c = torch.einsum('bi,kni->kbn', u, net.W_in) + net.b[:, None, :]
        r, q = find_fp(net, c, r)
        fps.append(r); qs.append(q); eig.append(max_eig(net, c, r) if x in (0.0, 0.5, 1.0) else None)
    if not from_a:
        fps, qs, eig = fps[::-1], qs[::-1], eig[::-1]
    return torch.stack(fps, 2), torch.stack(qs, 2), eig       # (K, n, n_alpha, N), (K, n, n_alpha)


def stage_fixed(run=ED.RUN, pairs=None):
    net, bat, cfg, _ = load_nets(os.path.join(RUNS, run), device='cpu'); net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    seeds = list(net.seeds); K, N = net.K, net.N
    U, Pt, cuts = ED.unit_table(run)
    Ug = {k: g for k, g in U.groupby(['task_a', 'task_b'])}
    tasks = [t for t in bat.names if t in Q.PRE_OK]
    pairs = pairs or [(a, b) for a, b in ED.pairs_of(bat.names) if a in tasks and b in tasks and (a, b) in Ug]
    G = {t: go_states(net, bat, t) for t in tasks}
    t0 = time.time(); rows, units, paths = [], [], {}
    for i, (a, b) in enumerate(pairs):
        typ = Q.relation(a, b, 'shared')
        common = np.intersect1d(G[a][3], G[b][3])
        if len(common) < 4:
            continue
        ia = np.array([np.flatnonzero(G[a][3] == k)[0] for k in common]); ib = np.array([np.flatnonzero(G[b][3] == k)[0] for k in common])
        rA, uA, sA = G[a][0][:, ia], G[a][1][ia], G[a][2][ia]
        rB, uB, sB = G[b][0][:, ib], G[b][1][ib], G[b][2][ib]
        FA, qA, eA = _bridge(net, uA, uB, rA, True)               # A's choice points carried to B
        FB, qB, eB = _bridge(net, uA, uB, rB, False)              # B's choice points carried to A
        ansA0 = answer_from(net, bat, a, FA[:, :, 0]); ansB1 = answer_from(net, bat, b, FB[:, :, -1])
        ansA1 = answer_from(net, bat, b, FA[:, :, -1])            # A's points, after continuation, answered under B's rule
        ansB0 = answer_from(net, bat, a, FB[:, :, 0])
        FAn, FBn = FA.numpy(), FB.numpy()
        by = {s: g for s, g in Ug[(a, b)].groupby('seed')}
        for k, s in enumerate(seeds):
            g = by.get(s)
            if g is None:
                continue
            # own landscapes: choice axis of A's fixed points under A's rule, of B's under B's rule
            cA = FAn[k, sA == 1, 0].mean(0) - FAn[k, sA == 0, 0].mean(0)
            cB = FBn[k, sB == 1, -1].mean(0) - FBn[k, sB == 0, -1].mean(0)
            # landing: does a carried point sit nearer the other task's same-side or opposite-side fixed points?
            def land(Fc, side_c, Fown, side_own):
                mR, mL = Fown[side_own == 1].mean(0), Fown[side_own == 0].mean(0)
                nearR = np.linalg.norm(Fc - mR, axis=-1) < np.linalg.norm(Fc - mL, axis=-1)
                return float((nearR == (side_c == 1)).mean())
            step = lambda F: np.linalg.norm(np.diff(F, axis=1), axis=-1)                     # (n, n_alpha - 1)
            jA, jB = step(FAn[k]), step(FBn[k])
            jr = lambda j: float(np.median(j.max(1) / np.maximum(j.sum(1), 1e-9)))
            span = np.linalg.norm(FAn[k, :, -1] - FAn[k, :, 0], axis=-1)
            row = dict(task_a=a, task_b=b, type=typ, seed=s,
                       q_max=float(max(qA[k].max(), qB[k].max())), q_med=float(torch.cat([qA[k].flatten(), qB[k].flatten()]).median()),
                       own_ok_a=float((ansA0[k] == sA).mean()), own_ok_b=float((ansB1[k] == sB).mean()),
                       carried_same_side_ab=float((ansA1[k] == sA).mean()), carried_same_side_ba=float((ansB0[k] == sB).mean()),
                       land_same_ab=land(FAn[k, :, -1], sA, FBn[k, :, -1], sB), land_same_ba=land(FBn[k, :, 0], sB, FAn[k, :, 0], sA),
                       jump_ratio_ab=jr(jA), jump_ratio_ba=jr(jB), span_rel=float(np.median(span / np.linalg.norm(FAn[k, :, 0], axis=-1))),
                       eig_a=float(eA[0][k].max()), eig_mid=float(eA[5][k].max()), eig_b=float(eB[-1][k].max()),
                       cos_axis_all=float(cA @ cB / (np.linalg.norm(cA) * np.linalg.norm(cB) + 1e-12)))
            for cl in ('TI', 'Int', 'TD'):
                idx = g.unit[g.cls_ti == cl].to_numpy()
                row[f'cos_axis_{cl}'] = float(cA[idx] @ cB[idx] / (np.linalg.norm(cA[idx]) * np.linalg.norm(cB[idx]) + 1e-12)) if len(idx) else np.nan
                # along the bridge from A: the carried choice axis at each alpha vs A's own, within the class
                ca = FAn[k, sA == 1].mean(0) - FAn[k, sA == 0].mean(0)                       # (n_alpha, N)
                row[f'bridge_cos_{cl}'] = [float(ca[j, idx] @ ca[0, idx] / (np.linalg.norm(ca[j, idx]) * np.linalg.norm(ca[0, idx]) + 1e-12))
                                           for j in range(len(ALPHAS))] if len(idx) else None
            rows.append(row)
            # per unit: fixed-point transfer 2 cA cB / (cA^2 + cB^2) (+1 same, -1 reversed, 0 one-task) next to its snCCGP
            u_ = g.unit.to_numpy(); xa, xb = cA[u_], cB[u_]
            units.append(pd.DataFrame(dict(task_a=a, task_b=b, type=typ, seed=s, unit=u_, cls=g.cls_ti.to_numpy(), snCCGP=g.snCCGP.to_numpy(),
                                           fp_transfer=2 * xa * xb / np.maximum(xa ** 2 + xb ** 2, 1e-12), fp_mag=np.sqrt(xa ** 2 + xb ** 2))))
        if (a, b) in EXAMPLE_PAIRS:
            paths[(a, b)] = dict(FA=FAn.astype(np.float32), FB=FBn.astype(np.float32), sA=sA, sB=sB, rA=rA.numpy(), rB=rB.numpy())
        if i % 10 == 0:
            print(f'  fixed {i + 1}/{len(pairs)} {a} vs {b}: {time.time() - t0:.0f}s', flush=True)
    save(f'fixed_{run}', dict(table=pd.DataFrame(rows), units=pd.concat(units, ignore_index=True), paths=paths, alphas=ALPHAS, cuts=cuts))


# ═══ the output-sharing dial (tm_relu_partial_g*) ═══════════════════════════════════════════════════════════════════════
DIAL_RUNS = ['tm_relu_partial_g000', 'tm_relu_partial_g025', 'tm_relu_partial_g050', 'tm_relu_partial_g075', 'tm_relu_partial_g100']
RESP_STEP = 10                    # Sac / Pursuit: the response-epoch state and input 200 ms after go


def pair_labels(run, a, b, w):
    """Whole-session index of the pair's choice units in every network; TI / TD = 20 % tails pooled over the networks of the pair
    (the data's convention for one pair). -> unit table with cls_ti."""
    F = Q.load_features(run); seeds = list(F['seeds']); rows = []
    for k, s in enumerate(seeds):
        X, y, ctx = Q.session(F, a, b, w, k)
        U = Q.unit_measures(X, y, ctx); g = U['group']
        rows.append(pd.DataFrame(dict(seed=s, unit=np.flatnonzero(g), snCCGP=U['snCCGP'][g])))
    U = pd.concat(rows, ignore_index=True)
    lo, hi = U.snCCGP.quantile(.2), U.snCCGP.quantile(.8)
    U['cls_ti'] = np.where(U.snCCGP >= hi, 'TI', np.where(U.snCCGP <= lo, 'TD', 'Int'))
    return U


@torch.no_grad()
def resp_states(net, bat, t, seed=47):
    """One noise-free trial per direction of task t (Pursuit: forward-step trials), state and input RESP_STEP steps after go, the
    trial's output rings at that point. -> state (K, n, N), input (n, I), side (n,), keys (n,), response ring, share."""
    P = trials(bat, t, 96, seed)
    ok = np.ones(len(P['T']), bool) if 'step_forward' not in P['meta'] else P['meta']['step_forward'] == 1
    key = fp_key(P)
    keep = np.array([np.flatnonzero(ok & (key == k))[0] for k in np.unique(key[ok])])
    P = {k_: (v[keep] if k_ != 'meta' else {m: a[keep] for m, a in v.items()}) for k_, v in P.items()}
    d = render(P, bat.n_rules, 'cpu', noise=False, alpha=net.alpha, **getattr(bat, 'render_kw', {}))
    s = int(P['resp_on'][0]) + RESP_STEP
    R, _ = net(d['inputs'][None].expand(net.K, *d['inputs'].shape)[:, :, :s + 1], noise=False)
    return R[:, :, -1].contiguous(), d['inputs'][:, s].clone(), hemifield(P['resp_dir']), key[keep], int(P['resp_ring'][0]), float(P['resp_share'][0])


@torch.no_grad()
def fp_side(net, r, rr, share):
    """Side of the response the output layer reads at state r (K, n, N), on response ring rr (ring A added under layout partial)."""
    Z = torch.sigmoid(torch.einsum('kbn,kon->kbo', r, net.W_out) + net.b_out[:, None, :]).numpy()
    return hemifield(popvec(resp_ring_rates(Z, rr, share)))


def _pair_bridge(net, A, B, U, seeds, readout):
    """Bridge metrics for one pair from (state, input, side, key) tuples A, B; readout(r, which) -> side under task a / b."""
    common = np.intersect1d(A[3], B[3])
    ia = np.array([np.flatnonzero(A[3] == k)[0] for k in common]); ib = np.array([np.flatnonzero(B[3] == k)[0] for k in common])
    rA, uA, sA = A[0][:, ia], A[1][ia], A[2][ia]
    rB, uB, sB = B[0][:, ib], B[1][ib], B[2][ib]
    FA, qA, eA = _bridge(net, uA, uB, rA, True)
    FB, qB, eB = _bridge(net, uA, uB, rB, False)
    ownA, ownB = readout(FA[:, :, 0], 'a'), readout(FB[:, :, -1], 'b')
    carA, carB = readout(FA[:, :, -1], 'b'), readout(FB[:, :, 0], 'a')
    FAn, FBn = FA.numpy(), FB.numpy(); rows, units = [], []
    by = {s: g for s, g in U.groupby('seed')}
    for k, s in enumerate(seeds):
        g = by.get(s)
        cA = FAn[k, sA == 1, 0].mean(0) - FAn[k, sA == 0, 0].mean(0)
        cB = FBn[k, sB == 1, -1].mean(0) - FBn[k, sB == 0, -1].mean(0)
        step = lambda F: np.linalg.norm(np.diff(F, axis=1), axis=-1)
        jr = lambda j: float(np.median(j.max(1) / np.maximum(j.sum(1), 1e-9)))
        gap = np.linalg.norm(FAn[k, :, -1] - FBn[k, :, -1], axis=-1) / np.linalg.norm(FBn[k, :, -1], axis=-1)   # carried A vs B's own, same key
        row = dict(seed=s, q_med=float(torch.cat([qA[k].flatten(), qB[k].flatten()]).median()), q_max=float(max(qA[k].max(), qB[k].max())),
                   own_ok_a=float((ownA[k] == sA).mean()), own_ok_b=float((ownB[k] == sB).mean()),
                   carried_same_side_ab=float((carA[k] == sA).mean()), carried_same_side_ba=float((carB[k] == sB).mean()),
                   jump_ratio_ab=float(jr(step(FAn[k]))), jump_ratio_ba=float(jr(step(FBn[k]))), end_gap=float(np.median(gap)),
                   eig_a=float(eA[0][k].max()), eig_mid=float(eA[5][k].max()), eig_b=float(eB[-1][k].max()),
                   cos_axis_all=float(cA @ cB / (np.linalg.norm(cA) * np.linalg.norm(cB) + 1e-12)))
        for cl in ('TI', 'Int', 'TD'):
            idx = g.unit[g.cls_ti == cl].to_numpy() if g is not None else np.array([], int)
            row[f'cos_axis_{cl}'] = float(cA[idx] @ cB[idx] / (np.linalg.norm(cA[idx]) * np.linalg.norm(cB[idx]) + 1e-12)) if len(idx) else np.nan
            ca = FAn[k, sA == 1].mean(0) - FAn[k, sA == 0].mean(0)
            row[f'bridge_cos_{cl}'] = [float(ca[j, idx] @ ca[0, idx] / (np.linalg.norm(ca[j, idx]) * np.linalg.norm(ca[0, idx]) + 1e-12))
                                       for j in range(len(ALPHAS))] if len(idx) else None
        rows.append(row)
        if g is not None:
            u_ = g.unit.to_numpy(); xa, xb = cA[u_], cB[u_]
            units.append(pd.DataFrame(dict(seed=s, unit=u_, cls=g.cls_ti.to_numpy(), snCCGP=g.snCCGP.to_numpy(),
                                           fp_transfer=2 * xa * xb / np.maximum(xa ** 2 + xb ** 2, 1e-12))))
    path = dict(FA=FAn.astype(np.float32), FB=FBn.astype(np.float32), sA=sA, sB=sB)
    return pd.DataFrame(rows), pd.concat(units, ignore_index=True), path


def stage_dial(run=None):
    """For each output-sharing run: Sac / Pursuit bridges in the response epoch (inputs 200 ms after go, Pursuit forward-step trials),
    and the pre-go bridges of Go Mod1 / Go Mod2 and T-maze Vis / T-maze Aud in the same networks."""
    rows, units, paths = [], [], {}; t0 = time.time()
    for run in DIAL_RUNS:
        net, bat, cfg, _ = load_nets(os.path.join(RUNS, run), device='cpu'); net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        seeds = list(net.seeds); g = bat.pursuit_share
        # Sac / Pursuit, response epoch: each task read on its own output (Pursuit: ring B + ring A under 'partial')
        A, B = resp_states(net, bat, 'Sac'), resp_states(net, bat, 'Pursuit')
        ro = lambda r, which: fp_side(net, r, *(A[4:6] if which == 'a' else B[4:6]))
        U = pair_labels(run, 'Sac', 'Pursuit', 'resp')
        T, Uu, path = _pair_bridge(net, A[:4], B[:4], U, seeds, ro)
        for D_ in (T, Uu):
            D_['run'], D_['g'], D_['pair'] = run, g, 'Sac / Pursuit'
        rows.append(T); units.append(Uu); paths[(run, 'Sac / Pursuit')] = path
        # mouse pairs, pre-go window, read through the response epoch with the stimulus blanked (as in stage_fixed)
        for a, b in (('Go Mod1', 'Go Mod2'), ('T-maze Vis', 'T-maze Aud')):
            A, B = go_states(net, bat, a), go_states(net, bat, b)
            ro = lambda r, which, a=a, b=b: answer_from(net, bat, a if which == 'a' else b, r)
            U = pair_labels(run, a, b, 'pre')
            T, Uu, path = _pair_bridge(net, A, B, U, seeds, ro)
            for D_ in (T, Uu):
                D_['run'], D_['g'], D_['pair'] = run, g, f'{a} / {b}'
            rows.append(T); units.append(Uu); paths[(run, f'{a} / {b}')] = path
        print(f'  dial {run}: {time.time() - t0:.0f}s', flush=True)
    save('dial', dict(table=pd.concat(rows, ignore_index=True), units=pd.concat(units, ignore_index=True), paths=paths, alphas=ALPHAS))


EXAMPLE_PAIRS = {('Go Mod1', 'Go Mod2'), ('Go', 'Dly Go'), ('Go', 'DM 1'), ('Go', 'Cat'), ('Go', 'Anti'), ('Dly Go', 'Dly Anti'), ('Sac', 'Cat')}

STAGES = dict(transplant=stage_transplant, start=stage_start, fixed=stage_fixed, dial=stage_dial)

if __name__ == '__main__':
    st_, run_ = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else ED.RUN)
    t0 = time.time(); print(f'== {st_} {run_}', flush=True); STAGES[st_](run_); print(f'== done in {time.time() - t0:.0f}s', flush=True)
