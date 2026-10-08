"""Shattering dimensionality (Stage 2b). python -m ti_td_network_model.shattering [stage2_results] [stage1_results]

Test 1: Stage 1 four-condition SD from the decode tables (mean of choice / task / XOR 5-fold accuracy, full group).
Test 2: Stage 2 frozen (and released) networks on all 8 pro / anti cells -> 35 balanced dichotomies, paper coding-direction rule, 5-fold.
Writes <stage2>/tables/shattering.csv (one row per network and dichotomy) and shattering_summary.csv; figure figures/stage2b_shattering.
"""
from __future__ import annotations

import glob
import itertools
import os
import sys

import numpy as np
import pandas as pd
import torch

from . import figures as F
from .analysis import D, GROUP_MIN_WITHIN
from .tasks_stage2 import make_stage2_task, STAGE1_OF
from .train import load_checkpoint
from .stage2_analysis import TYPE_ORDER

HERE = os.path.dirname(os.path.abspath(__file__))


def dichotomies(n_cond=8):
    """All balanced dichotomies of n_cond conditions as +-1 vectors (one of each complementary pair)."""
    out = []
    for k in itertools.combinations(range(n_cond), n_cond // 2):
        if 0 in k:
            v = -np.ones(n_cond); v[list(k)] = 1; out.append(v)
    return np.array(out)


def shatter(Xb, dich, n_folds=5):
    """Xb (draws, C, m, n) balanced tensor -> accuracy per dichotomy (draws, n_dich), 5-fold, paper rule."""
    m = Xb.shape[-2]; fold = np.arange(m) % n_folds
    accs = np.zeros((Xb.shape[0], len(dich)))
    for f in range(n_folds):
        te = fold == f
        mu = Xb[..., ~te, :].mean(-2)                     # (draws, C, n)
        Xte = Xb[..., te, :]
        for j, s in enumerate(dich):
            w, thr, ok = D.cd_rule(mu[:, s > 0, :].mean(1), mu[:, s < 0, :].mean(1))
            accs[:, j] += D._acc(Xte[:, s < 0], Xte[:, s > 0], w, thr, ok) / n_folds
    return accs


@torch.no_grad()
def network_sd(net_dir, n_per_cell=100, n_draws=10, seed=0):
    model, _, ck = load_checkpoint(os.path.join(net_dir, 'model.pt')); cfg = ck['cfg']
    task_name = cfg['stage2_task']; kw = dict(cfg['task_kw'])
    if task_name.startswith('mouse'): kw = {k: v for k, v in kw.items() if k in ('input_noise', 'context_gain')}
    task = make_stage2_task(task_name, held_out=False, **kw)
    rng = np.random.default_rng([seed, 2026])
    d = task.balanced(n_per_cell, rng, context_on=cfg['context_on'], masked_loss=cfg['masked_loss'])
    R, _ = model(torch.as_tensor(d['inputs']))
    X = R[:, task.decision_window].mean(1).numpy(); cell = d['cell']
    # group as in Stage 1: units with within-task choice accuracy >= 0.55 on this session (task = Stage 1 task, label = response side)
    from .analysis import sn
    M = sn._decode_matrix(X, d['side'], d['task'] + 1, method='fast'); within = np.nanmean([M['1_1'], M['2_2']], 0)
    g = np.flatnonzero((within >= GROUP_MIN_WITHIN) & (X.mean(0) > 1e-4))
    Z = D.zpool(X[:, g])
    idx = np.stack([np.stack([rng.permutation(np.flatnonzero(cell == c))[:n_per_cell] for c in range(8)]) for _ in range(n_draws)])   # (draws, 8, m)
    Xb = Z[idx]                                                             # (draws, 8, m, n)
    dich = dichotomies(8)
    acc = shatter(Xb, dich).mean(0)
    task_vec = np.array([1 if c // 4 == 1 else -1 for c in range(8)]); rule_vec = np.array([1 if c % 2 == 1 else -1 for c in range(8)]); cue_vec = np.array([1 if (c // 2) % 2 == 1 else -1 for c in range(8)])
    rows = []
    for j, (s, a) in enumerate(zip(dich, acc)):
        rows.append(dict(dich=j, acc=a, is_task=bool((s == task_vec).all() or (s == -task_vec).all()), is_rule=bool((s == rule_vec).all() or (s == -rule_vec).all()),
                         is_cue=bool((s == cue_vec).all() or (s == -cue_vec).all()), corr_task=float(abs(np.dot(s, task_vec)) / 8)))
    T = pd.DataFrame(rows); T['n_group'] = len(g)
    return T


def main(stage2='results_stage2', stage1='results_v2'):
    stage2 = stage2 if os.path.isabs(stage2) else os.path.join(HERE, stage2); stage1 = stage1 if os.path.isabs(stage1) else os.path.join(HERE, stage1)
    # Test 1
    Dd = pd.read_csv(os.path.join(stage1, 'tables', 'decode.csv')); Dd = Dd[Dd.set == 'full']
    S1 = Dd.groupby(['pair', 'condition', 'composition', 'seed'], as_index=False)[['acc_choice', 'acc_task', 'acc_xor']].mean()
    S1['sd4'] = S1[['acc_choice', 'acc_task', 'acc_xor']].mean(1)
    # Test 2
    rows = []
    for proto in ('frozen', 'released'):
        for f in sorted(glob.glob(os.path.join(stage2, '*', proto, '*', 'seed*', 'model.pt'))):
            task, _, cond, seed = f.split(os.sep)[-5:-1]
            T = network_sd(os.path.dirname(f)); T['task'] = task; T['pair'] = STAGE1_OF[task]; T['protocol'] = proto; T['condition'] = cond; T['seed'] = int(seed[4:])
            rows.append(T)
    T = pd.concat(rows, ignore_index=True)
    os.makedirs(os.path.join(stage2, 'tables'), exist_ok=True)
    T.to_csv(os.path.join(stage2, 'tables', 'shattering.csv'), index=False)
    per_net = T.groupby(['pair', 'protocol', 'condition', 'seed']).apply(lambda g: pd.Series(dict(
        sd8=g.acc.mean(), frac_above_075=(g.acc > 0.75).mean(), sd8_no_task=g[g.corr_task == 0].acc.mean(), acc_task=g[g.is_task].acc.iloc[0],
        acc_rule=g[g.is_rule].acc.iloc[0], acc_cue=g[g.is_cue].acc.iloc[0], n_group=g.n_group.iloc[0]))).reset_index()
    per_net.to_csv(os.path.join(stage2, 'tables', 'shattering_per_network.csv'), index=False)
    summ = per_net.groupby(['pair', 'protocol', 'condition'])[['sd8', 'frac_above_075', 'sd8_no_task', 'acc_task', 'acc_rule', 'acc_cue', 'n_group']].agg(['mean', 'sem'])
    summ.columns = ['_'.join(c) for c in summ.columns]; summ = summ.reset_index(); summ.to_csv(os.path.join(stage2, 'tables', 'shattering_summary.csv'), index=False)
    S1.to_csv(os.path.join(stage2, 'tables', 'shattering_stage1_sd4.csv'), index=False)
    # figure: Stage 1 SD4, Stage 2 SD8 (frozen), SD8 orthogonal to task (frozen) — network type on x, both pairs
    import matplotlib.pyplot as plt
    with plt.rc_context(F.PAPER_RC):
        fig, axs = plt.subplots(2, 3, figsize=(7.4, 4.0), sharey=False)
        for r, pair in enumerate(F.PAIRS):
            panels = [(S1[S1.pair == pair], 'sd4', 'Stage 1: SD over 4 conditions\n(choice, task, XOR)'),
                      (per_net[(per_net.pair == pair) & (per_net.protocol == 'frozen')], 'sd8', 'Stage 2 frozen: SD over 8 cells\n(35 dichotomies)'),
                      (per_net[(per_net.pair == pair) & (per_net.protocol == 'frozen')], 'sd8_no_task', 'Stage 2 frozen: dichotomies\northogonal to task identity')]
            for ax, (A, q, title) in zip(axs[r], panels):
                rng = np.random.default_rng(5); labs = []
                for i, cond in enumerate(TYPE_ORDER):
                    a = A[A.condition == cond]
                    if len(a) == 0: labs.append(''); continue
                    F._swarm(ax, i, a[q].to_numpy(float), rng, F.GREY_FILL); labs.append(F.STYLE_LABEL[F._comp_of(cond)])
                ax.axhline(0.5, color='#555555', lw=0.8, ls=(0, (1.5, 1.5))); ax.set_ylim(0.45, 1.0)
                ax.set_xticks(range(len(TYPE_ORDER))); ax.set_xticklabels(labs, rotation=60, ha='right'); ax.tick_params(axis='x', length=0)
                if r == 0: ax.set_title(title, fontsize=7)
            axs[r, 0].set_ylabel(f'{F.PAIR_LABEL[pair].split(" (")[0]}\nmean decoding acc.')
        fig.subplots_adjust(hspace=0.55, wspace=0.3)
        F._save(fig, 'stage2b_shattering')
    pd.set_option('display.width', 250)
    print(S1.groupby(['pair', 'condition'])[['acc_choice', 'acc_task', 'acc_xor', 'sd4']].mean().round(3).to_string())
    print(summ[['pair', 'protocol', 'condition', 'sd8_mean', 'sd8_sem', 'frac_above_075_mean', 'sd8_no_task_mean', 'acc_task_mean', 'acc_rule_mean', 'n_group_mean']].round(3).to_string())


if __name__ == '__main__':
    main(*sys.argv[1:])
