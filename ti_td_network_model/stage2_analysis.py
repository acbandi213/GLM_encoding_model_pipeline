"""Stage 2 tables and figures. python -m ti_td_network_model.stage2_analysis [results_stage2] [figures]

Tables (results_stage2/tables): history.csv (every evaluation of every network), final.csv (one row per network), summary.csv (per task x
protocol x type: mean ± SEM of trained / held-out / pro / anti accuracy, trials to criterion).
Figures (figures/stage2_*): learning curves of trained-cell accuracy per type (rows = task pair, columns = protocol); final anti and held-out
accuracy per type in the paper dot style; trials to criterion per type.
"""
from __future__ import annotations

import glob
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from . import figures as F
from .tasks_stage2 import STAGE1_OF

HERE = os.path.dirname(os.path.abspath(__file__))
TYPE_ORDER = ['unconstrained', 'ti_only_lam1', 'mix_lam1', 'mix75_lam1', 'graded_lam1', 'td_only_lam1']
PROTO_ORDER = ['frozen', 'constrained', 'released']
TASK_LABEL = {'proanti': 'pro/anti (rule input)', 'taskanti': 'task-bound anti (no rule)'}


def aggregate(res):
    H, Fn = [], []
    for f in sorted(glob.glob(os.path.join(res, '*', '*', '*', 'seed*', 'model.pt'))):
        task, proto, cond, seed = f.split(os.sep)[-5:-1]
        ck = torch.load(f, map_location='cpu', weights_only=False)
        meta = dict(task=task, pair=STAGE1_OF[task], protocol=proto, condition=cond, composition=ck['cfg']['composition'], seed=ck['cfg']['seed'])
        H.append(pd.DataFrame(ck['history']).assign(**meta)); Fn.append(pd.DataFrame([ck['final']]).assign(**meta))
    H, Fn = pd.concat(H, ignore_index=True), pd.concat(Fn, ignore_index=True)
    os.makedirs(os.path.join(res, 'tables'), exist_ok=True)
    H.to_csv(os.path.join(res, 'tables', 'history.csv'), index=False); Fn.to_csv(os.path.join(res, 'tables', 'final.csv'), index=False)
    g = Fn.groupby(['task', 'protocol', 'condition', 'composition'])
    S = g[['acc_trained', 'acc_heldout', 'acc_pro', 'acc_anti', 'acc_all']].agg(['mean', 'sem'])
    S.columns = ['_'.join(c) for c in S.columns]
    ttc = Fn.trials_to_criterion.astype(float)
    S['frac_reached'] = Fn.assign(r=np.isfinite(ttc)).groupby(['task', 'protocol', 'condition', 'composition']).r.mean()
    S['ttc_median'] = Fn.assign(t=ttc).groupby(['task', 'protocol', 'condition', 'composition']).t.median()
    S = S.reset_index(); S.to_csv(os.path.join(res, 'tables', 'summary.csv'), index=False)
    return H, Fn, S


def fig_learning(H, fig_dir):
    tasks = sorted(H.task.unique())
    with plt.rc_context(F.PAPER_RC):
        fig, axs = plt.subplots(len(tasks), 3, figsize=(7.2, 2.2 * len(tasks)), squeeze=False, sharey=True)
        for r, task in enumerate(tasks):
            for c, proto in enumerate(PROTO_ORDER):
                ax = axs[r, c]
                for cond in TYPE_ORDER:
                    a = H[(H.task == task) & (H.protocol == proto) & (H.condition == cond)]
                    if len(a) == 0: continue
                    comp = a.composition.iloc[0]; g = a.groupby('trials')
                    m, s = g.acc_trained.mean(), g.acc_trained.sem()
                    ax.plot(m.index, m.values, color=F.COMP_COL[comp], lw=1.1, label=F.STYLE_LABEL[comp])
                    ax.fill_between(m.index, m - s, m + s, color=F.COMP_COL[comp], alpha=0.2, lw=0)
                ax.axhline(0.85, color='k', lw=0.5, ls=':'); ax.set_title(f'{F.PAIR_LABEL[STAGE1_OF[task]].split(" (")[0]} {TASK_LABEL.get(task.split("_")[1], "")} — {proto}', fontsize=7)
                if r == len(tasks) - 1: ax.set_xlabel('Stage 2 training trials')
            axs[r, 0].set_ylabel('accuracy, trained cells')
        axs[0, 0].legend(frameon=False, fontsize=5.5)
        fig.subplots_adjust(hspace=0.5, wspace=0.25)
        F._save(fig, 'stage2_learning_curves')


def fig_final(Fn, fig_dir, measure, label, fname):
    tasks = sorted(Fn.task.unique())
    with plt.rc_context(F.PAPER_RC):
        fig, axs = plt.subplots(len(tasks), 3, figsize=(7.2, 2.0 * len(tasks)), squeeze=False, sharey=True)
        for r, task in enumerate(tasks):
            for c, proto in enumerate(PROTO_ORDER):
                ax = axs[r, c]; rng = np.random.default_rng(3); labs = []
                for i, cond in enumerate(TYPE_ORDER):
                    a = Fn[(Fn.task == task) & (Fn.protocol == proto) & (Fn.condition == cond)]
                    if len(a) == 0: labs.append(''); continue
                    F._swarm(ax, i, a[measure].to_numpy(float), rng, F.GREY_FILL); labs.append(F.STYLE_LABEL[a.composition.iloc[0]])
                ax.axhline(0.5, color='#555555', lw=0.8, ls=(0, (1.5, 1.5))); ax.set_ylim(0, 1.03)
                ax.set_xticks(range(len(TYPE_ORDER))); ax.set_xticklabels(labs, rotation=60, ha='right'); ax.tick_params(axis='x', length=0)
                ax.set_title(f'{F.PAIR_LABEL[STAGE1_OF[task]].split(" (")[0]} {TASK_LABEL.get(task.split("_")[1], "")} — {proto}', fontsize=7)
            axs[r, 0].set_ylabel(label)
        fig.subplots_adjust(hspace=0.9, wspace=0.25)
        F._save(fig, fname)


def main(res='results_stage2', fig_dir='figures'):
    res = res if os.path.isabs(res) else os.path.join(HERE, res)
    F.set_root(figures=fig_dir)
    H, Fn, S = aggregate(res)
    fig_learning(H, fig_dir)
    fig_final(Fn, fig_dir, 'acc_anti', 'final accuracy, anti trials (all cells)', 'stage2_final_anti')
    fig_final(Fn, fig_dir, 'acc_heldout', 'final accuracy, held-out cells (anti, task 1)', 'stage2_final_heldout')
    fig_final(Fn, fig_dir, 'acc_pro', 'final accuracy, pro trials', 'stage2_final_pro')
    pd.set_option('display.width', 250)
    print(S[['task', 'protocol', 'condition', 'acc_trained_mean', 'acc_anti_mean', 'acc_heldout_mean', 'acc_pro_mean', 'frac_reached', 'ttc_median']].round(3).to_string())
    return S


if __name__ == '__main__':
    main(*sys.argv[1:])
