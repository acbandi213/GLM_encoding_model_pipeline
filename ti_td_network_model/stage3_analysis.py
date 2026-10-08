"""Stage 3 tables and figures. python -m ti_td_network_model.stage3_analysis [results_stage3] [figures]
Tables: history.csv, final.csv, summary.csv. Figures: stage3_switch_curves (accuracy vs trials since switch per type), stage3_final_acc
(overall accuracy, dots), stage3_learning (overall accuracy vs training trials)."""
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
from .tasks_stage3 import STAGE1_OF3
from .stage2_analysis import TYPE_ORDER

HERE = os.path.dirname(os.path.abspath(__file__))


def aggregate(res):
    H, Fn = [], []
    for f in sorted(glob.glob(os.path.join(res, '*', '*', '*', 'seed*', 'model.pt'))):
        task, proto, cond, seed = f.split(os.sep)[-5:-1]
        ck = torch.load(f, map_location='cpu', weights_only=False)
        meta = dict(task=task, pair=STAGE1_OF3[task], protocol=proto, condition=cond, composition=ck['cfg']['composition'], seed=ck['cfg']['seed'])
        H.append(pd.DataFrame(ck['history']).assign(**meta)); Fn.append(pd.DataFrame([ck['final']]).assign(**meta))
    H, Fn = pd.concat(H, ignore_index=True), pd.concat(Fn, ignore_index=True)
    os.makedirs(os.path.join(res, 'tables'), exist_ok=True)
    H.to_csv(os.path.join(res, 'tables', 'history.csv'), index=False); Fn.to_csv(os.path.join(res, 'tables', 'final.csv'), index=False)
    S = Fn.groupby(['task', 'protocol', 'condition', 'composition'])[['acc', 'acc_lag0', 'acc_lag1', 'acc_lag2', 'acc_lag3_5', 'acc_lag6_11']].agg(['mean', 'sem'])
    S.columns = ['_'.join(c) for c in S.columns]; S = S.reset_index(); S.to_csv(os.path.join(res, 'tables', 'summary.csv'), index=False)
    return H, Fn, S


def main(res='results_stage3', fig_dir='figures'):
    res = res if os.path.isabs(res) else os.path.join(HERE, res); F.set_root(figures=fig_dir)
    H, Fn, S = aggregate(res)
    tasks = sorted(Fn.task.unique()); protos = [p for p in ('frozen', 'constrained', 'released', 'released_tonic', 'constrained_tonic') if p in set(Fn.protocol)]
    with plt.rc_context(F.PAPER_RC):
        fig, axs = plt.subplots(len(tasks), len(protos), figsize=(2.5 * len(protos), 2.1 * len(tasks)), squeeze=False, sharey=True)
        for r, task in enumerate(tasks):
            for c, proto in enumerate(protos):
                ax = axs[r, c]
                for cond in TYPE_ORDER:
                    a = Fn[(Fn.task == task) & (Fn.protocol == proto) & (Fn.condition == cond)]
                    if len(a) == 0: continue
                    comp = a.composition.iloc[0]; m = a[[f'lag{L}' for L in range(12)]].mean(); s = a[[f'lag{L}' for L in range(12)]].sem()
                    ax.errorbar(range(12), m.values, s.values, color=F.COMP_COL[comp], lw=1.1, capsize=1.5, label=F.STYLE_LABEL[comp])
                ax.axhline(0.5, color='#555555', lw=0.8, ls=(0, (1.5, 1.5))); ax.set_title(f'{F.PAIR_LABEL[STAGE1_OF3[task]].split(" (")[0]} — {proto}', fontsize=7)
                if r == len(tasks) - 1: ax.set_xlabel('trials since rule switch')
            axs[r, 0].set_ylabel('accuracy')
        axs[0, 0].legend(frameon=False, fontsize=5.5)
        fig.subplots_adjust(hspace=0.5, wspace=0.25); F._save(fig, 'stage3_switch_curves')
        fig, axs = plt.subplots(len(tasks), len(protos), figsize=(2.5 * len(protos), 2.1 * len(tasks)), squeeze=False, sharey=True)
        for r, task in enumerate(tasks):
            for c, proto in enumerate(protos):
                ax = axs[r, c]; rng = np.random.default_rng(7); labs = []
                for i, cond in enumerate(TYPE_ORDER):
                    a = Fn[(Fn.task == task) & (Fn.protocol == proto) & (Fn.condition == cond)]
                    if len(a) == 0: labs.append(''); continue
                    F._swarm(ax, i, a.acc.to_numpy(float), rng, F.GREY_FILL); labs.append(F.STYLE_LABEL[a.composition.iloc[0]])
                ax.axhline(0.5, color='#555555', lw=0.8, ls=(0, (1.5, 1.5))); ax.set_ylim(0.4, 1.0)
                ax.set_xticks(range(len(TYPE_ORDER))); ax.set_xticklabels(labs, rotation=60, ha='right'); ax.tick_params(axis='x', length=0)
                ax.set_title(f'{F.PAIR_LABEL[STAGE1_OF3[task]].split(" (")[0]} — {proto}', fontsize=7)
            axs[r, 0].set_ylabel('overall accuracy')
        fig.subplots_adjust(hspace=0.9, wspace=0.25); F._save(fig, 'stage3_final_acc')
        fig, axs = plt.subplots(len(tasks), len(protos), figsize=(2.5 * len(protos), 2.1 * len(tasks)), squeeze=False, sharey=True)
        for r, task in enumerate(tasks):
            for c, proto in enumerate(protos):
                ax = axs[r, c]
                for cond in TYPE_ORDER:
                    a = H[(H.task == task) & (H.protocol == proto) & (H.condition == cond)]
                    if len(a) == 0: continue
                    comp = a.composition.iloc[0]; g = a.groupby('trials'); m, s = g.acc.mean(), g.acc.sem()
                    ax.plot(m.index, m.values, color=F.COMP_COL[comp], lw=1.1, label=F.STYLE_LABEL[comp]); ax.fill_between(m.index, m - s, m + s, color=F.COMP_COL[comp], alpha=0.2, lw=0)
                ax.axhline(0.5, color='#555555', lw=0.8, ls=(0, (1.5, 1.5))); ax.set_title(f'{F.PAIR_LABEL[STAGE1_OF3[task]].split(" (")[0]} — {proto}', fontsize=7)
                if r == len(tasks) - 1: ax.set_xlabel('Stage 3 training trials')
            axs[r, 0].set_ylabel('overall accuracy')
        axs[0, 0].legend(frameon=False, fontsize=5.5)
        fig.subplots_adjust(hspace=0.5, wspace=0.25); F._save(fig, 'stage3_learning')
    pd.set_option('display.width', 250)
    print(S[['task', 'protocol', 'condition', 'acc_mean', 'acc_sem', 'acc_lag0_mean', 'acc_lag1_mean', 'acc_lag2_mean', 'acc_lag3_5_mean', 'acc_lag6_11_mean']].round(3).to_string())
    return S


if __name__ == '__main__':
    main(*sys.argv[1:])
