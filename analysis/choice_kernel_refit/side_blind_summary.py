"""Summary of side_blind.py: what the choice kernels of lesion-defined choice neurons actually carry.
    python -m analysis.choice_kernel_refit.side_blind_summary"""
import os, numpy as np, pandas as pd
from analysis.choice_kernel_refit.refit import OUT
T = pd.read_csv(OUT + 'side_blind_table.csv').drop(columns=['g_w_A', 'g_a_A', 'w1_train', 'w2_train'], errors='ignore').merge(pd.read_csv(OUT + 'pilot_table.csv')[['sid', 'col', 'g_w_A', 'g_a_A', 'w1_train', 'w2_train']], on=['sid', 'col'])
pd.set_option('display.width', 250)
T['loss_total'] = T.fde_side - T.fde_none; T['from_side_blind'] = T.fde_side_blind - T.fde_none; T['needs_side'] = T.fde_side - T.fde_side_blind; T['needs_task'] = T.fde_task - T.fde_side
T['stored_delta_choice'] = T.stored_delta_choice_spatial.clip(lower=0) + T.stored_delta_turn_onset.clip(lower=0)
print(len(T), 'neurons. medians of held-out deviance explained:'); print(T[['fde_stored_full', 'fde_none', 'fde_side_blind', 'fde_side', 'fde_task', 'stored_delta_choice', 'loss_total', 'from_side_blind', 'needs_side', 'needs_task']].median().round(4).to_string())
print('per session:'); print(T.groupby('sid')[['fde_stored_full', 'fde_none', 'fde_side_blind', 'fde_side', 'fde_task']].median().round(3).to_string())
print('\nstored unique choice contribution: quantiles', T.stored_delta_choice.quantile([0, .05, .25, .5, .75, .95]).round(4).to_dict())
print('  of which choice x position', round(T.stored_delta_choice_spatial.clip(lower=0).median(), 4), ', turn onset', round(T.stored_delta_turn_onset.clip(lower=0).median(), 4))
G = T.groupby('g_w_A').agg(n=('col', 'size'), stored_delta_choice=('stored_delta_choice', 'median'), loss_when_choice_kernels_removed=('loss_total', 'median'), recovered_by_side_blind=('from_side_blind', 'median'),
                           needs_side=('needs_side', 'median'), needs_task=('needs_task', 'median'), share_needs_side_gt_0p01=('needs_side', lambda s: (s > .01).mean()), share_needs_task_gt_0p01=('needs_task', lambda s: (s > .01).mean()))
print('\nby rule-based group from weights (half A):'); print(G.round(3).T.to_string())
T['share_side_blind'] = (T.from_side_blind / T.loss_total).where(T.loss_total > 0.01)
print('\nshare of the choice-kernel contribution that a side-blind kernel recovers (neurons with loss > 0.01):'); print(T.groupby('g_w_A').share_side_blind.agg(['median', 'count']).round(2).to_string()); print('all:', round(T.share_side_blind.median(), 2), int(T.share_side_blind.notna().sum()))
print('\nall neurons: needs_side > 0.01 in %.0f%%, > 0.03 in %.0f%%; loss_total > 0.01 in %.0f%%' % (100 * (T.needs_side > .01).mean(), 100 * (T.needs_side > .03).mean(), 100 * (T.loss_total > .01).mean()))
ns = T[T.g_w_A == 'not selective']; print('"not selective": needs_side > 0.01 in %.0f%%; loss_total > 0.01 in %.0f%%; side-blind gain > 0.01 in %.0f%%' % (100 * (ns.needs_side > .01).mean(), 100 * (ns.loss_total > .01).mean(), 100 * (ns.from_side_blind > .01).mean()))
T.to_csv(OUT + 'side_blind_table.csv', index=False)

import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams['font.family'] = 'Arial'; rcParams['axes.spines.right'] = False; rcParams['axes.spines.top'] = False
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')); fig_dir = os.path.join(ROOT, 'figures', 'scratch', 'choice_clusters', '')
INK = '#222222'; PART = {'same on left and right trials': ('from_side_blind', '#B8B8B8'), 'needs the side': ('needs_side', '#2a78d6'), 'needs the task as well': ('needs_task', '#eb6834')}
order = ['same side in both tasks', 'differs between tasks', 'not selective']
fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.4))
ax = axes[0]; bottom = np.zeros(len(order))
for lab, (col, c) in PART.items():
    v = T.groupby('g_w_A')[col].mean().reindex(order).values; ax.bar(range(len(order)), v, 0.6, bottom=bottom, color=c, label=lab, edgecolor='white', linewidth=1.0); bottom += v
ax.set_xticks(range(len(order))); ax.set_xticklabels([f'{o}\n(n = {int((T.g_w_A == o).sum())})'.replace(' in both', '\nin both').replace(' between', '\nbetween') for o in order], fontsize=5.5)
ax.set_ylabel('held-out deviance explained\nby the choice kernels (mean)', fontsize=6); ax.legend(frameon=False, fontsize=5.5, loc='upper right'); ax.set_title('what the choice kernels carry', fontsize=7)
ax = axes[1]; a = (T.w1_train.abs() + T.w2_train.abs()) / 2
ax.scatter(a, T.needs_side, s=3, color='#8A8A8A', alpha=0.6, lw=0, rasterized=True); ax.axhline(0, color=INK, lw=0.4); ax.axhline(0.01, color=INK, lw=0.5, ls='--')
ax.set_xlabel('|right minus left|, averaged over the run\n(the number plotted before)', fontsize=6); ax.set_ylabel('gain from separate left / right kernels\n(held-out deviance explained)', fontsize=6); ax.set_title('side dependence the average misses', fontsize=7)
for ax in axes: ax.tick_params(labelsize=6, width=0.5, length=2)
plt.tight_layout(); plt.savefig(fig_dir + 'choice_kernels_side_blind.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.savefig(fig_dir + 'preview/choice_kernels_side_blind.png', dpi=220, bbox_inches='tight', facecolor='white', edgecolor='none')
lo = a < a.quantile(.25); print('\nneurons in the lowest quarter of |average right minus left|: gain from separate left / right kernels > 0.01 in %.0f%%, median %.3f' % (100 * (T.needs_side[lo] > .01).mean(), T.needs_side[lo].median()))
print('mean parts by group:'); print(T.groupby('g_w_A')[['from_side_blind', 'needs_side', 'needs_task']].mean().reindex(order).round(3).to_string())
