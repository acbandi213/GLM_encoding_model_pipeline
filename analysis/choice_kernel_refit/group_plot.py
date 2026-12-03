"""Every neuron in its group (output of transfer.py).
Left: the two numbers the groups come from. Right: each neuron's left / right difference kernel along the maze in the two tasks.
    python -m analysis.choice_kernel_refit.group_plot"""
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.colors import LinearSegmentedColormap
from analysis.choice_kernel_refit.refit import OUT, ROOT
rcParams['font.family'] = 'Arial'; rcParams['axes.spines.right'] = False; rcParams['axes.spines.top'] = False
fig_dir = os.path.join(ROOT, 'figures', 'scratch', 'choice_clusters', ''); INK = '#222222'
GCOL = {'same preference in both tasks': '#2a78d6', 'one task only': '#eda100', 'both tasks, unrelated pattern': '#1baf7a', 'opposite preference': '#e34948', 'no side preference': '#B8B8B8'}
DIV = LinearSegmentedColormap.from_list('div', ['#184f95', '#86b6ef', '#f1f1f1', '#f3a27f', '#b2401a'])

T = pd.read_csv(OUT + 'transfer_table.csv'); T['agreement'] = (T.transfer - T.flipped) / 2
K = {}
for sid in T.sid.unique():
    z = np.load(OUT + f'diff_kernels_{sid}.npz'); K.update({(sid, int(c)): (v, a) for c, v, a in zip(z['cols'], z['visual'], z['audio'])})
V = np.array([K[(s, c)][0][:30] for s, c in zip(T.sid, T.col)]); A = np.array([K[(s, c)][1][:30] for s, c in zip(T.sid, T.col)])
# one sign per neuron: 'preferred side' = the side favoured where the neuron's difference is largest (either task)
both = np.column_stack([V, A]); peak = np.abs(both).argmax(1); sgn = np.sign(both[np.arange(len(both)), peak]); scale = float(np.quantile(np.abs(both), .98)); Vn, An = V * sgn[:, None] / scale, A * sgn[:, None] / scale   # ONE colour scale for all neurons, so weak neurons look pale

fig = plt.figure(figsize=(7.4, 3.6)); gs = fig.add_gridspec(1, 4, width_ratios=[3.2, 0.12, 1.5, 1.5], wspace=0.12)
ax = fig.add_subplot(gs[0]); xl = (-0.04, float(T.within.quantile(.995))); yl = (float(T.agreement.quantile(.003)), float(T.agreement.quantile(.997)))
for g, c in list(GCOL.items())[::-1]:
    m = T.group == g; ax.scatter(T.within[m].clip(*xl), T.agreement[m].clip(*yl), s=5, color=c, alpha=0.75, lw=0, label=f'{g} ({m.sum()}, {100 * m.mean():.0f}%)', rasterized=True)
ax.axhline(0, color=INK, lw=0.4); ax.axvline(0, color=INK, lw=0.4); ax.set_xlim(*xl); ax.set_ylim(*yl); ax.tick_params(labelsize=6, width=0.5, length=2)
ax.set_xlabel('side preference inside a task\n(held-out gain from a left / right kernel, mean of the two tasks)', fontsize=6)
ax.set_ylabel('agreement between tasks\n(opposite  ←  0  →  same preference)', fontsize=6)
h, l = ax.get_legend_handles_labels(); ax.legend(h[::-1], l[::-1], frameon=False, fontsize=5.5, loc='upper left', markerscale=1.6, handletextpad=0.2); ax.set_title(f'{len(T)} choice neurons, {T.sid.nunique()} sessions', fontsize=7)

order = np.concatenate([np.flatnonzero((T.group == g).values)[np.argsort(np.abs(np.column_stack([Vn, An])[(T.group == g).values]).argmax(1) % 30)] for g in GCOL])
strip = fig.add_subplot(gs[1]); strip.imshow(np.array([matplotlib.colors.to_rgb(GCOL[g]) for g in T.group.values[order]])[:, None, :], aspect='auto', interpolation='nearest'); strip.set_xticks([]); strip.set_yticks([])
for sp in strip.spines.values(): sp.set_visible(False)
for j, (M, name) in enumerate(((Vn, 'visual task'), (An, 'audio task'))):
    a = fig.add_subplot(gs[2 + j]); im = a.imshow(M[order], aspect='auto', cmap=DIV, vmin=-1, vmax=1, interpolation='nearest', extent=(0, 1, len(order), 0)); a.set_yticks([]); a.set_title(name, fontsize=7)
    a.set_xticks([0.02, 0.98]); a.set_xticklabels(['start', 'turn'], fontsize=6); [t.set_ha(h) for t, h in zip(a.get_xticklabels(), ('left', 'right'))]; a.tick_params(width=0.5, length=2); a.set_xlabel('position in the maze', fontsize=6)
    for b in np.cumsum([(T.group == g).sum() for g in GCOL])[:-1]: a.axhline(b, color='white', lw=1.2)
cb = fig.colorbar(im, ax=fig.axes[2:], fraction=0.035, pad=0.03); cb.set_ticks([-1, 0, 1]); cb.set_ticklabels(['other side', 'no difference', 'preferred side'], fontsize=5.5); cb.set_label('left / right difference in log rate (same scale for every neuron)', fontsize=5.5); cb.outline.set_visible(False)
fig.text(0.72, 0.965, 'left / right difference along the maze, one row per neuron', ha='center', fontsize=6.5)
plt.savefig(fig_dir + 'neurons_by_group.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.savefig(fig_dir + 'preview/neurons_by_group.png', dpi=220, bbox_inches='tight', facecolor='white', edgecolor='none')
print(T.groupby('group')[['within', 'agreement']].median().round(3).to_string())
