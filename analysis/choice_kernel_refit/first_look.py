"""First look at the per-task choice-kernel weights (output of refit.py): how they compare with the activity version, how repeatable
they are, how much per-task kernels improve held-out prediction, and a first rule-based count of three groups
(same side in both tasks / differs between tasks / not selective), defined on trial half A and checked on half B.

    python -m analysis.choice_kernel_refit.first_look
"""
import os, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
CACHE = os.path.join(ROOT, 'analysis', 'notebooks', 'scratch_choice_clusters_cache', '')
fig_dir = os.path.join(ROOT, 'figures', 'scratch', 'choice_clusters', '')
rcParams['font.family'] = 'Arial'; rcParams['axes.spines.right'] = False; rcParams['axes.spines.top'] = False
INK, MUTED = '#222222', '#8A8A8A'; GCOL = {'same side in both tasks': '#2a78d6', 'differs between tasks': '#eb6834', 'not selective': '#B8B8B8'}


def load():
    F = pd.read_csv(CACHE + 'four_numbers.csv'); rows = []
    for f in sorted(glob.glob(CACHE + 'kernel_refit/*.npz')):
        z = np.load(f, allow_pickle=True); d = pd.DataFrame({'sid': str(z['sid']), 'col': z['cols']})
        for h in ('train', 'A', 'B'):
            V = z[f'four_{h}']; d[f'w1_{h}'] = V[:, 1] - V[:, 0]; d[f'w2_{h}'] = V[:, 3] - V[:, 2]
        d['gain'] = z['fde_pertask_both'] - z['fde_pooled_both']; d['fde_stored'] = z['fde_stored_both']; d['fde_pooled'] = z['fde_pooled_both']; d['fde_pertask'] = z['fde_pertask_both']
        d['seconds'] = float(sum(z[k] for k in z.files if k.startswith('time_'))); rows.append(d)
    D = pd.concat(rows, ignore_index=True)
    for h in ('A', 'B', 'all'):
        a = F[F.half == h][['sid', 'col', 'sel1', 'sel2', 'se1', 'se2']].rename(columns=lambda c: c if c in ('sid', 'col') else f'{c}_{h}'); D = D.merge(a, on=['sid', 'col'], how='left')
    return D


def three_groups(s1, s2, n1, n2, z=1.96):
    """same side in both tasks: selective in both, same sign; differs: selective in at least one task and not 'same'
    (one task only, or opposite sides); not selective: neither. n1, n2 = noise SD of the two selectivities."""
    a, b = np.abs(s1) > z * n1, np.abs(s2) > z * n2; same = a & b & (np.sign(s1) == np.sign(s2))
    return np.where(same, 'same side in both tasks', np.where(a | b, 'differs between tasks', 'not selective'))


if __name__ == '__main__':
    D = load(); pd.set_option('display.width', 250)
    # noise of a weight-based selectivity: from the difference between the two half fits, per session and task
    for c in (1, 2): D[f'wn{c}'] = D.groupby('sid').apply(lambda g: pd.Series((g[f'w{c}_A'] - g[f'w{c}_B']).std() / np.sqrt(2), index=g.index)).reset_index(level=0, drop=True)
    D['g_w_A'] = three_groups(D.w1_A, D.w2_A, D.wn1, D.wn2); D['g_w_B'] = three_groups(D.w1_B, D.w2_B, D.wn1, D.wn2)
    D['g_a_A'] = three_groups(D.sel1_A, D.sel2_A, D.se1_A, D.se2_A); D['g_a_B'] = three_groups(D.sel1_B, D.sel2_B, D.se1_B, D.se2_B)
    D['flip_w'] = (np.abs(D.w1_A) > 1.96 * D.wn1) & (np.abs(D.w2_A) > 1.96 * D.wn2) & (np.sign(D.w1_A) != np.sign(D.w2_A))
    D.to_csv(CACHE + 'kernel_refit/pilot_table.csv', index=False)
    print(f'{len(D)} choice neurons, {D.sid.nunique()} sessions; seconds per session: ' + ', '.join(f'{s} {v:.0f}' for s, v in D.groupby('sid').seconds.first().items()))
    for tag, name in (('w', 'GLM weights'), ('a', 'activity')):
        T = pd.DataFrame({'share on half A': D[f'g_{tag}_A'].value_counts(normalize=True), 'same group on half B': D.groupby(f'g_{tag}_A').apply(lambda g: (g[f'g_{tag}_B'] == g[f'g_{tag}_A']).mean()),
                          'by chance': D[f'g_{tag}_B'].value_counts(normalize=True), 'held-out gain from per-task kernels': D.groupby(f'g_{tag}_A').gain.median()}).reindex(list(GCOL))
        print(f'\nthree groups by rule, from {name}:'); print(T.round(3).to_string())
    print('\nsame neuron, group from weights (rows) vs from activity (columns), half A:'); print(pd.crosstab(D.g_w_A, D.g_a_A).reindex(index=list(GCOL), columns=list(GCOL)).to_string())
    print(f'opposite sides in the two tasks (weights, half A): {int(D.flip_w.sum())} neurons ({100 * D.flip_w.mean():.1f}%)')

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4))
    ax = axes[0]; lim = float(np.quantile(np.abs(D[['w1_A', 'w2_A']].values), .995))
    for g, col in list(GCOL.items())[::-1]: m = D.g_w_A == g; ax.scatter(D.w1_A[m], D.w2_A[m], s=3, color=col, alpha=0.7, lw=0, label=f'{g} ({100 * m.mean():.0f}%)', rasterized=True)
    ax.axhline(0, color=INK, lw=0.4); ax.axvline(0, color=INK, lw=0.4); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect('equal')
    ax.set_xlabel('choice weight, visual task\n(right minus left, log rate)', fontsize=6); ax.set_ylabel('choice weight, audio task', fontsize=6); ax.set_title('per-task GLM choice weights', fontsize=7)
    h, l = ax.get_legend_handles_labels(); ax.legend(h[::-1], l[::-1], frameon=False, fontsize=5, loc='upper center', bbox_to_anchor=(0.5, -0.32), markerscale=1.8, handletextpad=0.2)
    ax = axes[1]
    for c, col, name in ((1, '#2a78d6', 'visual'), (2, '#eb6834', 'audio')):
        ax.scatter(D[f'sel{c}_all'], D[f'w{c}_train'], s=3, color=col, alpha=0.5, lw=0, rasterized=True, label=f'{name}: r = {np.corrcoef(D[f"sel{c}_all"], D[f"w{c}_train"])[0, 1]:.2f}')
    ax.axhline(0, color=INK, lw=0.4); ax.axvline(0, color=INK, lw=0.4); ax.set_xlabel('choice selectivity from activity\n(right minus left, in SDs)', fontsize=6); ax.set_ylabel('choice weight (log rate)', fontsize=6)
    ax.set_title('weights against activity, same neurons', fontsize=7); ax.legend(frameon=False, fontsize=5.5, loc='upper left', markerscale=1.8, handletextpad=0.2)
    ax = axes[2]; b = np.linspace(-0.05, 0.1, 46); ax.hist(np.clip(D.gain, b[0], b[-1]), bins=b, color=MUTED); ax.axvline(0, color=INK, lw=0.6)
    ax.set_xlabel('gain in held-out deviance explained\nfrom separate kernels per task', fontsize=6); ax.set_ylabel('neurons', fontsize=6); ax.set_title(f'median {D.gain.median():+.3f}; {100 * (D.gain > 0.01).mean():.0f}% gain more than 0.01', fontsize=7)
    for ax in axes: ax.tick_params(labelsize=6, width=0.5, length=2)
    plt.tight_layout(); plt.savefig(fig_dir + 'kernel_refit_first_look.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
    os.makedirs(fig_dir + 'preview', exist_ok=True); plt.savefig(fig_dir + 'preview/kernel_refit_first_look.png', dpi=220, bbox_inches='tight', facecolor='white', edgecolor='none')
