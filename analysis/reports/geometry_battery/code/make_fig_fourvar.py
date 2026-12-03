"""Figure 10: CI vs CD across all four task variables — CCGP and shattering.

Design (c) per session (context x stimulus x choice) is the only design containing all
four variables at once, since outcome = XOR(stimulus, choice) lives in it.
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/figures/geometry'

d8c = pd.read_csv(os.path.join(HERE, 'battery_d8c_persession.csv'))


def get_d8c(subpop, meas, epoch='choice', floor=2):
    s = d8c[(d8c.subpop == subpop) & (d8c.epoch == epoch)
            & (d8c.floor == floor) & (~d8c.shuffled)]
    return s.groupby('sid')[meas].mean()


def plot_ci_vs_cd_grid(getter, epoch='choice', floor=2, figsize=(9.0, 3.8), dpi=800,
                       save_path=None):
    """2 x 5 grid: CCGP (top) and cross-validated decoding / SD (bottom)."""
    variables = [('choice', 'Choice'), ('outcome', 'Outcome'),
                 ('stimulus', 'Stimulus'), ('context', 'Context')]
    rows = [('ccgp_', 'CCGP', [f'ccgp_{v}' for v, _ in variables] + [None]),
            ('dec_',  'Decoding acc.', [f'dec_{v}' for v, _ in variables] + ['sd'])]

    fig, axes = plt.subplots(2, 5, figsize=figsize, dpi=dpi)

    for ri, (_, rowlab, meases) in enumerate(rows):
        for ci in range(5):
            ax = axes[ri, ci]
            meas = meases[ci]
            if meas is None:                      # top-right slot: mean CCGP over the 4
                a = np.mean([getter('CI_fm', f'ccgp_{v}', epoch, floor) for v, _ in variables], 0)
                b = np.mean([getter('CD_fm', f'ccgp_{v}', epoch, floor) for v, _ in variables], 0)
                j = pd.DataFrame({'CI': a, 'CD': b}).dropna()
                title = 'Mean over all four\n(no net difference)'
            else:
                j = pd.concat([getter('CI_fm', meas, epoch, floor),
                               getter('CD_fm', meas, epoch, floor)],
                              axis=1, keys=['CI', 'CD']).dropna()
                title = ('Shattering dim.\n(all 35 dichotomies)' if meas == 'sd'
                         else dict(variables)[meas.split('_', 1)[1]])

            x, y = j.CD.values, j.CI.values
            delta = y.mean() - x.mean()
            p = wilcoxon(y, x).pvalue

            ax.scatter(x, y, color='#333333', s=7, alpha=0.75, edgecolors='none', zorder=3)
            ax.plot([0, 1], [0, 1], color='k', lw=0.8, ls='--', alpha=0.6, zorder=2)
            ax.axhline(.5, color='#ddd', lw=.6, zorder=1)
            ax.axvline(.5, color='#ddd', lw=.6, zorder=1)

            sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'ns'))
            p_str = 'p < 0.001' if p < 0.001 else f'p = {p:.3g}'
            # place the annotation in the corner the points do NOT occupy
            above = delta >= 0
            ax.text(0.97 if above else 0.03, 0.03 if above else 0.97,
                    f'Δ = {delta:+.3f} {sig}\n{p_str}',
                    transform=ax.transAxes, ha='right' if above else 'left',
                    va='bottom' if above else 'top', fontsize=6)

            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.set_aspect('equal', adjustable='box')
            emph = meas is None or meas == 'sd'
            ax.set_title(title, fontsize=7, fontweight='bold' if emph else 'normal')
            if emph:
                for sp in ax.spines.values():
                    sp.set_edgecolor('#3c6ce8'); sp.set_linewidth(1.2)
            if ri == 1:
                ax.set_xlabel('CD units', fontsize=7)
            else:
                ax.set_xticklabels([])
            if ci == 0:
                ax.set_ylabel(f'{rowlab}\nCI units', fontsize=7)
            else:
                ax.set_yticklabels([])

    n = len(get_d8c('CI_fm', 'sd', epoch, floor))
    fig.suptitle(f'Design (c): context × stimulus × choice, per session · n + FDE-matched · '
                 f'{epoch} epoch · floor {floor} · n = {n} sessions',
                 fontsize=7.5, x=.01, ha='left', y=1.0)
    sns.despine(fig=fig)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', facecolor='white', edgecolor='none')
        print(f'Saved: {save_path}')
    return fig


fig = plot_ci_vs_cd_grid(get_d8c, save_path=os.path.join(FIG, 'geom_fig10_fourvar_grid.svg'))
plt.close(fig)

# summary table
print(f"\n{'measure':16s} {'CI':>7s} {'CD':>7s} {'delta':>8s} {'p':>9s}")
for meas in ['ccgp_choice', 'ccgp_outcome', 'ccgp_stimulus', 'ccgp_context',
             'dec_choice', 'dec_outcome', 'dec_stimulus', 'dec_context', 'sd']:
    j = pd.concat([get_d8c('CI_fm', meas), get_d8c('CD_fm', meas)],
                  axis=1, keys=['CI', 'CD']).dropna()
    print(f'{meas:16s} {j.CI.mean():7.3f} {j.CD.mean():7.3f} '
          f'{j.CI.mean()-j.CD.mean():+8.3f} {wilcoxon(j.CI, j.CD).pvalue:9.2g}')

print('\nshuffle nulls (CI_fm / CD_fm, choice epoch, floor 2):')
sh = d8c[(d8c.shuffled) & (d8c.epoch == 'choice') & (d8c.floor == 2)]
print(sh.groupby('subpop')[['ccgp_choice', 'ccgp_outcome', 'ccgp_stimulus', 'ccgp_context',
                            'dec_choice', 'dec_outcome', 'dec_stimulus', 'dec_context',
                            'sd']].mean().T.to_string(float_format='%.4f'))
