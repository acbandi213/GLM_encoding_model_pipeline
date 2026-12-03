# Cosyne Fig 3 with intermediate-snCCGP (Int) removals: two versions of the figure of the cell above.
#   'cosyne_fig3_int'     random, TI, Int, TD. Int = the same number of random Int neurons as the class holds
#                         (mean of the removal size-matched to TI and the one size-matched to TD, as for "− random").
#   'cosyne_fig3_ladder'  random, then the four snCCGP quartiles: TD, Int-low, Int-high, TI (every neuron of the quartile).
# Plotting only: reads results/sessions.csv (run_main; the random, TI and TD dots are those of the cell above) and
# results/sessions_int.csv (run_int). This file is the source of the notebook cell; it also runs alone:
#     python -m analysis.xor_removal.cosyne_fig3_int

# ── settings: change here ─────────────────────────────────────────────────────────────────────────
C = {'all': '#777777', 'rand': '#D9B449', 'TI': '#2186B5', 'TD': '#121313', 'Int': '#8C8C8C', 'IntLo': '#7A7A7A', 'IntHi': '#8FB8D4'}
LABEL = {'rand': '− random', 'TI': '− TI', 'TD': '− TD', 'Int': '− Int', 'IntLo': '− Int low', 'IntHi': '− Int high'}
VERSIONS = {'cosyne_fig3_int': ('rand', 'TI', 'Int', 'TD'),                    # figure name -> removals, left to right
            'cosyne_fig3_ladder': ('rand', 'TD', 'IntLo', 'IntHi', 'TI')}
YLIM_ACC,   YTICKS_ACC   = (0.35, 1.02), [0.5, 0.75, 1.0]                      # left panels (all neurons), both species
YLIM_DELTA, YTICKS_DELTA = (-0.25, 0.25), [-0.2, 0, 0.2]                       # change panels: every panel, both species, both versions; sessions outside are cut off (counted below)
ROW_H, HEADER_H = 1.25, 0.20                                                   # inches: height of one row, band for the headers
AX_H, AX_BOTTOM = 0.78, 0.36                                                   # inches: axes height and distance from the bottom of the row
LEFT_PAD, W_ALL = 0.40, 0.62                                                   # inches: left margin, width of the "All neurons" panel
GAP_ALL, W_COL, GAP_DELTA, W_LEGEND = 0.46, 0.14, 0.17, 0.62                   # inches: space before the change panels, width per removal within a panel, space between panels, legend column on the right
DOT, DOT_ALPHA  = 3, 0.55                                                      # session dots: area (pt^2) and opacity
HEADERS = ('All neurons', 'Change after removal')
TICK_FS = 5.5                                                                  # x tick labels and the 'choice' bracket
EXTS = ('pdf', 'svg', 'png')
# ──────────────────────────────────────────────────────────────────────────────────────────────────
import os
import matplotlib
if 'get_ipython' not in globals():
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import wilcoxon
from analysis.xor_removal.lib import paths as P

fig_dir = P.FIGURES + '/'
SPECIES = {'mouse': 'Mouse', 'fef': 'Macaque'}
MEASURE = {'within': 'pipe_within', 'across': 'pipe_across', 'xor': 'acc_xor'}       # columns of the saved session tables
GROUPS = (('within', 'within', False), ('across', 'across', True), ('xor', 'XOR', True))                  # measure, label, filled marker
STYLE = {'font.family': 'Arial', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'font.size': 6.5, 'axes.labelsize': 6.5,
         'xtick.labelsize': 6.5, 'ytick.labelsize': 6, 'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6,
         'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.spines.right': False, 'axes.spines.top': False, 'legend.frameon': False}
stars = lambda p: '***' if p < .001 else ('**' if p < .01 else ('*' if p < .05 else 'ns'))


def load(tag):
    """{measure: dict(full = accuracy of the whole group per session,
                      d = sessions x removal, change from the whole group,
                      c = sessions x removal, difference from the size-matched random removal)}.
    TI, TD and the two random removals come from results/sessions.csv exactly as in the cell above; the Int removals from
    results/sessions_int.csv (row-matched differences). A session without a removal has NaN there."""
    S = pd.read_csv(os.path.join(P.RESULTS, 'sessions.csv')); S = S[(S.trials == 'all') & (S.tag == tag)]
    I = pd.read_csv(os.path.join(P.RESULTS, 'sessions_int.csv')); I = I[I.tag == tag]
    out = {}
    for m, col in MEASURE.items():
        w = S.pivot(index='sid', columns='set', values=col)[['full', '-TI', '-TD', '-rTI', '-rTD']]
        assert not w.isna().any().any(), f'{tag}: a saved value is missing'
        dI = I.pivot(index='sid', columns='set', values='d_full_' + col).reindex(w.index)
        cI = I.pivot(index='sid', columns='set', values='d_ctrl_' + col).reindex(w.index)
        d = pd.DataFrame({'TI': w['-TI'] - w['full'], 'TD': w['-TD'] - w['full'], 'Int': dI[['-IntTI', '-IntTD']].mean(1),
                          'IntLo': dI['-IntLo'], 'IntHi': dI['-IntHi'], 'rand2': (w[['-rTI', '-rTD']].mean(1) - w['full'])})
        d['rand4'] = pd.concat([w['-rTI'] - w['full'], w['-rTD'] - w['full'], dI['-rIntLo'], dI['-rIntHi']], axis=1).mean(1)
        c = pd.DataFrame({'TI': w['-TI'] - w['-rTI'], 'TD': w['-TD'] - w['-rTD'], 'Int': cI[['-IntTI', '-IntTD']].mean(1),
                          'IntLo': cI['-IntLo'], 'IntHi': cI['-IntHi']})
        out[m] = dict(full=w['full'], d=d, c=c)
    return out


def change(W, m, k, cols):
    """Per session: change from the whole group after removal k. '− random' is the mean of the size-matched random
    removals of the classes in the figure (two in the Int version, four in the ladder)."""
    v = W[m]['d']['rand4' if 'IntLo' in cols else 'rand2'] if k == 'rand' else W[m]['d'][k]
    return v.dropna()


def _dots(ax, x, v, color, filled, rng, width=.22, clip=False):
    ax.scatter(x + rng.uniform(-width, width, len(v)), v, s=DOT, color=color, facecolor=color if filled else 'white', alpha=DOT_ALPHA, lw=.4, zorder=2, clip_on=clip)
    ax.errorbar(x, np.mean(v), yerr=np.std(v, ddof=1) / np.sqrt(len(v)), fmt='_', color='k', ms=5.5, mew=1.1, capsize=0, elinewidth=.8, zorder=3)


def _choice_bracket(ax, x0, x1, y=-.235):
    tr = ax.get_xaxis_transform()
    ax.plot([x0, x1], [y, y], color='k', lw=.5, transform=tr, clip_on=False)
    ax.text((x0 + x1) / 2, y - .03, 'choice', transform=tr, ha='center', va='top', fontsize=TICK_FS)


def all_panel(ax, W):
    """Whole population: choice within and across task, and XOR. One dot per session, mean ± SEM."""
    rng = np.random.default_rng(0); xs = (0, 1.35, 2.75)
    for x, (m, lab, filled) in zip(xs, GROUPS):
        _dots(ax, x, W[m]['full'].to_numpy(), C['all'], filled, rng)
    ax.axhline(.5, color='#555555', lw=.6, ls=':', zorder=0)
    ax.set_xticks(xs); ax.set_xticklabels([g[1] for g in GROUPS], fontsize=TICK_FS); ax.set_xlim(-.5, 3.2)
    _choice_bracket(ax, xs[0] - .45, xs[1] + .45)
    ax.set_ylim(*YLIM_ACC); ax.set_yticks(YTICKS_ACC); ax.set_ylabel('Decoding acc.')


def delta_panel(ax, W, m, label, filled, first, cols):
    """One decoded variable: change from the whole population after each removal.
    Stars: the removal against its own size-matched random removal (paired Wilcoxon)."""
    rng = np.random.default_rng(1 + list(MEASURE).index(m))
    for j, k in enumerate(cols):
        _dots(ax, j, change(W, m, k, cols).to_numpy(), C[k], filled, rng, clip=True)
        if k != 'rand':
            ax.text(j, 1.01, stars(wilcoxon(W[m]['c'][k].dropna()).pvalue), transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=4.5 if len(cols) > 4 else 5, color=C[k])
    ax.axhline(0, color='k', lw=.6, ls='--', zorder=0)
    ax.set_xticks([(len(cols) - 1) / 2]); ax.set_xticklabels([label], fontsize=TICK_FS); ax.tick_params(axis='x', length=0, pad=6); ax.set_xlim(-.7, len(cols) - .3)
    ax.set_ylim(*YLIM_DELTA); ax.set_yticks(YTICKS_DELTA)
    if first:
        ax.set_ylabel('Δ decoding acc.')
    else:
        ax.set_yticklabels([])


def figure(name):
    cols = VERSIONS[name]; w_delta = W_COL * len(cols)
    fig_w = LEFT_PAD + W_ALL + GAP_ALL + 3 * w_delta + 2 * GAP_DELTA + W_LEGEND
    fig_h = 2 * ROW_H + HEADER_H; x_delta = LEFT_PAD + W_ALL + GAP_ALL
    fig = plt.figure(figsize=(fig_w, fig_h))
    for r, tag in enumerate(('mouse', 'fef')):
        W = load(tag); y0 = (1 - r) * ROW_H + AX_BOTTOM
        ax = fig.add_axes([LEFT_PAD / fig_w, y0 / fig_h, W_ALL / fig_w, AX_H / fig_h]); all_panel(ax, W)
        ax.text(-.62, 1.12, SPECIES[tag], transform=ax.transAxes, fontsize=6.5, fontweight='bold', ha='left', va='bottom')
        for i, (m, label, filled) in enumerate(GROUPS):
            ax = fig.add_axes([(x_delta + i * (w_delta + GAP_DELTA)) / fig_w, y0 / fig_h, w_delta / fig_w, AX_H / fig_h])
            delta_panel(ax, W, m, label, filled, first=(i == 0), cols=cols)
            if i == 0:                                                   # 'choice' under the within and across panels
                span = len(cols) + .4
                _choice_bracket(ax, -.5, len(cols) - .3 + (GAP_DELTA + w_delta) / w_delta * span - .2)
    h = [Line2D([], [], marker='o', ls='', color=C[k], ms=3, label=LABEL[k]) for k in cols]
    fig.legend(handles=h, loc='center left', bbox_to_anchor=((fig_w - W_LEGEND + .03) / fig_w, (ROW_H + AX_BOTTOM + AX_H / 2) / fig_h),
               fontsize=5.5, handletextpad=.1, labelspacing=.35, borderpad=0, borderaxespad=0)
    for xm, head in zip((LEFT_PAD + W_ALL / 2, x_delta + (3 * w_delta + 2 * GAP_DELTA) / 2), HEADERS):
        fig.text(xm / fig_w, (2 * ROW_H + 0.05) / fig_h, head, ha='center', va='bottom', fontsize=7)
    for ext in EXTS:
        plt.savefig(fig_dir + f'{name}.{ext}', facecolor='white', edgecolor='none', dpi=600)
    plt.show()
    return fig


def numbers(name):
    """Per species, variable and removal: n sessions, mean ± SEM of the change from the whole group, the difference from the
    size-matched random removal with its paired Wilcoxon test, sessions below zero, and sessions outside the y-axis."""
    cols = VERSIONS[name]; rows = []
    for tag, sp in SPECIES.items():
        W = load(tag)
        for m, label, _ in GROUPS:
            for k in cols:
                d = change(W, m, k, cols)
                r = dict(figure=name, species=sp, variable=label, removal=LABEL[k], n_sessions=len(d), change_mean=d.mean(), change_sem=d.sem(),
                         off_axis=int(((d < YLIM_DELTA[0]) | (d > YLIM_DELTA[1])).sum()))
                if k != 'rand':
                    c = W[m]['c'][k].dropna(); t = wilcoxon(c)
                    r.update(vs_random_mean=c.mean(), vs_random_sem=c.sem(), vs_random_p=t.pvalue, vs_random_stars=stars(t.pvalue), sessions_below_random=f'{int((c < 0).sum())}/{len(c)}')
                rows.append(r)
    return pd.DataFrame(rows)


def removed():
    """Mean number of neurons each Int removal takes out, per species (TI and TD for reference)."""
    I = pd.read_csv(os.path.join(P.RESULTS, 'sessions_int.csv'))
    t = I.groupby(['tag', 'set']).agg(sessions=('sid', 'nunique'), n_removed=('n_removed', 'mean'), n_group=('n_group', 'mean'), n_TI=('n_ti', 'mean'), n_TD=('n_td', 'mean'), n_Int=('n_int', 'mean'))
    return t.loc[[(g, s) for g in SPECIES for s in ('-IntTI', '-IntTD', '-IntLo', '-IntHi')]].round(1)


show = display if 'display' in globals() else print
with plt.rc_context(STYLE):
    figure('cosyne_fig3_int')
NUM_INT = numbers('cosyne_fig3_int'); show(NUM_INT.round(4)); show(removed())
