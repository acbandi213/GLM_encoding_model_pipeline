# Cosyne Fig 3: decoding accuracy of the whole population (choice within / across task, XOR), then the change in each
# after removing random, TI or TD neurons, one panel per decoded variable.
# Plotting only: reads analysis/xor_removal/results/sessions.csv (saved XOR-removal run); no decoder is rerun.
# This file is the source of the notebook cell of the same name; it also runs alone:
#     python -m analysis.xor_removal.cosyne_fig3

# ── settings: change here ─────────────────────────────────────────────────────────────────────────
C = {'all': '#777777', 'rand': '#D9B449', 'TI': '#2186B5', 'TD': '#121313'}
LABEL = {'rand': '− random', 'TI': '− TI', 'TD': '− TD'}
YLIM_ACC,   YTICKS_ACC   = (0.35, 1.02), [0.5, 0.75, 1.0]                      # left panels (all neurons), both species
YLIM_DELTA, YTICKS_DELTA = (-0.25, 0.25), [-0.2, 0, 0.2]                       # change panels: every panel, both species; sessions outside are cut off (counted below)
ROW_H, HEADER_H = 1.25, 0.20                                                   # inches: height of one row, band for the headers
AX_H, AX_BOTTOM = 0.78, 0.36                                                   # inches: axes height and distance from the bottom of the row
LEFT_PAD, W_ALL = 0.40, 0.62                                                   # inches: left margin, width of the "All neurons" panel
GAP_ALL, W_DELTA, GAP_DELTA, RIGHT_PAD = 0.46, 0.42, 0.17, 0.12                # inches: space before the change panels, width of each, space between them, right margin
FIG_W = LEFT_PAD + W_ALL + GAP_ALL + 3 * W_DELTA + 2 * GAP_DELTA + RIGHT_PAD   # block width follows from the parts (3.20 in)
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
MEASURE = {'within': 'pipe_within', 'across': 'pipe_across', 'xor': 'acc_xor'}       # columns of the saved session table
GROUPS = (('within', 'within', False), ('across', 'across', True), ('xor', 'XOR', True))                  # measure, label, filled marker
STYLE = {'font.family': 'Arial', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'font.size': 6.5, 'axes.labelsize': 6.5,
         'xtick.labelsize': 6.5, 'ytick.labelsize': 6, 'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6,
         'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.spines.right': False, 'axes.spines.top': False, 'legend.frameon': False}
stars = lambda p: '***' if p < .001 else ('**' if p < .01 else ('*' if p < .05 else 'ns'))


def load(tag):
    """{measure: sessions x condition}. '-rand' = mean of the two size-matched random removals; gap = within − across."""
    S = pd.read_csv(os.path.join(P.RESULTS, 'sessions.csv')); S = S[(S.trials == 'all') & (S.tag == tag)]
    W = {m: S.pivot(index='sid', columns='set', values=c)[['full', '-TI', '-TD', '-rTI', '-rTD']] for m, c in MEASURE.items()}
    assert not pd.concat(W.values(), axis=1).isna().any().any(), f'{tag}: a saved value is missing'
    W['gap'] = W['within'] - W['across']
    for w in W.values():
        w['-rand'] = w[['-rTI', '-rTD']].mean(1)
    return W


def vs_all(W, m, k):
    """Per session: measure m after the removal − measure m of the whole population."""
    return W[m][f'-{k}'] - W[m]['full']


def vs_random(W, m, cls):
    """Per session: measure m after removing the class − after its own size-matched random removal."""
    return W[m][f'-{cls}'] - W[m][f'-r{cls}']


def _dots(ax, x, v, color, filled, rng, width=.22, clip=False):
    ax.scatter(x + rng.uniform(-width, width, len(v)), v, s=DOT, color=color, facecolor=color if filled else 'white', alpha=DOT_ALPHA, lw=.4, zorder=2, clip_on=clip)
    ax.errorbar(x, np.mean(v), yerr=np.std(v, ddof=1) / np.sqrt(len(v)), fmt='_', color='k', ms=5.5, mew=1.1, capsize=0, elinewidth=.8, zorder=3)


def _choice_bracket(ax, x0, x1, y=-.235):
    """Thin line under the within and across labels with the word 'choice' (they are both choice decoding)."""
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


def delta_panel(ax, tag, W, m, label, filled, first, legend):
    """One decoded variable: change from the whole population after removing random, TI or TD neurons.
    Stars: the class removal against its own size-matched random removal (paired Wilcoxon)."""
    rng = np.random.default_rng(1 + list(MEASURE).index(m))
    for j, k in enumerate(('rand', 'TI', 'TD')):
        _dots(ax, j, vs_all(W, m, k).to_numpy(), C[k], filled, rng, clip=True)
        if k != 'rand':
            ax.text(j, 1.01, stars(wilcoxon(vs_random(W, m, k)).pvalue), transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=5, color=C[k])
    ax.axhline(0, color='k', lw=.6, ls='--', zorder=0)
    ax.set_xticks([1]); ax.set_xticklabels([label], fontsize=TICK_FS); ax.tick_params(axis='x', length=0, pad=6); ax.set_xlim(-.7, 2.7)
    ax.set_ylim(*YLIM_DELTA); ax.set_yticks(YTICKS_DELTA)
    if first:
        ax.set_ylabel('Δ decoding acc.')
    else:
        ax.set_yticklabels([])
    if legend:
        h = [Line2D([], [], marker='o', ls='', color=C[k], ms=3, label=LABEL[k]) for k in ('rand', 'TI', 'TD')]
        ax.legend(handles=h, loc='lower center', fontsize=5.5, handletextpad=.1, labelspacing=.25, borderpad=.1, borderaxespad=.2)


def figure(name):
    fig_h = 2 * ROW_H + HEADER_H; x_delta = LEFT_PAD + W_ALL + GAP_ALL
    fig = plt.figure(figsize=(FIG_W, fig_h))
    for r, tag in enumerate(('mouse', 'fef')):
        W = load(tag); y0 = (1 - r) * ROW_H + AX_BOTTOM
        ax = fig.add_axes([LEFT_PAD / FIG_W, y0 / fig_h, W_ALL / FIG_W, AX_H / fig_h]); all_panel(ax, W)
        for i, (m, label, filled) in enumerate(GROUPS):
            ax = fig.add_axes([(x_delta + i * (W_DELTA + GAP_DELTA)) / FIG_W, y0 / fig_h, W_DELTA / FIG_W, AX_H / fig_h])
            delta_panel(ax, tag, W, m, label, filled, first=(i == 0), legend=(r == 0 and m == 'xor'))
            if i == 0:                                                   # 'choice' under the within and across panels
                _choice_bracket(ax, -.5, 2.7 + (GAP_DELTA + W_DELTA) / W_DELTA * 3.4 - .2)
    for xm, head in zip((LEFT_PAD + W_ALL / 2, x_delta + (3 * W_DELTA + 2 * GAP_DELTA) / 2), HEADERS):
        fig.text(xm / FIG_W, (2 * ROW_H + 0.05) / fig_h, head, ha='center', va='bottom', fontsize=7)
    for ext in EXTS:
        plt.savefig(fig_dir + f'{name}.{ext}', facecolor='white', edgecolor='none', dpi=600)
    plt.show()
    return fig


def off_axis():
    """Sessions whose change lies outside YLIM_DELTA and is therefore not drawn, per species, variable and removal."""
    rows = []
    for tag, name in SPECIES.items():
        W = load(tag)
        for m, label, _ in GROUPS:
            for k in ('rand', 'TI', 'TD'):
                d = vs_all(W, m, k); n = int(((d < YLIM_DELTA[0]) | (d > YLIM_DELTA[1])).sum())
                if n:
                    rows.append(dict(species=name, variable=label, removal=LABEL[k], sessions_off_axis=n, n_sessions=len(d), mean=round(d.mean(), 4), lowest=round(d.min(), 3), highest=round(d.max(), 3)))
    return pd.DataFrame(rows)


def numbers():
    """Per species and condition: n, mean ± SEM of within, across, gap (within − across) and XOR; the change from the whole
    population; and for − TI / − TD the difference from the size-matched random removal. Paired Wilcoxon signed-rank tests."""
    rows = []
    for tag, name in SPECIES.items():
        W = load(tag)
        for cond, col in (('all', 'full'), ('minus_random', '-rand'), ('minus_TI', '-TI'), ('minus_TD', '-TD'),
                          ('minus_random_size_matched_to_TI', '-rTI'), ('minus_random_size_matched_to_TD', '-rTD')):
            r = dict(species=name, condition=cond, n_sessions=len(W['xor']))
            for m in ('within', 'across', 'gap', 'xor'):
                r[f'{m}_mean'], r[f'{m}_sem'] = W[m][col].mean(), W[m][col].sem()
            for m in ('within', 'across', 'gap', 'xor'):
                if cond != 'all':
                    d = W[m][col] - W[m]['full']; t = wilcoxon(d)
                    r[f'd_{m}_vs_all_mean'], r[f'd_{m}_vs_all_sem'], r[f'd_{m}_vs_all_wilcoxon_W'], r[f'd_{m}_vs_all_p'] = d.mean(), d.sem(), t.statistic, t.pvalue
                if cond in ('minus_TI', 'minus_TD'):
                    d = vs_random(W, m, cond[-2:]); t = wilcoxon(d)
                    r[f'd_{m}_vs_random_mean'], r[f'd_{m}_vs_random_sem'], r[f'd_{m}_vs_random_wilcoxon_W'], r[f'd_{m}_vs_random_p'] = d.mean(), d.sem(), t.statistic, t.pvalue
            rows.append(r)
    T = pd.DataFrame(rows)
    T.insert(3, 'note', T.condition.map({'minus_random': 'mean of the two size-matched random removals', 'minus_TI': 'vs_random: against the random removal size-matched to TI',
                                         'minus_TD': 'vs_random: against the random removal size-matched to TD'}).fillna(''))
    return T


with plt.rc_context(STYLE):
    figure('cosyne_fig3_choice_xor')
OFF = off_axis()
print('sessions outside the change axis (not drawn):' if len(OFF) else 'no session outside the change axis'); print(OFF.to_string(index=False) if len(OFF) else '')
NUMBERS = numbers(); NUMBERS.to_csv(fig_dir + 'cosyne_fig3_numbers.csv', index=False)
(display if 'display' in globals() else print)(NUMBERS.round(4))
