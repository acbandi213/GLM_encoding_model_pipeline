"""Figures from results/tables/*.csv (run after `run_all aggregate`). SVG + PNG in figures/.

(a) task_schematic_<pair>     inputs, targets and a trained network's outputs as traces, plus example units of each pool
(b) snccgp_<pair>             snCCGP distributions per composition (group units, pooled over seeds), data alongside
(c) learning_<pair>           accuracy, task loss and constraint loss vs training trials, per composition and lambda
(d) decoding_<pair>           within / across / XOR / task per composition next to the data
(e) removal_<pair>            class removal minus random removal (across, within, XOR) next to the data
(f) monkey_loss_variants      monkey-like accuracy and off-head leak, unused head at zero vs masked loss
(g) robustness_<pair>         accuracy vs input noise and vs random silencing; silencing of TI / TD units
(h) check_<pair>              manipulation check: median snCCGP of TI-pool vs TD-pool units per network and lambda
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from .data_reference import DATA, HIST_EDGES

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, 'results'), os.path.join(HERE, 'figures')
GRID_FILE = os.path.join(HERE, 'configs', 'grid.yaml')


def set_root(results=None, figures=None, grid=None):
    """Point every figure / table function at another results root (v2: results_v2 / figures_v2 / grid_v2.yaml)."""
    global RES, FIG, GRID_FILE
    if results:
        RES = results if os.path.isabs(results) else os.path.join(HERE, results)
    if figures:
        FIG = figures if os.path.isabs(figures) else os.path.join(HERE, figures)
    if grid:
        GRID_FILE = grid if os.path.isabs(grid) else os.path.join(HERE, 'configs', grid)
plt.rcParams.update({'font.size': 7, 'axes.titlesize': 8, 'axes.labelsize': 7, 'legend.fontsize': 6, 'xtick.labelsize': 6,
                     'ytick.labelsize': 6, 'svg.fonttype': 'none', 'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'figure.dpi': 150})
COMP_ORDER = ['unconstrained', 'ti_only', 'mix', 'mix75', 'graded', 'td_only']
COMP_LABEL = {'unconstrained': 'unconstrained', 'ti_only': 'TI-only', 'mix': 'mix 50/50', 'mix75': 'mix 75/25', 'graded': 'graded', 'td_only': 'TD-only', 'data': 'data'}
COMP_COL = {'unconstrained': '#777777', 'ti_only': '#1E86B5', 'mix': '#7A4EA3', 'mix75': '#9B6FC2', 'graded': '#4E9A8F', 'td_only': '#D1495B', 'data': '#111111'}
POOL_COL = {1: '#1E86B5', 0: '#D1495B', -1: '#777777'}
PAIRS = ('mouse_like', 'monkey_like')
PAIR_LABEL = {'mouse_like': 'mouse-like (cue V / A)', 'monkey_like': 'monkey-like (saccade / pursuit)'}


def _save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    for ext in ('svg', 'png'):
        fig.savefig(os.path.join(FIG, f'{name}.{ext}'), bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close(fig)


def _grid():
    return yaml.safe_load(open(GRID_FILE))


def _tables():
    T = {k: pd.read_csv(os.path.join(RES, 'tables', f'{k}.csv')) for k in ('decode', 'behavior', 'check', 'history', 'index', 'final')
         if os.path.exists(os.path.join(RES, 'tables', f'{k}.csv'))}
    return T


def _comp_of(cond):
    for k in ('ti_only', 'td_only', 'mix75', 'graded', 'mix', 'unconstrained'):
        if cond.startswith(k):
            return k
    return cond


def base_conditions(T, pair, lam):
    """Condition names of the main comparison: unconstrained + the three compositions at one lambda (default variant)."""
    return ['unconstrained'] + [f'{c}_lam{lam:g}' for c in ('ti_only', 'mix', 'td_only')]


def _sem(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def _dots_bar(ax, x, vals, color, label=None, w=0.6):
    vals = np.asarray(vals, float); vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return
    ax.bar(x, vals.mean(), w, color=color, alpha=0.35, edgecolor=color, linewidth=0.8, label=label)
    ax.errorbar(x, vals.mean(), _sem(vals), color=color, capsize=2, linewidth=0.8)
    ax.scatter(x + (np.random.default_rng(0).uniform(-0.18, 0.18, len(vals))), vals, s=5, color=color, zorder=3, linewidth=0)


# ═══ (a) schematic ══════════════════════════════════════════════════════════════════════════════════════════════════
def fig_schematic(pair, cond, seed=0):
    from .tasks import make_task
    d = os.path.join(RES, pair, cond, f'seed{seed}')
    z = np.load(os.path.join(d, 'session.npz'))
    I = pd.read_parquet(os.path.join(d, 'index.parquet')); I = I[I.half == 'all']
    task = make_task(pair)
    inp, out, rates = z['trace_inputs'], z['trace_outputs'], z['trace_rates']      # (4, T, .)
    t = np.arange(task.T) * task.dt_ms / 1000
    cond_lab = [f'{task.task_names[0]} L', f'{task.task_names[0]} R', f'{task.task_names[1]} L', f'{task.task_names[1]} R']
    cond_col = ['#1E86B5', '#1E86B5', '#D1495B', '#D1495B']; cond_ls = ['--', '-', '--', '-']
    n_in, n_out = inp.shape[2], out.shape[2]
    ex = []
    for p in (1, 0):
        a = I[(I.pool == p) & I.group].sort_values('sn_within', ascending=False)
        ex += list(a.unit.to_numpy()[:2])
    if not ex:
        ex = list(I[I.group].sort_values('sn_within', ascending=False).unit.to_numpy()[:4])
    n_rows = n_in + n_out + len(ex)
    fig, axs = plt.subplots(n_rows, 1, figsize=(3.2, 0.55 * n_rows + 0.4), sharex=True)
    r = 0
    for i in range(n_in):
        for c in range(4):
            axs[r].plot(t, inp[c, :, i], color=cond_col[c], ls=cond_ls[c], lw=0.8, label=cond_lab[c] if i == 0 else None)
        axs[r].set_ylabel(task.input_names[i], rotation=0, ha='right', va='center'); r += 1
    for o in range(n_out):
        for c in range(4):
            axs[r].plot(t, out[c, :, o], color=cond_col[c], ls=cond_ls[c], lw=0.8)
        axs[r].set_ylabel(f'out: {task.output_names[o]}', rotation=0, ha='right', va='center'); r += 1
    for u in ex:
        for c in range(4):
            axs[r].plot(t, rates[c, :, u], color=cond_col[c], ls=cond_ls[c], lw=0.8)
        p = int(I[I.unit == u].pool.iloc[0]); sc = float(I[I.unit == u].snCCGP.iloc[0])
        axs[r].set_ylabel(f'unit {u}\n{ {1: "TI pool", 0: "TD pool", -1: ""}[p]} snCCGP {sc:.2f}', rotation=0, ha='right', va='center', fontsize=5.5); r += 1
    for ax in axs:
        ax.axvspan(task.decision_window.start * task.dt_ms / 1000, task.decision_window.stop * task.dt_ms / 1000, color='#F2C94C', alpha=0.25, lw=0)
        ax.tick_params(length=2)
    axs[0].legend(ncol=2, frameon=False, loc='upper left', bbox_to_anchor=(0, 1.9))
    axs[-1].set_xlabel('time (s)')
    fig.suptitle(f'{PAIR_LABEL[pair]} — {cond} seed {seed}; shaded = decision window', y=1.0)
    _save(fig, f'a_task_schematic_{pair}')


# ═══ (b) snCCGP distributions ═══════════════════════════════════════════════════════════════════════════════════════
def fig_snccgp(T, pair, lam):
    I = T['index']; I = I[(I.pair == pair) & I.group & np.isfinite(I.snCCGP)]
    conds = base_conditions(T, pair, lam)
    fig, axs = plt.subplots(1, 5, figsize=(7.5, 1.6), sharey=False)
    dref = DATA[pair]['snccgp_gated']; h = np.array(dref['hist'], float)
    ax = axs[0]; ax.bar(HIST_EDGES[:-1] + 0.025, h / h.sum(), 0.05, color='#111111', alpha=0.6)
    ax.set_title(f"{DATA[pair]['label']} (sn_within ≥ 0.55)\n{dref['frac_below_05']:.0%} below 0.5, n = {dref['n']:,}")
    ax.axvline(0.5, color='k', lw=0.5, ls=':')
    for ax, c in zip(axs[1:], conds):
        a = I[I.condition == c]
        if len(a) == 0:
            ax.set_title(f'{c}: no data'); continue
        for p in (1, 0, -1):
            v = a[a.pool == p].snCCGP.to_numpy()
            if len(v):
                ax.hist(v, bins=HIST_EDGES, weights=np.ones(len(v)) / len(a), color=POOL_COL[p], alpha=0.6,
                        label={1: 'TI pool', 0: 'TD pool', -1: 'all units'}[p])
        ax.axvline(0.5, color='k', lw=0.5, ls=':')
        comp = a.composition.iloc[0]
        ax.set_title(f"{COMP_LABEL[comp]}\n{(a.snCCGP < 0.5).mean():.0%} below 0.5, n = {len(a):,} ({a.seed.nunique()} nets)")
        ax.legend(frameon=False)
    for ax in axs:
        ax.set_xlabel('snCCGP'); ax.set_xlim(0.1, 1.0)
    axs[0].set_ylabel('fraction of group units')
    fig.suptitle(f'{PAIR_LABEL[pair]}, lambda = {lam:g}', y=1.08)
    _save(fig, f'b_snccgp_{pair}_lam{lam:g}')


# ═══ (c) learning curves ════════════════════════════════════════════════════════════════════════════════════════════
def fig_learning(T, pair, lambdas):
    H = T['history']; H = H[(H.pair == pair) & ~H.masked_loss & (H.n_units == 200) & (H.constraint_window == 'decision') & H.context_on]
    fig, axs = plt.subplots(3, len(lambdas), figsize=(2.2 * len(lambdas), 4.2), sharex=True, squeeze=False)
    for j, lam in enumerate(lambdas):
        for comp in COMP_ORDER:
            a = H[(H.composition == comp) & ((H.lam == lam) | (comp == 'unconstrained'))]
            if len(a) == 0:
                continue
            g = a.groupby('trials')
            for i, (q, lab) in enumerate((('acc', 'accuracy'), ('task_loss', 'task loss'), ('constraint', 'constraint loss'))):
                m, s = g[q].mean(), g[q].sem()
                axs[i, j].plot(m.index, m.values, color=COMP_COL[comp], lw=1, label=COMP_LABEL[comp])
                axs[i, j].fill_between(m.index, m - s, m + s, color=COMP_COL[comp], alpha=0.2, lw=0)
                axs[i, j].set_ylabel(lab)
        axs[0, j].set_title(f'lambda = {lam:g}'); axs[0, j].axhline(0.85, color='k', lw=0.5, ls=':')
        axs[2, j].set_xlabel('training trials'); axs[1, j].set_yscale('log')
    axs[0, 0].legend(frameon=False)
    fig.suptitle(PAIR_LABEL[pair], y=1.0)
    _save(fig, f'c_learning_{pair}')


# ═══ (d) decoding next to data ══════════════════════════════════════════════════════════════════════════════════════
def _full(T, pair):
    Dd = T['decode']; Dd = Dd[(Dd.pair == pair) & (Dd.set == 'full')]
    return Dd.groupby(['condition', 'composition', 'lam', 'seed'], as_index=False)[['within_cd', 'across_cd', 'acc_xor', 'acc_task', 'acc_choice', 'cos_cd']].mean()


def fig_decoding(T, pair, lam, suffix=''):
    S = _full(T, pair); conds = base_conditions(T, pair, lam)
    conds = [c + suffix for c in conds] if suffix else conds
    qs = [('within_cd', 'within-task choice', 'within'), ('across_cd', 'across-task choice', 'across'), ('acc_xor', 'XOR (choice x task)', 'xor'), ('acc_task', 'task identity', 'task')]
    fig, axs = plt.subplots(1, 4, figsize=(7.5, 1.7))
    for ax, (q, title, dk) in zip(axs, qs):
        _dots_bar(ax, 0, [DATA[pair][dk]], COMP_COL['data'])
        for i, c in enumerate(conds):
            a = S[S.condition == c]
            if len(a):
                _dots_bar(ax, i + 1, a[q].to_numpy(), COMP_COL[a.composition.iloc[0]])
        ax.set_xticks(range(len(conds) + 1)); ax.set_xticklabels([DATA[pair]['label']] + [COMP_LABEL[_comp_of(c)] for c in conds], rotation=45, ha='right')
        ax.axhline(0.5, color='k', lw=0.5, ls=':'); ax.set_ylim(0.3, 1.02); ax.set_title(title)
    axs[0].set_ylabel('decoding accuracy')
    fig.suptitle(f'{PAIR_LABEL[pair]}, lambda = {lam:g}{" " + suffix if suffix else ""} (data = session mean; model = one dot per network)', y=1.05)
    _save(fig, f'd_decoding_{pair}_lam{lam:g}{suffix}')


# ═══ (e) removal next to data ═══════════════════════════════════════════════════════════════════════════════════════
def removal_deltas(T, pair, by='label'):
    """Per network: class removal minus random removal (within, across, XOR, task), labels from snCCGP quartiles
    (by='label': sets -TI / -rTI) or from the pools (by='pool': -poolTI / -rpoolTI)."""
    Dd = T['decode']; Dd = Dd[Dd.pair == pair]
    key = ['condition', 'composition', 'lam', 'seed']
    M = Dd.groupby(key + ['set'])[['within_cd', 'across_cd', 'acc_xor', 'acc_task']].mean()
    rows = []
    for k, g in M.groupby(level=key):
        g = g.droplevel(key)
        for cls in ('TI', 'TD'):
            a, r = (f'-{cls}', f'-r{cls}') if by == 'label' else (f'-pool{cls}', f'-rpool{cls}')
            if a in g.index and r in g.index:
                rows.append(dict(zip(key, k), cls=cls, **{f'd_{q}': g.loc[a, q] - g.loc[r, q] for q in g.columns},
                                 **{f'full_{q}': g.loc['full', q] for q in g.columns}))
    return pd.DataFrame(rows)


def fig_removal(T, pair, lam, by='label', suffix=''):
    R = removal_deltas(T, pair, by)
    conds = [c + suffix for c in base_conditions(T, pair, lam)[1:]] if by == 'pool' else [c + suffix for c in base_conditions(T, pair, lam)]
    conds = [c for c in conds if not c.startswith('unconstrained')] if by == 'pool' else conds
    qs = [('across_cd', 'across'), ('within_cd', 'within'), ('acc_xor', 'xor')]
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 1.8))
    for ax, (q, dk) in zip(axs, qs):
        x = 0; ticks, labs = [], []
        for cls in ('TI', 'TD'):
            _dots_bar(ax, x, [DATA[pair]['removal'][f'-{cls}'][dk]], COMP_COL['data']); ticks.append(x); labs.append(f'data −{cls}'); x += 1
            for c in conds:
                a = R[(R.condition == c) & (R.cls == cls)]
                if len(a):
                    _dots_bar(ax, x, a[f'd_{q}'].to_numpy(), COMP_COL[a.composition.iloc[0]])
                    ticks.append(x); labs.append(f'{COMP_LABEL[_comp_of(c)]} −{cls}')
                x += 1
            x += 0.5
        ax.set_xticks(ticks); ax.set_xticklabels(labs, rotation=60, ha='right'); ax.axhline(0, color='k', lw=0.5)
        ax.set_title({'across': 'across-task choice', 'within': 'within-task choice', 'xor': 'XOR'}[dk])
    axs[0].set_ylabel('Δ accuracy\n(class removed − random removed)')
    fig.suptitle(f'{PAIR_LABEL[pair]}, lambda = {lam:g}, removal by {"snCCGP label" if by == "label" else "pool"}{" " + suffix if suffix else ""}', y=1.05)
    _save(fig, f'e_removal_{pair}_lam{lam:g}_{by}{suffix}')


# ═══ (f) monkey-like loss variants ══════════════════════════════════════════════════════════════════════════════════
def fig_monkey_loss(T, lambdas):
    F = T['final']; F = F[(F.pair == 'monkey_like') & (F.n_units == 200) & (F.constraint_window == 'decision') & F.context_on]
    fig, axs = plt.subplots(2, len(lambdas), figsize=(2.3 * len(lambdas), 3.4), squeeze=False, sharey='row')
    for j, lam in enumerate(lambdas):
        for i, (q, lab) in enumerate((('acc', 'accuracy (active head)'), ('offhead', 'mean |unused head| in response'))):
            ax = axs[i, j]; x = 0; ticks, labs = [], []
            for comp in COMP_ORDER:
                for masked, tag in ((False, 'zero'), (True, 'masked')):
                    a = F[(F.composition == comp) & ((F.lam == lam) | (comp == 'unconstrained')) & (F.masked_loss == masked)]
                    if len(a):
                        _dots_bar(ax, x, a[q].to_numpy(), COMP_COL[comp])
                        ticks.append(x); labs.append(f'{COMP_LABEL[comp]}\n{tag}')
                    x += 1
                x += 0.4
            ax.set_xticks(ticks); ax.set_xticklabels(labs if i == 1 else [''] * len(labs), rotation=60, ha='right', fontsize=5)
            if i == 0: ax.axhline(0.85, color='k', lw=0.5, ls=':'); ax.set_title(f'lambda = {lam:g}'); ax.set_ylim(0.5, 1.0)
            if j == 0: ax.set_ylabel(lab)
    fig.suptitle('monkey-like: unused head held at zero ("zero") vs masked loss ("masked")', y=1.0)
    _save(fig, 'f_monkey_loss_variants')


# ═══ (g) robustness ═════════════════════════════════════════════════════════════════════════════════════════════════
def fig_robustness(T, pair, lam):
    B = T['behavior']; B = B[B.pair == pair]; conds = base_conditions(T, pair, lam)
    fig, axs = plt.subplots(1, 3, figsize=(7.5, 1.8))
    for ax, test, xl in zip(axs[:2], ('noise', 'silence_random'), ('input-noise scale (x training noise)', 'fraction of units silenced')):
        for c in conds:
            a = B[(B.condition == c) & (B.test == test)].copy()
            if len(a) == 0: continue
            a['level'] = a.level.astype(float)
            m = a.groupby('level').acc.mean(); s = a.groupby(['level', 'seed']).acc.mean().groupby('level').sem()
            ax.errorbar(m.index, m.values, s.values, color=COMP_COL[a.composition.iloc[0]], lw=1, capsize=2, label=COMP_LABEL[a.composition.iloc[0]])
        ax.set_xlabel(xl); ax.set_ylabel('accuracy'); ax.axhline(0.5, color='k', lw=0.5, ls=':')
    axs[0].legend(frameon=False)
    ax = axs[2]; x = 0; ticks, labs = [], []
    for c in conds:
        a = B[(B.condition == c) & (B.test == 'silence_group')]
        if len(a) == 0: continue
        comp = a.composition.iloc[0]
        base = a[a.level == 'none'].groupby('seed').acc.mean()
        for grp in ('label_TI', 'label_TD'):
            g = a[a.level == grp].groupby('seed').acc.mean(); r = a[a.level == f'random_{grp}'].groupby('seed').acc.mean()
            if len(g):
                _dots_bar(ax, x, (g - r).reindex(g.index).to_numpy(), COMP_COL[comp]); ticks.append(x); labs.append(f'{COMP_LABEL[comp]}\n−{grp[-2:]}')
            x += 1
        x += 0.4
    ax.set_xticks(ticks); ax.set_xticklabels(labs, rotation=60, ha='right', fontsize=5); ax.axhline(0, color='k', lw=0.5)
    ax.set_ylabel('Δ accuracy\n(class − matched random)'); ax.set_title('silencing snCCGP-labelled units')
    fig.subplots_adjust(wspace=0.45)
    fig.suptitle(f'{PAIR_LABEL[pair]}, lambda = {lam:g}', y=1.08)
    _save(fig, f'g_robustness_{pair}_lam{lam:g}')


# ═══ (h) manipulation check ═════════════════════════════════════════════════════════════════════════════════════════
def fig_check(T, pair, lambdas):
    C = T['check']; C = C[(C.pair == pair) & (C.composition != 'unconstrained')]
    fig, axs = plt.subplots(1, 2, figsize=(4.6, 1.8), sharey=True)
    for ax, (q, lab, thr) in zip(axs, (('median_TI_pool', 'TI-pool units', 0.60), ('median_TD_pool', 'TD-pool units', 0.52))):
        x = 0; ticks, labs = [], []
        for comp in ('ti_only', 'mix', 'td_only'):
            for lam in lambdas:
                a = C[(C.composition == comp) & (C.lam == lam) & ~C.masked_loss & (C.n_units == 200) & (C.constraint_window == 'decision') & C.context_on]
                if len(a) and np.isfinite(a[q]).any():
                    _dots_bar(ax, x, a[q].to_numpy(), COMP_COL[comp]); ticks.append(x); labs.append(f'{COMP_LABEL[comp]}\nλ={lam:g}')
                x += 1
            x += 0.4
        ax.axhline(thr, color='k', lw=0.5, ls=':'); ax.axhline(0.5, color='k', lw=0.3)
        ax.set_xticks(ticks); ax.set_xticklabels(labs, rotation=60, ha='right', fontsize=5); ax.set_title(f'median snCCGP of {lab}')
    axs[0].set_ylabel('median snCCGP (group units)')
    fig.suptitle(f'{PAIR_LABEL[pair]}: manipulation check (dotted = pass threshold)', y=1.05)
    _save(fig, f'h_check_{pair}')


def main():
    G = _grid(); lambdas = G['lambdas']; lam = G['primary_lambda']
    T = _tables()
    for pair in PAIRS:
        if (T['index'].pair == pair).sum() == 0:
            continue
        have = set(T['decode'][T['decode'].pair == pair].condition)
        for c in (f'mix_lam{lam:g}', 'unconstrained'):
            if os.path.exists(os.path.join(RES, pair, c, 'seed0', 'session.npz')):
                fig_schematic(pair, c); break
        for l in lambdas:
            fig_snccgp(T, pair, l); fig_decoding(T, pair, l); fig_removal(T, pair, l, 'label'); fig_removal(T, pair, l, 'pool'); fig_robustness(T, pair, l)
        if pair == 'monkey_like' and any(c.endswith('_masked') for c in have):
            fig_decoding(T, pair, lam, '_masked'); fig_removal(T, pair, lam, 'label', '_masked')
        fig_learning(T, pair, lambdas); fig_check(T, pair, lambdas)
    if (T['final'].pair == 'monkey_like').any():
        fig_monkey_loss(T, lambdas)
    fig_snccgp_side_by_side(T, lam)
    fig_species_overlay(T, lam)
    user_plots_from_tables()
    print('figures written to', FIG)


if __name__ == '__main__':
    main()


# ═══ per-network overview plots (requested 2026-10-07) ═════════════════════════════════════════════════════════════
def _cond_order(conds):
    """Order conditions: unconstrained, then TI-only / mix / TD-only by lambda, variants after their base."""
    rank = {'unconstrained': 0, 'ti_only': 1, 'mix': 2, 'mix75': 3, 'graded': 4, 'td_only': 5}
    def key(c):
        comp = _comp_of(c)
        lam = float(c.split('_lam')[1].split('_')[0]) if '_lam' in c else 0
        var = c.split('_')[-1] if c.split('_')[-1] in ('masked', 'N400', 'postcue', 'noctx') else ''
        return (['', 'masked', 'N400', 'postcue', 'noctx'].index(var), rank[comp], lam)
    return sorted(conds, key=key)


def fig_performance_by_task(P, tag='', title_note=''):
    """P: one row per network with pair, condition, composition, seed, acc_t1, acc_t2 (session accuracy).
    One panel per task pair; x = network condition; two dots per network (task 1, task 2) with condition means."""
    pairs = [p for p in PAIRS if (P.pair == p).any()]
    fig, axs = plt.subplots(len(pairs), 1, figsize=(max(4, 0.32 * P.condition.nunique() + 1.5), 2.6 * len(pairs)), squeeze=False, constrained_layout=True)
    for ax, pair in zip(axs[:, 0], pairs):
        a = P[P.pair == pair]; conds = _cond_order(a.condition.unique())
        from .tasks import TASKS
        names = TASKS[pair].task_names
        for i, c in enumerate(conds):
            b = a[a.condition == c]
            for q, dx, col, mk in (('acc_t1', -0.15, '#1E86B5', 'o'), ('acc_t2', 0.15, '#D1495B', 's')):
                v = b[q].to_numpy(float)
                ax.scatter(np.full(len(v), i + dx) + np.random.default_rng(i).uniform(-0.06, 0.06, len(v)), v, s=9, color=col, marker=mk, alpha=0.7, linewidth=0,
                           label=names[0 if q == 'acc_t1' else 1] if i == 0 else None)
                ax.plot([i + dx - 0.12, i + dx + 0.12], [v.mean()] * 2, color=col, lw=1.2)
        ax.axhline(0.9, color='k', lw=0.5, ls=':'); ax.axhline(0.5, color='k', lw=0.3)
        ax.set_xticks(range(len(conds))); ax.set_xticklabels(conds, rotation=60, ha='right', fontsize=5.5)
        ax.set_ylabel('accuracy (session)'); ax.set_ylim(0.4, 1.02); ax.set_title(f'{PAIR_LABEL[pair]} — task performance per network' + title_note)
        ax.legend(frameon=False, loc='lower right', ncol=2)
    _save(fig, f'user_performance_by_task{tag}')


def fig_within_across_xor(S, tag='', title_note=''):
    """S: one row per network with pair, condition, composition, seed, within_cd, across_cd, acc_xor (full group).
    One row per task pair, three panels (within, across, XOR); x = condition; one dot per network, mean ± SEM; data line."""
    pairs = [p for p in PAIRS if (S.pair == p).any()]
    qs = [('within_cd', 'within-task choice', 'within'), ('across_cd', 'across-task choice', 'across'), ('acc_xor', 'XOR (choice x task)', 'xor')]
    fig, axs = plt.subplots(len(pairs), 3, figsize=(max(7.5, 0.3 * S.condition.nunique() * 3 + 2), 2.6 * len(pairs)), squeeze=False, constrained_layout=True)
    for r, pair in enumerate(pairs):
        a = S[S.pair == pair]; conds = _cond_order(a.condition.unique())
        for ax, (q, title, dk) in zip(axs[r], qs):
            for i, c in enumerate(conds):
                b = a[a.condition == c]; col = COMP_COL[b.composition.iloc[0]]
                _dots_bar(ax, i, b[q].to_numpy(float), col, w=0.7)
            ax.axhline(DATA[pair][dk], color='k', lw=0.8, ls='--', label=f"{DATA[pair]['label']} {DATA[pair][dk]:.2f}")
            ax.axhline(0.5, color='k', lw=0.3)
            ax.set_xticks(range(len(conds))); ax.set_xticklabels(conds, rotation=60, ha='right', fontsize=5.5)
            ax.set_ylim(0.0, 1.02); ax.set_title(f'{PAIR_LABEL[pair]}: {title}'); ax.legend(frameon=False, loc='lower left')
        axs[r, 0].set_ylabel('decoding accuracy (full group)')
    fig.suptitle('one dot per network; bar = mean ± SEM; dashed = data' + title_note)
    _save(fig, f'user_within_across_xor{tag}')


def user_plots_from_tables():
    T = _tables()
    P = T['check'][['pair', 'condition', 'composition', 'lam', 'seed', 'acc_t1', 'acc_t2']]
    S = _full_all(T)
    fig_performance_by_task(P); fig_within_across_xor(S)


def _full_all(T):
    Dd = T['decode']; Dd = Dd[Dd.set == 'full']
    return Dd.groupby(['pair', 'condition', 'composition', 'lam', 'seed'], as_index=False)[['within_cd', 'across_cd', 'acc_xor', 'acc_task', 'acc_choice']].mean()


# ═══ paper-style panels (requested 2026-10-07): per network type, and network type on the x-axis ═══════════════════
PAPER_RC = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 7, 'axes.titlesize': 7.5,
            'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'axes.linewidth': 0.8, 'xtick.major.width': 0.8,
            'ytick.major.width': 0.8, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'svg.fonttype': 'none', 'pdf.fonttype': 42,
            'axes.spines.top': False, 'axes.spines.right': False}
STYLE_LABEL = {'unconstrained': 'unconstrained', 'ti_only': 'TI-only', 'mix': 'mix 50/50', 'mix75': 'mix 75/25', 'graded': 'graded', 'td_only': 'TD-only'}
MEASURES = [('within_cd', 'within'), ('across_cd', 'across'), ('acc_xor', 'XOR')]
GREY_OPEN = dict(facecolors='none', edgecolors='#8A8A8A', linewidths=0.8)
GREY_FILL = dict(facecolors='#8A8A8A', edgecolors='#6E6E6E', linewidths=0.5, alpha=0.85)


def _swarm(ax, x, v, rng, style, s=14, width=0.22):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) == 0:
        return
    jit = rng.uniform(-width, width, len(v))
    ax.scatter(x + jit, v, s=s, zorder=2, **style)
    m, se = v.mean(), (v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0)
    ax.plot([x - 0.3, x + 0.3], [m, m], color='k', lw=1.6, zorder=3, solid_capstyle='butt')
    ax.plot([x, x], [m - se, m + se], color='k', lw=1.0, zorder=3)


def _ylim_ticks(ax, vals):
    lo = np.nanmin(vals) if len(vals) else 0.5
    ymin = 0.45 if lo >= 0.47 else (0.2 if lo >= 0.22 else 0.0)
    ax.set_ylim(ymin, 1.03)
    ax.set_yticks([t for t in (0.0, 0.25, 0.5, 0.75, 1.0) if t >= ymin])
    ax.set_yticklabels([f'{t:.2f}' for t in ax.get_yticks()])
    ax.axhline(0.5, color='#555555', lw=0.8, ls=(0, (1.5, 1.5)), zorder=1)


def panel_measures_one_network_type(ax, S, pair, cond, title=None, ylim_vals=None):
    """The data-figure layout for one network type: x = within / across / XOR, one dot per network, mean ± SEM.
    ylim_vals: values that set the shared y-range (default: this panel's own)."""
    a = S[(S.pair == pair) & (S.condition == cond)]
    rng = np.random.default_rng(1)
    vals = []
    for i, (q, lab) in enumerate(MEASURES):
        v = a[q].to_numpy(float); vals += list(v)
        _swarm(ax, i, v, rng, GREY_OPEN if q == 'within_cd' else GREY_FILL)
    _ylim_ticks(ax, vals if ylim_vals is None else ylim_vals)
    ax.set_xlim(-0.6, 2.6); ax.set_xticks(range(3)); ax.set_xticklabels([m[1] for m in MEASURES])
    ax.set_ylabel('Decoding acc.')
    ax.set_title(title or f'{STYLE_LABEL.get(a.composition.iloc[0], cond)} network', pad=4)
    # "choice" bracket under within + across
    ax.annotate('', xy=(-0.35, -0.13), xytext=(1.35, -0.13), xycoords=('data', 'axes fraction'),
                arrowprops=dict(arrowstyle='-', lw=0.8, color='k'))
    ax.text(0.5, -0.15, 'choice', ha='center', va='top', transform=ax.get_xaxis_transform(), fontsize=7)
    ax.tick_params(axis='x', length=0)
    return a


def fig_paper_per_network_type(S, pair, conds, tag=''):
    """One panel per network type (file per panel + one combined file)."""
    with plt.rc_context(PAPER_RC):
        for cond in conds:
            fig, ax = plt.subplots(figsize=(1.6, 1.9))
            a = panel_measures_one_network_type(ax, S, pair, cond)
            if len(a):
                _save(fig, f'paper_measures_{pair}_{cond}{tag}')
            else:
                plt.close(fig)
        fig, axs = plt.subplots(1, len(conds), figsize=(1.6 * len(conds), 1.9), sharey=False)
        allv = S[(S.pair == pair) & S.condition.isin(conds)][[m[0] for m in MEASURES]].to_numpy().ravel()
        for ax, cond in zip(np.atleast_1d(axs), conds):
            panel_measures_one_network_type(ax, S, pair, cond, ylim_vals=allv)
        for ax in np.atleast_1d(axs)[1:]:
            ax.set_ylabel('')
        fig.subplots_adjust(wspace=0.55)
        _save(fig, f'paper_measures_{pair}_all_types{tag}')


def pairwise_tests(S, pair, conds, measures=MEASURES):
    """Two-sided Mann-Whitney U between network types (networks are independent samples), per measure.
    Also a Holm correction across the pairs within a measure."""
    from scipy.stats import mannwhitneyu
    rows = []
    for q, lab in measures:
        res = []
        for i in range(len(conds)):
            for j in range(i + 1, len(conds)):
                a = S[(S.pair == pair) & (S.condition == conds[i])][q].dropna().to_numpy()
                b = S[(S.pair == pair) & (S.condition == conds[j])][q].dropna().to_numpy()
                if len(a) and len(b):
                    p = mannwhitneyu(a, b, alternative='two-sided').pvalue
                    res.append(dict(pair=pair, measure=lab, A=conds[i], B=conds[j], n_A=len(a), n_B=len(b), mean_A=a.mean(), mean_B=b.mean(),
                                    diff=a.mean() - b.mean(), p=p))
        if res:
            ps = np.array([r['p'] for r in res]); order = np.argsort(ps); holm = np.empty_like(ps)
            m = len(ps)
            for rank, k in enumerate(order):
                holm[k] = min(1.0, ps[k] * (m - rank))
            holm = np.maximum.accumulate(holm[order])[np.argsort(order)]
            for r, h in zip(res, holm):
                r['p_holm'] = h
            rows += res
    return pd.DataFrame(rows)


def fig_paper_by_network_type(S, pair, conds, labels=None, tag='', stats=True):
    """Three panels (within, across, XOR), network type on the x-axis, one dot per network, mean ± SEM.
    Writes the pairwise Mann-Whitney table to results/tables/stats_by_network_type_<pair><tag>.csv."""
    labels = labels or [STYLE_LABEL.get(S[S.condition == c].composition.iloc[0], c) if (S.condition == c).any() else c for c in conds]
    with plt.rc_context(PAPER_RC):
        fig, axs = plt.subplots(1, 3, figsize=(1.75 * 3, 1.9))
        for ax, (q, lab) in zip(axs, MEASURES):
            rng = np.random.default_rng(2); vals = []
            for i, c in enumerate(conds):
                v = S[(S.pair == pair) & (S.condition == c)][q].to_numpy(float); vals += list(v)
                _swarm(ax, i, v, rng, GREY_OPEN if q == 'within_cd' else GREY_FILL)
            _ylim_ticks(ax, vals)
            ax.set_xlim(-0.6, len(conds) - 0.4); ax.set_xticks(range(len(conds))); ax.set_xticklabels(labels, rotation=45, ha='right')
            ax.set_title({'within': 'within-task choice', 'across': 'across-task choice', 'XOR': 'XOR'}[lab], pad=4)
            ax.tick_params(axis='x', length=0)
        axs[0].set_ylabel('Decoding acc.')
        fig.subplots_adjust(wspace=0.5)
        _save(fig, f'paper_by_network_type_{pair}{tag}')
    if stats:
        T = pairwise_tests(S, pair, conds)
        os.makedirs(os.path.join(RES, 'tables'), exist_ok=True)
        T.to_csv(os.path.join(RES, 'tables', f'stats_by_network_type_{pair}{tag}.csv'), index=False)
        return T


def fig_snccgp_side_by_side(T, lam=1.0, tag='_lam1'):
    """Data vs the four network types: snCCGP histograms of group units pooled over the networks of each type, both pairs."""
    I = T['index']; I = I[I.group & np.isfinite(I.snCCGP)]
    conds = [c for c in ('unconstrained', f'ti_only_lam{lam:g}', f'mix_lam{lam:g}', f'mix75_lam{lam:g}', f'graded_lam{lam:g}', f'td_only_lam{lam:g}') if (I.condition == c).any()]
    with plt.rc_context(PAPER_RC):
        fig, axs = plt.subplots(2, len(conds) + 1, figsize=(2.0 * (len(conds) + 1), 3.9))
        for r, pair in enumerate(PAIRS):
            d = DATA[pair]['snccgp_gated']; h = np.concatenate([[0, 0], np.array(d['hist'], float)])
            ax = axs[r, 0]; ax.bar(HIST_EDGES[:-1] + 0.025, h / h.sum(), 0.05, color='#111111', alpha=0.7)
            ax.set_title(f"{DATA[pair]['label']} (data)\n{d['frac_below_05']:.0%} < 0.5 · {d['n']:,} neurons", fontsize=7)
            for ax, c in zip(axs[r, 1:], conds):
                a = I[(I.pair == pair) & (I.condition == c)]
                if len(a) == 0:
                    continue
                for p, col, lab in ((-1, '#777777', 'all units'), (1, '#1E86B5', 'TI pool'), (0, '#D1495B', 'TD pool')):
                    v = a[a.pool == p].snCCGP.to_numpy()
                    if len(v):
                        ax.hist(v, bins=HIST_EDGES, weights=np.ones(len(v)) / len(a), color=col, alpha=0.65, label=lab)
                ax.set_title(f"{STYLE_LABEL[a.composition.iloc[0]]}\n{(a.snCCGP < 0.5).mean():.0%} < 0.5 · {len(a) / a.seed.nunique():.0f} units/net × {a.seed.nunique()}", fontsize=7)
                if r == 0 and c.startswith('mix'):
                    ax.legend(frameon=False, loc='upper left')
            for ax in axs[r]:
                ax.axvline(0.5, color='k', lw=0.6, ls=':'); ax.set_xlim(0.1, 1.0); ax.set_xticks([0.25, 0.5, 0.75, 1.0])
                if r == 1:
                    ax.set_xlabel('snCCGP')
            axs[r, 0].set_ylabel(f'{PAIR_LABEL[pair]}\nfraction of group units')
        fig.subplots_adjust(hspace=0.7, wspace=0.4)
        _save(fig, f'user_snccgp_distributions{tag}')



def fig_species_overlay(T, lam=1.0, tag=''):
    """v2 acceptance figure: for each network type, the snCCGP distribution of group units in the mouse-like pair overlaid on the
    monkey-like pair (step histograms, pooled over networks), with KS statistic and Δ median."""
    from scipy.stats import ks_2samp
    I = T['index']; I = I[I.group & np.isfinite(I.snCCGP)]
    conds = [c for c in ('unconstrained', f'ti_only_lam{lam:g}', f'mix_lam{lam:g}', f'mix75_lam{lam:g}', f'graded_lam{lam:g}', f'td_only_lam{lam:g}') if (I.condition == c).any()]
    with plt.rc_context(PAPER_RC):
        fig, axs = plt.subplots(1, len(conds), figsize=(2.0 * len(conds), 1.9))
        for ax, c in zip(axs, conds):
            vals = {}
            for pair, col in (('mouse_like', '#1E86B5'), ('monkey_like', '#D1495B')):
                a = I[(I.pair == pair) & (I.condition == c)]
                if len(a) == 0:
                    continue
                vals[pair] = a.snCCGP.to_numpy()
                ax.hist(vals[pair], bins=HIST_EDGES, weights=np.ones(len(a)) / len(a), histtype='step', lw=1.2, color=col,
                        label=f"{PAIR_LABEL[pair].split(' (')[0]} ({(a.snCCGP < 0.5).mean():.0%} < 0.5)")
            comp = _comp_of(c)
            if len(vals) == 2:
                ks = ks_2samp(vals['mouse_like'], vals['monkey_like']).statistic; dm = np.median(vals['mouse_like']) - np.median(vals['monkey_like'])
                ax.set_title(f"{STYLE_LABEL[comp]}\nKS {ks:.2f}, Δmedian {dm:+.3f}", fontsize=7)
            else:
                ax.set_title(STYLE_LABEL[comp], fontsize=7)
            ax.axvline(0.5, color='k', lw=0.6, ls=':'); ax.set_xlim(0.1, 1.0); ax.set_xticks([0.25, 0.5, 0.75, 1.0]); ax.set_xlabel('snCCGP')
            ax.legend(frameon=False, fontsize=5.5, loc='upper left')
        axs[0].set_ylabel('fraction of group units')
        fig.subplots_adjust(wspace=0.35)
        _save(fig, f'species_overlay{tag}')



def main_v2():
    """v2 figure set (Akhil, 2026-10-07): only the snCCGP distributions of the four network types per species (next to the data,
    plus the two-species overlay) and the within / across / XOR panels per network type (per-type layout and network-type-on-x layout)."""
    G = _grid(); lam = G['primary_lambda']
    T = _tables()
    conds = ['unconstrained', f'ti_only_lam{lam:g}', f'mix_lam{lam:g}', f'mix75_lam{lam:g}', f'graded_lam{lam:g}', f'td_only_lam{lam:g}']
    S = _full_all(T)
    fig_snccgp_side_by_side(T, lam, tag='')
    fig_species_overlay(T, lam)
    for pair in PAIRS:
        have = [c for c in conds if ((S.pair == pair) & (S.condition == c)).any()]
        if have:
            fig_paper_per_network_type(S, pair, have); fig_paper_by_network_type(S, pair, have)
    print('v2 figures written to', FIG)
