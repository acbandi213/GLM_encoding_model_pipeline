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
plt.rcParams.update({'font.size': 7, 'axes.titlesize': 8, 'axes.labelsize': 7, 'legend.fontsize': 6, 'xtick.labelsize': 6,
                     'ytick.labelsize': 6, 'svg.fonttype': 'none', 'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'figure.dpi': 150})
COMP_ORDER = ['unconstrained', 'ti_only', 'mix', 'td_only']
COMP_LABEL = {'unconstrained': 'unconstrained', 'ti_only': 'TI-only', 'mix': 'mix', 'td_only': 'TD-only', 'data': 'data'}
COMP_COL = {'unconstrained': '#777777', 'ti_only': '#1E86B5', 'mix': '#7A4EA3', 'td_only': '#D1495B', 'data': '#111111'}
POOL_COL = {1: '#1E86B5', 0: '#D1495B', -1: '#777777'}
PAIRS = ('mouse_like', 'monkey_like')
PAIR_LABEL = {'mouse_like': 'mouse-like (cue V / A)', 'monkey_like': 'monkey-like (saccade / pursuit)'}


def _save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    for ext in ('svg', 'png'):
        fig.savefig(os.path.join(FIG, f'{name}.{ext}'), bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close(fig)


def _grid():
    return yaml.safe_load(open(os.path.join(HERE, 'configs', 'grid.yaml')))


def _tables():
    T = {k: pd.read_csv(os.path.join(RES, 'tables', f'{k}.csv')) for k in ('decode', 'behavior', 'check', 'history', 'index', 'final')
         if os.path.exists(os.path.join(RES, 'tables', f'{k}.csv'))}
    return T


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
        ax.set_xlabel('snCCGP'); ax.set_xlim(0.2, 1.0)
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
        ax.set_xticks(range(len(conds) + 1)); ax.set_xticklabels([DATA[pair]['label']] + [COMP_LABEL[c.split('_lam')[0]] for c in conds], rotation=45, ha='right')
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
                    ticks.append(x); labs.append(f'{COMP_LABEL[c.split("_lam")[0]]} −{cls}')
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
            ax.set_xticks(ticks); ax.set_xticklabels(labs, rotation=60, ha='right', fontsize=5)
            if i == 0: ax.axhline(0.85, color='k', lw=0.5, ls=':'); ax.set_title(f'lambda = {lam:g}')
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
    ax.set_ylabel('Δ accuracy\n(silence class − silence matched random)'); ax.set_title('silencing snCCGP-labelled units')
    fig.suptitle(f'{PAIR_LABEL[pair]}, lambda = {lam:g}', y=1.05)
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
    print('figures written to', FIG)


if __name__ == '__main__':
    main()
