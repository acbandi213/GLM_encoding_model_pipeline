"""Figures of the XOR-removal analysis. Arial 6-7 pt, panels <= 2.5 in wide; every figure is saved as PDF and PNG in
analysis/xor_removal/figures/. Colours: TI blue, TD black, random gold, tuning-matched = a lighter tint of the group it matches."""
from __future__ import annotations

from analysis.xor_removal.lib import paths as P                             # first

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import rcParams
from matplotlib.lines import Line2D

from analysis.reuse_separation.lib import stats as ST

SAVED = []
TITLE = P.SPECIES_LABEL
VAR = {'mouse': 'choice', 'fef': 'direction'}
C = P.COL
ORDER = [('TI', 'TI'), ('matchTI', 'match\nTI'), ('random', 'rand'), ('matchTD', 'match\nTD'), ('TD', 'TD')]
EXAMPLE = {'mouse': 'IS-2-1L_2025-03-10', 'fef': '0145a'}
N_BOOT = 2000


def style():
    rcParams.update({'font.family': 'Arial', 'font.size': 6.5, 'axes.labelsize': 7, 'axes.titlesize': 7, 'xtick.labelsize': 6,
                     'ytick.labelsize': 6, 'legend.fontsize': 6, 'axes.spines.right': False, 'axes.spines.top': False,
                     'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 2.5,
                     'ytick.major.size': 2.5, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.dpi': 150, 'savefig.dpi': 300,
                     'legend.frameon': False})


def save(fig, name):
    os.makedirs(P.FIGURES, exist_ok=True)
    for ext in ('pdf', 'png'):
        f = os.path.join(P.FIGURES, f'{name}.{ext}')
        fig.savefig(f, bbox_inches='tight', facecolor='white', edgecolor='none'); SAVED.append(f)
    return fig


def R(name):
    return pd.read_csv(os.path.join(P.RESULTS, name + '.csv'))


def stars(p):
    return 'n.s.' if not np.isfinite(p) or p >= .05 else ('***' if p < .001 else ('**' if p < .01 else '*'))


def mean_ci(ax, x, v, animals, color, ms=4.5, mfc=None, zorder=5):
    v = np.asarray(v, float); m = np.nanmean(v); lo, hi = ST.hier_boot_ci(v, animals, n_boot=N_BOOT)
    ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt='o', ms=ms, color=color, mfc=color if mfc is None else mfc, mec=color, mew=.8,
                capsize=1.5, lw=1.0, zorder=zorder)
    return m, lo, hi


# ═══ 0. raw picture: what a choice x task interaction looks like in single neurons ═══════════════════════════════════
def fig_raw_tuning(name='fig0_raw_tuning'):
    """Left: d' in task 1 against d' in task 2 on the decode half (split 0), one dot per neuron, coloured by the class
    given on the label half. Middle / right: an example TI and TD neuron (picked by a rule on the label half), mean +- SEM
    response in the four conditions on the decode half."""
    from analysis.nulls_labelfree import reuse
    from analysis.nulls_labelfree.surrogate import task_stats
    from analysis.reuse_separation.lib import data as RSD, labels as LB
    ns = reuse.function_namespace()
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.3), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    for i, tag in enumerate(('mouse', 'fef')):
        pts = {k: [] for k in ('Int', 'TD', 'TI')}; t1, t2 = P.TASKS[tag]
        for sid in RSD.sessions(tag):
            e = RSD.load(tag, sid, cache=False); g = e['group']
            A, B = ns['make_halves'](e['y'], e['ctx'], seed=0, mode='interleaved')
            if np.bincount(2 * (e['ctx'][B] - 1) + e['y'][B], minlength=4).min() < P.MIN_PER:
                continue
            lab = LB.session_labels(tag, sid, 'interleaved', 0, len(g))['A']
            X = e['X'][:, g]
            d1 = task_stats(X, e['y'], B & (e['ctx'] == 1))['d']; d2 = task_stats(X, e['y'], B & (e['ctx'] == 2))['d']
            for k in pts:
                pts[k].append(np.column_stack([d1[lab['cls'] == k], d2[lab['cls'] == k]]))
            if sid == EXAMPLE[tag]:
                ex = dict(X=X, y=e['y'], ctx=e['ctx'], B=B, lab=lab)
        ax = axes[i, 0]; lim = 2.6 if tag == 'mouse' else 2.2
        for k, col, a, s, z in (('Int', C['Int'], .35, 1.5, 1), ('TD', C['TD'], .55, 2.5, 2), ('TI', C['TI'], .55, 2.5, 3)):
            v = np.concatenate(pts[k]); ax.scatter(v[:, 0], v[:, 1], s=s, color=col, alpha=a, lw=0, zorder=z, rasterized=True,
                                                   label=f'{k if k != "Int" else "middle"} (n = {len(v):,})')
        ax.plot([-lim, lim], [-lim, lim], color='k', lw=.5, ls='--', zorder=0); ax.axhline(0, color='k', lw=.4); ax.axvline(0, color='k', lw=.4)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect('equal')
        ax.set_xlabel(f"{VAR[tag]} d′, {t1} task"); ax.set_ylabel(f"{VAR[tag]} d′, {t2} task"); ax.set_title(f'{TITLE[tag]}: decode half, split 0')
        ax.legend(loc='upper left', handletextpad=.2, borderpad=.2, markerscale=2.5, fontsize=5.5, frameon=True, framealpha=.85, edgecolor='none')
        d1, d2 = ex['lab']['d1'], ex['lab']['d2']                           # label-half d' (the rule never sees the plotted trials)
        ti, td = ex['lab']['ti'], ex['lab']['td']
        pick = {'TI': ti[np.argmax(np.where(np.sign(d1[ti]) == np.sign(d2[ti]), np.minimum(np.abs(d1[ti]), np.abs(d2[ti])), -1))],
                'TD': td[np.argmax(np.abs(d1[td] - d2[td]))]}
        scale, unit = (1.0, 'ΔF/F (%)') if tag == 'mouse' else (10.0, 'spikes / s')
        for ax, k in zip(axes[i, 1:], ('TI', 'TD')):
            for c, tn, col in ((1, t1, C['T1']), (2, t2, C['T2'])):
                mu, se = [], []
                for yy in (0, 1):
                    v = ex['X'][ex['B'] & (ex['ctx'] == c) & (ex['y'] == yy), pick[k]] * scale
                    mu.append(v.mean()); se.append(v.std(ddof=1) / np.sqrt(len(v)))
                ax.errorbar([0, 1], mu, yerr=se, fmt='o-', ms=3.5, lw=1.0, color=col, capsize=1.5, label=f'{tn} task')
            ax.set_xticks([0, 1]); ax.set_xticklabels(['left', 'right']); ax.set_xlim(-.35, 1.35)
            ax.set_xlabel('turn' if tag == 'mouse' else 'movement hemifield'); ax.set_ylabel(unit)
            ax.set_title(f'example {k} neuron\n({EXAMPLE[tag]}, held-out trials)', color=C[k])
            ax.legend(loc='best', handlelength=1.2)
    fig.tight_layout(w_pad=1.2, h_pad=1.4)
    return save(fig, name)


# ═══ a. XOR / Task / Choice by subset ════════════════════════════════════════════════════════════════════════════════
def fig_subsets(S, SUB, trials='all', name='a_subsets'):
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 4.1))
    for i, tag in enumerate(('mouse', 'fef')):
        d = S[(S.tag == tag) & (S.trials == trials)]; T = SUB[(SUB.tag == tag) & (SUB.trials == trials)]
        for j, (metric, col) in enumerate((('XOR', 'acc_xor'), ('Task', 'acc_task'), ('Choice', 'acc_choice'))):
            ax = axes[i, j]; W = ST.wide(d, col, [k for k, _ in ORDER]).dropna(); x = np.arange(len(ORDER))
            for _, r in W.iterrows():
                ax.plot(x, [r[k] for k, _ in ORDER], color='#BBBBBB', lw=.4, alpha=.6, zorder=1)
            for q, (k, _) in enumerate(ORDER):
                mean_ci(ax, q, W[k], W.animal, C[k])
            ax.axhline(.5, color='#999999', lw=.6, ls=':', zorder=0)
            ax.set_xticks(x); ax.set_xticklabels([l for _, l in ORDER]); ax.set_xlim(-.5, len(ORDER) - .5)
            ax.set_ylim(.3, 1.02)
            nm = {'XOR': f'XOR ({VAR[tag]} × task)', 'Task': 'Task', 'Choice': VAR[tag].capitalize()}[metric]
            ax.set_title(f'{TITLE[tag]} — {nm}  ({len(W)} sessions)')
            if j == 0:
                ax.set_ylabel('5-fold accuracy,\nall four conditions')
            t = T[T.metric == metric].set_index('test')
            txt = [f'{lab} {stars(t.loc[key].p)}' for key, lab in (('TD vs tuning-matched', 'TD vs match TD'), ('TI vs random', 'TI vs rand'), ('TD vs TI', 'TD vs TI')) if key in t.index]
            ax.text(.02, .02, '\n'.join(txt), transform=ax.transAxes, fontsize=5.3, va='bottom', ha='left', color='#444444')
    fig.tight_layout(w_pad=1.0, h_pad=1.4)
    return save(fig, name)


# ═══ b. removal: Δ XOR, Δ Task, Δ CCGP(choice) against matched removal ═══════════════════════════════════════════════
BARS = [('TI', 'rand', 0.0, C['TI']), ('TI', 'match', 1.0, C['matchTI']), ('TD', 'rand', 2.5, C['TD']), ('TD', 'match', 3.5, C['matchTD'])]


def fig_removal(REM, RT, trials='all', name='b_removal'):
    """Bars: mean over sessions of [accuracy without the class] − [accuracy without the control neurons]; dark bars =
    control is the same number of random group neurons, light bars = the same number of tuning-matched neurons."""
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 4.1))
    for i, tag in enumerate(('mouse', 'fef')):
        d = REM[(REM.tag == tag) & (REM.trials == trials)]; T = RT[(RT.tag == tag) & (RT.trials == trials)].set_index('column')
        for j, (metric, lab) in enumerate((('xor', 'Δ XOR'), ('task', 'Δ Task'), ('ccgp', f'Δ CCGP({VAR[tag]})'))):
            ax = axes[i, j]; tops = []
            for cls, ctl, x, col in BARS:
                c = f'd{metric}_{cls}_{ctl}'; w = d[[c, 'animal']].dropna()
                ax.bar(x, w[c].mean(), width=.8, color=col, zorder=2)
                ax.scatter(x + np.random.default_rng(7).uniform(-.25, .25, len(w)), w[c], s=3, color='white', edgecolor='#555555', lw=.3, zorder=3)
                lo, hi = ST.hier_boot_ci(w[c], w.animal, n_boot=N_BOOT)
                ax.errorbar(x, w[c].mean(), yerr=[[w[c].mean() - lo], [hi - w[c].mean()]], fmt='none', ecolor='#D62728', elinewidth=1.0, capsize=1.5, zorder=4)
                tops.append((x, w[c].abs().max(), stars(T.loc[c].p)))
            ax.axhline(0, color='k', lw=.6)
            yl = max(t[1] for t in tops) * 1.25; ax.set_ylim(-yl, yl)
            for x, _, s in tops:
                ax.text(x, yl * .93, s, ha='center', va='top', fontsize=5.5)
            ax.set_xticks([b[2] for b in BARS]); ax.set_xticklabels(['vs\nrand', 'vs\nmatch', 'vs\nrand', 'vs\nmatch']); ax.set_xlim(-.7, 4.2)
            ax.text(.5, -yl * .97, '−TI', ha='center', va='bottom', color=C['TI'], fontsize=6.5); ax.text(3.0, -yl * .97, '−TD', ha='center', va='bottom', color=C['TD'], fontsize=6.5)
            ax.set_title(f'{TITLE[tag]} — {lab}  ({len(d)} sessions)')
            if j == 0:
                ax.set_ylabel('accuracy after removing the class\n− after the control removal')
    fig.tight_layout(w_pad=1.0, h_pad=1.4)
    return save(fig, name)


# ═══ c. double dissociation ══════════════════════════════════════════════════════════════════════════════════════════
def fig_dissociation(REM, trials='all', name='c_double_dissociation'):
    """x = Δ CCGP(choice), y = Δ XOR, one point per session and removed class; crosses = mean with 95% CI."""
    fig, axes = plt.subplots(2, 2, figsize=(4.9, 4.7))
    for r, (ctl, cl) in enumerate((('rand', 'random removal'), ('match', 'tuning-matched removal'))):
        for j, tag in enumerate(('mouse', 'fef')):
            ax = axes[r, j]; d = REM[(REM.tag == tag) & (REM.trials == trials)]
            mk = {a: m for a, m in zip(sorted(d.animal.unique()), ('o', '^'))} if tag == 'fef' else {a: 'o' for a in d.animal.unique()}
            for cls in ('TI', 'TD'):
                x, y = d[f'dccgp_{cls}_{ctl}'], d[f'dxor_{cls}_{ctl}']
                for a, m in mk.items():
                    k = d.animal == a
                    ax.scatter(x[k], y[k], s=8, marker=m, color=C[cls], alpha=.6, lw=0, zorder=2)
                (xl, xh), (yl_, yh) = ST.hier_boot_ci(x, d.animal, n_boot=N_BOOT), ST.hier_boot_ci(y, d.animal, n_boot=N_BOOT)
                ax.errorbar(x.mean(), y.mean(), xerr=[[x.mean() - xl], [xh - x.mean()]], yerr=[[y.mean() - yl_], [yh - y.mean()]], fmt='s', ms=4.5,
                            mfc='white', mec=C[cls], ecolor=C[cls], mew=1.1, elinewidth=1.1, capsize=1.5, zorder=4)
            ax.axhline(0, color='k', lw=.5, zorder=0); ax.axvline(0, color='k', lw=.5, zorder=0)
            xm = max(abs(v) for v in ax.get_xlim()); ym = max(abs(v) for v in ax.get_ylim()); ax.set_xlim(-xm, xm); ax.set_ylim(-ym, ym)
            ax.set_xlabel(f'Δ CCGP({VAR[tag]}) vs {cl}'); ax.set_ylabel(f'Δ XOR vs {cl}')
            ax.set_title(f'{TITLE[tag]} ({len(d)} sessions)')
            h = [Line2D([], [], marker='o', ls='', color=C['TI'], ms=3.5, label='−TI'), Line2D([], [], marker='o', ls='', color=C['TD'], ms=3.5, label='−TD')]
            if tag == 'fef':
                h += [Line2D([], [], marker=m, ls='', color='#888888', ms=3.5, label=f'Monkey {a}') for a, m in mk.items()]
            if r == 0:
                ax.legend(handles=h, loc='best', handletextpad=.2, borderpad=.2, labelspacing=.25)
    fig.tight_layout(w_pad=1.2, h_pad=1.4)
    return save(fig, name)


# ═══ d. confound checks ══════════════════════════════════════════════════════════════════════════════════════════════
SETS4 = [('TI', 'TI', C['TI']), ('random', 'rand', C['random']), ('TD', 'TD', C['TD']), ('full', 'all', C['full'])]
SETS6 = [('TI', 'TI', C['TI']), ('matchTI', 'match\nTI', C['matchTI']), ('random', 'rand', C['random']), ('matchTD', 'match\nTD', C['matchTD']),
         ('TD', 'TD', C['TD']), ('full', 'all', C['full'])]


def _paired(ax, d, sets, a, b, la, lb):
    """For each set: open marker = column a, filled = column b, grey lines = sessions. d: index sid, columns (set, a/b), animal."""
    for q, (k, _, col) in enumerate(sets):
        w = d[d.set == k].set_index('sid')[[a, b, 'animal']].dropna()
        for _, s in w.iterrows():
            ax.plot([q - .17, q + .17], [s[a], s[b]], color='#CCCCCC', lw=.3, zorder=1)
        mean_ci(ax, q - .17, w[a], w.animal, col, ms=4, mfc='white', zorder=3); mean_ci(ax, q + .17, w[b], w.animal, col, ms=4, zorder=3)
    ax.axhline(.5, color='#999999', lw=.6, ls=':', zorder=0)
    ax.set_xticks(range(len(sets))); ax.set_xticklabels([l for _, l, _ in sets]); ax.set_xlim(-.6, len(sets) - .4)
    ax.legend(handles=[Line2D([], [], marker='o', ls='', mfc='white', mec='#555555', ms=3.5, label=la), Line2D([], [], marker='o', ls='', color='#555555', ms=3.5, label=lb)],
              loc='lower left', handletextpad=.2, borderpad=.2, labelspacing=.25)


def fig_confound_fef(S, CS, REM, name='d_confound_fef'):
    """Monkey S only for panels 1, 2 and 4 (Monkey Y has no forward-step trials)."""
    fig, axes = plt.subplots(2, 2, figsize=(5.4, 4.6))
    ax = axes[0, 0]                                                       # 1. XOR with backward- vs forward-step pursuit trials
    W = S[S.variant.isin(['bwd', 'fwd'])].pivot_table(index=['sid', 'animal', 'set'], columns='variant', values='acc_xor').reset_index()
    _paired(ax, W, SETS4, 'bwd', 'fwd', 'pursuit: backward step (XOR = target side)', 'pursuit: forward step (target side = movement side)')
    ax.set_ylabel('XOR accuracy'); ax.set_ylim(.4, 1.0); ax.set_title(f'Monkey S ({W.sid.nunique()} sessions): XOR by step direction')
    ax = axes[0, 1]                                                       # 2. cross-step XOR
    d = CS[CS.test == 'train backward, test forward']
    for q, (k, _, col) in enumerate(SETS6):
        w = d[d.set == k]
        ax.scatter(q + np.random.default_rng(3).uniform(-.18, .18, len(w)), w.acc_xor_cross, s=5, color=col, alpha=.45, lw=0, zorder=2)
        mean_ci(ax, q, w.acc_xor_cross, w.animal, col, ms=4.5, mfc='white', zorder=4)
    ax.axhline(.5, color='#999999', lw=.6, ls=':', zorder=0); ax.set_ylim(0, 1)
    ax.set_xticks(range(len(SETS6))); ax.set_xticklabels([l for _, l, _ in SETS6]); ax.set_xlim(-.6, len(SETS6) - .4)
    ax.set_ylabel('XOR accuracy on forward-step trials\n(movement-defined label)')
    ax.set_title('XOR rule from saccade + backward step,\ntested on forward-step pursuit')
    ax.text(.98, .97, 'follows movement × task', transform=ax.transAxes, ha='right', va='top', fontsize=5.3, color='#444444')
    ax.text(.98, .03, 'follows target side', transform=ax.transAxes, ha='right', va='bottom', fontsize=5.3, color='#444444')
    ax = axes[1, 0]                                                       # 3. Δ XOR by window / step
    V = [('window_after', '−50..+50\nms'), ('pre', '−50..0\nms'), ('post', '0..+50\nms'), ('bwd', 'backward\nstep'), ('fwd', 'forward\nstep')]
    for q, (v, _) in enumerate(V):
        d = REM[REM.variant == v]
        for cls, dx in (('TI', -.17), ('TD', .17)):
            w = d[[f'dxor_{cls}_rand', 'animal']].dropna()
            ax.scatter(q + dx + np.random.default_rng(5).uniform(-.07, .07, len(w)), w.iloc[:, 0], s=3, color=C[cls], alpha=.35, lw=0, zorder=2)
            mean_ci(ax, q + dx, w.iloc[:, 0], w.animal, C[cls], ms=4, mfc='white', zorder=4)
    ax.axhline(0, color='k', lw=.6); ax.axvline(2.5, color='#BBBBBB', lw=.5, ls='--')
    ax.set_xticks(range(len(V))); ax.set_xticklabels([l for _, l in V]); ax.set_xlim(-.6, len(V) - .4)
    ax.set_ylabel('Δ XOR vs random removal'); ax.set_title('removal by window (all sessions) and by step (Monkey S)')
    ax.legend(handles=[Line2D([], [], marker='o', ls='', mfc='white', mec=C['TI'], ms=3.5, label='−TI'), Line2D([], [], marker='o', ls='', mfc='white', mec=C['TD'], ms=3.5, label='−TD')],
              loc='lower left', handletextpad=.2, borderpad=.2, labelspacing=.25)
    ax = axes[1, 1]                                                       # 4. pursuit trials only: movement hemifield vs target side
    W = S[S.variant == 'pursuit'].rename(columns={'acc_choice': 'movement', 'acc_xor': 'target'})
    _paired(ax, W, SETS4, 'movement', 'target', 'movement hemifield', 'target side')
    ax.set_ylabel('accuracy, pursuit trials'); ax.set_ylim(.4, 1.0); ax.set_title(f'Monkey S: what the decode window carries in pursuit')
    fig.tight_layout(w_pad=1.2, h_pad=1.5)
    return save(fig, name)


def fig_confound_mouse(E, min_err=5, strict=10, name='d_confound_mouse'):
    """Decoder trained on correct trials: accuracy on held-out correct trials (open) and on error trials (filled), scored
    against the turn-defined label. Grey lines = sessions with >= min_err error trials per cell; darker = >= strict."""
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.3))
    E = E[(E.min_error_cell >= min_err) & E.acc_error.notna()]
    for ax, (k, ttl) in zip(axes, (('xor', 'XOR (turn × task)'), ('choice', 'Choice (turn)'), ('task', 'Task'))):
        d = E[E.dichotomy == k]
        for q, (st, _, col) in enumerate(SETS6):
            w = d[d.set == st]
            for _, s in w.iterrows():
                big = s.min_error_cell >= strict
                ax.plot([q - .17, q + .17], [s.acc_correct_heldout, s.acc_error], color='#555555' if big else '#CCCCCC', lw=.6 if big else .3, zorder=2 if big else 1)
            mean_ci(ax, q - .17, w.acc_correct_heldout, w.animal, col, ms=4, mfc='white', zorder=3); mean_ci(ax, q + .17, w.acc_error, w.animal, col, ms=4, zorder=3)
        ax.axhline(.5, color='#999999', lw=.6, ls=':', zorder=0); ax.set_ylim(.15, 1.02)
        ax.set_xticks(range(len(SETS6))); ax.set_xticklabels([l for _, l, _ in SETS6]); ax.set_xlim(-.6, len(SETS6) - .4)
        ax.set_title(ttl)
    axes[0].set_ylabel('accuracy against the turn-defined label\n(open: held-out correct, filled: error trials)')
    n = E.drop_duplicates('sid')
    fig.suptitle(f'Mouse PPC, decoder trained on correct trials: {len(n)} sessions with ≥ {min_err} error trials per task × turn cell '
                 f'(dark lines: the {int((n.min_error_cell >= strict).sum())} with ≥ {strict})', fontsize=7, y=1.0)
    axes[0].text(.98, .03, 'below 0.5: follows cue identity', transform=axes[0].transAxes, ha='right', va='bottom', fontsize=5.3, color='#444444')
    fig.tight_layout(w_pad=1.0)
    return save(fig, name)
