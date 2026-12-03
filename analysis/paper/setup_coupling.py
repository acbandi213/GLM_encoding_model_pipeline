"""
setup_coupling.py — shared setup for Fig5 / FigS5 (same-side coupling): style, colours and the loaders for the two coupling runs.

    mouse : models/unisensory/GLM_ti_td_side_coupling.py        -> {BASE_DATA_PATH}/{mouse}/{date}/GLM_ti_td_side*_results/side_session.pkl
    FEF   : NHP_FEF/FEF_v2/models/GLM_single_neuron_coupling_tasksplit.py -> {RESULTS_DIR}/single_neuron_coupling/{edges,targets}_tasksplit.pkl
    mouse weights : models/unisensory/GLM_ti_td_side_joint.py -> .../GLM_ti_td_side_results/side_joint_session.pkl

Nothing is fitted here; the notebook only reads finished runs.  Use as  %run -i ../paper/setup_coupling.py
"""
import os, sys, pickle, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.stats import wilcoxon
warnings.filterwarnings('ignore')
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))   # repo root, from this file
if ROOT not in sys.path: sys.path.insert(0, ROOT)
from core.session_pipeline import BASE_DATA_PATH
from config.session_registry import PPC_AVC
import analysis.ti_td_noise_corr as NC
import analysis.ti_td_unique_gain as UG          # ΔFDE by source category from the fitted joint models (no refits)
# ── Plot style (as in Figure_3_analysis_plots.ipynb) ───────────────────────
rcParams['font.family']       = 'Arial'
rcParams['axes.spines.right'] = False
rcParams['axes.spines.top']   = False
rcParams['axes.labelsize']    = 7
rcParams['xtick.labelsize']   = 7
rcParams['ytick.labelsize']   = 7
rcParams['figure.dpi']        = 800
POP_COL = {'TI': '#333333', 'TD': '#A0A0A0', 'random': '#D9B44A'}; MK_MARK = {'S': 'o', 'Y': 's'}
TI_COLOR, TD_COLOR, CTL_COLOR = POP_COL['TI'], POP_COL['TD'], POP_COL['random']
pstr = lambda p: '***' if p < .001 else ('**' if p < .01 else ('*' if p < .05 else f'p={p:.2f}'))
FEF_RES = '/Volumes/Akhil Data/Akhil/FEF_Data/model_results_v2/single_neuron_coupling'

# ── fixed panel geometry: every matched mouse / monkey panel has the same canvas AND the same axes box ──────────────
# (tight_layout + bbox_inches='tight' resize a figure to its labels, so two "identical" plots come out different shapes;
#  these panels therefore use a fixed subplots_adjust and are saved WITHOUT bbox_inches='tight')
BAR_FIGSIZE, BAR_ADJ = (3.8, 1.8), dict(left=.17, right=.985, bottom=.27, top=.86, wspace=.12)
SCAT_FIGSIZE, SCAT_ADJ = (4.4, 2.0), dict(left=.12, right=.985, bottom=.22, top=.88, wspace=.55)


def bar_axes():
    fig, axes = plt.subplots(1, 2, figsize=BAR_FIGSIZE, sharey=True); fig.subplots_adjust(**BAR_ADJ); return fig, axes


def scatter_axes():
    fig, axes = plt.subplots(1, 2, figsize=SCAT_FIGSIZE); fig.subplots_adjust(**SCAT_ADJ); return fig, axes


fef_session = lambda probe: probe.rsplit('_', 1)[0]      # FEF statistics unit = session (both hemispheres' units pooled; pairs stay within a hemisphere)

# source blocks of the mouse model: key, tick label, colour, alpha  (dark = same side as the target, light = opposite side)
BLK = [('sTI', 'TI\nsame', TI_COLOR, .9), ('oTI', 'TI\nopp.', TI_COLOR, .4), ('sTD', 'TD\nsame', TD_COLOR, .9),
       ('oTD', 'TD\nopp.', TD_COLOR, .4), ('CTL', 'control', CTL_COLOR, .9)]


def load_mouse(model_dir):
    """Per-target table of one GLM_ti_td_side_coupling variant; coupling gain g_<block> = FDE(task + block) − FDE(task)."""
    rows = []
    for m, ds in PPC_AVC.items():
        for d in ds:
            p = os.path.join(BASE_DATA_PATH, m, d, model_dir, 'side_session.pkl')
            if not os.path.exists(p): continue
            with open(p, 'rb') as f: S = pickle.load(f)
            n = len(S['target_idx'])
            r = pd.DataFrame({k: v for k, v in S.items() if isinstance(v, np.ndarray) and v.ndim == 1 and len(v) == n})
            r['unit'], r['animal'] = f'{m}_{d}', m
            rows.append(r)
    if not rows: return None
    T = pd.concat(rows, ignore_index=True)
    for k, _, _, _ in BLK: T['g_' + k] = T['fde_' + k] - T['fde_base']
    T['near'] = T[[c for c in T.columns if c.startswith('near_')]].any(axis=1)
    num = [c for c in T.columns if c.startswith(('g_', 'fde_'))] + ['n_block', 'snCCGP', 'sn_within', 'dprime', 'near']
    return T.groupby(['unit', 'animal', 'target_idx', 'target_cls'], as_index=False)[num].mean()   # Int / control targets: mean of the two folds


def mouse_sessions(T, cls, min_block=0, drop_near=False):
    """One row per session: mean coupling gain of each block on the targets of class `cls`."""
    t = T[(T.target_cls == cls) & (T.n_block >= min_block)]
    if drop_near: t = t[~t.near.astype(bool)]
    return t.groupby(['unit', 'animal'])[['g_' + k for k, _, _, _ in BLK]].mean().dropna()


def mouse_report(T, tag, **kw):
    for cls, tests in (('TI', (('sTI', 'oTI'), ('sTI', 'sTD'), ('sTI', 'CTL'))), ('TD', (('sTD', 'oTD'), ('sTD', 'sTI'), ('sTD', 'CTL'))),
                       ('Int', (('sTI', 'sTD'),)), ('CTL', (('sTI', 'CTL'),))):
        s = mouse_sessions(T, cls, **kw)
        if len(s) < 6: continue
        print(f'[{tag}] {cls} targets (n={len(s)} sessions): ' + '  '.join(f'{k} {s["g_" + k].mean():+.4f}' for k, _, _, _ in BLK))
        for a, b in tests:
            print(f'       {a} vs {b}: {a} larger in {np.mean(s["g_" + a] > s["g_" + b])*100:.0f}% of sessions, p={wilcoxon(s["g_" + a], s["g_" + b])[1]:.1e}')


def load_fef():
    """FEF single-neuron coupling: edges (target <- source weights, with side congruence) and targets (total gain)."""
    E, T = pd.read_pickle(os.path.join(FEF_RES, 'edges.pkl')), pd.read_pickle(os.path.join(FEF_RES, 'targets.pkl'))
    S = pd.read_csv(os.path.join(NC.CACHE, 'fef_side_movement_locked.csv'))[['probe', 'neuron_idx', 'd_sac', 'd_pur']]
    for s in ('target', 'source'):
        E = E.merge(S.rename(columns={'neuron_idx': s, 'd_sac': f'ds_{s[0]}', 'd_pur': f'dp_{s[0]}'}), on=['probe', s], how='left')
    same_sac, same_pur = np.sign(E.ds_t) == np.sign(E.ds_s), np.sign(E.dp_t) == np.sign(E.dp_s)
    E['cong'] = np.where(same_sac & same_pur, 'same', np.where(~same_sac & ~same_pur, 'opposite', 'mixed'))   # same / opposite side in BOTH tasks
    T['gain'] = T.fde_full - T.fde_base
    return E, T


def fef_per_target(E):
    """Per target unit: mean signed coupling weight from same-side own-class, opposite-side own-class and other-class sources."""
    out = {}
    for cls, other in (('TI', 'TD'), ('TD', 'TI')):
        e = E[E.cls_t == cls]; key = ['probe', 'monkey', 'target']
        out[cls] = pd.DataFrame({'own_same': e[(e.cls_s == cls) & (e.cong == 'same')].groupby(key).w_sum.mean(),
                                 'own_opp': e[(e.cls_s == cls) & (e.cong == 'opposite')].groupby(key).w_sum.mean(),
                                 'other': e[e.cls_s == other].groupby(key).w_sum.mean()})
    return out


# ── coupling WEIGHTS in the five source categories (same axes in both species) ─────────────────────────────────────
FIVE = ['TI same', 'TI opp', 'TD same', 'TD opp', 'control']
FIVE_STYLE = [(TI_COLOR, .9), (TI_COLOR, .4), (TD_COLOR, .9), (TD_COLOR, .4), (CTL_COLOR, .9)]
FIVE_TICKS = ['TI\nsame', 'TI\nopp.', 'TD\nsame', 'TD\nopp.', 'control']


def load_fef_weights():
    """FEF task-specific single-neuron coupling.  Returns (per-target table, targets table).
    Per target unit: mean signed coupling weight from each of the five source categories, side congruence judged INSIDE each
    task (movement-locked d'), the two tasks pooled afterwards.  Columns session / monkey / probe / target / target_cls + FIVE."""
    E = pd.read_pickle(os.path.join(FEF_RES, 'edges_tasksplit.pkl')); T = pd.read_pickle(os.path.join(FEF_RES, 'targets_tasksplit.pkl'))
    S = pd.read_csv(os.path.join(NC.CACHE, 'fef_side_movement_locked.csv'))
    L = S.melt(id_vars=['probe', 'neuron_idx'], value_vars=['d_sac', 'd_pur'], var_name='task', value_name='d'); L['task'] = L.task.str[2:]
    E = E.merge(L.rename(columns={'neuron_idx': 'target', 'd': 'd_t'}), on=['probe', 'target', 'task'], how='left')
    E = E.merge(L.rename(columns={'neuron_idx': 'source', 'd': 'd_s'}), on=['probe', 'source', 'task'], how='left')
    E['cat'] = np.where(E.cls_s == 'CTL', 'control', np.where(E.cls_s == 'Int', 'Int', E.cls_s + np.where(np.sign(E.d_t) == np.sign(E.d_s), ' same', ' opp')))
    E['session'] = E.probe.map(fef_session)
    P = E[E.cat.isin(FIVE)].groupby(['session', 'monkey', 'probe', 'target', 'cls_t', 'cat']).w_sum.mean().unstack('cat').reset_index()
    T['gain'], T['session'] = T.fde_full - T.fde_base, T.probe.map(fef_session)
    return P.rename(columns={'cls_t': 'target_cls', 'monkey': 'animal', 'session': 'unit'}), T


def load_mouse_weights(min_block=0):
    """Mouse joint fit (all five blocks in one model): per target neuron, mean signed coupling weight per source category."""
    rows = []
    for m, ds in PPC_AVC.items():
        for d in ds:
            p = os.path.join(BASE_DATA_PATH, m, d, 'GLM_ti_td_side_results', 'side_joint_session.pkl')
            if os.path.exists(p): rows.append(pd.read_pickle(p))
    if not rows: return None
    J = pd.concat(rows, ignore_index=True); J = J[J.n_block >= min_block]
    J['cat'] = np.where(J.src_cls == 'CTL', 'control', J.src_cls + np.where(J.same_side, ' same', ' opp'))
    return J.groupby(['unit', 'animal', 'target', 'target_cls', 'cat']).w_sum.mean().unstack('cat').reset_index()


def five_weight_bars(P, species, ylabel='Coupling weight', min_targets=1):
    """(also used for the ΔFDE-by-category tables of UG.build — any per-target table with the FIVE columns)
    The five-bar panel (TI targets | TD targets) on a per-target table with the FIVE columns; one dot = one session."""
    fig, axes = bar_axes(); rng = np.random.default_rng(42); lims = []
    for ax, cls in zip(axes, ('TI', 'TD')):
        g = P[P.target_cls == cls]; s = g.groupby(['unit', 'animal'])[FIVE].mean().dropna()
        for xi, (k, (color, a)) in enumerate(zip(FIVE, FIVE_STYLE)):
            v = s[k].values
            ax.bar(xi, v.mean(), yerr=v.std() / np.sqrt(len(v)), width=.62, color=color, alpha=a, error_kw=dict(elinewidth=1, capsize=2.5, ecolor='#333333'), zorder=2)
            for mk in (('S', 'Y') if species == 'fef' else (None,)):
                kk = np.ones(len(s), bool) if mk is None else (s.index.get_level_values('animal') == mk)
                ax.scatter(xi + rng.uniform(-.14, .14, kk.sum()), v[kk], color='#222222', s=4, alpha=.4, zorder=3, linewidths=0, marker='o' if mk is None else MK_MARK[mk])
        own, oth = f'{cls} same', ('TD same' if cls == 'TI' else 'TI same'); top = np.percentile(s.values, 98)
        for b, h in ((oth, 1.02), ('control', 1.16)):
            xa, xb = FIVE.index(own), FIVE.index(b); p = wilcoxon(s[own], s[b])[1]
            ax.plot([xa, xa, xb, xb], [top * h, top * (h + .02), top * (h + .02), top * h], lw=.6, color='k'); ax.text((xa + xb) / 2, top * (h + .02), pstr(p), ha='center', va='bottom', fontsize=4.5)
        ax.axhline(0, color='#555555', lw=.6, ls='--'); ax.set_xticks(range(5)); ax.set_xticklabels(FIVE_TICKS, fontsize=5.5)
        ax.set_title(f'{cls} targets (n={len(s)} sessions)', fontsize=6.5); lims.append((min(0, np.percentile(s.values, 1) * 1.3), top * 1.35))
        print(f'{"Mouse PPC" if species == "mouse" else "Macaque FEF"} — {cls} targets (n={len(s)} sessions' + (f'; S {sum(s.index.get_level_values("animal") == "S")}, Y {sum(s.index.get_level_values("animal") == "Y")}' if species == 'fef' else '') + '): ' + '  '.join(f'{k} {s[k].mean():+.4f}' for k in FIVE))
        for a_, b_ in ((own, own.replace('same', 'opp')), (own, oth), (own, 'control')):
            print(f'       {a_} vs {b_}: larger in {np.mean(s[a_] > s[b_])*100:.0f}% of sessions, p={wilcoxon(s[a_], s[b_])[1]:.1e}')
    axes[0].set_ylim(min(l for l, _ in lims), max(h for _, h in lims)); axes[0].set_ylabel(ylabel, fontsize=7)
    return fig
