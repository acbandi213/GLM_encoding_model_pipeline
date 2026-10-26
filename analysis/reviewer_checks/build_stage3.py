"""Builds analysis/reviewer_checks/stage3_pursuit_step.ipynb (Stage 3 of the reviewer checks: the macaque TD reversal by pursuit step direction).

    python analysis/reviewer_checks/build_stage3.py
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=28800 analysis/reviewer_checks/stage3_pursuit_step.ipynb
"""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))

md(r"""# Reviewer checks · Stage 3 — is the macaque TD reversal about where the pursuit target appears?

**Question (reviewer 3).** On backward-step pursuit trials the target first appears on the side opposite to the eye movement. A unit that
codes the side of the *target* rather than the side of the *movement* would then prefer opposite hemifields in saccade and pursuit trials and
land in the TD tail with an index below 0.5. If so, the reversal should disappear on forward-step trials, where the target appears on the
movement side.

**How.** Monkey S, all 16 sessions (Stage 0e: every session has ≥ 47 pursuit trials per hemifield in each step direction; monkey Y is
backward-only and is left out). Saccade trials are always all used. Pursuit trials are restricted to one step direction at a time, after
balancing: in each subsample every one of the six hemifield movement directions has the same number of pursuit trials, and forward and
backward get the same number (the smallest direction × step cell of the session). Twenty subsamples for the per-unit index, five for the
population readouts. A third condition, *mixed*, uses the same number of trials with half from each step direction (trial-count control).
Labels, trial halves and subset draws are the paper's (full setting, labels `066f0f72`); the readout half only keeps the trials of the
condition (`e['decode_mask']`, new sandbox hook). Two-sided Wilcoxon signed-rank, exact P.""")

code(r"""import os, sys, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import wilcoxon, mannwhitneyu
from joblib import Parallel, delayed
warnings.filterwarnings('ignore')
ROOT = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + '/paper_figures'); sys.path.insert(0, ROOT + '/NHP_FEF/FEF_v2')
OUT = os.path.join(ROOT, 'analysis', 'reviewer_checks'); TAB = os.path.join(OUT, 'tables', ''); FIG = os.path.join(OUT, 'figures', '')
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 40)
from analysis.sandbox import sandbox as sb
import analysis.sn_ccgp as sn
from windows import PAPER_WINDOW
from fef import config as CFG
MOUSE, FEF = 'Mouse PPC — choice', 'Macaque FEF — hemifield'
S0 = sb.settings(mode='full', window=PAPER_WINDOW, sn_method='fast', sn_weights=None, gate=None, index='snCCGP', rule=('bins', {MOUSE: 2, FEF: 1}),
                 n_bins={MOUSE: 10, FEF: 5}, norm='zctx', axis='meandiff', min_units=6, n_per_bin={MOUSE: 10, FEF: 6})
sb.init(os.path.join(FIG, 'stage3_sandbox_setup', ''), window=PAPER_WINDOW)
L = sb.label_table(S0, verbose=False); LF = L[L.dataset == FEF]
def wsr(a, b=None):
    a = np.asarray(a, float); d = a if b is None else a - np.asarray(b, float); d = d[np.isfinite(d)]
    return (float(wilcoxon(d).pvalue), len(d)) if len(d) >= 5 and np.any(d != 0) else (np.nan, len(d))
LAB = LF[LF.half == 'all'].set_index(['sid', 'col']); CUT_TD, CUT_TI = float(LAB.cut_lo.iloc[0]), float(LAB.cut_hi.iloc[0])
print(f'paper FEF cuts (all trials, 20 % tails): TD <= {CUT_TD:.4f}, TI >= {CUT_TI:.4f}')""")

md(r"""## Trial metadata and balance (item 4)

The session matrices are the paper's (`setup_population.py`). Step direction (`trial_jump`, +1 forward, −1 backward) and the measured
movement direction come from the same WP1 epoch files, with the same trial mask; the cell asserts that context and hemifield match the
paper's arrays trial for trial.""")
code(r"""FITS, EPD = os.path.join(CFG.RESULTS_DIR, 'fits'), os.path.join(CFG.RESULTS_DIR, 'epochs')
def epoch_path(probe):
    s, h = probe.rsplit('_', 1); return os.path.join(EPD, f'{s if s.startswith("Ya_") else "kendra_scrappy_" + s}_{h}.npz')
probes = sorted(k for k in os.listdir(FITS) if os.path.exists(os.path.join(FITS, k, 'GLM_base_results', 'glm_base_full.pkl')))
RIGHT, LEFT = {7, 0, 1}, {3, 4, 5}; HDIRS = sorted(RIGHT | LEFT)
META, bal_rows = {}, []
for sid, e in sb.SESS_OF[FEF].items():
    if sid.startswith('Ya_'): continue
    ref = None
    for p in sorted(q for q in probes if q.rsplit('_', 1)[0] == sid):
        z = np.load(epoch_path(p), allow_pickle=True); tr = z['trial_truncated'].astype(bool)
        if ref is None: ref = dict(ctx=z['trial_context'].astype(int), ang=z['trial_movement_direction'], jump=z['trial_jump'], trunc=tr.copy())
        else: ref['trunc'] |= tr
    ang = ref['ang']; dirs = np.where(np.isfinite(ang), np.round(np.nan_to_num(ang) / 45.0) % 8, -1).astype(int)
    hemi = np.full(len(dirs), -1); hemi[np.isin(dirs, list(RIGHT))] = 1; hemi[np.isin(dirs, list(LEFT))] = 0
    ok = (~ref['trunc']) & np.isfinite(ang) & np.isin(ref['ctx'], [1, 2]) & (hemi >= 0)
    assert np.array_equal(ref['ctx'][ok], e['ctx']) and np.array_equal(hemi[ok], e['y']), f'{sid}: trial mask differs from the paper loader'
    jump, d8 = ref['jump'][ok], dirs[ok]; pur = e['ctx'] == 2
    cnt = {(d, s): int((pur & (d8 == d) & (jump == s)).sum()) for d in HDIRS for s in (1, -1)}
    n_min = min(cnt.values()); META[sid] = dict(jump=jump, d8=d8, n_min=n_min)
    bal_rows.append(dict(session=sid, **{f'fwd_{int(d * 45)}': cnt[d, 1] for d in HDIRS}, **{f'bwd_{int(d * 45)}': cnt[d, -1] for d in HDIRS},
                         n_per_direction_used=n_min, pursuit_trials_per_condition=6 * n_min, per_hemifield=3 * n_min, saccade_trials=int((e['ctx'] == 1).sum()),
                         direction_units=len(e['group'])))
BAL = pd.DataFrame(bal_rows); BAL.to_csv(TAB + 'stage3_balance.csv', index=False); print(BAL.to_string(index=False))
assert (BAL.per_hemifield >= 8).all()
def masks(e, m, rng):
    # one balanced subsample (e = session entry, m = META[sid]): n_min pursuit trials per hemifield movement direction in each step
    # condition; 'mixed' = half from each step. Self-contained so that joblib workers can run it.
    pur = e['ctx'] == 2; out = {k: np.zeros(len(e['y']), bool) for k in ('forward', 'backward', 'mixed')}
    h = m['n_min'] // 2
    for d in HDIRS:
        for s, k in ((1, 'forward'), (-1, 'backward')):
            pick = rng.permutation(np.flatnonzero(pur & (m['d8'] == d) & (m['jump'] == s)))
            out[k][pick[:m['n_min']]] = True; out['mixed'][pick[:h]] = True
    return {k: v | (e['ctx'] == 1) for k, v in out.items()}""")

md(r"""## 1, 2 · The per-unit index by step direction

Index of every direction unit (the paper's estimator on raw spike counts: one-unit threshold, 5-fold within task, train one task / test
the other), on all saccade trials plus one balanced pursuit condition; mean over 20 subsamples.""")
code(r"""N_SUB = 20; rows = []
for sid, e in sb.SESS_OF[FEF].items():
    if sid not in META: continue
    g = np.asarray(e['group'], int); acc = {k: [] for k in ('forward', 'backward', 'mixed')}
    for r in range(N_SUB):
        for k, m in masks(e, META[sid], np.random.default_rng([31, r, sb.SID_IX[FEF][sid]])).items():
            M = sn._decode_matrix(e['X'][m][:, g].astype(float), e['y'][m], e['ctx'][m], method='fast'); s_ = sn._summarise(M)
            acc[k].append(np.vstack([s_['snCCGP'], s_['sn_within'], M['1_2'], M['2_1'], M['2_2']]))
    A = {k: np.nanmean(v, 0) for k, v in acc.items()}
    rows.append(pd.DataFrame(dict(sid=sid, col=g, **{f'{q}_{k}': A[k][i] for k in A for i, q in enumerate(('index', 'within', 'sac_to_pur', 'pur_to_sac', 'within_pur'))})))
U = pd.concat(rows, ignore_index=True); U = U.merge(LAB[['snCCGP', 'cls']].reset_index(), on=['sid', 'col'], how='left')
U.to_csv(TAB + 'stage3_unit_index.csv', index=False, float_format='%.17g')
d = U.index_forward - U.index_backward; per = U.assign(d=d).groupby('sid').d.median()
print(f'units {len(U)}, sessions {U.sid.nunique()} (monkey S)')
print(f'index forward − backward over units: mean {d.mean():+.4f}, median {d.median():+.4f}, Wilcoxon P = {wsr(d)[0]!r} (n = {wsr(d)[1]})')
print(f'over sessions (median per session): mean {per.mean():+.4f}, {int((per > 0).sum())}/{len(per)} sessions > 0, Wilcoxon P = {wsr(per)[0]!r}')
dm = U.index_mixed - U.index_backward; print(f'control, mixed − backward over units: mean {dm.mean():+.4f}, P = {wsr(dm)[0]!r}')
rows = []
for c in ('TD', 'Int', 'TI'):
    u = U[U.cls == c]; dd = u.index_forward - u.index_backward; ps = u.assign(d=dd).groupby('sid').d.median()
    rows.append(dict(cls=c, n_units=len(u), index_paper=u.snCCGP.mean(), index_forward=u.index_forward.mean(), index_backward=u.index_backward.mean(), index_mixed=u.index_mixed.mean(),
                     frac_forward_above_05=(u.index_forward > .5).mean(), frac_backward_above_05=(u.index_backward > .5).mean(), frac_mixed_above_05=(u.index_mixed > .5).mean(),
                     d_fwd_bwd=dd.mean(), P_units=wsr(dd)[0], n_sessions=len(ps), sessions_fwd_gt_bwd=f'{int((ps > 0).sum())}/{len(ps)}', P_sessions=wsr(ps)[0],
                     sac_to_pur_fwd=u.sac_to_pur_forward.mean(), sac_to_pur_bwd=u.sac_to_pur_backward.mean(), pur_to_sac_fwd=u.pur_to_sac_forward.mean(), pur_to_sac_bwd=u.pur_to_sac_backward.mean(),
                     within_pur_fwd=u.within_pur_forward.mean(), within_pur_bwd=u.within_pur_backward.mean()))
CL = pd.DataFrame(rows); CL.to_csv(TAB + 'stage3_index_by_class.csv', index=False, float_format='%.17g')
print('\nmode: full (20 balanced subsamples) · by the paper\'s class (all-trial index, 20 % tails)'); print(CL.round(4).T.to_string())""")
code(r"""COL = {'TD': '#111111', 'Int': '#BBBBBB', 'TI': '#1E86B5'}
fig, ax = plt.subplots(figsize=(2.8, 2.6))
for c in ('Int', 'TD', 'TI'):
    u = U[U.cls == c]; ax.scatter(u.index_backward, u.index_forward, s=5, color=COL[c], alpha=.7, lw=0, label=f'{c} (n = {len(u)})')
for v in (CUT_TD, CUT_TI): ax.axvline(v, color='#777777', lw=.5, ls=':'); ax.axhline(v, color='#777777', lw=.5, ls=':')
ax.plot([.1, .95], [.1, .95], 'k--', lw=.6); ax.set_xlim(.1, .95); ax.set_ylim(.1, .95)
ax.set_xlabel('index, backward-step pursuit trials', fontsize=7); ax.set_ylabel('index, forward-step pursuit trials', fontsize=7)
ax.set_title('Monkey S, direction units (dotted = paper 20 % cuts)', fontsize=6.5); ax.legend(frameon=False, fontsize=5.5, loc='upper left'); ax.tick_params(labelsize=6)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(FIG + 'stage3_index_fwd_vs_bwd.png', dpi=200, facecolor='white'); plt.savefig(FIG + 'stage3_index_fwd_vs_bwd.svg', facecolor='white'); plt.show()""")

md(r"""## 3 · TD-only / random / TI-only readouts by step direction

Figure 4n exactly (size-matched populations, coding-direction readout on per-task z-scored activity, 10 splits × 2 directions, 5 draws),
except that the readout half keeps only saccade trials plus one balanced pursuit condition; 5 subsamples. saccade → pursuit and pursuit →
saccade are reported separately and averaged.""")
code(r"""N_SUB3 = 5
def job(sid, e, meta, six, Ls, cond, r):
    rng = np.random.default_rng([31, r, six]); m = masks(e, meta, rng)[cond]; e2 = dict(e, decode_mask=m); rows = []
    for seed in range(S0['splits']):
        for x in sb._three_job(FEF, sid, seed, e2, six, Ls[Ls.seed == seed], S0): rows.append(dict(x, cond=cond, sub=r))
    return rows
out = Parallel(n_jobs=-1)(delayed(job)(sid, sb.SESS_OF[FEF][sid], META[sid], sb.SID_IX[FEF][sid], LF[LF.sid == sid], cond, r)
                          for sid in META for cond in ('forward', 'backward', 'mixed') for r in range(N_SUB3))
T3 = pd.DataFrame([x for xx in out for x in xx]); T3.to_csv(TAB + 'stage3_three_point_rows.csv', index=False, float_format='%.17g')
C3 = T3.groupby(['sid', 'cond', 'pop'], as_index=False)[['within_cd', 'across_cd', 'across_12', 'across_21', 'within_2']].mean()
rows = []
for cond in ('forward', 'backward', 'mixed'):
    for ycol, lab in (('across_12', 'saccade → pursuit'), ('across_21', 'pursuit → saccade'), ('across_cd', 'mean of both'), ('within_2', 'within pursuit')):
        W = C3[C3.cond == cond].pivot(index='sid', columns='pop', values=ycol).dropna()
        rows.append(dict(cond=cond, measure=lab, n=len(W), TD=W.TD.mean(), random=W.random.mean(), TI=W.TI.mean(), P_TD_vs_05=wsr(W.TD - .5)[0],
                         P_TD_random=wsr(W.TD, W.random)[0], P_TI_random=wsr(W.TI, W.random)[0], sessions_TD_below_05=f'{int((W.TD < .5).sum())}/{len(W)}'))
for ycol, lab in (('across_12', 'saccade → pursuit'), ('across_21', 'pursuit → saccade'), ('across_cd', 'mean of both')):
    Wf = C3[C3.cond == 'forward'].pivot(index='sid', columns='pop', values=ycol); Wb = C3[C3.cond == 'backward'].pivot(index='sid', columns='pop', values=ycol)
    ix = Wf.dropna().index.intersection(Wb.dropna().index)
    for p in ('TD', 'random', 'TI'):
        rows.append(dict(cond='forward − backward', measure=lab, n=len(ix), **{p: (Wf.loc[ix, p] - Wb.loc[ix, p]).mean()}, **{f'P_{p}_fwd_vs_bwd': wsr(Wf.loc[ix, p], Wb.loc[ix, p])[0]}))
TP3 = pd.DataFrame(rows); TP3.to_csv(TAB + 'stage3_three_point.csv', index=False, float_format='%.17g')
print('mode: full (10 splits x 2 directions, 5 draws, 5 balanced subsamples)'); print(TP3.round(4).to_string(index=False))""")
code(r"""POP = {'TD': '#111111', 'random': '#D9B449', 'TI': '#1E86B5'}
fig, axs = plt.subplots(2, 3, figsize=(6.0, 3.6), sharey=True)
for i, cond in enumerate(('forward', 'backward')):
    for j, (ycol, lab) in enumerate((('across_12', 'saccade → pursuit'), ('across_21', 'pursuit → saccade'), ('across_cd', 'mean'))):
        ax = axs[i, j]; W = C3[C3.cond == cond].pivot(index='sid', columns='pop', values=ycol).dropna()[['TD', 'random', 'TI']]
        for _, r in W.iterrows(): ax.plot([0, 1, 2], r.values, color='#DDDDDD', lw=.4)
        for x, p in enumerate(W.columns): ax.errorbar(x, W[p].mean(), yerr=W[p].sem(), fmt='o', color=POP[p], ms=4)
        ax.axhline(.5, color='k', ls='--', lw=.6); ax.set_xticks([0, 1, 2]); ax.set_xticklabels(['TD only', 'random', 'TI only'], fontsize=6)
        ax.set_title(f'{cond} step · {lab} (n = {len(W)})', fontsize=6.5); ax.tick_params(labelsize=6); ax.set_ylim(0, 1.02)
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
    axs[i, 0].set_ylabel('across-task accuracy', fontsize=7)
plt.tight_layout(); plt.savefig(FIG + 'stage3_three_point_by_step.png', dpi=200, facecolor='white'); plt.savefig(FIG + 'stage3_three_point_by_step.svg', facecolor='white'); plt.show()""")

md(r"""## 5 · The GLM step-direction term

`delta_jump` (unique ΔFDE of the step-direction × target-onset group; a main effect of step direction, not a target-side term; monkey S
only — the group is dropped for monkey Y) for TI and TD units. Within session: rank-sum over units; across sessions: signed-rank of the
per-session median difference.""")
code(r"""PN = pd.read_csv(os.path.join(ROOT, 'paper_figures', 'figures', 'figure_3', 'per_neuron_fef.csv'))
colmap = []
for sid in META:
    off = 0
    for p in sorted(q for q in probes if q.rsplit('_', 1)[0] == sid):
        nu = np.load(epoch_path(p), allow_pickle=True)['counts_saccade'].shape[1]; colmap.append(pd.DataFrame(dict(sid=sid, col=off + np.arange(nu), unit_key=p, neuron_idx=np.arange(nu)))); off += nu
G = U[['sid', 'col', 'cls']].merge(pd.concat(colmap), on=['sid', 'col']).merge(PN[['unit_key', 'neuron_idx', 'neuron_class', 'delta_jump']], on=['unit_key', 'neuron_idx'])
assert (G.neuron_class == 'Direction').all() and len(G) == len(U)
rows = []
for sid, g in G.groupby('sid'):
    a, b = g[g.cls == 'TI'].delta_jump, g[g.cls == 'TD'].delta_jump
    rows.append(dict(sid=sid, n_TI=len(a), n_TD=len(b), med_TI=a.median(), med_TD=b.median(), P_ranksum=mannwhitneyu(a, b).pvalue if min(len(a), len(b)) >= 3 else np.nan))
GJ = pd.DataFrame(rows); GJ.to_csv(TAB + 'stage3_glm_jump.csv', index=False, float_format='%.17g'); print(GJ.round(5).to_string(index=False))
ok = GJ.dropna(subset=['med_TI', 'med_TD'])
print(f"\nunits: TI mean {G[G.cls == 'TI'].delta_jump.mean():.5f} (n = {int((G.cls == 'TI').sum())}), TD mean {G[G.cls == 'TD'].delta_jump.mean():.5f} (n = {int((G.cls == 'TD').sum())}); "
      f"rank-sum over all units P = {mannwhitneyu(G[G.cls == 'TI'].delta_jump, G[G.cls == 'TD'].delta_jump).pvalue!r}")
print(f"sessions (n = {len(ok)}): median TI − TD {np.median(ok.med_TI - ok.med_TD):+.5f}, Wilcoxon P = {wsr(ok.med_TI, ok.med_TD)[0]!r}; "
      f"sessions with a within-session rank-sum P < 0.05: {int((GJ.P_ranksum < .05).sum())}/{int(GJ.P_ranksum.notna().sum())}")""")

nb['cells'] = C; nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, os.path.join(HERE, 'stage3_pursuit_step.ipynb')); print('written', os.path.join(HERE, 'stage3_pursuit_step.ipynb'))
