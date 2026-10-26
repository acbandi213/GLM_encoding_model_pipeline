"""Builds analysis/reviewer_checks/stage1_frozen.ipynb (Stage 1 of the reviewer checks: frozen-preprocessing transfer).

    python analysis/reviewer_checks/build_stage1.py
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=21600 analysis/reviewer_checks/stage1_frozen.ipynb
"""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))

md(r"""# Reviewer checks · Stage 1 — does transfer survive frozen preprocessing?

**Question (reviewer 1).** In every choice readout of the paper the target task is z-scored with its own mean and s.d. (Stage 0b). Does
across-task transfer survive when the whole mapping from activity to prediction is frozen on the source task?

**How.** Two new readout normalizations, next to the paper's `zctx` (per-task z-score, target recentred):

* `zsrc` — each neuron's mean and s.d. come from the source task's **training trials only** and are applied unchanged to the target task;
  no recentring. Within-task accuracy: the statistics are estimated inside each training fold and applied to the held-out fold.
* `raw` — the window means as stored (mouse: dF/F minus the previous trial's baseline; macaque: spike counts); source-task axis and
  threshold, no scaling at all. The most literal frozen readout.

Same functions, new flags (`sandbox.cd_fit(scale='train')`, `setup_fig2.pg_rule(scale='train')`); the default path is byte-identical to the
cached tables. Everything at the **full** setting on the v5 data (mouse window −2 to −1 s before turn onset; macaque ±50 ms around movement
onset). Session = unit; macaque probes pooled within a session (sandbox) or averaged per session (Fig. 2 pipeline, as in the paper).
Two-sided Wilcoxon signed-rank, exact P.""")

code(r"""import os, sys, json, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import wilcoxon
warnings.filterwarnings('ignore')
ROOT = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + '/paper_figures')
OUT = os.path.join(ROOT, 'analysis', 'reviewer_checks'); TAB = os.path.join(OUT, 'tables', ''); FIG = os.path.join(OUT, 'figures', '')
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 40)
NORMS = ('zctx', 'zsrc', 'raw'); NLAB = {'zctx': 'per-task z-score (paper)', 'zsrc': 'frozen z-score (source training trials)', 'raw': 'raw activity, frozen'}
SPECIES = {'mouse': 'Mouse PPC', 'fef': 'Macaque FEF'}
def wsr(a, b=None):
    a = np.asarray(a, float); d = a if b is None else a - np.asarray(b, float); d = d[np.isfinite(d)]
    return (float(wilcoxon(d).pvalue), len(d)) if len(d) >= 5 and np.any(d != 0) else (np.nan, len(d))""")

md(r"""## 1 · Figure 2: all choice neurons, within and across task

The Figure 2 pipeline itself (`setup_fig2.py`, primary convention `per_context-meandiff-rc-corrected`, its own window and trial set), run
again under the two frozen conventions. First a check that the default convention reproduces the logged Figure 2 values.""")
code(r"""fig_dir = os.path.join(FIG, 'stage1_fig2_setup', ''); os.makedirs(fig_dir, exist_ok=True)
%run -i "{ROOT}/analysis/paper/setup_fig2.py"
ref = pd.read_csv(os.path.join(ROOT, 'paper_figures', 'tables', 'fig2.csv'), float_precision='round_trip')
for tag, panel in (('mouse', 'f'), ('fef', 'j')):
    r = ref[(ref.Panel == panel) & (ref.Measure == 'Decoding accuracy')].set_index('Group / comparison').Mean
    s = PG[tag]['sess']
    print(f"{tag}: within {s.within.mean()!r} vs logged {r['Within task']!r}; across {s.across.mean()!r} vs logged {r['Across task']!r} -> "
          f"identical: {s.within.mean() == r['Within task'] and s.across.mean() == r['Across task']}")""")
code(r"""F2 = {'zctx': {t: PG[t]['sess'] for t in PG}}
for k in ('zsrc', 'raw'):
    F2[k] = {t: pg_headline(t, conv=FROZEN_CONVENTIONS[k], keep_X=False, verbose=False)['sess'] for t in PG}
rows, sess_rows = [], []
for t in PG:
    base = F2['zctx'][t].set_index('session')
    for k in NORMS:
        s = F2[k][t].set_index('session').loc[base.index]
        p_wa, n = wsr(s.within, s.across); p_a5, _ = wsr(s.across - .5)
        r = dict(species=SPECIES[t], norm=k, n=n, within=s.within.mean(), within_sem=s.within.sem(), across=s.across.mean(), across_sem=s.across.sem(),
                 P_within_vs_across=p_wa, P_across_vs_chance=p_a5)
        if k != 'zctx':
            r['d_across_vs_zctx'] = (s.across - base.across).mean(); r['P_across_vs_zctx'] = wsr(s.across, base.across)[0]
            r['d_within_vs_zctx'] = (s.within - base.within).mean(); r['P_within_vs_zctx'] = wsr(s.within, base.within)[0]
        rows.append(r)
        sess_rows.append(s[['animal', 'within', 'across']].reset_index().assign(species=SPECIES[t], norm=k))
FIG2 = pd.DataFrame(rows); FIG2.to_csv(TAB + 'stage1_fig2_within_across.csv', index=False, float_format='%.17g')
pd.concat(sess_rows).to_csv(TAB + 'stage1_fig2_sessions.csv', index=False, float_format='%.17g')
print('mode: full (the Figure 2 pipeline has one setting); mean ± s.e.m. over sessions')
print(FIG2.round(4).to_string(index=False))""")
code(r"""fig, axs = plt.subplots(1, 2, figsize=(5.2, 2.5))
for ax, t in zip(axs, PG):
    b = F2['zctx'][t].set_index('session')
    for k, mk, c in (('zsrc', 'o', '#1E86B5'), ('raw', 's', '#D9B449')):
        s = F2[k][t].set_index('session').loc[b.index]; ax.scatter(b.across, s.across, s=12, marker=mk, color=c, alpha=.8, lw=0, label=NLAB[k])
    ax.plot([.3, 1], [.3, 1], 'k--', lw=.6); ax.axhline(.5, color='#999999', lw=.5, ls=':'); ax.axvline(.5, color='#999999', lw=.5, ls=':')
    ax.set_xlim(.3, 1); ax.set_ylim(.3, 1); ax.set_xlabel('across-task accuracy, per-task z-score (paper)', fontsize=7)
    ax.set_ylabel('across-task accuracy, frozen', fontsize=7); ax.set_title(SPECIES[t] + ' — all choice neurons (Fig. 2)', fontsize=7); ax.tick_params(labelsize=6)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
axs[0].legend(frameon=False, fontsize=5.5, loc='upper left')
plt.tight_layout(); plt.savefig(FIG + 'stage1_fig2_zctx_vs_frozen.png', dpi=200, facecolor='white'); plt.savefig(FIG + 'stage1_fig2_zctx_vs_frozen.svg', facecolor='white'); plt.show()""")

md(r"""## 2 · Figures 4h,n and ED 5: TD-only / random / TI-only subsets and removal

The sandbox at the paper's full setting (`figure_4.ipynb`: 10 trial splits × 2 directions, 5 draws per subset, 50 random removals; labels
from one half, readout on the other; same labels `066f0f72` for every normalization). Only the readout normalization changes.""")
code(r"""from analysis.sandbox import sandbox as sb
from windows import PAPER_WINDOW
def settings(norm):
    return sb.settings(mode='full', window=PAPER_WINDOW, sn_method='fast', sn_weights=None, gate=None, index='snCCGP',
                       rule=('bins', {'Mouse PPC — choice': 2, 'Macaque FEF — hemifield': 1}), n_bins={'Mouse PPC — choice': 10, 'Macaque FEF — hemifield': 5},
                       norm=norm, axis='meandiff', min_units=6, n_per_bin={'Mouse PPC — choice': 10, 'Macaque FEF — hemifield': 6})
sb.init(os.path.join(FIG, 'stage1_sandbox_setup', ''), window=PAPER_WINDOW)
L = sb.label_table(settings('zctx'), verbose=False)
TP, LS, S2 = {}, {}, {}
for k in NORMS:
    S = settings(k); print(k, '-> readouts', sb.shash(S, sb.DEC_KEYS), flush=True)
    TP[k] = sb.three_point(L, S); LS[k] = sb.lesions(L, S); S2[k] = sb.all_neurons(S)[0]""")
code(r"""rows = []
for k in NORMS:
    st = sb.three_point_stats(TP[k]); st.insert(0, 'norm', k); rows.append(st)
TPS = pd.concat(rows, ignore_index=True); TPS.to_csv(TAB + 'stage1_three_point.csv', index=False, float_format='%.17g')
print('mode: full · three-point (Fig. 4h, n), session means'); print(TPS[TPS.y == 'across_cd'].round(4).to_string(index=False))
print(); print(TPS[TPS.y == 'within_cd'].round(4).to_string(index=False))
# the retained fraction per session, (across − 0.5) / (within − 0.5)
rows = []
for k in NORMS:
    for name, d in TP[k].groupby('dataset', sort=False):
        W = d.pivot(index='sid', columns='pop', values=['within_cd', 'across_cd']).dropna(); R = (W.across_cd - .5) / (W.within_cd - .5)
        rows.append(dict(norm=k, dataset=sb.SHORT[name], n=len(R), **{f'retained_{p}': R[p].mean() for p in ('TD', 'random', 'TI')}))
print(); print(pd.DataFrame(rows).round(3).to_string(index=False))""")
code(r"""rows = []
for k in NORMS:
    st = sb.lesion_stats(LS[k]); st.insert(0, 'norm', k); rows.append(st)
LST = pd.concat(rows, ignore_index=True); LST.to_csv(TAB + 'stage1_removal.csv', index=False, float_format='%.17g')
keep = LST[LST.variable.isin(['within', 'across']) & LST.lesion.isin(['− TI', '− TD', '− random'])]
print('mode: full · removal (ED 5): change from the whole population; vs_random = change minus its size-matched random removal')
print(keep[['norm', 'species', 'variable', 'lesion', 'n_sessions', 'acc_all', 'change', 'vs_random', 'p', 'sessions_below_random']].round(4).to_string(index=False))""")
code(r"""rows = []
for k in NORMS:
    for name, d in S2[k].groupby('dataset', sort=False):
        rows.append(dict(norm=k, dataset=sb.SHORT[name], n=len(d), within=d.within_cd.mean(), across=d.across_cd.mean(),
                         P_within_vs_across=wsr(d.within_cd, d.across_cd)[0], P_across_vs_chance=wsr(d.across_cd - .5)[0]))
SB2 = pd.DataFrame(rows); SB2.to_csv(TAB + 'stage1_sandbox_all_neurons.csv', index=False, float_format='%.17g')
print('mode: full · all choice neurons on the sandbox readout (the Figure 4 population, all trials)'); print(SB2.round(4).to_string(index=False))""")
code(r"""fig, axs = plt.subplots(2, 3, figsize=(6.0, 3.6), sharey=True); POP = {'TD': '#111111', 'random': '#D9B449', 'TI': '#1E86B5'}
for i, name in enumerate(sb.SESS_OF):
    for j, k in enumerate(NORMS):
        ax = axs[i, j]; W = TP[k][TP[k].dataset == name].pivot(index='sid', columns='pop', values='across_cd').dropna()[['TD', 'random', 'TI']]
        for _, r in W.iterrows(): ax.plot([0, 1, 2], r.values, color='#CCCCCC', lw=.4)
        for x, p in enumerate(W.columns): ax.errorbar(x, W[p].mean(), yerr=W[p].sem(), fmt='o', color=POP[p], ms=4)
        ax.axhline(.5, color='k', ls='--', lw=.6); ax.set_xticks([0, 1, 2]); ax.set_xticklabels(['TD only', 'random', 'TI only'], fontsize=6)
        ax.set_title(f'{sb.SHORT[name]} · {k}', fontsize=7); ax.tick_params(labelsize=6); ax.set_ylim(0, 1.02)
        for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    axs[i, 0].set_ylabel('across-task accuracy', fontsize=7)
plt.tight_layout(); plt.savefig(FIG + 'stage1_three_point_norms.png', dpi=200, facecolor='white'); plt.savefig(FIG + 'stage1_three_point_norms.svg', facecolor='white'); plt.show()""")

md(r"""## 3 · The index on recentred activity

The paper's index uses raw window means: a neuron whose choice preference is the same in both tasks but whose baseline shifts between
tasks puts the threshold of one task in the wrong place for the other and can land in the TD tail. Here every neuron is z-scored within each
task first (all trials), the same one-neuron threshold readout is run, and the same 20 % tails are cut. Cross-tab against the paper's labels
(all trials).""")
code(r"""import analysis.sn_ccgp as sn
rows = []
for name, SESS in sb.SESS_OF.items():
    for sid, e in SESS.items():
        g = np.asarray(e['group'], int); r = sn._summarise(sn._decode_matrix(sb.zctx(e['X'][:, g], e['ctx']), e['y'], e['ctx'], method='fast'))
        rows.append(pd.DataFrame(dict(dataset=name, sid=sid, seed=-1, half='all', col=g, snCCGP=r['snCCGP'], sn_within=r['sn_within'])))
R = pd.concat(rows, ignore_index=True); R = R[np.isfinite(R.snCCGP)]
R = sb.classify(R, settings('zctx'))
P = L[L.half == 'all'][['dataset', 'sid', 'col', 'snCCGP', 'cls']].merge(R[['dataset', 'sid', 'col', 'snCCGP', 'cls']], on=['dataset', 'sid', 'col'], suffixes=('_raw', '_recentred'))
out = []
for name, d in P.groupby('dataset', sort=False):
    ct = pd.crosstab(d.cls_raw, d.cls_recentred).reindex(index=['TD', 'Int', 'TI'], columns=['TD', 'Int', 'TI'], fill_value=0)
    print(f'{sb.SHORT[name]}: rows = paper labels (raw index), columns = labels from the recentred index'); print(ct.to_string(), '\n')
    td = d[d.cls_raw == 'TD']
    out.append(dict(dataset=sb.SHORT[name], n_TD_raw=len(td), TD_stay_TD=int((td.cls_recentred == 'TD').sum()), TD_to_Int=int((td.cls_recentred == 'Int').sum()),
                    TD_to_TI=int((td.cls_recentred == 'TI').sum()), frac_TD_leave=float((td.cls_recentred != 'TD').mean()),
                    TI_stay_TI=float((d[d.cls_raw == 'TI'].cls_recentred == 'TI').mean()), median_shift_TD=float((td.snCCGP_recentred - td.snCCGP_raw).median()),
                    median_shift_all=float((d.snCCGP_recentred - d.snCCGP_raw).median())))
RC = pd.DataFrame(out); RC.to_csv(TAB + 'stage1_index_recentred_crosstab.csv', index=False, float_format='%.17g'); print(RC.round(3).to_string(index=False))""")

nb['cells'] = C; nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, os.path.join(HERE, 'stage1_frozen.ipynb')); print('written', os.path.join(HERE, 'stage1_frozen.ipynb'))
