"""Builds analysis/reviewer_checks/window_pilot.ipynb: does the mouse result depend on the frames the index and readouts average over?

    python analysis/reviewer_checks/build_window_pilot.py
    jupyter nbconvert --to notebook --execute --inplace analysis/reviewer_checks/window_pilot.ipynb
"""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))

md(r"""# Mouse window pilot — what changes if the index and the readouts use different frames?

**Question.** The paper's mouse index and the Fig. 4–5 readouts average `fig3f`. That window mixes the first ~4 s of the trial with the
last 2 s before turn onset and ~1 s after it (Stage 0a). Does the TI > random > TD result hold when the index and the readouts use
the decision window instead, or a window before the mouse enters the turn?

**How.** 7 sessions, one per mouse (the session with the median number of choice neurons). Window means are rebuilt from the raw epochs
with the paper's normalisation (`window_pilot.py`; the rebuilt `fig3f` equals the stored matrix). Index, 20 % tails, trial halves and
readouts are the sandbox functions themselves. With the paper's labels on `fig3f` the pilot reproduces the cached full-setting rows exactly.
Two splits × 2 directions, 5 draws per subset. **Pilot only — 7 sessions, so read the direction of effects, not the P values.**
The 20 % cuts for every window are pooled over these 7 sessions, so even `fig3f` labels differ a little from the paper's
(row `fig3f · paper labels` uses the paper's cuts).""")

code(r"""import os, sys, numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import spearmanr, wilcoxon
ROOT = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'; sys.path.insert(0, ROOT)
from analysis.reviewer_checks import window_pilot as wp
from analysis.sandbox import sandbox as sb
OUT = os.path.join(ROOT, 'analysis', 'reviewer_checks'); TAB, FIG = os.path.join(OUT, 'tables', ''), os.path.join(OUT, 'figures', '')
pd.set_option('display.width', 220)
PILOT = ['IS-2-1L_2025-03-10', 'IS-3-1R_2024-12-23', 'JP-2-1L_2025-09-16', 'KA-1-00_2025-12-16', 'KA-2-00_2026-01-14', 'KO-5-1L_2026-03-05', 'KO-6-00_2026-03-25']
L = pd.read_csv(wp.LABELS); LM = L[L.dataset == wp.MOUSE]; SIX = {s: i for i, s in enumerate(dict.fromkeys(LM.sid))}
Ws = [wp.session_windows(s, np.sort(LM[(LM.sid == s) & (LM.half == 'all')].col.unique())) for s in PILOT]
S = sb.settings(mode='full', rule=('bins', {wp.MOUSE: 2, 'Macaque FEF — hemifield': 1}), n_bins={wp.MOUSE: 10, 'Macaque FEF — hemifield': 5}, norm='zctx', axis='meandiff', min_units=6)
SEEDS = (0, 1); WIN = list(wp.WINDOWS)
for k, (d, _) in wp.WINDOWS.items(): print(f'{k:12s} {d}')
print('neurons', sum(len(W['group']) for W in Ws), '· trials', sum(len(W['y']) for W in Ws))""")

md(r"""## 1 · Where the windows sit in the trial""")
code(r"""E = np.concatenate([W['entry'] for W in Ws]) / wp.FS
spans = {'fig3f': [(-7.1, -3.3), (-1.92, 0), (0, .96)], 'fig3f_fixed': [(-7.1, -3.3), (-1.92, 0), (0, .96)], 'no_post': [(-7.1, -3.3), (-1.92, 0)],
         'cue': [(-6.2, -3.3)], 'pre_3_0': [(-2.88, 0)], 'pre_2_1': [(-1.92, -.96)], 'pre_1_0': [(-.96, 0)], 'pre_entry': [(np.median(E) - .96, np.median(E))], 'post_1': [(0, .96)]}
fig, ax = plt.subplots(figsize=(5, 2.6))
for i, w in enumerate(WIN[::-1]):
    for a, b in spans[w]: ax.barh(i, b - a, left=a, color='#1E86B5' if w != 'fig3f' else '#111111', height=.6)
ax.set_yticks(range(len(WIN))); ax.set_yticklabels(WIN[::-1], fontsize=7)
ax.axvspan(np.percentile(E, 25), np.percentile(E, 75), color='#F26522', alpha=.25, lw=0); ax.axvline(np.median(E), color='#F26522', lw=1)
ax.axvline(0, color='k', lw=.8, ls='--'); ax.set_xlabel('time from turn onset = arrival at end of arm (s); median trial', fontsize=7)
ax.text(np.median(E), len(WIN) - .3, 'turn entry\n(median, IQR)', color='#F26522', fontsize=6, ha='center', va='bottom'); ax.tick_params(labelsize=7)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(FIG + 'window_pilot_timeline.png', dpi=200, facecolor='white'); plt.show()
print('"cue" and the trial-start piece are trial-start-locked; shown at their median position relative to turn onset.')""")

md(r"""## 2 · The index in each window

Per window, on all trials: mean within-task accuracy of one neuron, share of neurons that code the choice in at least one task
(best task ≥ 0.55), mean index, split-half Spearman of the index (two halves of each split, median over sessions), and how far each
window's index and labels agree with `fig3f` (share of `fig3f` TD / TI neurons that keep their class; chance = 0.20).""")
code(r"""LAB = {w: wp.label_rows(Ws, w, S, SEEDS) for w in WIN}
LAB['fig3f · paper labels'] = LM[LM.sid.isin(PILOT) & LM.seed.isin([-1, *SEEDS])].assign(window='fig3f · paper labels')
ref = LAB['fig3f'][LAB['fig3f'].half == 'all'].set_index(['sid', 'col'])
rows = []
for w in WIN:
    d = LAB[w]; a = d[d.half == 'all'].set_index(['sid', 'col']).loc[ref.index]
    rel = []
    for seed in SEEDS:
        A, B = (d[(d.seed == seed) & (d.half == h)].set_index(['sid', 'col']).snCCGP for h in 'AB')
        rel += [spearmanr(A.xs(s, level='sid'), B.xs(s, level='sid').reindex(A.xs(s, level='sid').index)).correlation for s in PILOT]
    rho = [spearmanr(a.snCCGP.xs(s, level='sid'), ref.snCCGP.xs(s, level='sid')).correlation for s in PILOT]
    rows.append(dict(window=w, sn_within=a.sn_within.mean(), frac_coding=(a.wmax >= .55).mean(), index_mean=a.snCCGP.mean(), index_sd=a.snCCGP.std(),
                     TD_cut=float(a.cut_lo.iloc[0]), TI_cut=float(a.cut_hi.iloc[0]), split_half_rho=np.median(rel), rho_vs_fig3f=np.median(rho),
                     TD_kept=float((a.cls[ref.cls == 'TD'] == 'TD').mean()), TI_kept=float((a.cls[ref.cls == 'TI'] == 'TI').mean()),
                     fig3f_TD_now_TI=float((a.cls[ref.cls == 'TD'] == 'TI').mean())))
IX = pd.DataFrame(rows); IX.to_csv(TAB + 'window_pilot_index.csv', index=False); print(IX.round(3).to_string(index=False))""")

md(r"""## 3 · Readouts in each window

(a) All choice neurons, and lateral running speed alone, decoding the choice within and across tasks. (b) The three-point readout
(TI-only / random / TD-only, size-matched; labels from one trial half, readout on the other) with labels and readouts in the same
window. (c) Mixed: labels from one window, readouts in another.""")
code(r"""POP = pd.concat([wp.population(Ws, w, S).assign(source='neurons') for w in WIN] + [wp.population(Ws, w, S, source='V').assign(source='running') for w in WIN])
PS = POP.groupby(['source', 'window'], sort=False)[['within', 'across']].mean().unstack(0); PS = PS.reindex(WIN)
print('(a) mean over 7 sessions'); print(PS.round(3).to_string())
def summarise(C, tag):
    W_ = C.pivot(index='sid', columns='pop', values=['within_cd', 'across_cd']).dropna(); a, wi = W_.across_cd, W_.within_cd
    ret = lambda p: ((a[p] - .5) / (wi[p] - .5)).mean()
    return dict(case=tag, n=len(W_), TD=a.TD.mean(), random=a.random.mean(), TI=a.TI.mean(), within_TD=wi.TD.mean(), within_random=wi.random.mean(), within_TI=wi.TI.mean(),
                retained_TD=ret('TD'), retained_random=ret('random'), retained_TI=ret('TI'),
                TI_gt_random=f"{int((a.TI > a.random).sum())}/{len(W_)}", TD_lt_random=f"{int((a.TD < a.random).sum())}/{len(W_)}",
                p_TI_random=wilcoxon(a.TI, a.random).pvalue, p_TD_random=wilcoxon(a.TD, a.random).pvalue)
cases = [(w, w) for w in WIN] + [('fig3f · paper labels', 'fig3f'), ('fig3f', 'pre_2_1'), ('pre_2_1', 'fig3f'), ('fig3f', 'pre_entry'), ('pre_entry', 'fig3f'), ('fig3f', 'cue'), ('fig3f', 'post_1')]
TP = {}; rows = []
for lw, rw in cases:
    TP[(lw, rw)] = wp.three_point(Ws, LAB[lw], rw, S, SEEDS, SIX); rows.append(summarise(TP[(lw, rw)], f'labels {lw} → readout {rw}'))
TPS = pd.DataFrame(rows); TPS.to_csv(TAB + 'window_pilot_three_point.csv', index=False)
print('\n(b, c) across-task accuracy, session means; within-task accuracy; retained fraction (across−.5)/(within−.5)')
print(TPS.round(3).to_string(index=False))""")

code(r"""fig, axs = plt.subplots(1, 2, figsize=(7, 2.6), gridspec_kw=dict(width_ratios=[1.5, 1]))
x = np.arange(len(WIN)); diag = TPS.iloc[:len(WIN)]
for pop, c in (('TI', '#1E86B5'), ('random', '#D9B449'), ('TD', '#111111')): axs[0].plot(x, diag[pop], 'o-', color=c, lw=1, ms=4, label=f'{pop}-only')
axs[0].plot(x, PS[('across', 'running')].to_numpy(), 's--', color='#F26522', lw=1, ms=3, label='running speed alone')
axs[0].axhline(.5, color='k', ls=':', lw=.6); axs[0].set_xticks(x); axs[0].set_xticklabels(WIN, rotation=40, ha='right', fontsize=6)
axs[0].set_ylabel('across-task accuracy', fontsize=7); axs[0].legend(frameon=False, fontsize=5.5); axs[0].set_title('labels and readout in the same window', fontsize=7)
axs[1].bar(x - .2, IX.TD_kept, .4, color='#111111', label='fig3f TD still TD'); axs[1].bar(x + .2, IX.TI_kept, .4, color='#1E86B5', label='fig3f TI still TI')
axs[1].axhline(.2, color='k', ls=':', lw=.6); axs[1].set_xticks(x); axs[1].set_xticklabels(WIN, rotation=40, ha='right', fontsize=6); axs[1].set_ylim(0, 1)
axs[1].set_ylabel('share keeping its class', fontsize=7); axs[1].legend(frameon=False, fontsize=5.5); axs[1].set_title('label agreement with fig3f', fontsize=7)
for a in axs:
    a.tick_params(labelsize=6)
    for s in ('top', 'right'): a.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(FIG + 'window_pilot_three_point.png', dpi=200, facecolor='white'); plt.show()""")

nb['cells'] = C; nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, os.path.join(HERE, 'window_pilot.ipynb')); print('written', os.path.join(HERE, 'window_pilot.ipynb'))
