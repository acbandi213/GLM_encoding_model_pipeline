"""Builds the two Stage 5 notebooks of the reviewer checks (robustness additions).

stage5a_robustness_cached.ipynb  items 1, 2, 5, 6 -- read the v5 full-setting sandbox tables and the behaviour cache only (no data drive)
stage5b_robustness_rerun.ipynb   items 3, 4 + the default-path checks -- re-run readouts on the session data (needs /Volumes/Akhil Data)

    python analysis/reviewer_checks/build_stage5.py
    jupyter nbconvert --to notebook --execute --inplace analysis/reviewer_checks/stage5a_robustness_cached.ipynb
"""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))

# ════════════════════════════════════════════════════════════════════════════════════════════════════ 5a
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))
md(r"""# Reviewer checks · Stage 5a — robustness from the stored full-setting tables

Items 1 (per animal), 2 (within monkey), 5 (hierarchical bootstrap over mice) and 6 (ED 1a without the display floor). Everything is read
from the v5 full-setting sandbox tables (`analysis/sandbox/cache/ed8664c1/`: Figure 4 three-point, composition, removal; labels `066f0f72`)
and the behaviour cache; nothing is recomputed. Items 3 and 4 re-run readouts and are in `stage5b_robustness_rerun.ipynb`.""")
code(r"""import os, sys, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import wilcoxon, pearsonr, linregress
warnings.filterwarnings('ignore')
ROOT = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + '/paper_figures')
OUT = os.path.join(ROOT, 'analysis', 'reviewer_checks'); TAB = os.path.join(OUT, 'tables', ''); FIG = os.path.join(OUT, 'figures', '')
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 40)
CACHE = os.path.join(ROOT, 'analysis', 'sandbox', 'cache', 'ed8664c1', '')
MOUSE, FEF = 'Mouse PPC — choice', 'Macaque FEF — hemifield'; SHORT = {MOUSE: 'Mouse PPC', FEF: 'Macaque FEF'}
animal = lambda name, sid: sid.split('_')[0] if name == MOUSE else ('Y' if sid.startswith('Ya_') else 'S')
def wsr(a, b=None):
    a = np.asarray(a, float); d = a if b is None else a - np.asarray(b, float); d = d[np.isfinite(d)]
    return float(wilcoxon(d).pvalue) if len(d) >= 5 and np.any(d != 0) else np.nan
T5 = pd.read_csv(CACHE + 's5_three_point.csv', float_precision='round_trip')
C5 = T5.groupby(['dataset', 'sid', 'pop'], as_index=False)[['within_cd', 'across_cd']].mean(); C5['animal'] = [animal(n, s) for n, s in zip(C5.dataset, C5.sid)]
print('mode: full (sandbox ed8664c1 = Figure 4 v5)')""")

md(r"""## 1 · Three-point (Figure 4h, n) per animal""")
code(r"""rows = []
for name, d in C5.groupby('dataset', sort=False):
    W = d.pivot(index='sid', columns='pop', values='across_cd').dropna(); W['animal'] = [animal(name, s) for s in W.index]
    for a, g in W.groupby('animal'):
        rows.append(dict(dataset=SHORT[name], animal=a, n_sessions=len(g), TD=g.TD.mean(), random=g.random.mean(), TI=g.TI.mean(),
                         sessions_TI_gt_random=f'{int((g.TI > g.random).sum())}/{len(g)}', sessions_TD_lt_random=f'{int((g.TD < g.random).sum())}/{len(g)}',
                         P_TI_random=wsr(g.TI, g.random), P_TD_random=wsr(g.TD, g.random)))
PA = pd.DataFrame(rows); PA.to_csv(TAB + 'stage5_per_animal_three_point.csv', index=False, float_format='%.17g')
print('Wilcoxon only where the animal has >= 5 sessions'); print(PA.round(4).to_string(index=False))""")
code(r"""fig, axs = plt.subplots(1, 2, figsize=(4.4, 1.9), sharey=True); POP = ['TD', 'random', 'TI']
for ax, (name, g) in zip(axs, PA.groupby('dataset', sort=False)):
    cols = plt.cm.tab10.colors
    for i, (_, r) in enumerate(g.iterrows()):
        ax.plot(range(3), r[POP].values.astype(float), '-o', color=cols[i % 10], ms=3, lw=1, label=f"{r.animal} ({r.n_sessions})")
    ax.axhline(.5, color='k', ls='--', lw=.6); ax.set_xticks(range(3)); ax.set_xticklabels(['TD only', 'random', 'TI only'], fontsize=6); ax.set_ylim(.2, 1.02)
    ax.set_title(name, fontsize=7); ax.tick_params(labelsize=6); ax.legend(frameon=False, fontsize=4.5, loc='lower right', handlelength=1.2)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
axs[0].set_ylabel('Across-task decoding acc.', fontsize=6)
plt.tight_layout(); plt.savefig(FIG + 'stage5_per_animal_three_point.png', dpi=200, facecolor='white'); plt.savefig(FIG + 'stage5_per_animal_three_point.svg', facecolor='white'); plt.show()""")

md(r"""## 2 · Composition within each monkey (Figure 4l, m design)

% TD / % TI of one half of a session's direction units against across-task accuracy decoded from the other half (`neuron_split`), per
monkey; and the correlation over both monkeys after removing the monkey mean (partial correlation with monkey as a dummy).""")
code(r"""H = pd.read_csv(CACHE + 's4_heterogeneity.csv', float_precision='round_trip')
D = H.groupby(['dataset', 'sid', 'design'], as_index=False)[['pct_TI', 'pct_TD', 'across_cd']].mean()
D = D[(D.design == 'neuron_split') & (D.dataset == FEF)].copy(); D['monkey'] = ['Y' if s.startswith('Ya_') else 'S' for s in D.sid]
rows = []
for cls in ('TI', 'TD'):
    x = f'pct_{cls}'
    for mk, g in list(D.groupby('monkey')) + [('both (pooled)', D)]:
        r, p = pearsonr(g[x], g.across_cd); rows.append(dict(cls=cls, monkey=mk, n=len(g), r=r, P=p, slope_per_10pct=10 * linregress(g[x], g.across_cd).slope))
    dm = pd.get_dummies(D.monkey, drop_first=True).astype(float).values
    res = lambda v: v - np.column_stack([np.ones(len(D)), dm]) @ np.linalg.lstsq(np.column_stack([np.ones(len(D)), dm]), v, rcond=None)[0]
    r, p = pearsonr(res(D[x].values), res(D.across_cd.values))
    rows.append(dict(cls=cls, monkey='partial (monkey dummy)', n=len(D), r=r, P=p, slope_per_10pct=10 * linregress(res(D[x].values), res(D.across_cd.values)).slope))
WM = pd.DataFrame(rows); WM.to_csv(TAB + 'stage5_within_monkey_composition.csv', index=False, float_format='%.17g')
print('mode: full · note: the partial-correlation P uses n − 2 d.f. (pearsonr), one less would be exact'); print(WM.round(4).to_string(index=False))""")

md(r"""## 5 · Hierarchical bootstrap over mice

1,000 resamples: mice with replacement, then sessions with replacement within each drawn mouse; statistic = mean over the drawn sessions.
Three-point differences (TI-only − random, TD-only − random, across task) and the removal effects (Δ across- and within-task accuracy of
−TI and −TD, each minus its size-matched random removal; ED 5). Next to the session-level mean ± s.e.m. and its normal 95 % interval.""")
code(r"""L8 = pd.read_csv(CACHE + 's8_lesions.csv', float_precision='round_trip'); L8 = L8[L8.dataset == MOUSE]
key = ['sid', 'seed', 'dir']; rows = {}
for les, ctl in (('-TI', '-rand_TI'), ('-TD', '-rand_TD')):
    a = L8[L8.lesion == les].set_index(key); b = L8[L8.lesion == ctl].set_index(key).reindex(a.index)
    for v in ('across', 'within'): rows[f'removal {les} vs random, {v}'] = (a[v] - b[v]).groupby('sid').mean()
W = C5[C5.dataset == MOUSE].pivot(index='sid', columns='pop', values='across_cd').dropna()
rows['three-point TI − random, across'] = W.TI - W.random; rows['three-point TD − random, across'] = W.TD - W.random
rng = np.random.default_rng(20261023); N_BOOT = 1000; out = []
for nm, s in rows.items():
    s = s.dropna(); mice = np.array([x.split('_')[0] for x in s.index]); by = {m: s.values[mice == m] for m in np.unique(mice)}; keys = list(by)
    boot = np.empty(N_BOOT)
    for b in range(N_BOOT):
        draw = rng.choice(keys, len(keys), replace=True); boot[b] = np.concatenate([rng.choice(by[m], len(by[m]), replace=True) for m in draw]).mean()
    out.append(dict(quantity=nm, n_sessions=len(s), n_mice=len(keys), mean=s.mean(), sem=s.sem(), session_ci_lo=s.mean() - 1.96 * s.sem(), session_ci_hi=s.mean() + 1.96 * s.sem(),
                    boot_ci_lo=np.percentile(boot, 2.5), boot_ci_hi=np.percentile(boot, 97.5), boot_frac_same_sign=float(np.mean(np.sign(boot) == np.sign(s.mean()))),
                    sessions_same_sign=f'{int((np.sign(s) == np.sign(s.mean())).sum())}/{len(s)}', P_wilcoxon_sessions=wsr(s)))
HB = pd.DataFrame(out); HB.to_csv(TAB + 'stage5_hierarchical_bootstrap_mouse.csv', index=False, float_format='%.17g')
print(f'mode: full · {N_BOOT} resamples'); print(HB.round(4).to_string(index=False))""")

md(r"""## 6 · ED 1a without the display floor

`paper_figures/figure_s1.ipynb` draws sessions below 55 % correct at 55 % (`FLOOR = 55.0`). Same plotting function (taken from that
notebook's setup cell), raw values; saved here so it can replace the floored panel. The notebook itself is not changed.""")
code(r"""import nbformat
src = nbformat.read(os.path.join(ROOT, 'paper_figures', 'figure_s1.ipynb'), 4).cells[1].source
ns = {}; exec(compile(src, 'figure_s1 setup', 'exec'), ns)                 # paper_style, behaviour metrics (M), plot_paired_on_ax, CONTEXT_COLORS
M = ns['M']; MS, _ = M.load_mouse(); W_raw = M.mouse_session_summary(MS).pivot(index='sid', columns='ctx', values='pct_correct')[['Visual', 'Audio']]
fig, ax = plt.subplots(1, 1, figsize=(1.5, 1.5), dpi=150)
W_, p = ns['plot_paired_on_ax'](ax, W_raw, ['Visual', 'Audio'], ns['CONTEXT_COLORS'], ylim=(0, 105), yticks=np.arange(0, 101, 20), ylabel='Accuracy (%)', dot_size=8, p_y=104, ref=50)
plt.tight_layout(); plt.savefig(FIG + 'stage5_ed1a_mouse_accuracy_raw.svg', bbox_inches='tight', dpi=800, facecolor='white', edgecolor='none')
plt.savefig(FIG + 'stage5_ed1a_mouse_accuracy_raw.png', bbox_inches='tight', dpi=200, facecolor='white'); plt.show()
print(f'raw: visual {W_raw.Visual.mean():.2f} ± {W_raw.Visual.sem():.2f} %, audio {W_raw.Audio.mean():.2f} ± {W_raw.Audio.sem():.2f} %, Wilcoxon P = {p!r}, n = {len(W_raw)}; '
      f'lowest visual {W_raw.Visual.min():.1f} %, lowest audio {W_raw.Audio.min():.1f} %')
W_raw.reset_index().to_csv(TAB + 'stage5_ed1a_mouse_accuracy_raw.csv', index=False, float_format='%.17g')""")
nb['cells'] = C; nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, os.path.join(HERE, 'stage5a_robustness_cached.ipynb'))

# ════════════════════════════════════════════════════════════════════════════════════════════════════ 5b
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))
md(r"""# Reviewer checks · Stage 5b — blocked trial split and balanced accuracy (re-run on the session data)

Item 3: the three-point and the neuron-split composition with **blocked** trial halves (within each task, the first half of the trials in
time labels the neurons and the second half is read out, and the reverse) — new sandbox setting `halves='blocked'`. Item 4: every readout
scored with **balanced accuracy** (mean of the two choices' recalls) — sandbox `metric='balanced'`, Figure 2 `conv['metric']='balanced'`.
Both flags default to the paper's behaviour and stay out of the cache hash at their defaults; the first cells check that the default path is
byte-identical. Full setting, v5 data. Needs the data drive.""")
code(r"""import os, sys, warnings
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, pearsonr, linregress
warnings.filterwarnings('ignore')
ROOT = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + '/paper_figures')
OUT = os.path.join(ROOT, 'analysis', 'reviewer_checks'); TAB = os.path.join(OUT, 'tables', ''); FIG = os.path.join(OUT, 'figures', '')
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 40)
assert os.path.isdir('/Volumes/Akhil Data/Akhil/ProcessedData'), 'the data drive is not mounted'
from analysis.sandbox import sandbox as sb
from windows import PAPER_WINDOW
MOUSE, FEF = 'Mouse PPC — choice', 'Macaque FEF — hemifield'
def settings(mode='full', window=PAPER_WINDOW, **o):
    return sb.settings(mode=mode, window=window, sn_method='fast', sn_weights=None, gate=None, index='snCCGP', rule=('bins', {MOUSE: 2, FEF: 1}),
                       n_bins={MOUSE: 10, FEF: 5}, norm='zctx', axis='meandiff', min_units=6, n_per_bin={MOUSE: 10, FEF: 6}, **o)
def wsr(a, b=None):
    a = np.asarray(a, float); d = a if b is None else a - np.asarray(b, float); d = d[np.isfinite(d)]
    return float(wilcoxon(d).pvalue) if len(d) >= 5 and np.any(d != 0) else np.nan""")
code(r"""# default path unchanged: (1) the fast legacy three-point recomputed with the edited code is byte-identical to its cache
sb.init(os.path.join(FIG, 'stage5_sandbox_setup', ''), window='fig3f'); Sf = settings(mode='fast', window='fig3f'); assert sb.shash(Sf, sb.DEC_KEYS) == '188d546b'
Lf = pd.read_csv(os.path.join(sb.CACHE_ROOT, '486ff62f', 'labels.csv'), float_precision='round_trip'); rows = []
for n in sb.SESS_OF:
    for s in sb.SESS_OF[n]:
        for sd in range(Sf['splits']): rows += sb._three_job(n, s, sd, sb.SESS_OF[n][s], sb.SID_IX[n][s], Lf[(Lf.dataset == n) & (Lf.sid == s) & (Lf.seed == sd)], Sf)
f = os.path.join(FIG, 'stage5_sandbox_setup', 'fresh_three_point.csv'); pd.DataFrame(rows).to_csv(f, index=False)
print('sandbox default path byte-identical to cache 188d546b:', open(f).read() == open(os.path.join(sb.CACHE_ROOT, '188d546b', 's5_three_point.csv')).read())""")
code(r"""# the v5 sandbox, and the per-session choice proportions (where balanced and plain accuracy can differ)
sb.init(os.path.join(FIG, 'stage5_sandbox_setup', ''), window=PAPER_WINDOW); S0 = settings(); L0 = sb.label_table(S0, verbose=False)
rows = []
for name, SESS in sb.SESS_OF.items():
    for sid, e in SESS.items():
        for c in (1, 2): rows.append(dict(dataset=sb.SHORT[name], sid=sid, task=c, frac_choice1=float(e['y'][e['ctx'] == c].mean()), n=int((e['ctx'] == c).sum())))
CP = pd.DataFrame(rows); CP.to_csv(TAB + 'stage5_choice_proportions.csv', index=False)
print(CP.groupby('dataset').frac_choice1.describe().round(3).to_string())""")

md(r"""## 3 · Blocked trial split""")
code(r"""SB = settings(halves='blocked'); print('blocked: labels', sb.shash(SB, sb.LABEL_KEYS), 'readouts', sb.shash(SB, sb.DEC_KEYS))
LB = sb.label_table(SB, verbose=False); CB = sb.three_point(LB, SB); HBk = sb.heterogeneity(LB, SB)
C0 = sb.three_point(L0, S0); H0 = sb.heterogeneity(L0, S0)
rows = []
for tag, C_ in (('interleaved (paper)', C0), ('blocked', CB)):
    st = sb.three_point_stats(C_); st.insert(0, 'split', tag); rows.append(st)
BL3 = pd.concat(rows, ignore_index=True); BL3.to_csv(TAB + 'stage5_blocked_three_point.csv', index=False, float_format='%.17g')
print('mode: full · three-point'); print(BL3.round(4).to_string(index=False))
rows = []
for tag, H_ in (('interleaved (paper)', H0), ('blocked', HBk)):
    for name in sb.SESS_OF:
        d = H_[(H_.design == 'neuron_split') & (H_.dataset == name)]
        for cls in ('TI', 'TD'):
            r, p = pearsonr(d[f'pct_{cls}'], d.across_cd); rows.append(dict(split=tag, dataset=sb.SHORT[name], cls=cls, n=len(d), r=r, P=p, slope_per_10pct=10 * linregress(d[f'pct_{cls}'], d.across_cd).slope))
BLC = pd.DataFrame(rows); BLC.to_csv(TAB + 'stage5_blocked_composition.csv', index=False, float_format='%.17g')
print('\nmode: full · composition (neuron split, Figure 4f, g, l, m)'); print(BLC.round(4).to_string(index=False))""")

md(r"""## 4 · Balanced accuracy""")
code(r"""SBal = settings(metric='balanced'); print('balanced: readouts', sb.shash(SBal, sb.DEC_KEYS)); CBal = sb.three_point(L0, SBal)
rows = []
for tag, C_ in (('plain (paper)', C0), ('balanced', CBal)):
    st = sb.three_point_stats(C_); st.insert(0, 'metric', tag); rows.append(st)
BA3 = pd.concat(rows, ignore_index=True); BA3.to_csv(TAB + 'stage5_balanced_three_point.csv', index=False, float_format='%.17g')
print('mode: full · three-point'); print(BA3.round(4).to_string(index=False))""")
code(r"""fig_dir = os.path.join(FIG, 'stage5_fig2_setup', ''); os.makedirs(fig_dir, exist_ok=True)
%run -i "{ROOT}/analysis/paper/setup_fig2.py"
ref = pd.read_csv(os.path.join(ROOT, 'paper_figures', 'tables', 'fig2.csv'), float_precision='round_trip'); rows = []
for tag, panel in (('mouse', 'f'), ('fef', 'j')):
    r = ref[(ref.Panel == panel) & (ref.Measure == 'Decoding accuracy')].set_index('Group / comparison').Mean; s0 = PG[tag]['sess']
    print(f"{tag}: default convention reproduces the logged Figure 2 values: {s0.within.mean() == r['Within task'] and s0.across.mean() == r['Across task']}")
    sb_ = pg_headline(tag, conv=dict(CONVENTION, metric='balanced'), keep_X=False, verbose=False)['sess'].set_index('session').loc[s0.session]
    s0 = s0.set_index('session')
    for k, s in (('plain (paper)', s0), ('balanced', sb_)):
        rows.append(dict(species=tag, metric=k, n=len(s), within=s.within.mean(), across=s.across.mean(), P_within_vs_across=wsr(s.within, s.across), P_across_vs_chance=wsr(s.across - .5)))
    rows.append(dict(species=tag, metric='balanced − plain', n=len(s0), within=(sb_.within - s0.within).mean(), across=(sb_.across - s0.across).mean(),
                     P_within_vs_across=wsr(sb_.within, s0.within), P_across_vs_chance=wsr(sb_.across, s0.across)))
BA2 = pd.DataFrame(rows); BA2.to_csv(TAB + 'stage5_balanced_fig2.csv', index=False, float_format='%.17g')
print('mode: full (Figure 2 pipeline) · in the "balanced − plain" rows the two P columns are within (balanced vs plain) and across (balanced vs plain)')
print(BA2.round(4).to_string(index=False))""")
nb['cells'] = C; nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, os.path.join(HERE, 'stage5b_robustness_rerun.ipynb'))
print('written stage5a_robustness_cached.ipynb, stage5b_robustness_rerun.ipynb')
