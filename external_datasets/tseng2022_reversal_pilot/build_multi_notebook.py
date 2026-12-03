"""Builds Multi_Tseng2022_reversal.ipynb from the outputs of multi.py (figure code lives in the notebook)."""
import nbformat as nbf, os
HERE = os.path.dirname(os.path.abspath(__file__))
nb = nbf.v4.new_notebook(); C = nb.cells
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# Reversal test across sessions: Tseng et al. 2022 (DANDI 000579), mouse PPC

**Question.** When the stimulus → response mapping reverses (rule A: black → left; rule B: black → right), do PPC choice neurons lean
task-dependent (TD), and do TD-only populations flip (decode below chance across rules), as the multitask RNN predicts?

**Sessions.** 27 sessions from 8 mice (`results/selected_sessions.csv`). Rules: the mouse follows both rules at ≥ 60 %, every cue × choice
cell has ≥ 10 trials within each rule, ≥ 200 neurons, at most 4 sessions per mouse. PPC neurons only (CCF areas A and MM).

**Read-out.** As in the pilot (paper sandbox defaults, no GLM, shuffle gate), with one change: TI / TD = top / bottom 2 of 10 equal-count
snCCGP bins **pooled over sessions** within each split and half, as the paper does. Session statistics = Wilcoxon over sessions.
Reference = the paper's current mouse PPC (visual vs auditory) and monkey FEF (saccade vs pursuit) numbers, read from the sandbox cache.""")

code(f"""import os, sys, numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import wilcoxon, mannwhitneyu, spearmanr
sys.path.insert(0, {HERE!r}); import pilot, multi
fig_dir = {os.path.join(HERE, 'figures', 'multi') + '/'!r}; os.makedirs(fig_dir, exist_ok=True)
plt.rcParams.update({{'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none'}})
COL = {{'TI': '#1E86B5', 'TD': '#111111', 'random': '#BBBBBB'}}
OUT = multi.OUT; MAIN = multi.cname((-2.0, -1.0), 0)
sel = pd.read_csv(os.path.join({HERE!r}, 'results', 'selected_sessions.csv')).set_index('sid')
def load(c):
    R = pd.read_csv(f'{{OUT}}/decoding_{{c}}.csv'); I = pd.read_csv(f'{{OUT}}/sessions_{{c}}.csv').set_index('sid')
    L = pd.read_csv(f'{{OUT}}/labels_{{c}}.csv.gz'); return R, I, L
def per_session(R): return R.groupby(['sid', 'pop'])[['within', 'across']].mean().reset_index()
# paper reference (read-only)
CACHE = os.path.join(pilot.ROOT, 'analysis', 'sandbox', 'cache')
ref3 = pd.read_csv(os.path.join(CACHE, 'ed8664c1', 's5_three_point.csv'))
ref3 = ref3.groupby(['dataset', 'sid', 'pop'])[['within_cd', 'across_cd']].mean().reset_index()
refL, refcuts = pilot.paper_reference(); lo, hi = refcuts.loc['Mouse PPC — choice', 'cut_lo'], refcuts.loc['Mouse PPC — choice', 'cut_hi']
R, I, L = load(MAIN); P = per_session(R)
print(f"{{P.sid.nunique()}} sessions decoded, {{sel.loc[P.sid.unique(), 'mouse'].nunique()}} mice; paper mouse cuts {{lo:.3f}} / {{hi:.3f}}")""")

md("""## 0. The cross task generalization index (snCCGP) histograms
Same plot as the paper's Figure 4 e / k (`plot_index_hist`): all trials, choice neurons only, stacked density of TD / Int / TI (bottom
20 % / middle / top 20 % of the index, pooled over sessions), median dotted. Tseng choice neurons = the shuffle gate (no GLM); the paper
panels are its GLM choice neurons, redrawn from the paper's current label table (read-only).""")
code("""CLS_COL = {'TI': '#1E86B5', 'TD': '#111111', 'Int': '#BBBBBB'}
def index_hist(ax, d, title, bin_w=0.04, legend=True):
    td_cut, ti_cut = float(d.cut_lo.iloc[0]), float(d.cut_hi.iloc[0]); lo_, hi_, w = .2, 1.0, bin_w
    bins = np.unique(np.concatenate([np.linspace(lo_, td_cut, max(int(round((td_cut - lo_) / w)), 1) + 1),
                                     np.linspace(td_cut, ti_cut, max(int(round((ti_cut - td_cut) / w)), 1) + 1),
                                     np.linspace(ti_cut, hi_, max(int(round((hi_ - ti_cut) / w)), 1) + 1)]))
    order = ('TD', 'Int', 'TI'); x = [d.loc[d.cls == c, 'snCCGP'].clip(lo_, hi_).values for c in order]
    ax.hist(x, bins=bins, stacked=True, density=True, edgecolor='none', alpha=.3, color=[CLS_COL[c] for c in order],
            label=[f'{c} (n = {len(a):,})' for c, a in zip(order, x)])
    ax.axvline(float(np.nanmedian(d.snCCGP)), color='k', lw=.6, ls=':')
    ax.set(xlim=(.2, 1), xticks=[.2, .4, .6, .8, 1], ylim=(0, 5), title=title, xlabel='cross task generalization index (choice)')
    if legend: ax.legend(frameon=False, fontsize=5, loc='upper right', handlelength=1, handletextpad=.4, borderaxespad=0)
    return dict(n=len(d), median=np.nanmedian(d.snCCGP), below_05=(d.snCCGP < .5).mean(), TD_cut=td_cut, TI_cut=ti_cut)
TS = L[(L.seed == -1) & (L.cls != 'out')]
PP = refL[(refL.dataset == 'Mouse PPC — choice') & (refL.cls != 'out')]; FF_ = refL[(refL.dataset == 'Macaque FEF — hemifield') & (refL.cls != 'out')]
fig, axs = plt.subplots(1, 3, figsize=(6.0, 1.7), sharey=True)
H = {}
for ax, (nm, d) in zip(axs, (('Tseng PPC: reversed rules', TS), ('paper mouse PPC: vis / aud', PP), ('paper monkey FEF: sac / pur', FF_))):
    H[nm] = index_hist(ax, d, nm)
axs[0].set_ylabel('Density')
plt.savefig(fig_dir + 'index_hist_vs_paper.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.show()
pd.DataFrame(H).T.round(3)""")

md("""### Is the low bump real? Fine bins, and the cue index
The class-aligned bins above could hide or create structure, so: the same Tseng neurons in uniform 0.01 bins (gated, and every neuron),
and each gated neuron's choice index against its cue index (the same estimator with the cue colour as the label).""")
code("""Aall = L[L.seed == -1]; G = Aall[Aall.p_shuffle < multi.GATE]
fig, axs = plt.subplots(1, 3, figsize=(6.0, 1.7))
axs[0].hist(G.snCCGP, np.arange(.2, 1, .01), color='k'); axs[0].set(title=f'choice neurons (n = {len(G):,})', xlabel='cross task generalization index', ylabel='neurons')
axs[1].hist(Aall.snCCGP, np.arange(.2, 1, .01), color='#888888'); axs[1].set(title=f'every PPC neuron (n = {len(Aall):,})', xlabel='cross task generalization index')
axs[2].scatter(G.snCCGP, G.cue_snCCGP, s=1, alpha=.25, color='k', lw=0); axs[2].axvline(.5, ls='--', color='k', lw=.5); axs[2].axhline(.5, ls='--', color='k', lw=.5)
axs[2].set(xlabel='choice index (across rules)', ylabel='cue index (across rules)', title='choice neurons')
plt.savefig(fig_dir + 'index_fine_bins_and_cue.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.show()
low = G.snCCGP < .5
print(f"choice neurons below 0.5: {low.mean():.1%}; in 0.48-0.52: {((G.snCCGP > .48) & (G.snCCGP < .52)).mean():.1%}; "
      f"median cue index below 0.5 {G.cue_snCCGP[low].median():.3f} vs above {G.cue_snCCGP[~low].median():.3f}")
print('share of choice neurons below 0.5 per mouse:', G.assign(m=sel.loc[G.sid, 'mouse'].to_numpy()).groupby('m').snCCGP.apply(lambda x: round((x < .5).mean(), 3)).to_dict())
print('sessions in the label table:', L.sid.nunique())""")

md("""Per mouse (Tseng, same pooled cuts): is the shape the same in every animal?""")
code("""TS2 = TS.assign(mouse=sel.loc[TS.sid, 'mouse'].to_numpy())
mice = sorted(TS2.mouse.unique()); fig, axs = plt.subplots(2, 4, figsize=(6.0, 2.8), sharex=True, sharey=True)
for ax, m in zip(axs.flat, mice):
    d = TS2[TS2.mouse == m]; r = index_hist(ax, d, f'mouse {m} ({d.sid.nunique()} sess.)', legend=False); ax.set_xlabel('')
    ax.text(.97, .95, f'n {len(d):,}\\nmedian {r["median"]:.2f}', transform=ax.transAxes, ha='right', va='top', fontsize=5)
for ax in axs[1]: ax.set_xlabel('cross task generalization index')
for ax in axs[:, 0]: ax.set_ylabel('Density')
plt.savefig(fig_dir + 'index_hist_per_mouse.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.show()""")

md("""The same Tseng histogram in the other three conditions (window, post-switch trials dropped).""")
code("""fig, axs = plt.subplots(1, 4, figsize=(7.6, 1.7), sharey=True); Hc = {}
for ax, (w, dr) in zip(axs, multi.CONDITIONS):
    Lc = pd.read_csv(f'{OUT}/labels_{multi.cname(w, dr)}.csv.gz'); dd = Lc[(Lc.seed == -1) & (Lc.cls != 'out')]
    Hc[f'{w[0]:+.0f} to {w[1]:+.0f} s, drop {dr}'] = index_hist(ax, dd, f'{w[0]:+.0f} to {w[1]:+.0f} s, drop {dr}')
axs[0].set_ylabel('Density')
plt.savefig(fig_dir + 'index_hist_conditions.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.show()
pd.DataFrame(Hc).T.round(3)""")

md("""## 1. Where do the reversal sessions sit?
Choice decoding across rules (Tseng) or across tasks (paper) from size-matched TI-only, random and TD-only populations, held-out trials.
One dot per session; bar = mean ± SEM. Dashed line = 0.5.""")
code("""groups = [('Tseng PPC\\n(reversal)', P.rename(columns={'across': 'acc'})),
          ('paper mouse PPC\\n(vis / aud)', ref3[ref3.dataset == 'Mouse PPC — choice'].rename(columns={'across_cd': 'acc'})),
          ('paper monkey FEF\\n(sac / pur)', ref3[ref3.dataset == 'Macaque FEF — hemifield'].rename(columns={'across_cd': 'acc'}))]
fig, ax = plt.subplots(figsize=(3.6, 1.8)); xt, xl = [], []
for g, (name, D) in enumerate(groups):
    for i, p in enumerate(('TI', 'random', 'TD')):
        x0 = g * 4 + i; v = D[D['pop'] == p].acc.to_numpy()
        ax.scatter(x0 + np.random.default_rng(x0).uniform(-.18, .18, len(v)), v, s=5, facecolors='none', edgecolors=COL[p], lw=.5)
        ax.errorbar(x0, v.mean(), v.std(ddof=1) / np.sqrt(len(v)), fmt='o', color=COL[p], ms=4, capsize=0)
    xt.append(g * 4 + 1); xl.append(name)
ax.axhline(.5, ls='--', color='k', lw=.6); ax.set(xticks=xt, xticklabels=xl, ylabel='choice decoding across', ylim=(0, 1.02))
for p, c in COL.items(): ax.plot([], [], 'o', color=c, ms=4, label=p)
ax.legend(frameon=False, fontsize=5, loc='lower left', ncol=3)
plt.savefig(fig_dir + 'across_by_class_vs_paper.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
rows = []
for name, D in groups:
    td = D[D['pop'] == 'TD'].acc; ti = D[D['pop'] == 'TI'].acc
    rows.append(dict(data=name.replace('\\n', ' '), sessions=len(td), TI_across=ti.mean(), TD_across=td.mean(), TD_sem=td.sem(),
                     TD_below_half=f'{(td < .5).sum()}/{len(td)}', p_TD_below_05=wilcoxon(td - .5, alternative='less').pvalue))
T1 = pd.DataFrame(rows); T1.round(4)""")

code("""tseng_td = P[P['pop'] == 'TD'].across; ppc_td = ref3[(ref3.dataset == 'Mouse PPC — choice') & (ref3['pop'] == 'TD')].across_cd
fef_td = ref3[(ref3.dataset == 'Macaque FEF — hemifield') & (ref3['pop'] == 'TD')].across_cd
print(f"TD-only across, Tseng vs paper mouse PPC: Mann-Whitney p = {mannwhitneyu(tseng_td, ppc_td).pvalue:.3g}")
print(f"TD-only across, Tseng vs paper monkey FEF: Mann-Whitney p = {mannwhitneyu(tseng_td, fef_td).pvalue:.3g}")
M = P[P['pop'] == 'TD'].assign(mouse=lambda d: sel.loc[d.sid, 'mouse'].to_numpy()).groupby('mouse').across.mean()
print(f"per mouse TD-only across: {M.round(3).to_dict()}  ({(M < .5).sum()}/{len(M)} mice below 0.5)")""")

md("""## 2. Are there more TD than TI neurons?
Share of each session's gated choice neurons beyond the paper's mouse TD cut (snCCGP ≤ cut) and TI cut (≥ cut), all trials. The pooled
equal-count bins make TI and TD the same size overall by construction, so the fixed paper cuts are used here. Paper mouse PPC sessions
(GLM choice neurons, no extra gate) are shown for comparison. Lines join the two shares of one session.""")
code("""def shares(Lall, keep):
    d = Lall[keep]; return d.groupby('sid').snCCGP.agg(TD=lambda x: (x <= lo).mean(), TI=lambda x: (x >= hi).mean(), n='size')
A0 = L[L.seed == -1]; St = shares(A0, A0.p_shuffle < multi.GATE)
Rp = refL[refL.dataset == 'Mouse PPC — choice']; Sp = shares(Rp, np.ones(len(Rp), bool))
fig, ax = plt.subplots(figsize=(2.4, 1.8))
for g, (name, Sx) in enumerate((('Tseng PPC', St), ('paper mouse PPC', Sp))):
    for _, r in Sx.iterrows(): ax.plot([g * 3, g * 3 + 1], [r.TD, r.TI], color='#CCCCCC', lw=.5)
    for j, c in enumerate(('TD', 'TI')):
        ax.errorbar(g * 3 + j, Sx[c].mean(), Sx[c].sem(), fmt='o', color=COL[c], ms=4)
ax.set(xticks=[0, 1, 3, 4], xticklabels=['TD', 'TI', 'TD', 'TI'], ylabel='share of choice neurons')
ax.text(.5, -.25, 'Tseng PPC', ha='center', transform=ax.get_xaxis_transform(), fontsize=6)
ax.text(3.5, -.25, 'paper mouse PPC', ha='center', transform=ax.get_xaxis_transform(), fontsize=6)
plt.savefig(fig_dir + 'td_vs_ti_share.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
for name, Sx in (('Tseng PPC', St), ('paper mouse PPC', Sp)):
    print(f"{name}: TD {Sx.TD.mean():.3f} vs TI {Sx.TI.mean():.3f}; TD > TI in {(Sx.TD > Sx.TI).sum()}/{len(Sx)} sessions; "
          f"Wilcoxon p = {wilcoxon(Sx.TD - Sx.TI).pvalue:.3g}; median gated n = {Sx.n.median():.0f}")
print(f"TD - TI difference, Tseng vs paper: Mann-Whitney p = {mannwhitneyu(St.TD - St.TI, Sp.TD - Sp.TI).pvalue:.3g}")""")

md("""### What the TD neurons are made of
Cue-labelled snCCGP (the same estimator with the cue colour as the label). A neuron that keeps its cue preference across rules has a high
cue snCCGP. Medians over gated neurons, all trials, classes from the pooled all-trial bins.""")
code("""A0g = A0[A0.p_shuffle < multi.GATE].copy()
b = pd.qcut(A0g.snCCGP.rank(method='first'), 10, labels=False) + 1
A0g['cls'] = np.where(b > 8, 'TI', np.where(b <= 2, 'TD', 'Int'))
A0g.groupby('cls')[['snCCGP', 'cue_snCCGP', 'sn_within']].median().round(3)""")

md("""## 3. Does the flip depend on how well the mouse follows the rule?
A pure cue neuron can predict choice only as well as the mouse follows the rule, so sessions with better rule following should show a
deeper TD flip. x = the weaker of the two rules' cue–choice correlations (1 = perfect).""")
code("""td = P[P['pop'] == 'TD'].set_index('sid').across; f = I.loc[td.index, 'follow_min']
fig, ax = plt.subplots(figsize=(2.0, 1.8))
ax.scatter(f, td, s=10, color=COL['TD']); ax.axhline(.5, ls='--', color='k', lw=.6)
rho, p = spearmanr(f, td); ax.set(xlabel='rule following (weaker rule, r)', ylabel='TD-only across', title=f'Spearman {rho:.2f}, p = {p:.2g}')
plt.savefig(fig_dir + 'td_flip_vs_rule_following.svg', bbox_inches='tight', facecolor='white', edgecolor='none')""")

md("""## 4. Robustness: window and post-switch trials
Same numbers in the four conditions (window −2 to −1 s or −3 to −2 s before the choice point; all trials or without the first 20 trials
after each switch). Labels and bins are recomputed in each condition.""")
code("""rows = []
for w, d in multi.CONDITIONS:
    c = multi.cname(w, d); Rc, Ic, Lc = load(c); Pc = per_session(Rc); tdc = Pc[Pc['pop'] == 'TD'].across
    Ac = Lc[(Lc.seed == -1) & (Lc.p_shuffle < multi.GATE)]; Sc = Ac.groupby('sid').snCCGP.agg(TD=lambda x: (x <= lo).mean(), TI=lambda x: (x >= hi).mean())
    rows.append(dict(window=f'{w[0]:+.0f} to {w[1]:+.0f} s', drop_after_switch=d, sessions=Pc.sid.nunique(),
                     TI_across=Pc[Pc['pop'] == 'TI'].across.mean(), random_across=Pc[Pc['pop'] == 'random'].across.mean(),
                     TD_across=tdc.mean(), TD_below_half=f'{(tdc < .5).sum()}/{len(tdc)}', p_TD_below_05=wilcoxon(tdc - .5, alternative='less').pvalue,
                     share_TD=Sc.TD.mean(), share_TI=Sc.TI.mean(), p_TD_vs_TI=wilcoxon(Sc.TD - Sc.TI).pvalue))
Rob = pd.DataFrame(rows); Rob.to_csv(os.path.join(OUT, 'summary_conditions.csv'), index=False); Rob.round(4)""")

nbf.write(nb, os.path.join(HERE, 'Multi_Tseng2022_reversal.ipynb')); print('written')
