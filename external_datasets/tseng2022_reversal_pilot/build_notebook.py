"""Builds Pilot_Tseng2022_reversal.ipynb (figure code lives in the notebook cells; computation in pilot.py)."""
import nbformat as nbf, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SESSION = sys.argv[1] if len(sys.argv) > 1 else 'data/session.nwb'
nb = nbf.v4.new_notebook(); C = nb.cells
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))

md(f"""# Reversal pilot: Tseng et al. 2022 (DANDI 000579), one PPC session

**Question.** The multitask RNN predicts that when two tasks use *reversed* stimulus→response mappings, task-dependent (TD) choice
units outnumber task-invariant (TI) ones, and TD-only populations transfer *below* chance (they flip). Does a real cortical
population recorded under both mappings show this?

**Data.** One session from Tseng et al. 2022 (Harvey lab), mouse posterior parietal cortex (visA), two-photon imaging, deconvolved
activity. Rule A: black cue → left, white → right. Rule B: the reverse. The rule switches without a signal within the session, so
the same neurons are recorded under both rules. "Task" = rule; label = choice (left / right). Visually-guided trials are excluded.

**Method (the paper's read-out, no GLM).** Mean activity −2 to −1 s before the choice point (the analogue of the paper's `pre_2_1`
window). Per neuron: snCCGP (nearest-centroid threshold decoder, all trials, unweighted). Choice-neuron gate: label-shuffle test on
the better rule's within-rule accuracy (p < 0.05), in place of the GLM choice class. TI / TD = top / bottom 2 of 10 equal-count
snCCGP bins, labelled on one half of the trials and read out on the other (interleaved halves balanced in rule × choice, 10 splits,
both directions). Population decoder = per-rule z-score, mean-difference axis, midpoint threshold; size-matched TI-only / TD-only /
random-gated populations.

Session file: `{SESSION}`""")

code(f"""import os, sys, numpy as np, pandas as pd, matplotlib.pyplot as plt
sys.path.insert(0, {HERE!r}); import pilot
fig_dir = {os.path.join(HERE, 'figures') + '/'!r}
res_dir = {os.path.join(HERE, 'results') + '/'!r}
plt.rcParams.update({{'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none'}})
COL = {{'TI': '#1E86B5', 'TD': '#111111', 'random': '#BBBBBB', 'all gated': '#888888'}}
S = pilot.load_session(os.path.join({HERE!r}, {SESSION!r}))
F = pilot.features(S, (-2.0, -1.0))                     # PPC neurons only (CCF areas A and MM)
X, y, ctx, cue, rows = F['X'], F['y'], F['ctx'], F['cue'], F['rows']
t = S['trials'].iloc[rows]
print(f'{{X.shape[1]}} PPC neurons ({{pd.Series(F["area"]).value_counts().to_dict()}}); {{len(rows)}} trials kept of {{len(S["trials"])}} '
      f'(visually-guided and no-frame-in-window trials dropped)')
for c in (1, 2): print(f'rule {{"AB"[c-1]}}: corr(cue, choice) = {{np.corrcoef(cue[ctx == c], y[ctx == c])[0, 1]:+.2f}}  (+1 / -1 = perfect rule following)')
print(pd.crosstab([t.is_ruleA.map({{True: 'rule A', False: 'rule B'}}), t.is_cueB.map({{True: 'black', False: 'white'}})],
                  t.is_choL.map({{True: 'left', False: 'right'}})))""")

md("""## 1. Behaviour: does the mouse follow the rule?
The fraction of left choices for each cue colour (running mean over 8 trials of that cue). Shaded = rule B. Under rule A, black
should mean left; under rule B, white should mean left.""")
code("""T = S['trials'].reset_index(drop=True); nv = ~T.is_vis.astype(bool)
fig, ax = plt.subplots(figsize=(4.2, 1.6))
for c, col, nm in ((True, 'k', 'black cue'), (False, '#AAAAAA', 'white cue')):
    m = nv & (T.is_cueB.astype(bool) == c); s = T.is_choL[m].astype(float).rolling(8, min_periods=3).mean()   # running mean over this cue's own trials
    ax.plot(s.index, s, color=col, lw=1, label=nm)
B = ~T.is_ruleA.astype(bool).to_numpy(); edges = np.flatnonzero(np.diff(np.r_[0, B.astype(int), 0]))
for a, b in zip(edges[::2], edges[1::2]): ax.axvspan(a, b, color='#E8F1F8', lw=0)
ax.set(xlabel='trial', ylabel='P(left)', ylim=(0, 1)); ax.legend(frameon=False, fontsize=6, loc='upper right')
plt.savefig(fig_dir + 'behaviour.svg', bbox_inches='tight', facecolor='white', edgecolor='none')""")

code("""# per-neuron numbers on all trials (for the histogram and the example units), and cue-labelled snCCGP
L0 = pilot.all_trial_index(X, y, ctx, n_shuffle=200)
Lc = pilot.cue_index(X, cue, ctx); L0 = L0.merge(Lc, on='col')
L0.to_csv(res_dir + 'neurons_all_trials.csv', index=False)
print(f"{(L0.cls != 'out').sum()} of {len(L0)} neurons pass the choice gate; TI {(L0.cls == 'TI').sum()}, TD {(L0.cls == 'TD').sum()}")""")

md("""## 2. Example neurons
Mean activity (± SEM over trials) around the choice point, split by rule and choice. The grey bar marks the −2 to −1 s window.
A TI neuron prefers the same side under both rules. A TD neuron prefers one side under rule A and the other under rule B, which in
this task is the same as following the cue colour.""")
code("""def trace(col, rows_, grid=np.arange(-5, 1.5, 1/6)):
    j = int(F['cols'][int(col)]); off = 0                  # col indexes the PPC matrix; F['cols'] maps it to the session's neuron order
    for P in S['planes']:
        if j < off + P['D'].shape[1]: break
        off += P['D'].shape[1]
    d = P['D'][:, j - off]; out = np.full((len(rows_), len(grid) - 1), np.nan)
    for i, r in enumerate(rows_):
        m = P['tn'] == r
        if m.any(): out[i] = pd.Series(d[m]).groupby(np.digitize(P['tc'][m], grid)).mean().reindex(range(1, len(grid))).to_numpy()
    return grid[:-1] + 1/12, out
g = L0[L0.cls != 'out']
ex = {'TI': g[g.cls == 'TI'].sort_values('sn_within').col.iloc[-1], 'TD': g[g.cls == 'TD'].sort_values('sn_within').col.iloc[-1]}
fig, axs = plt.subplots(1, 2, figsize=(4.2, 1.6))
for ax, (nm, col) in zip(axs, ex.items()):
    for rule, ls in ((1, '-'), (2, '--')):
        for ch, c in ((1, '#C0392B'), (0, '#2471A3')):
            rr = rows[(ctx == rule) & (y == ch)]; tt, M = trace(col, rr)
            mu = np.nanmean(M, 0); se = np.nanstd(M, 0) / np.sqrt(np.isfinite(M).sum(0))
            ax.plot(tt, mu, ls, color=c, lw=1, label=f"rule {'AB'[rule-1]}, {'left' if ch else 'right'}"); ax.fill_between(tt, mu - se, mu + se, color=c, alpha=.15, lw=0)
    ax.axvspan(-2, -1, color='#EEEEEE', zorder=-1)
    r = L0.set_index('col').loc[col]; ax.set(title=f"{nm} example (snCCGP {r.snCCGP:.2f})", xlabel='time from choice point (s)')
axs[0].set_ylabel('deconvolved activity'); axs[1].legend(frameon=False, fontsize=5, loc='upper left')
plt.savefig(fig_dir + 'example_neurons.svg', bbox_inches='tight', facecolor='white', edgecolor='none')""")

md("""## 3. How much does each neuron's choice preference carry over between the reversed rules?
Histogram of snCCGP for gated choice neurons in this session, next to the paper's mouse PPC (visual vs auditory task, same left/right
response) and monkey FEF (saccade vs pursuit). Values below 0.5 mean the neuron's preferred side flips between the rules. Dashed lines =
the paper's mouse TD / TI cuts. The paper's populations are the GLM choice neurons, with no extra gate.""")
code("""ref, cuts = pilot.paper_reference()
lo, hi = cuts.loc['Mouse PPC — choice', 'cut_lo'], cuts.loc['Mouse PPC — choice', 'cut_hi']
bins = np.linspace(0, 1, 41)
fig, ax = plt.subplots(figsize=(2.6, 1.6))
for x, lab, kw in ((g.snCCGP, 'Tseng PPC (reversal)', dict(color='#C0392B', lw=1.2)),
                   (ref[ref.dataset == 'Mouse PPC — choice'].snCCGP, 'paper mouse PPC', dict(color='#1E86B5', lw=1)),
                   (ref[ref.dataset == 'Macaque FEF — hemifield'].snCCGP, 'paper monkey FEF', dict(color='#777777', lw=1))):
    h, _ = np.histogram(x, bins, density=True); ax.step(bins[:-1], h, where='post', label=lab, **kw)
for v in (lo, hi): ax.axvline(v, ls='--', color='k', lw=.6)
ax.set(xlabel='snCCGP (choice, across rules / tasks)', ylabel='density'); ax.legend(frameon=False, fontsize=5)
plt.savefig(fig_dir + 'snccgp_hist.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
def tails(x): x = np.asarray(x); return dict(n=len(x), median=np.median(x), frac_below_05=(x < .5).mean(), frac_TD_cut=(x <= lo).mean(), frac_TI_cut=(x >= hi).mean())
H = pd.DataFrame({'Tseng PPC, gated': tails(g.snCCGP), 'Tseng PPC, all neurons': tails(L0.snCCGP),
                  'paper mouse PPC': tails(ref[ref.dataset == 'Mouse PPC — choice'].snCCGP),
                  'paper monkey FEF': tails(ref[ref.dataset == 'Macaque FEF — hemifield'].snCCGP)}).T
H.to_csv(res_dir + 'snccgp_tails.csv'); H.round(3)""")

md("""### What are the TD neurons? (cue-labelled snCCGP)
In a reversal task, "prefers left under rule A and right under rule B" is the same as "prefers one cue colour". If TD neurons are cue
neurons, their cue snCCGP (the same estimator with the cue as the label) should be high.""")
code("""print(L0[L0.cls != 'out'].groupby('cls')[['snCCGP', 'cue_snCCGP', 'sn_within', 'cue_within']].median().round(3))""")

md("""## 4. Held-out decoding: TI-only vs TD-only vs random choice neurons
Labels on one half of the trials, decoding on the other. Within = trained and tested inside one rule; across = trained on one rule and
tested on the other. Small dots = splits × directions (mean over draws); big dot = mean. Dashed line = 0.5.""")
code("""Lsplit, R = pilot.run(X, y, ctx, n_splits=10, n_draws=5)
R.to_csv(res_dir + 'decoding.csv', index=False)
D = R.groupby(['pop', 'seed', 'dir'])[['within', 'across']].mean().reset_index()
fig, axs = plt.subplots(1, 2, figsize=(3.2, 1.6), sharey=True)
for ax, m in zip(axs, ('within', 'across')):
    for i, p in enumerate(('TI', 'random', 'TD')):
        v = D[D['pop'] == p][m]; ax.scatter(i + np.random.default_rng(i).uniform(-.12, .12, len(v)), v, s=5, facecolors='none', edgecolors=COL[p], lw=.5)
        ax.errorbar(i, v.mean(), v.std() / np.sqrt(len(v)), fmt='o', color=COL[p], ms=4)
    ax.axhline(.5, ls='--', color='k', lw=.6); ax.set(xticks=range(3), xticklabels=['TI', 'random', 'TD'], title=m, ylim=(0, 1.02))
axs[0].set_ylabel('choice decoding accuracy')
plt.savefig(fig_dir + 'decoding_by_class.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
print('size-matched k per split:', sorted(R[R['pop'] == 'TI'].k.unique()))
D.groupby('pop')[['within', 'across']].agg(['mean', 'sem']).round(3)""")

md("""## 4b. Same read-out in the visual area AM (same field of view, same trials)
A secondary visual area should be more cue-driven, so if the method works its TD share and flipping should be at least as strong.""")
code("""FA = pilot.features(S, (-2.0, -1.0), areas=('AM',))
LA = pilot.all_trial_index(FA['X'], FA['y'], FA['ctx'], n_shuffle=200); gA = LA[LA.cls != 'out']
_, RA = pilot.run(FA['X'], FA['y'], FA['ctx'], n_splits=10, n_draws=5); RA.to_csv(res_dir + 'decoding_AM.csv', index=False)
print(f"AM: {FA['X'].shape[1]} neurons, {len(gA)} gated"); print(pd.Series(tails(gA.snCCGP)).round(3).to_dict())
RA.groupby(['pop', 'seed', 'dir'])[['within', 'across']].mean().groupby('pop').agg(['mean', 'sem']).round(3)""")

md("""## 5. Robustness: window and the trials right after a rule switch
Right after an unsignalled switch the mouse (and maybe its PPC) still runs the old rule. Repeat the class numbers dropping the first 20
trials after each switch, and in four 1-s windows before the choice point.""")
code("""rowsR = []
for drop in (0, 20):
    for w in ((-4, -3), (-3, -2), (-2, -1), (-1, 0)):
        FF = pilot.features(S, w, drop_after_switch=drop); XX, yy, cc, rr = FF['X'], FF['y'], FF['ctx'], FF['rows']
        LL = pilot.all_trial_index(XX, yy, cc, n_shuffle=200); gg = LL[LL.cls != 'out']
        _, RR = pilot.run(XX, yy, cc, n_splits=4, n_draws=3)
        a = RR.groupby('pop')[['within', 'across']].mean() if len(RR) else pd.DataFrame()
        rowsR.append(dict(drop_after_switch=drop, window=f'{w[0]} to {w[1]} s', n_trials=len(rr), n_gated=len(gg),
                          median_snCCGP=gg.snCCGP.median(), frac_below_05=(gg.snCCGP < .5).mean(),
                          **{f'{p}_{m}': a.loc[p, m] if p in a.index else np.nan for p in ('TI', 'TD', 'random', 'all gated') for m in ('within', 'across')}))
Rob = pd.DataFrame(rowsR); Rob.to_csv(res_dir + 'robustness.csv', index=False); Rob.round(3)""")

nbf.write(nb, os.path.join(HERE, 'Pilot_Tseng2022_reversal.ipynb'))
print('written')
