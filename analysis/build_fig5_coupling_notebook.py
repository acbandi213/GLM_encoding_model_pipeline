#!/usr/bin/env python
"""Builds analysis/notebooks/Fig5_coupling.ipynb — main Figure 5: ΔFDE, noise correlation and coupling weight, mouse + monkey (reads finished runs only).

    python analysis/build_fig5_coupling_notebook.py
    jupyter nbconvert --to notebook --execute --inplace analysis/notebooks/Fig5_coupling.ipynb
"""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'notebooks', 'Fig5_coupling.ipynb')
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))

md(r"""
# Figure 5 — Task-invariant neurons form side-specific coupled ensembles (mouse PPC and macaque FEF)

**Question.** Beyond what the task explains, is a neuron's activity predicted by other neurons of its own snCCGP class — and
does it matter whether they prefer the same side (mouse: choice; FEF: movement hemifield)?

**Neurons.** Exactly the groups snCCGP was computed on: responsive in the base GLM (FDE > 0.10 mouse, > 0.05 FEF), lesion
class Choice (mouse) / Direction (FEF), QC-passed; TI = top, TD = bottom snCCGP quartile, Int = the rest.

**Three measures, both species, the same five source categories on every x-axis** (same-/opposite-side TI, same-/opposite-side
TD, FDE-matched control neurons outside the class); one dot = one session; identical panel geometry throughout:

| measure | mouse | monkey |
|---|---|---|
| coupling gain, ΔFDE | a | b |
| noise correlation | c | d |
| coupling weight | e | f |

**Mouse block model** (`GLM_ti_td_side_coupling`, panel a). TI-left, TI-right, TD-left, TD-right are each split in half — one
half are sources, the other half targets, then swapped, so a neuron never predicts itself. Five source blocks of equal size
(3–10 neurons): the four side × class groups and a control block of non-Choice neurons matched to the TI sources on base FDE.
Single-neuron predictors (activity × 4 causal lag bases). Per fold: one task-only fit and one fit per block, all on the same
held-out trials. **Coupling gain = FDE(task + block) − FDE(task).**

**Monkey model** (`GLM_single_neuron_coupling_tasksplit`, panels b, f). Too few units per probe for blocks, so every unit is
fitted alone on task + *every other labelled unit on its probe* plus FDE-matched control units (each source its own lasso
group; no unit within 100 µm; never itself). FEF TD units reverse their preferred hemifield between saccades and pursuit, so
every source has **one weight per task** and *same side* is judged inside each task. Panel b switches one source category
off in the fitted model and recomputes the held-out FDE (same number of sources per category); panel f reads the fitted
signed coupling weights. Statistics are per **session** (both hemispheres' units pooled).

**Mouse weights** (`GLM_ti_td_side_joint`, panel e). The same sources as the block model, all five blocks in one fit per
fold, read out as coupling weights — the monkey's readout, so panels e and f share their axes.

**Noise correlations** (panels c, d). No model fitted: the base model's prediction is subtracted from each neuron and the
residuals of every pair are correlated inside each task.

Controls (residual sources, label shuffle, FDE-matched targets, block-size and near-source robustness), the per-neuron
scatters and the graded relation to snCCGP are in Figure S5.
""")

code(r"""
# ── Fig5: output folder, then the shared setup (style, colours, loaders of the two coupling runs) ──
import os
FIG = 'Fig5'
fig_dir = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/figures/paper/Fig5/'
os.makedirs(fig_dir, exist_ok=True)
%run -i ../paper/setup_coupling.py
""")

code(r"""
MAIN, RESID, NULL = load_mouse('GLM_ti_td_side_results'), load_mouse('GLM_ti_td_side_resid_results'), load_mouse('GLM_ti_td_side_null_results')
FW, FT = load_fef_weights(); MW = load_mouse_weights()
for name, T in (('mouse, main', MAIN), ('mouse, residual sources', RESID), ('mouse, label shuffle', NULL)):
    print(f'{name}: {T.unit.nunique()} sessions, {T.animal.nunique()} mice | targets ' + ', '.join(f'{c} {int((T.target_cls == c).sum()):,}' for c in ('TI', 'Int', 'TD', 'CTL')) +
          f' | block size median {T.groupby("unit").n_block.first().median():.0f} ({T.n_block.min():.0f}–{T.n_block.max():.0f})')
print(f'FEF: {len(FT):,} target units on {FT.probe.nunique()} probes = {FT.session.nunique()} sessions (monkey S {FT[FT.monkey == "S"].session.nunique()}, Y {FT[FT.monkey == "Y"].session.nunique()}) | sources per unit median {FT.n_src.median():.0f}')
print('mouse joint-weight fits: ' + ('not on disk yet' if MW is None else f'{MW.unit.nunique()} sessions'))
print(f'FDE gate: mouse min production base FDE {MAIN.fde_uni.min():.3f} (> 0.10) | FEF min base FDE {FT.fde_base.min():.3f} (single-unit refit; all units > 0.05 in the production base model)')
""")

md(r"""
## Fig5a · Mouse — coupling gain (ΔFDE) per session, by source block

`mouse_gain_bars_TI_TD.svg` — one dot = one session. Dark = sources preferring the same
side as the target, light = the opposite side, ochre = FDE-matched control neurons outside the Choice class.
""")

code(r"""
def gain_bars(T, classes, title=''):
    fig, axes = bar_axes(); rng = np.random.default_rng(42)
    for ax, cls in zip(np.atleast_1d(axes), classes):
        s = mouse_sessions(T, cls)
        for xi, (k, lab, color, a) in enumerate(BLK):
            v = s['g_' + k].values
            ax.bar(xi, v.mean(), yerr=v.std() / np.sqrt(len(v)), width=.62, color=color, alpha=a, error_kw=dict(elinewidth=1, capsize=2.5, ecolor='#333333'), zorder=2)
            ax.scatter(xi + rng.uniform(-.14, .14, len(v)), v, color='#222222', s=4, alpha=.4, zorder=3, linewidths=0)
        own = 'sTI' if cls != 'TD' else 'sTD'; top = np.percentile(s.values, 99)
        for j, (b, h) in enumerate(((('sTD' if own == 'sTI' else 'sTI'), 1.02), ('CTL', 1.14))):
            xa, xb = [k for k, _, _, _ in BLK].index(own), [k for k, _, _, _ in BLK].index(b); p = wilcoxon(s['g_' + own], s['g_' + b])[1]
            ax.plot([xa, xa, xb, xb], [top * h, top * (h + .02), top * (h + .02), top * h], lw=.6, color='k'); ax.text((xa + xb) / 2, top * (h + .02), pstr(p), ha='center', va='bottom', fontsize=4.5)
        ax.axhline(0, color='#555555', lw=.6, ls='--'); ax.set_xticks(range(5)); ax.set_xticklabels([b[1] for b in BLK], fontsize=5.5)
        ax.set_title(f'{"Control" if cls == "CTL" else cls} targets (n={len(s)}){title}', fontsize=6.5)
    np.atleast_1d(axes)[0].set_ylabel('Coupling gain (ΔFDE)', fontsize=7); return fig

fig = gain_bars(MAIN, ['TI', 'TD'])
plt.savefig(fig_dir + 'mouse_gain_bars_TI_TD.svg', facecolor='white', edgecolor='none'); plt.show()   # fixed canvas (no bbox_inches='tight'): same size in both species
mouse_report(MAIN, 'main')
d = mouse_sessions(MAIN, 'TI'); print('\nper mouse, TI targets, same-side TI − same-side TD: ' + ', '.join(f'{a} {v:+.4f} (n={int(n)})' for a, (v, n) in (d.g_sTI - d.g_sTD).groupby('animal').agg(['mean', 'count']).iterrows()))
""")

md(r"""
## Fig5b · Monkey — coupling gain (ΔFDE) by source category, from the fitted full model

`fef_gain_by_category_five_bars.svg` — the monkey's ΔFDE. Each unit has one fitted model containing every source category at
once (`GLM_single_neuron_coupling_tasksplit`). Its held-out prediction is rebuilt exactly (asserted to reproduce the stored FDE),
then the predictors of one category are switched off and the FDE recomputed:
**ΔFDE(category) = FDE(full) − FDE(full without that category)** — the held-out variance only that category accounts for.
No refits. The same number of sources is switched off in every category (the smallest category of that unit and task,
random draws averaged; side judged inside each task). One dot = one session. The mouse version of this readout is in Figure S5.
""")

code(r"""
UGAIN = UG.build('fef'); print(f'FEF: {len(UGAIN):,} TI/TD targets in {UGAIN.unit.nunique()} sessions | sources switched off per category: median {UGAIN.n_matched.median():.0f} (range {UGAIN.n_matched.min():.0f}–{UGAIN.n_matched.max():.0f})')
fig = five_weight_bars(UGAIN, 'fef', ylabel='Coupling gain (ΔFDE)')
plt.savefig(fig_dir + 'fef_gain_by_category_five_bars.svg', facecolor='white', edgecolor='none'); plt.show()
""")

md(r"""
## Fig5c, d · Both species — the same five bars on noise correlations (no model fitted)

`mouse_noise_corr_five_bars.svg`, `fef_noise_corr_five_bars.svg` — the same five bars on noise correlations, both species. y = noise correlation: the correlation of two neurons' residuals after the task model is subtracted, computed
**inside each task** (so a FEF TD unit, which flips its preferred hemifield between tasks, has a well-defined side in each).
For every TI (left) or TD (right) neuron: its mean correlation with same-side TI, opposite-side TI, same-side TD and
opposite-side TD neurons, and with control neurons outside the class matched to the TI neurons on base FDE.
One dot = one session in both species (FEF: the units of both hemispheres pooled, pairs always within a hemisphere; circles
monkey S, squares monkey Y). Both figures have the same canvas and the same axes box as panel b.
""")

code(r"""
FIVE = NC.FIVE; FIVE_STYLE = [(TI_COLOR, .9), (TI_COLOR, .4), (TD_COLOR, .9), (TD_COLOR, .4), (CTL_COLOR, .9)]
def five_bars(sp, min_targets=3):
    t = NC.build_five(sp).copy(); fig, axes = bar_axes(); rng = np.random.default_rng(42); lims = []
    if sp == 'fef': t['unit'] = t.unit.map(fef_session)          # one dot = one session (both hemispheres pooled)
    for ax, cls in zip(axes, ('TI', 'TD')):
        g = t[t.target_cls == cls]; ok = g.groupby('unit').neuron.nunique(); g = g[g.unit.isin(ok.index[ok >= min_targets])]
        s = g.groupby(['unit', 'animal'])[FIVE].mean().dropna()
        for xi, (k, (color, a)) in enumerate(zip(FIVE, FIVE_STYLE)):
            v = s[k].values
            ax.bar(xi, v.mean(), yerr=v.std() / np.sqrt(len(v)), width=.62, color=color, alpha=a, error_kw=dict(elinewidth=1, capsize=2.5, ecolor='#333333'), zorder=2)
            for mk in (('S', 'Y') if sp == 'fef' else (None,)):
                kk = np.ones(len(s), bool) if mk is None else (s.index.get_level_values('animal') == mk)
                ax.scatter(xi + rng.uniform(-.14, .14, kk.sum()), v[kk], color='#222222', s=4, alpha=.4, zorder=3, linewidths=0, marker='o' if mk is None else MK_MARK[mk])
        own, oth = (f'{cls} same', ('TD same' if cls == 'TI' else 'TI same')); top = np.percentile(s.values, 98)
        for b, h in ((oth, 1.02), ('control', 1.16)):
            xa, xb = FIVE.index(own), FIVE.index(b); p = wilcoxon(s[own], s[b])[1]
            ax.plot([xa, xa, xb, xb], [top * h, top * (h + .02), top * (h + .02), top * h], lw=.6, color='k'); ax.text((xa + xb) / 2, top * (h + .02), pstr(p), ha='center', va='bottom', fontsize=4.5)
        ax.axhline(0, color='#555555', lw=.6, ls='--'); ax.set_xticks(range(5)); ax.set_xticklabels(['TI\nsame', 'TI\nopp.', 'TD\nsame', 'TD\nopp.', 'control'], fontsize=5.5)
        ax.set_title(f'{cls} neurons (n={len(s)} sessions)', fontsize=6.5); lims.append((min(0, np.percentile(s.values, 1) * 1.2), top * 1.35))
        print(f'{"Mouse PPC" if sp == "mouse" else "Macaque FEF"} — {cls} neurons (n={len(s)}): ' + '  '.join(f'{k} {s[k].mean():+.4f}' for k in FIVE))
        for a_, b_ in ((own, own.replace('same', 'opp')), (own, oth), (own, 'control')):
            print(f'       {a_} vs {b_}: larger in {np.mean(s[a_] > s[b_])*100:.0f}%, p={wilcoxon(s[a_], s[b_])[1]:.1e}')
    axes[0].set_ylim(min(l for l, _ in lims), max(h for _, h in lims))          # shared y-axis: one range covering both panels
    axes[0].set_ylabel('Noise correlation', fontsize=7); return fig

fig = five_bars('mouse')
plt.savefig(fig_dir + 'mouse_noise_corr_five_bars.svg', facecolor='white', edgecolor='none'); plt.show()   # fixed canvas (no bbox_inches='tight'): same size in both species
fig = five_bars('fef')
plt.savefig(fig_dir + 'fef_noise_corr_five_bars.svg', facecolor='white', edgecolor='none'); plt.show()   # fixed canvas (no bbox_inches='tight'): same size in both species
""")

md(r"""
## Fig5e, f · Both species — coupling weight by source category 

`fef_weight_five_bars.svg`, `mouse_weight_five_bars.svg` —  mean signed coupling weight a TI
(left) or TD (right) neuron receives from same-/opposite-side TI sources, same-/opposite-side TD sources and FDE-matched
control sources. One dot = one session (monkey: circles S, squares Y). Same canvas and axes box as panels a–d.
""")

code(r"""
fig = five_weight_bars(FW, 'fef')
plt.savefig(fig_dir + 'fef_weight_five_bars.svg', facecolor='white', edgecolor='none'); plt.show()
fig = five_weight_bars(MW, 'mouse')
plt.savefig(fig_dir + 'mouse_weight_five_bars.svg', facecolor='white', edgecolor='none'); plt.show()
""")

md(r"""
### Note for the legend / text
* Monkey side labels are task-specific because FEF TD units reverse their preferred hemifield between saccades and pursuit
  (99 % of TI units keep their side, ~0 % of TD units). An earlier pooled-task version of the monkey model could not separate
  "other class" from "congruent in only one task"; the task-specific weights used here can.
* All six panels share one x-axis and one panel geometry; the y-axes differ because they are different quantities.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
nbf.write(nb, OUT)
print('wrote', OUT)
