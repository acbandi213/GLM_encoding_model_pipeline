#!/usr/bin/env python
"""Builds analysis/notebooks/FigS5_coupling_supp.ipynb — supplement to Figure 5 (scatters, graded index, controls).

    python analysis/build_figS5_coupling_supp_notebook.py
    jupyter nbconvert --to notebook --execute --inplace analysis/notebooks/FigS5_coupling_supp.ipynb
"""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'notebooks', 'FigS5_coupling_supp.ipynb')
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))

md(r"""
# Figure S5 — supplement to Figure 5 (coupling): per-neuron scatters, the graded relation to snCCGP, and controls

Same data, models and neuron groups as Figure 5 (see its header). Here: the per-neuron versions of the Figure-5 bars, the
mouse ΔFDE by category from the fitted joint model (the monkey's readout, Fig 5b, applied to the mouse), coupling gain of
Intermediate and control targets, the graded relation between a neuron's coupling preference and its snCCGP, the two mouse
controls (residual sources, label shuffle) and robustness checks, and the total coupling gain in the monkey.
""")

code(r"""
# ── FigS5: output folder, then the shared setup (style, colours, loaders of the two coupling runs) ──
import os
FIG = 'FigS5'
fig_dir = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model/figures/paper/FigS5/'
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
## FigS5a · Mouse — every neuron: FDE with same-side TI coupling vs with same-side TD coupling

`mouse_fde_sameTI_vs_sameTD.svg` — one dot = one neuron; below the diagonal = better explained by same-side TI neurons.
""")

code(r"""
fig, axes = scatter_axes()
for ax, cls, color in ((axes[0], 'TI', TI_COLOR), (axes[1], 'TD', TD_COLOR)):
    sub = MAIN.loc[MAIN.target_cls == cls, ['fde_sTI', 'fde_sTD']].dropna()
    ax.scatter(sub.fde_sTI, sub.fde_sTD, color=color, s=1.5, alpha=0.3, rasterized=True)
    ax.plot([0, 1], [0, 1], 'k--', lw=0.8); ax.set_xlim(0.1, 0.8); ax.set_ylim(0.1, 0.8); ax.set_aspect('equal')
    ax.set_xlabel('FDE$_{TI}$ (base + same-side TI coupling)', fontsize=6.5); ax.set_ylabel('FDE$_{TD}$ (base + same-side TD coupling)', fontsize=6.5)
    ax.set_title(f'{cls} neurons  (n={len(sub):,})', fontsize=7)
    frac, p = (sub.fde_sTI > sub.fde_sTD).mean(), wilcoxon(sub.fde_sTI, sub.fde_sTD)[1]
    ax.text(0.97, 0.03, f'{frac*100:.0f}% below diag' + ('' if p < 0.001 else f'\np={p:.2e}'), ha='right', va='bottom', transform=ax.transAxes, fontsize=6)
    print(f'{cls} neurons: {frac*100:.1f}% below the diagonal (n={len(sub):,}, Wilcoxon p={p:.1e})')
plt.savefig(fig_dir + 'mouse_fde_sameTI_vs_sameTD.svg', facecolor='white', edgecolor='none')   # fixed canvas (no bbox_inches='tight'): same size in both species
plt.show()
""")

md(r"""
## FigS5b · Mouse — coupling gain (ΔFDE) by source category, from the fitted joint model (the Fig 5b readout in the mouse)

`mouse_gain_by_category_five_bars.svg` — the readout of Fig 5b applied to the mouse. Each target has one fitted model containing every source category at once (mouse: `GLM_ti_td_side_joint`; monkey:
`GLM_single_neuron_coupling_tasksplit`). Its held-out prediction is rebuilt exactly (asserted to reproduce the stored FDE),
then the predictors of one category are switched off and the FDE recomputed:
**ΔFDE(category) = FDE(full) − FDE(full without that category)** — the held-out variance only that category accounts for.
No refits. The same number of sources is switched off in every category (mouse: the equal-size blocks; monkey: the smallest
category of that unit and task, random draws averaged; side judged inside each task). One dot = one session.

Panel b is the refit version of the same question in the mouse (each block added to the task model on its own); the monkey
has too few units per category for that.
""")

code(r"""
UGAIN = UG.build('mouse'); print(f'mouse: {len(UGAIN):,} targets in {UGAIN.unit.nunique()} sessions | sources switched off per category: median {UGAIN.n_matched.median():.0f}')
fig = five_weight_bars(UGAIN, 'mouse', ylabel='Coupling gain (ΔFDE)')
plt.savefig(fig_dir + 'mouse_gain_by_category_five_bars.svg', facecolor='white', edgecolor='none'); plt.show()
""")

md(r"""
## FigS5c · Mouse — coupling gain of Intermediate and control targets; robustness of Fig 5a

`mouse_gain_bars_Int_control.svg` — the Fig 5a bars for Intermediate neurons and for the FDE-matched control targets
(non-Choice neurons matched to the TI targets). Printed: Fig 5a restricted to sessions with ≥ 4 neurons per block, and with
targets that have a source neuron within 20 px removed (shared neuropil).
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

fig = gain_bars(MAIN, ['Int', 'CTL'])
plt.savefig(fig_dir + 'mouse_gain_bars_Int_control.svg', facecolor='white', edgecolor='none'); plt.show()
mouse_report(MAIN, 'main')
mouse_report(MAIN, 'block size >= 4', min_block=4)
mouse_report(MAIN, 'no source within 20 px of the target', drop_near=True)
""")

md(r"""
## FigS5d · Mouse — graded with the generalization index

`mouse_coupling_preference_vs_snCCGP.svg` — same-side TI gain minus same-side TD gain against the neuron's snCCGP
(TI, Int and TD targets together; black = deciles ± s.e.m.).
""")

code(r"""
fig, ax = plt.subplots(figsize=(2.2, 1.8)); d = MAIN[MAIN.target_cls.isin(['TI', 'Int', 'TD'])].dropna(subset=['snCCGP']); pref = d.g_sTI - d.g_sTD
ax.scatter(d.snCCGP, pref, s=1, alpha=.15, color='#888888', rasterized=True); q = pd.qcut(d.snCCGP, 10); g = pref.groupby(q)
ax.errorbar(d.snCCGP.groupby(q).mean(), g.mean(), yerr=g.sem(), color='k', lw=1, marker='o', ms=2.5)
ax.axhline(0, color='#555555', lw=.7, ls='--'); ax.axvline(.5, color='#555555', lw=.7, ls=':'); ax.set_ylim(*np.percentile(pref, [1, 99]))
ax.set_xlabel('snCCGP'); ax.set_ylabel('Same-side TI gain −\nsame-side TD gain (ΔFDE)', fontsize=6.5)
print(f'Spearman(snCCGP, same-side TI − same-side TD gain) = {d.snCCGP.corr(pref, method="spearman"):+.3f} (n={len(d):,})')
fig.tight_layout()
plt.savefig(fig_dir + 'mouse_coupling_preference_vs_snCCGP.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

md(r"""
## FigS5e · Mouse — controls

`mouse_gain_bars_main_subset.svg`, `mouse_gain_bars_residual_sources.svg`, `mouse_gain_bars_label_shuffle.svg`

* **Residual sources** — each source neuron's predictor is its activity minus the task model's prediction, so it carries no
  task signal. If the result were shared choice signal leaking through an imperfect task model it would vanish.
  (Shown next to the main run restricted to the same sessions.)
* **Label shuffle** — TI/TD labels permuted among the neurons of each side, identical pipeline. Same-side > opposite-side
  should survive (side is kept); the TI-vs-TD difference should not.
""")

code(r"""
same = MAIN[MAIN.unit.isin(RESID.unit.unique())]
for T, tag, fname in ((same, ' · main', 'mouse_gain_bars_main_subset'), (RESID, ' · residual', 'mouse_gain_bars_residual_sources'), (NULL, ' · shuffled', 'mouse_gain_bars_label_shuffle')):
    fig = gain_bars(T, ['TI', 'TD'], title=tag)
    plt.savefig(fig_dir + fname + '.svg', facecolor='white', edgecolor='none'); plt.show()   # fixed canvas (no bbox_inches='tight'): same size in both species
mouse_report(same, 'main, same sessions'); mouse_report(RESID, 'residual sources'); mouse_report(NULL, 'label shuffle')
a, b = mouse_sessions(MAIN[MAIN.unit.isin(NULL.unit.unique())], 'TI'), mouse_sessions(NULL, 'TI')
print(f'\nsame-side TI − same-side TD on TI targets: real labels {np.mean(a.g_sTI - a.g_sTD):+.4f} vs shuffled labels {np.mean(b.g_sTI - b.g_sTD):+.4f}  ({len(b)} sessions)')
""")

md(r"""
## FigS5f · Monkey — every unit: coupling from same-side TI units vs from same-side TD units

`fef_weight_sameTI_vs_sameTD.svg` — the monkey counterpart of panel a, on **coupling weights** (not FDE). One dot = one unit;
x = its mean signed weight from same-side TI units, y = from same-side TD units (side judged inside each task). Below the
diagonal = coupled more strongly to same-side TI units.
""")

code(r"""
fig, axes = scatter_axes()
both = FW[['TI same', 'TD same']].dropna(); lo, hi = np.percentile(both.values, 1), np.percentile(both.values, 99)
for ax, cls, color in ((axes[0], 'TI', TI_COLOR), (axes[1], 'TD', TD_COLOR)):
    d = FW.loc[FW.target_cls == cls, ['TI same', 'TD same']].dropna()
    ax.scatter(d['TI same'], d['TD same'], color=color, s=2.5, alpha=0.45, rasterized=True)
    ax.plot([lo, hi], [lo, hi], 'k--', lw=0.8); ax.axhline(0, color='#999999', lw=.5); ax.axvline(0, color='#999999', lw=.5)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
    ax.set_xlabel('Coupling weight from same-side TI units', fontsize=6.5); ax.set_ylabel('Coupling weight from same-side TD units', fontsize=6.5)
    ax.set_title(f'{cls} units  (n={len(d):,})', fontsize=7)
    frac, p = (d['TI same'] > d['TD same']).mean(), wilcoxon(d['TI same'], d['TD same'])[1]
    ax.text(0.97, 0.03, f'{frac*100:.0f}% below diag' + ('' if p < 0.001 else f'\np={p:.2e}'), ha='right', va='bottom', transform=ax.transAxes, fontsize=6)
    print(f'{cls} units: same-side TI {d["TI same"].mean():+.4f} vs same-side TD {d["TD same"].mean():+.4f} | TI larger in {frac*100:.0f}% of {len(d)} units | p={p:.1e}')
plt.savefig(fig_dir + 'fef_weight_sameTI_vs_sameTD.svg', facecolor='white', edgecolor='none')   # fixed canvas (no bbox_inches='tight'): same size in both species
plt.show()
""")

md(r"""
## FigS5g · Monkey — how much coupling adds overall

`fef_total_coupling_gain.svg` — FDE(task + all other units) − FDE(task), both fitted for that unit alone on the same
held-out trials; one dot = one session.
""")

code(r"""
fig, ax = plt.subplots(figsize=(1.9, 1.7)); rng = np.random.default_rng(0)
for xi, (c, color) in enumerate((('TI', TI_COLOR), ('Int', '#BBBBBB'), ('TD', TD_COLOR))):
    v = FT[FT.cls == c].groupby('session').gain.mean().values
    ax.bar(xi, v.mean(), yerr=v.std() / np.sqrt(len(v)), width=.6, color=color, alpha=.85, error_kw=dict(elinewidth=1, capsize=3, ecolor='#333333'), zorder=2)
    ax.scatter(xi + rng.uniform(-.15, .15, len(v)), v, color='#222222', s=5, alpha=.4, zorder=3, linewidths=0)
    g = FT[FT.cls == c]; print(f'{c}: n={len(g)} units | base FDE {g.fde_base.mean():.3f} | coupling gain {g.gain.mean():+.4f} (median {g.gain.median():+.4f}, > 0 in {np.mean(g.gain > 0)*100:.0f}% of units)')
ax.set_xticks(range(3)); ax.set_xticklabels(['TI', 'Int', 'TD']); ax.set_ylabel('Coupling gain (ΔFDE)', fontsize=7); ax.set_ylim(0, np.percentile(FT.groupby('session').gain.mean(), 97) * 1.2)
fig.tight_layout()
plt.savefig(fig_dir + 'fef_total_coupling_gain.svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.show()
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
nbf.write(nb, OUT)
print('wrote', OUT)
