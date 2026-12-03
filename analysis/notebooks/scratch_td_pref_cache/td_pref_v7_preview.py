"""Scratch preview of the reorganised Figure S4 with ONE session set in every panel (the three-point sessions: >= 6 TI and >= 6 TD neurons
on a trial half; 35 mouse, 15 monkey). Runs the notebook's own cell code (read from figure_s4.ipynb, not modified) with three changes made
in memory only: output folder -> scratch, tables restricted to the common sessions, three-point letters d / j -> c / i. Adds the new d / j
panel (TD-only decoder, preferred vs non-preferred task). Nothing is written to paper_figures/."""
import json, os, sys, glob
import matplotlib; matplotlib.use('Agg')
ROOT = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
PREF_DEF = sys.argv[1] if len(sys.argv) > 1 else 'acc'; FLOOR = int(sys.argv[2]) if len(sys.argv) > 2 else 6      # smallest TI / TD population allowed (sandbox min_units)
OUTDIR = ROOT + f'/figures/scratch/Fig4_td_preferred_task/v7_preview_{PREF_DEF}_floor{FLOOR}/'; os.makedirs(OUTDIR, exist_ok=True)
for f in glob.glob(OUTDIR + '*.svg'): os.remove(f)
HERE = os.path.dirname(os.path.abspath(__file__))
cells = [''.join(c['source']) for c in json.load(open(ROOT + '/paper_figures/figure_s4.ipynb'))['cells']]
display = print
def swap(src, old, new):
    assert old in src, old; return src.replace(old, new)
exec(swap(swap(cells[1], "fig_dir = figure_dir('figure_s4')", "fig_dir = OUTDIR"), "min_units=6,", "min_units=FLOOR,"))
C5 = sb.three_point(L, S)
COMMON = {name: set(C5[C5.dataset == name].pivot(index='sid', columns='pop', values='within_cd').dropna().index) for name in SESS_OF}
keep = lambda D: D[[s in COMMON[n] for n, s in zip(D.dataset, D.sid)]]
print({n: len(v) for n, v in COMMON.items()})
exec(swap(cells[3], "H = sb.heterogeneity(L, S)", "H = keep(sb.heterogeneity(L, S))"))
exec(swap(swap(cells[7], "LETTERS3 = {'mouse': 'd', 'fef': 'j'}", "LETTERS3 = {'mouse': 'c', 'fef': 'i'}"), "ax.set_ylim(.2, 1.02)", "ax.set_ylim(.2, 1.02); ax.set_yticks([.2, .4, .6, .8, 1.0])"))
exec(swap(cells[9], "W6 = sb.sweep(L, S); SL6 = sb.sweep_slopes(W6)", "W6 = keep(sb.sweep(L, S)); SL6 = sb.sweep_slopes(W6)"))

# ── new d, j ──
T = pd.read_csv(HERE + '/td_pref_v6.csv'); T = keep(T[(T.pref_def == PREF_DEF) & (T[['n_ti', 'n_td']].min(1) >= FLOOR)])
def plot_pref_task(T, name, alpha=.5, fname=None):
    """TD-only populations: all TD neurons that share a preferred task (set on the label half of the trials), decoded on the other half
    within that task (preferred) and within the other task (non-preferred). Thin lines = sessions, dots = mean ± SEM."""
    W = T[T.dataset == name].groupby('sid')[['w_pref', 'w_non']].mean(); assert set(W.index) == COMMON[name]
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    for _, r in W.iterrows(): ax.plot([0, 1], r.values, color='#BBBBBB', lw=.5, alpha=alpha, zorder=1)
    for i, k in enumerate(('w_pref', 'w_non')): ax.errorbar(i, W[k].mean(), yerr=W[k].sem(), fmt='o', ms=4.5, color=POP_C['TD'], capsize=2, lw=1.2, zorder=3)
    ax.axhline(.5, color='k', ls='--', lw=.6)
    ax.text(.03, .97, f'pref. vs non-pref. {pstr(wsr(W.w_pref, W.w_non))}', transform=ax.transAxes, fontsize=FS_ANNOT, va='top')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['preferred', 'non-preferred'], fontsize=FS_TICK); ax.set_xlim(-.5, 1.5); ax.set_ylim(.2, 1.02); ax.set_yticks([.2, .4, .6, .8, 1.0])
    ax.set_ylabel('Within-task decoding acc.', fontsize=FS_LABEL); ax.set_xlabel('task (TD-only decoder)', fontsize=FS_LABEL)
    fit_panel(plt.gcf(), 'figure_s4', LETTERSP[tag_of(name)])
    plt.savefig(fig_dir + (fname or f'figs4_{LETTERSP[tag_of(name)]}_td_pref_task_within_cd_{tag_of(name)}') + '.svg', dpi=800, facecolor='white', edgecolor='none'); plt.close()
    print(f'  {SHORT[name]} [{PREF_DEF}]: n = {len(W)} sessions; preferred {W.w_pref.mean():.3f} ± {W.w_pref.sem():.3f}, non-preferred {W.w_non.mean():.3f} ± {W.w_non.sem():.3f}, p = {wsr(W.w_pref, W.w_non):.2g}')
LETTERSP = {'mouse': 'd', 'fef': 'j'}
for name in SESS_OF: plot_pref_task(T, name)
from figure_layout import assemble
assemble('figure_s4', panel_dir=OUTDIR, out=OUTDIR + 'figure_s4_PREVIEW_full.svg')
