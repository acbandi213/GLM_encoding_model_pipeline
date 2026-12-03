"""Scratch preview of Figure 4 at a lower neuron floor with ONE session set in the decoding panels (the three-point sessions, as in the
Figure S4 preview). Runs figure_4.ipynb's own cell code (read, not modified) with in-memory swaps only: output folder -> scratch,
min_units -> FLOOR, tables restricted to the common sessions. Nothing is written to paper_figures/.
usage: python fig4_v9_preview.py <floor> <common 0|1>"""
import json, os, sys, glob
import matplotlib; matplotlib.use('Agg')
ROOT = '/Users/akhilbandi/Documents/Portfolio/code_projects/Context Paper Code/GLM_encoding_model'
FLOOR = int(sys.argv[1]) if len(sys.argv) > 1 else 4; COMMON_ON = (sys.argv[2] if len(sys.argv) > 2 else '1') == '1'
OUTDIR = ROOT + f'/figures/scratch/Fig4_td_preferred_task/fig4_preview_floor{FLOOR}' + ('' if COMMON_ON else '_asis') + '/'; os.makedirs(OUTDIR, exist_ok=True)
for f in glob.glob(OUTDIR + '*.svg'): os.remove(f)
cells = [''.join(c['source']) for c in json.load(open(ROOT + '/paper_figures/figure_4.ipynb'))['cells']]
display = print
def swap(src, old, new):
    assert old in src, old; return src.replace(old, new)
exec(swap(swap(cells[2], "fig_dir = figure_dir('figure_4')", "fig_dir = OUTDIR"), "min_units=6,", "min_units=FLOOR,"))
import matplotlib.pyplot as plt; plt.show = lambda *a, **k: plt.close('all')
C5 = sb.three_point(L, S)
COMMON = {name: set(C5[C5.dataset == name].pivot(index='sid', columns='pop', values='across_cd').dropna().index) for name in SESS_OF}
keep = (lambda D: D[[s in COMMON[n] for n, s in zip(D.dataset, D.sid)]]) if COMMON_ON else (lambda D: D)
print('COMMON', {n: len(v) for n, v in COMMON.items()}, {n: pd.Series([SESS_OF[n][s]['animal'] for s in v]).value_counts().to_dict() for n, v in COMMON.items()})
exec(cells[4])
exec(swap(cells[6], "H = sb.heterogeneity(L, S)", "H = keep(sb.heterogeneity(L, S))"))
exec(cells[8])
exec(swap(cells[10], "W6 = sb.sweep(L, S); SL6 = sb.sweep_slopes(W6)", "W6 = keep(sb.sweep(L, S)); SL6 = sb.sweep_slopes(W6)"))
for name in SESS_OF:
    for cls in ('TD', 'TI'):
        n_sw = SL6[(SL6.dataset == name) & (SL6.cls == cls)].sid.nunique(); print('  sweep sessions', SHORT[name], cls, n_sw)
from figure_layout import assemble
assemble('figure_4', panel_dir=OUTDIR, out=OUTDIR + 'figure_4_PREVIEW_full.svg')
