"""Figure style of the adapted-methods analyses: Arial 6-7 pt, panels <= 2.5 in wide, PDF and PNG.

Colours: TI #3E8EC4, TD #1E1E1E, random #D9B44A, intermediate #BBBBBB; tuning-matched sets are a lighter tint of the
group they match; task 1 (visual, saccade) #E270AC, task 2 (auditory, pursuit) #649276. Matrices use a diverging map
centred on chance (accuracy) or 0 (correlation), with the same limits in both species (ACC_LIM, CORR_LIM).
"""
from __future__ import annotations

import os
import sys

import matplotlib
IN_NOTEBOOK = 'ipykernel' in sys.modules                                    # notebooks keep their inline backend
if not IN_NOTEBOOK:
    matplotlib.use('Agg', force=False)
import matplotlib.pyplot as plt                                             # noqa: E402
from matplotlib.colors import TwoSlopeNorm                                  # noqa: E402

from analysis.adapted_methods.lib import paths as P                         # noqa: E402

COL = P.COL
PANEL_W, PANEL_H = 2.2, 1.8
ACC_LIM = (0.2, 0.8)            # accuracy maps: diverging, centred on 0.5, same limits in both species
CORR_LIM = (-0.3, 0.3)          # correlation maps
CMAP = 'RdBu_r'
SET_LABEL = {'full': 'all choice neurons', 'TI': 'TI', 'TD': 'TD', 'random': 'random', 'matchTD': 'tuning-matched to TD',
             'matchTI': 'tuning-matched to TI', 'Int': 'intermediate'}


def apply():
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 6.5, 'axes.labelsize': 7, 'axes.titlesize': 7, 'xtick.labelsize': 6,
                         'ytick.labelsize': 6, 'legend.fontsize': 6, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                         'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'lines.linewidth': 1.0,
                         'axes.spines.right': False, 'axes.spines.top': False, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'figure.dpi': 150, 'savefig.dpi': 300, 'legend.frameon': False})


def acc_norm(lim=ACC_LIM, centre=0.5):
    return TwoSlopeNorm(vmin=lim[0], vcenter=centre, vmax=lim[1])


def corr_norm(lim=CORR_LIM):
    return TwoSlopeNorm(vmin=lim[0], vcenter=0.0, vmax=lim[1])


def save(fig, am, name):
    """Write figures/<am>/<name>.pdf and .png; returns the PNG path. The figure is closed afterwards, except inside a
    notebook, where it is left open so that the cell displays it."""
    d = P.figures(am)
    os.makedirs(d, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(d, f'{name}.{ext}'), bbox_inches='tight', facecolor='white')
    if not IN_NOTEBOOK:
        plt.close(fig)
    return os.path.join(d, f'{name}.png')


def stars(p):
    """'' for an undefined test (NaN), else n.s. / * / ** / ***."""
    if not (p == p):
        return ''
    return 'n.s.' if p >= .05 else ('***' if p < .001 else ('**' if p < .01 else '*'))
