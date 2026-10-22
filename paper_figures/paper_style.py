"""Colours and plot style shared by every paper_figures notebook.

Values are the RGB colours the figure code has always used. The Illustrator files are CMYK documents, so the same
colours read back slightly differently there (task-1 pink #EC008C -> #EB098D, task-2 green #006838 -> #0E6938,
'red' -> #ED1C24, 'blue' -> #2E3192): those are the CMYK round trips of the values below, not different colours.

Usage in a notebook (after the setup script, so these win over anything the setup defined):
    from paper_style import *
"""
import os, sys
import matplotlib.pyplot as plt
from matplotlib import rcParams

# ── tasks: task 1 (mouse visual / macaque saccade) pink, task 2 (mouse audio / macaque pursuit) green ───────────
TASK1, TASK2 = '#EC008C', '#006838'
TASK1_LIGHT, TASK2_LIGHT = '#F27DBF', '#8FCFAF'
TASK_COLORS = {'Visual': TASK1, 'Audio': TASK2, 'Saccade': TASK1, 'Pursuit': TASK2,
               'V': TASK1, 'A': TASK2, 'S': TASK1, 'P': TASK2, 'task1': TASK1, 'task2': TASK2}
CONFLICT = '#F26522'                         # audio-visual conflict task (Figure S5)

# ── choices ───────────────────────────────────────────────────────────────────────────────────────────────────────
C_LEFT, C_RIGHT = 'blue', 'red'              # matplotlib named colours, as in Figures 2 and 3
C_LEFT_LIGHT, C_RIGHT_LIGHT = '#9FA4D2', '#F1A485'
SIDE_COLS, SIDE_NAMES = (C_LEFT, C_RIGHT), ('Left', 'Right')

# ── neuron classes (Figures 4-6, S4, S5) ─────────────────────────────────────────────────────────────────────────
C_TI, C_TD, C_INT = '#1E86B5', '#111111', '#BBBBBB'
C_RANDOM = '#D9B449'
CLS_COL = {'TI': C_TI, 'TD': C_TD, 'Int': C_INT}
POP_C = {'TI': C_TI, 'TD': C_TD, 'random': C_RANDOM}
LES_C = {'all': '#777777', 'random': C_RANDOM, 'TI': '#2186B5', 'Int': '#8C8C8C', 'TD': '#121313'}

# ── coupling bars (Figure 6): same-side dark, opposite-side light, control yellow ────────────────────────────────
COUP_DARK, COUP_LIGHT, COUP_CTL = '#333333', '#A0A0A0', C_RANDOM

# ── GLM lesion classes (Figure S3 g heat maps and class decoding) ─────────────────────────────────────────────────
GLM_CLASS_COL = {'Choice': '#E8412C', 'Direction': '#E8412C', 'Kinematics': '#7F7F7F', 'Visual': TASK1,
                 'Audio': TASK2, 'Outcome': '#2CA02C', 'Movement': '#BCBE32', 'Target': '#27AAE1',
                 'Context': '#9268AD', 'Reward': '#2CA02C', 'Mixed': '#C8C7C7'}

MK_MARK = {'S': 'o', 'Y': 's'}               # monkey S circles, monkey Y squares
MOUSE_MARK = {'IS-2-1L': 'o', 'KO-5-1L': 's', 'KO-6-00': '^'}

# ── rcParams (Arial 7 pt, open spines, text kept as text in the SVG) ─────────────────────────────────────────────
STYLE = {'font.family': 'Arial', 'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
         'axes.spines.right': False, 'axes.spines.top': False, 'figure.dpi': 150, 'savefig.dpi': 800,
         'svg.fonttype': 'none', 'legend.frameon': False}
rcParams.update(STYLE)

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # repo root
for p in (ROOT, os.path.join(ROOT, 'analysis', 'notebooks'), os.path.join(ROOT, 'NHP_FEF', 'FEF_v2')):
    if p not in sys.path: sys.path.insert(0, p)


def figure_dir(name):
    """paper_figures/figures/<name>/ as an absolute string ending in '/', created if missing."""
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures', name, '')
    os.makedirs(d, exist_ok=True)
    return d


def save(fig, fig_dir, name, tight=True):
    """SVG only, white background; tight=False keeps a fixed canvas (matched mouse / macaque panels)."""
    kw = dict(dpi=800, facecolor='white', edgecolor='none')
    if tight: kw['bbox_inches'] = 'tight'
    fig.savefig(fig_dir + name + '.svg', **kw)
    print('saved', fig_dir + name + '.svg')
