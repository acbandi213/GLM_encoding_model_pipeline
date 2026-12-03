"""Build (and optionally execute) the four thin notebooks from analysis/adapted_methods/nb_am{1..4}.py.

    python -m analysis.adapted_methods.build_notebooks [--am 1 2 3 4] [--execute] [--smoke]

Each nb_amK.py defines NAME and CELLS = [('md' | 'code', source), ...]. The notebooks only load results/ and redraw the
figures with lib/plots_amK.py, so executing one takes minutes. A setup cell is prepended (repository root on sys.path,
inline backend). Full-run notebooks are written to analysis/notebooks/<NAME>.ipynb; with --smoke they read
results/smoke/ and are written to ~/scratch/adapted_methods/smoke_notebooks/ (never into analysis/notebooks/).
"""
from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys

import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
NB_DIR = os.path.join(ROOT, 'analysis', 'notebooks')
SMOKE_DIR = os.path.expanduser('~/scratch/adapted_methods/smoke_notebooks')

SETUP = '''# setup: repository root on the path; the notebook only reads analysis/adapted_methods/results/ and redraws the figures
import os, sys
ROOT = {root!r}
if ROOT not in sys.path: sys.path.insert(0, ROOT)
{smoke}%matplotlib inline
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 40); pd.set_option('display.max_colwidth', 120)
from analysis.adapted_methods.lib import paths as P, style as ST
ST.apply()
'''


def build(k, smoke=False):
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    mod = importlib.import_module(f'analysis.adapted_methods.nb_am{k}')
    nb = nbformat.v4.new_notebook()
    nb.metadata['kernelspec'] = {'display_name': 'runyan_lab_alignment', 'language': 'python', 'name': 'python3'}
    cells = [nbformat.v4.new_code_cell(SETUP.format(root=ROOT, smoke="os.environ['AM_SMOKE'] = '1'\n" if smoke else ''))]
    for kind, src in mod.CELLS:
        cells.append(nbformat.v4.new_markdown_cell(src) if kind == 'md' else nbformat.v4.new_code_cell(src))
    nb.cells = cells
    out_dir = SMOKE_DIR if smoke else NB_DIR
    os.makedirs(out_dir, exist_ok=True)
    f = os.path.join(out_dir, f'{mod.NAME}.ipynb')
    with open(f, 'w') as fh:
        nbformat.write(nb, fh)
    return f


def execute(f):
    env = dict(os.environ); env['PATH'] = os.path.dirname(sys.executable) + os.pathsep + env['PATH']
    cmd = [os.path.join(os.path.dirname(sys.executable), 'jupyter'), 'nbconvert', '--to', 'notebook', '--execute', '--inplace',
           '--ExecutePreprocessor.timeout=1800', '--ExecutePreprocessor.kernel_name=python3', os.path.basename(f)]
    return subprocess.run(cmd, cwd=os.path.dirname(f), env=env, capture_output=True, text=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--am', nargs='*', type=int, default=[1, 2, 3, 4])
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    for k in a.am:
        f = build(k, a.smoke)
        print('built', f)
        if a.execute:
            r = execute(f)
            print('  executed' if r.returncode == 0 else f'  FAILED\n{r.stderr[-3000:]}')


if __name__ == '__main__':
    main()
