"""Reuse the paper's own code without copying it.

Three sources, all read-only:
  * analysis/paper/setup_population.py — THE definition of the choice / direction group and the TI / TD labels. Exec'd
    whole (as cross_species_titration.py does) when the data are needed; its helper functions are also extracted by AST
    so that worker processes can build them without loading any data.
  * analysis/notebooks/Fig4_composition.ipynb — comp_labels / comp_setup / three_point_job / ablation_job and the
    aggregation statements live only in the notebook. They are extracted by AST (functions + the named assignments,
    never the top-level runs or plots) and exec'd into a namespace. Nothing is copied by hand, the notebook is never
    written, and the extracted source is hashed so every later run can prove it used the same code.
  * analysis/paper/setup_fig2.py + Fig2_population_generalization.ipynb (pg_alignment) — the Figure 2 population numbers.

Exec'ing the setup scripts has side effects (setup_population rewrites figures/supplement/neuron_accounting_...csv).
`write_guard` redirects every write that would land outside analysis/nulls_labelfree/ or ~/scratch/ti_nulls/ into
~/scratch/ti_nulls/redirected/ and records it, so no existing file is modified.
"""
from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
FEF_V2 = os.path.join(ROOT, 'NHP_FEF', 'FEF_v2')
for p in (ROOT, FEF_V2):
    if p not in sys.path:
        sys.path.insert(0, p)
SCRATCH = os.path.expanduser('~/scratch/ti_nulls')
REDIRECT_DIR = os.path.join(SCRATCH, 'redirected')
SETUP_POP = os.path.join(ROOT, 'analysis', 'paper', 'setup_population.py')
SETUP_FIG2 = os.path.join(ROOT, 'analysis', 'paper', 'setup_fig2.py')
NB_FIG4 = os.path.join(ROOT, 'analysis', 'notebooks', 'Fig4_composition.ipynb')
NB_FIG2 = os.path.join(ROOT, 'analysis', 'notebooks', 'Fig2_population_generalization.ipynb')
ALLOWED_ROOTS = (HERE, SCRATCH)
PROTECTED_ROOTS = (ROOT, '/Volumes/Akhil Data', os.path.expanduser('~/Library/Mobile Documents'))   # writes here are redirected
SPECIES = {'mouse': 'Mouse PPC — choice', 'fef': 'Macaque FEF — hemifield'}   # tag -> the dataset name the paper code uses
REDIRECTED: list[tuple[str, str]] = []

# ── names taken from each source ────────────────────────────────────────────────────────────────────────────────────
POP_NAMES = ['POP_COL', 'MK_MARK', 'MIN_UNITS', 'N_DRAWS_CLS', 'PROP_TI', 'N_FIXED', 'pstr',
             'make_halves', 'zctx', 'prep', 'snccgp', 'cd_decode', '_mean_res', 'wsr', 'classify']
FIG4_NAMES = ['CLS_COL', '_mean_res', 'COMP_NORM', 'SPLITS', 'COMP_DIRS', 'comp_labels', 'comp_setup', 'comp_rng',
              'three_point_job', 'POP_ORDER', 'POP_C', 'three_point_stats', 'ablation_job', 'ablation_deltas', 'ablation_stats']
FIG4_SID_IX = ['SID_IX']                   # re-executed whenever SESS_OF changes
FIG4_AGG = ['COMP3', 'ABL']                # the aggregation statements (groupby + animal column) of cells 6 and 10
FIG2_NAMES = ['pg_alignment']


# ═══ write guard ═════════════════════════════════════════════════════════════════════════════════════════════════════
def _under(p, roots):
    return any(p == r or p.startswith(r + os.sep) for r in roots)


def _allowed(path) -> bool:
    """A write is redirected only if it would land in the repo / data drive / iCloud and outside the two new roots."""
    try:
        p = os.path.abspath(os.fspath(path))
    except TypeError:
        return True                      # buffers / file handles: not a path on disk
    return _under(p, ALLOWED_ROOTS) or not _under(p, PROTECTED_ROOTS)


def _redirect(path):
    os.makedirs(REDIRECT_DIR, exist_ok=True)
    new = os.path.join(REDIRECT_DIR, os.path.basename(os.fspath(path)))
    REDIRECTED.append((os.path.abspath(os.fspath(path)), new))
    return new


@contextlib.contextmanager
def write_guard():
    """Patch the write paths the setup scripts use (DataFrame.to_csv, Figure.savefig, pyplot.savefig, os.makedirs,
    numpy.save/savez, open(..., 'w'))."""
    import builtins
    import numpy as np
    import pandas as pd
    import matplotlib.figure as mfig
    import matplotlib.pyplot as plt
    orig = dict(to_csv=pd.DataFrame.to_csv, savefig=mfig.Figure.savefig, plt_savefig=plt.savefig,
                makedirs=os.makedirs, np_save=np.save, np_savez=np.savez, open=builtins.open)

    def to_csv(self, path_or_buf=None, *a, **k):
        if path_or_buf is not None and isinstance(path_or_buf, (str, os.PathLike)) and not _allowed(path_or_buf):
            path_or_buf = _redirect(path_or_buf)
        return orig['to_csv'](self, path_or_buf, *a, **k)

    def savefig(self, fname, *a, **k):
        if isinstance(fname, (str, os.PathLike)) and not _allowed(fname):
            fname = _redirect(fname)
        return orig['savefig'](self, fname, *a, **k)

    def plt_savefig(fname, *a, **k):
        return savefig(plt.gcf(), fname, *a, **k)

    def makedirs(name, mode=0o777, exist_ok=False):
        if os.path.isdir(name) or _allowed(name):
            return orig['makedirs'](name, mode, exist_ok)
        REDIRECTED.append((os.path.abspath(os.fspath(name)), '(makedirs skipped)'))

    def np_save(file, *a, **k):
        if isinstance(file, (str, os.PathLike)) and not _allowed(file):
            file = _redirect(file)
        return orig['np_save'](file, *a, **k)

    def np_savez(file, *a, **k):
        if isinstance(file, (str, os.PathLike)) and not _allowed(file):
            file = _redirect(file)
        return orig['np_savez'](file, *a, **k)

    def guarded_open(file, mode='r', *a, **k):
        if isinstance(file, (str, os.PathLike)) and any(c in mode for c in 'wax+') and not _allowed(file):
            file = _redirect(file)
        return orig['open'](file, mode, *a, **k)

    pd.DataFrame.to_csv, mfig.Figure.savefig, plt.savefig = to_csv, savefig, plt_savefig
    os.makedirs, np.save, np.savez, builtins.open = makedirs, np_save, np_savez, guarded_open
    try:
        yield REDIRECTED
    finally:
        pd.DataFrame.to_csv, mfig.Figure.savefig, plt.savefig = orig['to_csv'], orig['savefig'], orig['plt_savefig']
        os.makedirs, np.save, np.savez, builtins.open = orig['makedirs'], orig['np_save'], orig['np_savez'], orig['open']


# ═══ AST extraction ══════════════════════════════════════════════════════════════════════════════════════════════════
def _sources(path):
    """Code-cell sources of a notebook (IPython magics commented out), or the text of a .py file, as a list."""
    if path.endswith('.ipynb'):
        with open(path) as f:
            nb = json.load(f)
        out = []
        for c in nb['cells']:
            if c['cell_type'] != 'code':
                continue
            s = ''.join(c['source'])
            out.append('\n'.join(('# ' + l) if l.lstrip().startswith(('%', '!')) else l for l in s.splitlines()))
        return out
    with open(path) as f:
        return [f.read()]


def _target_names(node):
    names = set()
    for t in node.targets:
        base = t
        while isinstance(base, (ast.Subscript, ast.Attribute)):
            base = base.value
        if isinstance(base, ast.Name):
            names.add(base.id)
        elif isinstance(base, (ast.Tuple, ast.List)):
            names |= {e.id for e in base.elts if isinstance(e, ast.Name)}
    return names


def extract(path, names, imports=False):
    """Source of the top-level defs / assignments named in `names`, in source order. Each def must occur exactly once;
    an assignment name may own several statements (e.g. `COMP3 = ...` then `COMP3['animal'] = ...`)."""
    want, found, chunks, imps = set(names), {}, [], []
    for src in _sources(path):
        for node in ast.parse(src).body:
            seg = ast.get_source_segment(src, node)
            if imports and isinstance(node, (ast.Import, ast.ImportFrom)):
                imps.append(seg)
            elif isinstance(node, ast.FunctionDef) and node.name in want:
                assert node.name not in found, f'{node.name} defined twice in {path}'
                found[node.name] = 1; chunks.append(seg)
            elif isinstance(node, ast.Assign) and (_target_names(node) & want):
                for n in _target_names(node) & want:
                    found[n] = found.get(n, 0) + 1
                chunks.append(seg)
    missing = want - set(found)
    assert not missing, f'not found in {os.path.basename(path)}: {sorted(missing)}'
    return '\n'.join(imps), '\n\n'.join(chunks)


def source_hash(*chunks):
    return hashlib.sha256('\n'.join(chunks).encode()).hexdigest()[:16]


_FUNC_NS_CACHE = {}


def function_namespace():
    """A data-free namespace with the setup_population helpers and the Fig4 composition functions (for worker processes).
    Import lines of setup_population are run first (so np / pd / sn / StratifiedKFold / wilcoxon exist)."""
    if 'ns' in _FUNC_NS_CACHE:
        return _FUNC_NS_CACHE['ns']
    imps, pop_src = extract(SETUP_POP, POP_NAMES, imports=True)
    imps = '\n'.join(l for l in imps.splitlines() if 'matplotlib' not in l)   # workers never plot
    _, fig4_src = extract(NB_FIG4, FIG4_NAMES)
    ns = {'__name__': 'nulls_labelfree_functions', 'POP_COL': None}
    exec(compile(imps, SETUP_POP, 'exec'), ns)
    exec(compile(pop_src, SETUP_POP, 'exec'), ns)
    exec(compile(fig4_src, NB_FIG4, 'exec'), ns)
    ns['_SOURCE_HASH'] = dict(setup_population=source_hash(pop_src), fig4=source_hash(fig4_src))
    _FUNC_NS_CACHE['ns'] = ns
    return ns


def set_sessions(ns, sess_of):
    """Point the extracted Fig4 functions at a SESS_OF dict {dataset name: {sid: session}} and rebuild SID_IX with the
    notebook's own statement (so per-session RNG offsets equal the notebook's when the session order is the same)."""
    ns['SESS_OF'] = sess_of
    _, sid_src = extract(NB_FIG4, FIG4_SID_IX)
    exec(compile(sid_src, NB_FIG4, 'exec'), ns)


def aggregate(ns, T3, TA):
    """The notebook's own aggregation (cells 6 and 10): COMP3 / ABL tables with the animal column."""
    _, agg_src = extract(NB_FIG4, FIG4_AGG)
    ns['T3'], ns['TA'] = T3, TA
    exec(compile(agg_src, NB_FIG4, 'exec'), ns)
    return ns['COMP3'], ns['ABL']


# ═══ loaders that need the data ═════════════════════════════════════════════════════════════════════════════════════
def load_population(verbose=False):
    """Exec setup_population.py exactly as the figure notebooks %run it (reads the existing snCCGP index cache; every
    write is redirected). Returns its namespace with the Fig4 functions added."""
    fig_dir = os.path.join(SCRATCH, 'setup_fig_dir') + '/'
    ns = {'fig_dir': fig_dir, '__file__': SETUP_POP, '__name__': 'setup_population'}
    buf = io.StringIO()
    with write_guard(), contextlib.redirect_stdout(buf if not verbose else sys.stdout):
        exec(compile(open(SETUP_POP).read(), SETUP_POP, 'exec'), ns)
    ns['_SETUP_STDOUT'] = buf.getvalue()
    _, fig4_src = extract(NB_FIG4, FIG4_NAMES)
    exec(compile(fig4_src, NB_FIG4, 'exec'), ns)
    _, pop_src = extract(SETUP_POP, POP_NAMES)
    ns['_SOURCE_HASH'] = dict(setup_population=source_hash(pop_src), fig4=source_hash(fig4_src),
                              setup_population_file=source_hash(open(SETUP_POP).read()))
    return ns


def load_fig2(verbose=False):
    """Exec setup_fig2.py (loads the 26 GB mouse pickle and the FEF binned epochs, builds PG) and add pg_alignment."""
    fig_dir = os.path.join(SCRATCH, 'setup_fig_dir') + '/'
    ns = {'fig_dir': fig_dir, '__file__': SETUP_FIG2, '__name__': 'setup_fig2'}
    buf = io.StringIO()
    with write_guard(), contextlib.redirect_stdout(buf if not verbose else sys.stdout):
        exec(compile(open(SETUP_FIG2).read(), SETUP_FIG2, 'exec'), ns)
    ns['_SETUP_STDOUT'] = buf.getvalue()
    _, al_src = extract(NB_FIG2, FIG2_NAMES)
    exec(compile(al_src, NB_FIG2, 'exec'), ns)
    ns['_SOURCE_HASH'] = dict(setup_fig2=source_hash(open(SETUP_FIG2).read()), fig2_alignment=source_hash(al_src))
    return ns
