"""TI / TD labels per trial split, from the paper's own code.

`comp_labels` (Fig4_composition.ipynb, extracted by AST through analysis/nulls_labelfree/reuse.py) computes snCCGP of
every group neuron on each half of a split and applies the pooled quartile rule per species, split and half. The table
is cached in scratch together with the label-half tuning strength used for the tuning-matched controls
(mean over the two tasks of |d'|, d' = (mean_R - mean_L) / pooled within-condition SD; nulls_labelfree.surrogate.task_stats).

Columns: sid, col (position in the GROUP, 0..n-1), half ('A' / 'B'), snCCGP, sn_within, cls ('TI' / 'Int' / 'TD'),
d1, d2 (signed d' in task 1 / 2 on that half), strength.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from analysis.nulls_labelfree import reuse
from analysis.nulls_labelfree.surrogate import task_stats
from analysis.reuse_separation.lib import data, paths as P

LAB_DIR = os.path.join(P.SCRATCH, 'labels')


def paper_ns(tag, sessions=None):
    """Namespace with the paper's helpers (make_halves, zctx, snccgp, cd_decode, comp_labels, comp_setup, three_point_job, ...)
    pointed at the sessions of one species."""
    ns = reuse.function_namespace()
    reuse.set_sessions(ns, {P.SPECIES[tag]: data.paper_sessions(tag) if sessions is None else sessions})
    return ns


def label_table(tag, mode, seed, ns=None):
    f = os.path.join(LAB_DIR, f'{tag}_{mode}_s{seed}.parquet')
    if os.path.exists(f):
        return pd.read_parquet(f)
    os.makedirs(os.path.join(LAB_DIR, 'raw'), exist_ok=True)
    ns = paper_ns(tag) if ns is None else ns
    name = P.SPECIES[tag]
    ns['CACHE'] = os.path.join(LAB_DIR, 'raw')            # comp_labels caches its csv here (never in the paper's cache)
    L = ns['comp_labels'](name, mode, seed).copy()
    L['sid'] = L.sid.astype(str)
    parts = []
    for sid, e in ns['SESS_OF'][name].items():
        A, B = ns['make_halves'](e['y'], e['ctx'], seed=seed, mode=mode)
        for h, m in (('A', A), ('B', B)):
            d1 = task_stats(e['X'], e['y'], m & (e['ctx'] == 1))['d']; d2 = task_stats(e['X'], e['y'], m & (e['ctx'] == 2))['d']
            parts.append(pd.DataFrame(dict(sid=sid, col=e['group'], half=h, d1=d1, d2=d2, strength=.5 * (np.abs(d1) + np.abs(d2)))))
    L = L.merge(pd.concat(parts, ignore_index=True), on=['sid', 'col', 'half'], how='left')
    L.to_parquet(f)
    return L


def build_all(tags=('mouse', 'fef'), splits=None):
    out = {}
    for tag in tags:
        ns = paper_ns(tag)
        for mode, seed in (P.SPLITS if splits is None else splits):
            out[(tag, mode, seed)] = label_table(tag, mode, seed, ns)
    return out


def session_labels(tag, sid, mode, seed, n_group):
    """{half: dict(ti, td, cls, snCCGP, sn_within, strength, d1, d2)} for one session. ti / td are positions in the group,
    ascending (the order the paper's comp_setup produces); the per-neuron arrays have length n_group, indexed by group
    position (NaN / 'none' for a neuron without a finite snCCGP on that half)."""
    L = label_table(tag, mode, seed)
    L = L[L.sid == sid]
    out = {}
    for h, g in L.groupby('half'):
        col = g.col.to_numpy().astype(int)
        d = dict(cls=np.full(n_group, 'none', dtype='<U4'))
        d['cls'][col] = g.cls.to_numpy()
        for k in ('snCCGP', 'sn_within', 'strength', 'd1', 'd2'):
            d[k] = np.full(n_group, np.nan); d[k][col] = g[k].to_numpy()
        d['ti'], d['td'] = np.flatnonzero(d['cls'] == 'TI'), np.flatnonzero(d['cls'] == 'TD')
        out[h] = d
    return out
