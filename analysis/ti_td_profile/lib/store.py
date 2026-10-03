"""Local session store and per-neuron lesion table, built from the paper's own setup.

The paper's setup script (analysis/paper/setup_population.py) is exec'd once, read-only, through
analysis/nulls_labelfree/reuse.load_population (every write it attempts is redirected to local scratch). From its
namespace:

  * neurons_<tag>.parquet — one row per fitted neuron: the stored full-model FDE (test_frac_dev), the stored ΔFDE of
    every predictor group (delta_<group>, raw, not clipped), the GLM lesion class, group membership, and for the choice /
    direction group the all-trial snCCGP with its TI / Int / TD class (the paper's RES[...]['IDX'], half 'all').
  * sessions/<tag>/<sid>.npz — the decode-window and pre-stimulus trial matrices, written by the session builders of
    analysis/reuse_separation/lib/data.py (same layout, same checks against the paper's matrices).

One session is built at a time; the mouse pre-stimulus window needs the session's stim-locked array (trials x 61 frames
x neurons, the only trial x neuron x time array this analysis ever loads), which is freed before the next session.
"""
from __future__ import annotations

import gc
import json
import os
import time

import numpy as np
import pandas as pd

from analysis.ti_td_profile.lib import paths as P
from analysis.nulls_labelfree import reuse
from analysis.reuse_separation.lib import data as RSD


def neuron_table(ns, tag):
    """Per-neuron lesion table of one species in the session store's column convention (`col`)."""
    name = P.SPECIES[tag]
    if tag == 'mouse':
        T = ns['mdf'].rename(columns={'session_id': 'sid', 'mouse': 'animal', 'neuron_idx': 'col'}).copy()
        T['in_group'] = T['is_choice'].astype(bool)
        T['pass_qc'] = True
    else:
        T = ns['LES'].rename(columns={'session': 'sid'}).copy()
        T['col'] = [ns['COL'][(p, int(u))] for p, u in zip(T.unit_key, T.neuron_idx)]
        T['in_group'] = T['is_direction'].astype(bool)
    keep = ['sid', 'animal', 'col', 'test_frac_dev', 'is_responsive', 'pass_qc', 'neuron_class', 'in_group'] + \
           [c for c in T.columns if c.startswith('delta_')]
    T = T[keep].copy()
    IDX = ns['RES'][name]['IDX']
    A = IDX[IDX.half.astype(str) == 'all'][['sid', 'col', 'snCCGP', 'sn_within', 'cls']].rename(columns={'cls': 'ti_td'})
    T = T.merge(A, on=['sid', 'col'], how='left')
    T.insert(0, 'tag', tag)
    assert int(T.in_group.sum()) == sum(len(e['group']) for e in ns['SESS_OF'][name].values()), f'{tag}: group size mismatch'
    return T


def build(overwrite=False):
    os.makedirs(RSD.SESS_DIR, exist_ok=True)
    t0 = time.time()
    print(f'exec setup_population (read-only) ... RSS {P.rss_gb():.2f} GB', flush=True)
    ns = reuse.load_population()
    print(f'  done in {time.time() - t0:.0f} s; RSS {P.rss_gb():.2f} GB; redirected writes: {len(reuse.REDIRECTED)}', flush=True)
    order = {}
    for tag, name in P.SPECIES.items():
        T = neuron_table(ns, tag)
        T.to_parquet(os.path.join(P.STORE, f'neurons_{tag}.parquet'))
        g = T[T.in_group]
        print(f'  {tag}: {len(T):,} fitted neurons, {len(g):,} in the group, {int(g.snCCGP.notna().sum()):,} with a snCCGP; '
              f'delta columns: {[c[6:] for c in T.columns if c.startswith("delta_")]}', flush=True)
        order[tag] = list(ns['SESS_OF'][name])
    with open(os.path.join(RSD.SESS_DIR, 'order.json'), 'w') as fh:
        json.dump(order, fh)
    cuts = {tag: {h: list(map(float, c)) for h, c in ns['RES'][name]['cuts'].items()} for tag, name in P.SPECIES.items()}
    with open(os.path.join(RSD.SESS_DIR, 'meta.json'), 'w') as fh:
        json.dump(dict(source_hash=ns['_SOURCE_HASH'], cuts=cuts, redirected=reuse.REDIRECTED), fh, indent=1)
    print(f'  all-trial cuts (TI >=, TD <=): ' + ', '.join(f'{t} {c["all"][0]:.3f} / {c["all"][1]:.3f}' for t, c in cuts.items()), flush=True)

    for tag in ('fef', 'mouse'):                                  # FEF first: small epoch files; the mouse needs the stim-locked arrays
        name = P.SPECIES[tag]; SESS = ns['SESS_OF'][name]
        d = os.path.join(RSD.SESS_DIR, tag); os.makedirs(d, exist_ok=True)
        todo = [s for s in SESS if overwrite or not os.path.exists(os.path.join(d, f'{s}.npz'))]
        print(f'\n{tag}: {len(SESS)} sessions, {len(todo)} to build', flush=True)
        tt = time.time()
        for i, sid in enumerate(todo):
            t1 = time.time(); r0 = P.rss_gb()
            out = (RSD._build_mouse if tag == 'mouse' else RSD._build_fef)(ns, sid, SESS[sid])
            f = os.path.join(d, f'{sid}.npz')
            np.savez(f + '.tmp.npz', **out); os.replace(f + '.tmp.npz', f)
            msg = (f'  {tag} {sid}: {out["X"].shape[0]} trials, {len(out["cand"])} candidates, {len(out["group"])} group, '
                   f'pre-stim ok {int(out["pre_ok"].sum())}; {time.time() - t1:.0f} s; RSS {r0:.2f} -> {P.rss_gb():.2f} GB')
            del out; gc.collect()
            if i == 0:
                msg += f'   [projected {tag} total: {(time.time() - t1) * len(todo) / 60:.0f} min]'
            print(msg, flush=True)
        print(f'{tag} store: {time.time() - tt:.0f} s', flush=True)
    print(f'\nstore built in {(time.time() - t0) / 60:.1f} min; peak RSS so far {P.rss_gb():.2f} GB (current)', flush=True)


def neurons(tag, group_only=True):
    T = pd.read_parquet(os.path.join(P.STORE, f'neurons_{tag}.parquet'))
    return T[T.in_group].reset_index(drop=True) if group_only else T


def block_table(tag):
    """Task-block structure of every session: number of runs of each task in time and trials per run (pipeline trials)."""
    rows = []
    for sid in RSD.sessions(tag):
        e = RSD.load(tag, sid, cache=False)
        ctx, blk = e['ctx'], e['block']
        runs = [(int(ctx[blk == b][0]), int((blk == b).sum())) for b in np.unique(blk)]
        r = dict(tag=tag, sid=sid, animal=e['animal'], n_trials=len(ctx), n_pre_ok=int(e['pre_ok'].sum()))
        for c, nm in zip((1, 2), P.TASKS[tag]):
            n = [k for cc, k in runs if cc == c]
            r[f'n_blocks_{nm}'] = len(n); r[f'trials_per_block_{nm}'] = '/'.join(map(str, n))
        r['n_task_blocks'] = len(runs)
        r['repeated_blocks'] = bool(min(r[f'n_blocks_{nm}'] for nm in P.TASKS[tag]) >= 2)
        rows.append(r)
    return pd.DataFrame(rows)
