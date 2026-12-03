"""Part B data: every candidate neuron of every session (not just the choice / direction class), cached in scratch.

mouse — all ROIs (fig3f window, the pipeline's trials), outcome per trial (for error-trial features), the class
        membership (robustness check only) and the 10-bin time course from timecache.py.
FEF   — all spike-sorting-QC units (task-independent QC), the pipeline's hemifield trials, plus for the same units the
        full valid-trial table incl. 90° / 270° (8-direction tuning), the saccade-task visual epoch and the 25-ms binned
        counts −400…+400 ms around movement onset (epochs_binned; same trial order as the epoch files).
The pipeline matrix is re-derived and checked against setup_population's session matrix column by column.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from analysis.nulls_labelfree import reuse

OUT = os.path.join(reuse.SCRATCH, 'partb_sessions')
RIGHT, LEFT = {7, 0, 1}, {3, 4, 5}


def build(ns_pop):
    os.makedirs(os.path.join(OUT, 'mouse'), exist_ok=True); os.makedirs(os.path.join(OUT, 'fef'), exist_ok=True)
    # ── mouse ──
    for sid, e in ns_pop['MOUSE'].items():
        f = os.path.join(OUT, 'mouse', f'{sid}.npz')
        if os.path.exists(f):
            continue
        t = ns_pop['G0'][sid.replace('_', '/', 1)]['trials']
        assert len(t) == len(e['y']) and np.array_equal((t.ch.to_numpy() > 0).astype(int), e['y'])
        np.savez(f, X=np.asarray(e['X'], np.float32), y=e['y'], ctx=e['ctx'], oc=t.oc.to_numpy().astype(int),
                 cand=np.arange(e['X'].shape[1]), group=np.asarray(e['group'], int), animal=str(e['animal']))
    # ── FEF ──
    CFG, epoch_path, COL, fdf = ns_pop['CFG'], ns_pop['epoch_path'], ns_pop['COL'], ns_pop['fdf']
    S_CTX, P_CTX = int(CFG.CTX_SACCADE), int(CFG.CTX_PURSUIT)
    BIN = os.path.join(CFG.RESULTS_DIR, 'epochs_binned')
    for sess_, probes in fdf.groupby('session').probe.unique().items():
        f = os.path.join(OUT, 'fef', f'{sess_}.npz')
        if os.path.exists(f):
            continue
        mats, vis, binned, ref = [], [], [], None
        for key in sorted(probes):
            p = epoch_path(key)
            z = np.load(p, allow_pickle=True); b = np.load(os.path.join(BIN, os.path.basename(p)), allow_pickle=True)
            ctx = z['trial_context'].astype(int); ang = z['trial_movement_direction']; trunc = z['trial_truncated'].astype(bool)
            if ref is None:
                ref, ang_ref, trunc_any = ctx, ang, trunc.copy()
            else:
                trunc_any |= trunc
            mats.append(np.where(ctx[:, None] == S_CTX, z['counts_saccade'], z['counts_pursuit']).astype(float))
            vis.append(z['counts_visual'].astype(float))
            binned.append(np.asarray(b['counts_move_binned'], np.float32))                 # (trials, units, 32)
        ctx = ref
        dirs = np.where(np.isfinite(ang_ref), np.round(ang_ref / 45.0) % 8, -1).astype(int)
        hemi = np.full(len(ctx), -1); hemi[np.isin(dirs, list(RIGHT))] = 1; hemi[np.isin(dirs, list(LEFT))] = 0
        valid = (~trunc_any) & np.isfinite(ang_ref) & np.isin(ctx, [S_CTX, P_CTX])
        pipe = valid & (hemi >= 0)
        X = np.concatenate(mats, 1); e = ns_pop['FEF'][sess_]
        assert np.array_equal(X[pipe].astype(np.float32), e['X']), sess_
        g = fdf[fdf.session == sess_]
        qc = np.zeros(X.shape[1], bool)
        for pr, u, q in zip(g.probe, g.neuron_idx, g.pass_qc):
            qc[COL[(pr, u)]] = bool(q)
        cand = np.flatnonzero(qc)
        Bn = np.concatenate(binned, 1)[valid][:, cand, :]
        np.savez(f, X=np.asarray(e['X'], np.float32), y=e['y'], ctx=e['ctx'], cand=cand, group=np.asarray(e['group'], int),
                 animal=str(e['animal']), Xfull=X[valid][:, cand].astype(np.float32),
                 Xvis=np.concatenate(vis, 1)[valid][:, cand].astype(np.float32), dir8=dirs[valid], ctx_full=ctx[valid],
                 pipe_rows=np.flatnonzero(pipe[valid]), binned=Bn)


_CACHE = {}


def load(tag, sid):
    k = (tag, sid)
    if k not in _CACHE:
        z = np.load(os.path.join(OUT, tag, f'{sid}.npz'), allow_pickle=False)
        _CACHE[k] = {n: z[n] for n in z.files}
        _CACHE[k]['animal'] = str(_CACHE[k]['animal'])
    return _CACHE[k]


def sessions(tag):
    import json
    with open(os.path.join(reuse.SCRATCH, 'sessions', 'order.json')) as fh:
        return json.load(fh)[tag]
