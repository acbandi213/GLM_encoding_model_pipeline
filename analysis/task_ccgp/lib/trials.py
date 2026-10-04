"""Per-trial tables of both species and the label / decode halves.

Mouse   the session store (analysis/reuse_separation/lib/data.py) plus the trial columns that are only on the server
        (previous turn / outcome / task, stimulus identity, frames of stimulus onset and ITI start), cached once per
        session in ~/scratch/task_ccgp/cache/mouse_meta/<sid>.parquet. Cue side = turn on correct trials, the other side
        on error trials (error_trials.lib.trials.table, reused).
FEF     the pipeline matrix holds the six hemifield directions only. The 8-direction table is rebuilt from the same
        epoch files with the pipeline's validity mask minus the hemifield restriction (the rule of data.fef_trials /
        nulls_labelfree.fef_dirs.rebuild) and checked row by row against the stored pipeline matrix.
        ~/scratch/task_ccgp/cache/fef8/<sid>.npz

Halves  `make_halves` of the paper (10 interleaved seeds) on the pipeline trials, unchanged. The FEF 90 / 270 degree trials
        were never in a label half; they are assigned to A / B at random within task x direction (seeded), so that every
        decoder is still trained and tested on the decode half only.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from analysis.task_ccgp.lib import paths as P
from analysis.error_trials.lib import trials as ET
from analysis.nulls_labelfree import reuse
from analysis.reuse_separation.lib import data as RSD

RIGHT, LEFT = (7, 0, 1), (3, 4, 5)                  # 315 / 0 / 45 deg, 135 / 180 / 225 deg (direction bin = round(angle / 45) % 8)
META_COLS = ['Visual_Stim', 'Audio_Stim', 'prev_choice', 'prev_outcome', 'prev_context', 'block_id', 'trial_in_block',
             'session_trial_index', 'sound_onset', 'iti_start', 'trial_length']


# ═══ mouse ═══════════════════════════════════════════════════════════════════════════════════════════════════════════
def mouse_meta(sid, overwrite=False):
    """Server-only trial columns of the pipeline trials (rows = store trials, same order)."""
    f = P.scratch('cache', 'mouse_meta', f'{sid}.parquet')
    if os.path.exists(f) and not overwrite:
        return pd.read_parquet(f)
    e = RSD.load('mouse', sid, cache=False)
    mouse, date = sid.split('_', 1)
    sl = pd.read_csv(os.path.join(P.MOUSE_DATA, mouse, date, 'stim_locked_trials.csv'))
    rows = np.asarray(e['trial_row'], int)
    M = sl.iloc[rows].reset_index(drop=True)
    assert np.array_equal(M['context'].to_numpy().astype(int), e['ctx']) and np.array_equal(M['choice'].to_numpy().astype(int), e['y']), sid
    M = M[META_COLS].copy(); M.insert(0, 'trial_row', rows)
    M.to_parquet(f)
    return M


def mouse_table(e, meta=None):
    """trial, task, turn, cue, correct, since_switch, block (error_trials) + t (time order), prev_turn (-1 if none)."""
    T = ET.table(e)
    T['t'] = np.asarray(e['trial_row'], float)
    if meta is not None:                               # previous turn, only when the previous trial was in the same task block
        pc, px = meta['prev_choice'].to_numpy(float), meta['prev_context'].to_numpy(float)
        ok = np.isin(pc, (0, 1)) & (px == T.task.to_numpy()) & (meta['trial_in_block'].to_numpy() > 0)
        T['prev_turn'] = np.where(ok, np.nan_to_num(pc), -1).astype(int)
    return T


# ═══ FEF ═════════════════════════════════════════════════════════════════════════════════════════════════════════════
def fef_config():
    FEF_V2 = os.path.join(P.ROOT, 'NHP_FEF', 'FEF_v2')
    if FEF_V2 not in sys.path:
        sys.path.insert(0, FEF_V2)
    from fef import config as C
    assert int(C.CTX_SACCADE) == 1 and int(C.CTX_PURSUIT) == 2
    return C


def _epoch_file(probe):
    C = fef_config()
    sess, hemi = str(probe).rsplit('_', 1)
    return os.path.join(C.RESULTS_DIR, 'epochs', (sess if sess.startswith('Ya_') else f'kendra_scrappy_{sess}') + f'_{hemi}.npz')


def build_fef8(sid, overwrite=False):
    """The 8-direction trial table of one FEF session (candidate units, the store's column order)."""
    f = P.scratch('cache', 'fef8', f'{sid}.npz')
    if os.path.exists(f) and not overwrite:
        return f
    e = RSD.load('fef', sid, cache=False)
    Z = [np.load(_epoch_file(p), allow_pickle=True) for p in e['probes']]
    z0 = Z[0]
    ctx = z0['trial_context'].astype(int); ang = z0['trial_movement_direction']
    trunc = np.zeros(len(ctx), bool)
    for z in Z:
        assert np.array_equal(z['trial_context'].astype(int), ctx) and np.array_equal(z['trial_trial'], z0['trial_trial']), sid
        trunc |= z['trial_truncated'].astype(bool)
    dirs = np.where(np.isfinite(ang), np.round(ang / 45.0) % 8, -1).astype(int)
    hemi = np.full(len(ctx), -1); hemi[np.isin(dirs, RIGHT)] = 1; hemi[np.isin(dirs, LEFT)] = 0
    valid = (~trunc) & np.isfinite(ang) & np.isin(ctx, [1, 2])
    rows = np.flatnonzero(valid); pipe = hemi[valid] >= 0
    cand = np.asarray(e['cand'], int)
    X = np.concatenate([np.where(ctx[:, None] == 1, z['counts_saccade'], z['counts_pursuit']) for z in Z], 1)[valid][:, cand].astype(np.float32)
    Xpre = np.concatenate([z['counts_baseline'] for z in Z], 1)[valid][:, cand].astype(np.float32)
    assert np.array_equal(rows[pipe], e['rows']) and np.array_equal(X[pipe], e['X']) and np.array_equal(Xpre[pipe], e['Xpre']), f'{sid}: 8-direction table != pipeline matrix'
    assert np.array_equal(hemi[valid][pipe], e['y']) and np.array_equal(ctx[valid][pipe], e['ctx']) and (X >= 0).all(), sid
    cmd = np.where(np.isfinite(z0['trial_angle']), np.round(z0['trial_angle'] / 45.0) % 8, -1).astype(int)
    np.savez(f + '.tmp.npz', X=X, Xpre=Xpre, ctx=ctx[valid], dir8=dirs[valid], hemi=hemi[valid], pipe=pipe, rows=rows,
             block_name=z0['trial_block'][valid].astype(str), tsec=z0['trial_imec_sec'][valid].astype(float),
             trial_in_block=z0['trial_trial'][valid].astype(int), jump=z0['trial_jump'][valid].astype(float), dir8_commanded=cmd[valid],
             target_on_ms=z0['trial_target_on_ms'][valid].astype(float), move_onset_ms=z0['trial_move_onset_ms'][valid].astype(float),
             go_cue_ms=z0['trial_go_cue_ms'][valid].astype(float), n_attempt_rows=len(ctx))
    os.replace(f + '.tmp.npz', f)
    return f


def load_fef8(sid):
    z = np.load(build_fef8(sid), allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d['block'] = RSD._runs(d['block_name'])
    return d


def fef_table(d):
    """trial (row of the 8-direction table), task, dir8, hemi (-1 for 90 / 270 deg), block (run index in storage order),
    t (s, imec clock), jump (step side of pursuit trials: -1 backward, +1 forward), prev_hemi (hemifield of the previous
    stored trial of the same block; -1 if none or vertical)."""
    T = pd.DataFrame(dict(trial=np.arange(len(d['ctx'])), task=d['ctx'].astype(int), dir8=d['dir8'].astype(int), hemi=d['hemi'].astype(int),
                          block=d['block'].astype(int), t=d['tsec'], jump=d['jump'], pipe=d['pipe'].astype(bool)))
    prev = np.full(len(T), -1)
    for b in np.unique(T.block):
        i = np.flatnonzero(T.block.to_numpy() == b); i = i[np.argsort(T.t.to_numpy()[i])]
        prev[i[1:]] = T.hemi.to_numpy()[i[:-1]]
    T['prev_hemi'] = prev
    return T


# ═══ halves ══════════════════════════════════════════════════════════════════════════════════════════════════════════
def halves(tag, e, seed, d8=None):
    """Boolean masks A, B. Mouse: over the store trials. FEF with d8: over the 8-direction table (pipeline trials keep the
    paper's assignment; 90 / 270 deg trials are split at random within task x direction)."""
    make_halves = reuse.function_namespace()['make_halves']
    A, B = make_halves(e['y'], e['ctx'], seed=seed, mode='interleaved')
    if tag == 'mouse' or d8 is None:
        return A, B
    A8 = np.zeros(len(d8['ctx']), bool); A8[np.flatnonzero(d8['pipe'])] = A
    rng = np.random.default_rng([P.SEED, 8, seed])
    for c in (1, 2):
        for k in (2, 6):
            idx = np.flatnonzero((d8['ctx'] == c) & (d8['dir8'] == k)); rng.shuffle(idx); A8[idx[: len(idx) // 2]] = True
    return A8, ~A8


def time_ordered_blocks(task, block, t):
    """Blocks of each task in time order: {task: [block ids]}."""
    out = {}
    for c in (1, 2):
        b = np.unique(block[task == c])
        out[c] = sorted(b, key=lambda r: t[block == r].min())
    return out
