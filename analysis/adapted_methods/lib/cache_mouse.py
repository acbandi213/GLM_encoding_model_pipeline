"""Shared cache, mouse: whole-trial activity of the choice neurons of one session, on the imaging frame clock (15 Hz).

The paper's 179-frame array is four blocks with three different alignments (trial start, ITI start, trial end), so it
cannot give a turn-aligned or a long cue-aligned window. This cache is cut from the whole-trial file
(<session>/glm_data_dict.pkl.gz: every pruned trial from trial start through the end of the ITI, same row order as
task_df_pruned.csv and as the 179-frame arrays) and keeps the pipeline's signal definition:

    dff      (dF/F - b) * 100, b = mean dF/F of the previous pruned row's last 15 frames before its final frame (the last
             15 frames of the 179-frame array; first row: its own first 15 frames), then a Gaussian of sigma = 0.8 frames
             along time (analysis/notebooks/data_loading.py: DataLoader.normalize_activity_previous_trial). The only
             difference from the pipeline is that the filter runs along continuous trial time, not across the seams of
             the 179-frame concatenation; `validate()` measures what that does to the decode-window response.
    deconv   deconvolved activity as stored (values < 0.05 are zero), unsmoothed.

Layout (ragged: frames of all pruned rows concatenated, so any alignment can be cut later and a window that starts before
trial start can be stitched to the previous trial):

    F, Dc      (frames_total, n) float32     dff / deconv of the n choice neurons (store order: cand[group])
    mov        (frames_total, 5) float32     y_position, x_position, y_velocity, x_velocity, view_angle
    off        (rows + 1,)                   first frame of every pruned row in F
    base       (rows, n) float32             b of every row, raw dF/F units (needed to re-reference stitched frames)
    r_*        per pruned row: Trial number, context, choice, outcome, so (cue onset frame), iti (ITI start frame),
               T (trial length), entry (first frame with maze y > 505; -1 if never), contig (previous row is the previous trial)
    rows       (trials,) pruned row of every pipeline trial;  y, ctx, oc, cue, block, block_id, trial_in_block
    label, decode   boolean masks over pipeline trials: the canonical split (make_halves seed 7; labels on A, readouts on B)
    X_fig3f    (trials, n) float32           the pipeline's decode-window response (store X, exact)
    n_*        per neuron: orig (ROI column), snCCGP / sn_within / cls / d1 / d2 / strength on the label half,
               snCCGP_dec / cls_dec on the decode half, activity (label-half raw dF/F in the decode window)
"""
from __future__ import annotations

import gzip
import os
import pickle
import time

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from analysis.adapted_methods.lib import paths as P
from analysis.adapted_methods.lib import labels as LB

MOV = ('y_position', 'x_position', 'y_velocity', 'x_velocity', 'view_angle')
SIGMA = 0.8
BASE_F = 15


def _entry(ypos):
    y = np.nan_to_num(np.asarray(ypos, float), nan=-np.inf)
    i = np.flatnonzero(y > P.ENTRY_Y)
    return int(i[0]) if len(i) else -1


def build(sid, overwrite=False):
    f = P.cache_file('mouse', sid)
    if os.path.exists(f) and not overwrite:
        return dict(sid=sid, seconds=0.0, skipped=True)
    t0 = time.time()
    e = P.RSD.load('mouse', sid, cache=False)
    rows = e['trial_row'].astype(int); cols = e['cand'][e['group']].astype(int)
    mouse, date = sid.split('_', 1)
    d = os.path.join(P.MOUSE_DATA, mouse, date)
    with gzip.open(os.path.join(d, 'glm_data_dict.pkl.gz'), 'rb') as fh:
        G = pickle.load(fh)
    td = pd.read_csv(os.path.join(d, 'task_df_pruned.csv'))
    sl = pd.read_csv(os.path.join(d, 'stim_locked_trials.csv'))
    R = len(G)
    assert R == len(td) == len(sl), f'{sid}: row counts differ ({R}, {len(td)}, {len(sl)})'
    r_ctx = np.array([g['context'] for g in G], int); r_ch = np.array([g['choice'] for g in G], int)
    r_oc = np.array([g['outcome'] for g in G], int)
    r_so = np.array([g['events']['sound_onset'] for g in G], int); r_iti = np.array([g['events']['iti_start'] for g in G], int)
    r_T = np.array([g['events']['trial_length'] for g in G], int)
    assert np.array_equal(r_so, td['sound onset'].to_numpy()) and np.array_equal(r_iti, td['iti start'].to_numpy()) \
        and np.array_equal(r_T, td['trial length'].to_numpy()), f'{sid}: events differ from task_df_pruned'
    assert np.array_equal(r_ctx, td['context'].to_numpy().astype(int)) and np.array_equal(r_ch, td['choice'].to_numpy().astype(int))
    assert np.array_equal(r_ctx[rows], e['ctx']) and np.array_equal(r_ch[rows], e['y']), f'{sid}: store trials differ from the whole-trial file'
    assert np.array_equal((r_oc[rows] > 0).astype(int), (e['oc'] > 0).astype(int))
    trial_no = td['Trial'].to_numpy().astype(int)
    contig = np.r_[False, np.diff(trial_no) == 1]

    off = np.r_[0, np.cumsum(r_T)].astype(np.int64)
    n = len(cols)
    F = np.empty((off[-1], n), np.float32); Dc = np.empty((off[-1], n), np.float32); mov = np.empty((off[-1], 5), np.float32)
    base = np.empty((R, n), np.float32); entry = np.empty(R, int)
    prev = None
    for r, g in enumerate(G):
        x = np.asarray(g['neural']['dff'], float)[:, cols]
        assert x.shape[0] == r_T[r], f'{sid} row {r}: {x.shape[0]} frames, trial length {r_T[r]}'
        b = x[:BASE_F].mean(0) if prev is None else prev[len(prev) - BASE_F - 1:len(prev) - 1].mean(0)
        F[off[r]:off[r + 1]] = gaussian_filter1d((x - b) * 100.0, sigma=SIGMA, axis=0)
        Dc[off[r]:off[r + 1]] = np.asarray(g['neural']['deconv'], float)[:, cols]
        mov[off[r]:off[r + 1]] = np.column_stack([np.asarray(g['movement'][k], float) for k in MOV])
        base[r] = b; entry[r] = _entry(g['movement']['y_position']); prev = x
    del G

    A, B = LB.halves(e['y'], e['ctx'])
    lab = LB.session_labels('mouse', sid, n)
    act = LB.activity(e['X'][:, e['group']] / 100.0 + base[rows], e['y'], e['ctx'], A)
    cue = np.where(e['oc'] > 0, e['y'], 1 - e['y']).astype(int)                      # cue side: the rewarded side
    out = dict(F=F, Dc=Dc, mov=mov, off=off, base=base, r_trial=trial_no, r_ctx=r_ctx, r_ch=r_ch, r_oc=r_oc, r_so=r_so,
               r_iti=r_iti, r_T=r_T, r_entry=entry, r_contig=contig, rows=rows, y=e['y'].astype(int), ctx=e['ctx'].astype(int),
               oc=(e['oc'] > 0).astype(int), cue=cue, block=e['block'].astype(int),
               block_id=sl['block_id'].to_numpy()[rows].astype(int), trial_in_block=sl['trial_in_block'].to_numpy()[rows].astype(int),
               label=A, decode=B, X_fig3f=np.asarray(e['X'][:, e['group']], np.float32), n_orig=cols,
               n_activity=act.astype(np.float32), animal=str(e['animal']), sid=sid, mov_names=np.array(MOV),
               **{f'n_{k}': v for k, v in lab.items()})
    os.makedirs(P.CACHE, exist_ok=True)
    np.savez(f, **out)
    v = validate(sid)
    return dict(sid=sid, seconds=time.time() - t0, skipped=False, rows=R, trials=len(rows), n=n, frames=int(off[-1]), **v)


def fig3f_from_whole_trial(c):
    """The pipeline's decode window rebuilt from the whole-trial signal: mean over the 105 frames [0, 60) from trial
    start, [-30, 0) before ITI start and [T-75, T-60) (frames 0:60 and 75:120 of the 179-frame array)."""
    out = np.empty((len(c['rows']), c['F'].shape[1]), np.float32)
    for k, r in enumerate(c['rows']):
        o, T, iti = int(c['off'][r]), int(c['r_T'][r]), int(c['r_iti'][r])
        idx = np.r_[np.arange(0, 60), np.arange(iti - 30, iti), np.arange(T - 75, T - 60)]
        out[k] = c['F'][o + idx].mean(0)
    return out


def validate(sid):
    """Whole-trial reconstruction of the decode-window response against the pipeline's own matrix (store X)."""
    z = np.load(P.cache_file('mouse', sid), allow_pickle=False)
    c = {k: z[k] for k in ('F', 'off', 'rows', 'r_T', 'r_iti', 'X_fig3f')}
    rec, ref = fig3f_from_whole_trial(c), c['X_fig3f']
    with np.errstate(invalid='ignore', divide='ignore'):
        r = np.array([np.corrcoef(rec[:, j], ref[:, j])[0, 1] for j in range(ref.shape[1])])
    return dict(fig3f_r_median=float(np.nanmedian(r)), fig3f_r_min=float(np.nanmin(r)), fig3f_frac_r_gt_099=float(np.mean(r > 0.99)),
                fig3f_max_abs_diff=float(np.abs(rec - ref).max()), fig3f_rms_ref=float(np.sqrt((ref ** 2).mean())))
