"""Read side of the shared cache (~/scratch/adapted_methods/cache/<species>_<session>.npz). AM1-AM4 read only from here.

    load(tag, sid)                    the cache dict of one session (see cache_mouse.py / cache_fef.py for the fields)
    neurons(c)                        per-neuron table (DataFrame): snCCGP, cls, d1, d2, strength, activity, ...
    aligned(c, align, ...)            X (trials, n, bins) float32, t (bins,) window centres in s from the event, ix (trials,)
                                      index of every row into the pipeline trials of the session, cov (trials, bins, k) or None
    epoch(c, name)                    single-window response (trials, n), ix
    precue(c)                         mouse: trial start -> cue onset in 4 equal bins; FEF: -200..0 ms before target in 4 bins

Mouse alignments: 'turn' (the anchor of paths.MOUSE_ANCHOR: ITI start, the paper's "turn onset"), 'iti', 'entry'
(first frame with maze y > 505), 'cue'. A trial enters an alignment only if its window is complete AND the cue-to-anchor
interval is at least T_min (so a turn-aligned window never reaches back before cue onset, and a cue-aligned window
never reaches the anchor); a cue-aligned window that starts before trial start is stitched to the previous trial
when that trial is contiguous (re-referenced to the current trial's baseline).
FEF alignments: paths.FEF_ALIGN ('sac_targ', 'sac_go', 'sac_move', 'pur_targ', 'pur_move'), each for one task.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from analysis.adapted_methods.lib import paths as P

_MEMO = {}
N_KEYS = ('orig', 'snCCGP', 'sn_within', 'cls', 'd1', 'd2', 'strength', 'snCCGP_dec', 'sn_within_dec', 'cls_dec', 'activity')


def load(tag, sid, memo=True):
    k = (tag, sid)
    if k in _MEMO:
        return _MEMO[k]
    z = np.load(P.cache_file(tag, sid), allow_pickle=False)
    c = {n: z[n] for n in z.files}
    c['tag'], c['sid'], c['animal'] = tag, sid, str(c['animal'])
    if memo:
        _MEMO.clear()                       # one session in memory at a time
        _MEMO[k] = c
    return c


def exists(tag, sid):
    return os.path.exists(P.cache_file(tag, sid))


def neurons(c):
    d = pd.DataFrame({k: c[f'n_{k}'] for k in N_KEYS})
    d.insert(0, 'pos', np.arange(len(d))); d.insert(0, 'sid', c['sid']); d.insert(0, 'animal', c['animal']); d.insert(0, 'tag', c['tag'])
    for k in ('probe', 'unit', 'depth'):
        if f'n_{k}' in c:
            d[k] = c[f'n_{k}']
    return d


def trials(c):
    """Per-trial table of the pipeline trials (task, side, split half and the event / block columns of that species)."""
    d = pd.DataFrame(dict(task=c['ctx'], side=c['y'], label=c['label'], decode=c['decode'], block=c['block']))
    if c['tag'] == 'mouse':
        r = c['rows']
        d = d.assign(correct=c['oc'], cue=c['cue'], block_id=c['block_id'], trial_in_block=c['trial_in_block'], row=r,
                     so=c['r_so'][r], iti=c['r_iti'][r], T=c['r_T'][r], entry=c['r_entry'][r], contig=c['r_contig'][r])
        d['cue_to_iti'] = d.iti - d.so; d['cue_to_entry'] = np.where(d.entry >= 0, d.entry - d.so, np.nan)
    else:
        d = d.assign(dir8=c['dir8'], jump=c['jump'], angle=c['angle'], speed=c['speed'], delay=c['delay'], tsec=c['tsec'],
                     target_on_ms=c['target_on_ms'], go_cue_ms=c['go_cue_ms'], move_onset_ms=c['move_onset_ms'],
                     latency_ms=c['latency_ms'], target_side=c['target_side'], block_name=c['block_name'])
    return d


# ═══ windows ═════════════════════════════════════════════════════════════════════════════════════════════════════════
def slide(X, win, step, how='mean', offset=0):
    """Sliding windows along the last axis: (..., B) -> (..., W), window `win` bins stepped `step` bins, the first
    window starting `offset` bins in. Returns (windows, centre of each window in bins from the first bin's left edge)."""
    B = X.shape[-1]
    starts = np.arange(offset, B - win + 1, step)
    cs = np.cumsum(np.concatenate([np.zeros(X.shape[:-1] + (1,), np.float64), X.astype(np.float64)], -1), -1)
    out = cs[..., starts + win] - cs[..., starts]
    if how == 'mean':
        out = out / win
    return out.astype(np.float32), starts + win / 2.0


def _slide_cov(cov, win, step, offset=0):
    """Windowed covariates (trials, bins, k) -> (trials, windows, k): mean of the FINITE samples of each window
    (the mouse movement traces have NaN frames, clustered before turn onset); NaN where a window has none."""
    a = cov.transpose(0, 2, 1)
    tot = slide(np.nan_to_num(a), win, step, how='sum', offset=offset)[0]
    cnt = slide(np.isfinite(a).astype(np.float32), win, step, how='sum', offset=offset)[0]
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(cnt > 0, tot / cnt, np.nan).astype(np.float32).transpose(0, 2, 1)


# ═══ mouse ═══════════════════════════════════════════════════════════════════════════════════════════════════════════
def _mouse_anchor(c, align):
    r = c['rows']
    a = P.MOUSE_ANCHOR if align == 'turn' else align
    if a == 'cue':
        return c['r_so'][r].astype(int), 'cue'
    return (c['r_iti'][r] if a == 'iti' else c['r_entry'][r]).astype(int), a


def mouse_frames(c, align, lo, hi, signal=None, anchor_tmin=None, with_cov=False):
    """Frames [anchor + lo, anchor + hi) of every pipeline trial. Returns X (trials, n, hi - lo), valid (trials,), cov or None.
    anchor_tmin: 'iti' / 'entry' -> also require cue-to-that-anchor >= T_min (None: no duration requirement)."""
    signal = P.MOUSE_SIGNAL if signal is None else signal
    A = c['F'] if signal == 'dff' else c['Dc']
    r = c['rows']; anc, kind = _mouse_anchor(c, align)
    off, T = c['off'][r], c['r_T'][r]
    fr = anc[:, None] + np.arange(lo, hi)[None, :]                      # frame within the trial (may be < 0)
    valid = (anc >= 0) & (fr[:, -1] < T)
    stitched = fr < 0
    need = stitched.any(1)
    prev_ok = c['r_contig'][r] & (r > 0)
    Tp = np.where(r > 0, c['r_T'][np.maximum(r - 1, 0)], 0)
    valid &= ~need | (prev_ok & (fr[:, 0] + Tp >= 0))
    gidx = np.where(stitched, c['off'][np.maximum(r - 1, 0)][:, None] + Tp[:, None] + fr, off[:, None] + fr)
    gidx = np.clip(gidx, 0, len(A) - 1)
    X = A[gidx]                                                          # (trials, frames, n)
    if signal == 'dff' and need.any():
        shift = (c['base'][np.maximum(r - 1, 0)] - c['base'][r]) * 100.0  # previous trial's frames on this trial's baseline
        X = X + np.where(stitched[:, :, None], shift[:, None, :], 0.0).astype(np.float32)
    if anchor_tmin is not None:
        ref = c['r_iti'][r] if anchor_tmin == 'iti' else c['r_entry'][r]
        valid &= (ref >= 0) & ((ref - c['r_so'][r]) >= P.T_MIN_F[anchor_tmin])
    cov = c['mov'][gidx] if with_cov else None
    return np.ascontiguousarray(X.transpose(0, 2, 1)), valid, cov


def _mouse_aligned(c, align, signal, win, step, with_cov):
    a = P.MOUSE_ANCHOR if align == 'turn' else align
    if a == 'cue':
        lo, hi, tmin = -P.PRE_CUE_F, P.T_MIN_F[P.MOUSE_ANCHOR], P.MOUSE_ANCHOR
    else:
        lo, hi, tmin = -P.T_MIN_F[a], P.POST_F, a
    X, valid, cov = mouse_frames(c, align, lo, hi, signal, anchor_tmin=tmin, with_cov=with_cov)
    ix = np.flatnonzero(valid)
    Xw, ctr = slide(X[ix], win, step)
    t = (lo + ctr) / P.FS
    if with_cov:
        return Xw, t, ix, _slide_cov(cov[ix], win, step)
    return Xw, t, ix, None


# ═══ FEF ═════════════════════════════════════════════════════════════════════════════════════════════════════════════
def _fef_aligned(c, align, win_ms, step_ms, with_cov):
    task, _, lo, hi = P.FEF_ALIGN[align]
    X10 = c[f'X_{align}']
    off_ms = (-win_ms / 2.0 - lo) % step_ms                            # shift the grid so that one window is centred on the event
    off = int(off_ms // P.BIN_MS) if off_ms % P.BIN_MS == 0 else 0     # (not possible when win / 2 is off the 10-ms grid)
    Xw, ctr = slide(X10, win_ms // P.BIN_MS, step_ms // P.BIN_MS, how='sum', offset=off)
    t = (lo + ctr * P.BIN_MS) / 1e3
    cov = None
    if with_cov:
        cov = _slide_cov(c[f'eye_{align}'], win_ms // P.BIN_MS, step_ms // P.BIN_MS, offset=off)
    return Xw, t, c[f'ix_{align}'].astype(int), cov


def aligned(c, align, signal=None, win=None, step=None, with_cov=False):
    """Windowed activity around one event. mouse: win / step in frames (default 3 / 1 = 200 / 66.7 ms), mean dF/F;
    FEF: win / step in ms (default 100 / 20), spike counts per window; the window grid is shifted so that one window is
    centred on the event (the 100-ms window at t = 0 of a movement alignment is the pipeline's decode window).
    t = window centres, s from the event."""
    if c['tag'] == 'mouse':
        return _mouse_aligned(c, align, signal, P.WIN_F if win is None else win, P.STEP_F if step is None else step, with_cov)
    w, s = P.FEF_WIN['am2']
    return _fef_aligned(c, align, w if win is None else win, s if step is None else step, with_cov)


def epoch(c, name, signal=None):
    """Single-window response. mouse: 'fig3f' (the pipeline's decode window, exact) or a key of paths.MOUSE_EPOCHS (mean
    dF/F); FEF: 'move' (the pipeline's decode window, exact, both tasks) or a key of paths.FEF_EPOCHS (spike counts,
    trials of that task). Returns (X (trials, n) float32, ix into the pipeline trials)."""
    if c['tag'] == 'mouse':
        if name == 'fig3f':
            return c['X_fig3f'].astype(np.float32), np.arange(len(c['y']))
        anchor, lo, hi = P.MOUSE_EPOCHS[name]
        X, valid, _ = mouse_frames(c, anchor, lo, hi, signal)
        if anchor == 'cue':                                            # the window must end before the animal reaches the arm end
            valid &= (c['r_so'][c['rows']] + hi) <= c['r_iti'][c['rows']]
        else:                                                          # the window must start after cue onset
            valid &= (c['r_iti'][c['rows']] + lo) >= c['r_so'][c['rows']]
        ix = np.flatnonzero(valid)
        return X[ix].mean(2).astype(np.float32), ix
    if name == 'move':
        return c['X_move'].astype(np.float32), np.arange(len(c['y']))
    align, lo, hi = P.FEF_EPOCHS[name]
    a_lo = P.FEF_ALIGN[align][2]
    b0, b1 = (lo - a_lo) // P.BIN_MS, (hi - a_lo) // P.BIN_MS
    return c[f'X_{align}'][:, :, b0:b1].sum(2).astype(np.float32), c[f'ix_{align}'].astype(int)


def precue(c, signal=None):
    """Activity before the cue / target in 4 equal bins. mouse: trial start -> cue onset (trials with >= 4 frames; each
    bin is the mean of the frames whose index falls in that quarter); FEF: -200..0 ms before target onset, 50-ms bins,
    both tasks. Returns (X (trials, n, 4), ix)."""
    if c['tag'] == 'mouse':
        A = c['F'] if (P.MOUSE_SIGNAL if signal is None else signal) == 'dff' else c['Dc']
        r = c['rows']; so = c['r_so'][r].astype(int)
        ix = np.flatnonzero(so >= 4)
        out = np.empty((len(ix), A.shape[1], 4), np.float32)
        for j, k in enumerate(ix):
            o = int(c['off'][r[k]]); e = np.round(np.linspace(0, so[k], 5)).astype(int)
            for b in range(4):
                out[j, :, b] = A[o + e[b]:o + max(e[b + 1], e[b] + 1)].mean(0)
        return out, ix
    parts, ixs = [], []
    for align in ('sac_targ', 'pur_targ'):
        a_lo = P.FEF_ALIGN[align][2]
        b0 = (-200 - a_lo) // P.BIN_MS
        X = c[f'X_{align}'][:, :, b0:b0 + 20].astype(np.float32)
        parts.append(X.reshape(X.shape[0], X.shape[1], 4, 5).sum(3)); ixs.append(c[f'ix_{align}'].astype(int))
    ix = np.concatenate(ixs); o = np.argsort(ix)
    return np.concatenate(parts)[o], ix[o]
