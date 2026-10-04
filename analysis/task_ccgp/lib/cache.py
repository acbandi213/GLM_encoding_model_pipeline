"""Per-session mouse inputs that are only on the server, built in ONE pass over each session's files (one session in
memory at a time, candidate neurons and pipeline trials only, float32) and written to ~/scratch/task_ccgp/cache/mouse/.

Read from the server (read only): neural_activity_windows_dff.npz (the 179-frame trial: baseline 0:15 and stimulus 15:60
from trial start, choice 60:105 = the 45 frames before ITI start, iti 105:179), stim_locked_windows.npz (dF/F, -2..+2 s
around stimulus onset) and movement_windows.npz. The npz members are stored uncompressed, so they are read in trial
chunks straight from the file and reduced to the candidate columns chunk by chunk.

    Xdec       (trials, n_cand)  the pipeline's response in the decision window, trial frames 75:90 = -2..-1 s before ITI
                                 start (ITI start is ~0.3 s after the turn; no turn-onset frame is stored). Pipeline response =
                                 dF/F minus the mean of the previous trial's last 15 frames, x 100, Gaussian sigma 0.8 frames
                                 (DataLoader.normalize_activity_previous_trial, reused) - the signal snCCGP is defined on
    Xdec_raw   (trials, n_cand)  raw dF/F in the same window (keeps tonic offsets and slow drift)
    W, t, seg  (trials, windows, n_cand) raw dF/F, 5-frame windows stepped by 3 frames (the Fig. 2 convention; timeres._centres)
               seg 0  trial-start-locked, 0..+4 s           (t = s from trial start)
               seg 1  stimulus-onset-locked, -2..+2 s       (t = s from stimulus onset)
               seg 2  ITI-start-locked, -3..+4.9 s          (t = s from ITI start; t < 0 is the choice block, t >= 0 the ITI)
    speed_dec, speed_W           running speed (sqrt(vy^2 + vx^2)) in the decision window and in every window of seg 0 / 2
    check_fig3f                  max |fig3f window mean recomputed here - the stored pipeline matrix X| (alignment check)
"""
from __future__ import annotations

import os
import struct
import sys
import time
import zipfile

import numpy as np
from numpy.lib import format as nf

from analysis.task_ccgp.lib import paths as P
from analysis.reuse_separation.lib import data as RSD
from analysis.reuse_separation.lib.timeres import _centres, _win_mean

DEC = slice(75, 90)                    # -2..-1 s before ITI start (analysis/paper/setup_fig2.py: 'premove')
FIG3F = (slice(0, 60), slice(75, 120))
MEMBERS = ('baseline', 'stimulus', 'choice', 'iti')


def _member(path, name):
    """(data offset, shape, dtype) of an uncompressed .npy member of an .npz."""
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(name + '.npy')
        assert info.compress_type == 0, f'{path}:{name} is compressed'
    with open(path, 'rb') as fh:
        fh.seek(info.header_offset); h = fh.read(30)
        n, m = struct.unpack('<HH', h[26:30]); fh.seek(info.header_offset + 30 + n + m)
        v = nf.read_magic(fh)
        shape, fortran, dt = (nf.read_array_header_1_0 if v == (1, 0) else nf.read_array_header_2_0)(fh)
        assert not fortran
        return fh.tell(), shape, dt


def read_member(path, name, cols, chunk_mb=64):
    """(trials, frames, len(cols)) float32 of one member, read sequentially in chunks of whole trials."""
    off, (T, F, N), dt = _member(path, name)
    out = np.empty((T, F, len(cols)), np.float32)
    per = F * N * dt.itemsize; chunk = max(1, int(chunk_mb * 2 ** 20 // per))
    with open(path, 'rb') as fh:
        fh.seek(off)
        for a in range(0, T, chunk):
            b = min(a + chunk, T)
            out[a:b] = np.frombuffer(fh.read((b - a) * per), dtype=dt).reshape(b - a, F, N)[:, :, cols]
    return out


def build_mouse(sid, overwrite=False, verbose=True):
    f = P.scratch('cache', 'mouse', f'{sid}.npz')
    if os.path.exists(f) and not overwrite:
        return f, 0.0, 0.0
    sys.path.insert(0, os.path.join(P.ROOT, 'analysis', 'notebooks'))
    from data_loading import DataLoader                                  # analysis/notebooks/data_loading.py, read-only reuse
    t0 = time.time()
    e = RSD.load('mouse', sid, cache=False)
    rows, cand = np.asarray(e['trial_row'], int), np.asarray(e['cand'], int)
    mouse, date = sid.split('_', 1); d = os.path.join(P.MOUSE_DATA, mouse, date)
    p = os.path.join(d, 'neural_activity_windows_dff.npz')
    raw = np.concatenate([read_member(p, k, cand) for k in MEMBERS], axis=1)             # (all trials, 179, n_cand) raw dF/F
    assert raw.shape[1] == 179, raw.shape
    nbytes = sum(np.prod(_member(p, k)[1]) * _member(p, k)[2].itemsize for k in MEMBERS)
    na = DataLoader.normalize_activity_previous_trial(raw)                               # the pipeline's response
    f3 = np.concatenate([na[rows][:, s] for s in FIG3F], axis=1).mean(1)
    check = float(np.abs(f3 - e['X']).max()); scale = float(np.abs(e['X']).mean())
    Xdec = na[rows][:, DEC].mean(1).astype(np.float32); del na
    raw = raw[rows]
    Xdec_raw = raw[:, DEC].mean(1).astype(np.float32)
    c0, c2 = _centres(60), _centres(119)                                                 # frames 0:60 and 60:179
    W0, W2 = _win_mean(raw[:, :60], c0), _win_mean(raw[:, 60:], c2); del raw
    ps = os.path.join(d, 'stim_locked_windows.npz')
    sl = read_member(ps, 'dff', cand)[rows]; nbytes += np.prod(_member(ps, 'dff')[1]) * 4
    c1 = _centres(sl.shape[1]); W1 = _win_mean(sl, c1); ok1 = np.isfinite(W1).all((1, 2)); del sl
    W = np.concatenate([W0, np.nan_to_num(W1), W2], axis=1).astype(np.float32)
    t = np.r_[c0 / 15.0, (c1 - RSD.SL_PRE) / 15.0, (c2 - 45) / 15.0]
    seg = np.r_[np.zeros(len(c0), int), np.ones(len(c1), int), np.full(len(c2), 2)]
    z = np.load(os.path.join(d, 'movement_windows.npz'))
    M = np.concatenate([z[k] for k in MEMBERS], axis=2)[rows]                            # (trials, 5 channels, 179 frames)
    sp = np.sqrt(M[:, 2] ** 2 + M[:, 3] ** 2)                                            # y_velocity, x_velocity (error_trials/run_speed.py)
    speed_W = np.concatenate([_win_mean(sp[:, :60], c0), np.full((len(rows), len(c1)), np.nan), _win_mean(sp[:, 60:], c2)], 1)
    dt = time.time() - t0
    np.savez(f + '.tmp.npz', Xdec=Xdec, Xdec_raw=Xdec_raw, W=W, t=t.astype(np.float32), seg=seg, stim_ok=ok1,
             speed_dec=np.nanmean(sp[:, DEC], 1).astype(np.float32), speed_W=speed_W.astype(np.float32),
             check_fig3f=check, scale_fig3f=scale, read_mb=nbytes / 2 ** 20, seconds=dt)
    os.replace(f + '.tmp.npz', f)
    if verbose:
        print(f'  cache {sid}: {len(rows)} trials x {len(cand)} candidates, {W.shape[1]} windows; fig3f check max |diff| {check:.2e} '
              f'(mean |X| {scale:.2f}); read {nbytes / 2 ** 20:.0f} MB in {dt:.0f} s ({nbytes / 2 ** 20 / dt:.1f} MB/s); RSS {P.rss_gb():.2f} GB', flush=True)
    return f, dt, nbytes / 2 ** 20


def load_mouse(sid, keys=('Xdec', 'Xdec_raw', 'speed_dec')):
    z = np.load(P.scratch('cache', 'mouse', f'{sid}.npz'))
    return {k: z[k] for k in keys}
