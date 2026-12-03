#!/usr/bin/env python3
"""
build_stim_locked_cache.py
==========================
One-time extraction of **stimulus-onset-locked** neural / movement windows for
the pre-stimulus context-ramping analysis.

What "stimulus onset" means here
--------------------------------
``events['sound_onset']`` is a misnomer inherited from the alignment pipeline: it
is the first frame at which ``y_position > 50``, i.e. the frame at which the
animal reaches **maze position 50**.  That position is the stimulus onset for
*both* contexts — audio in audio blocks, visual in visual blocks — and it is the
same landmark the GLM itself uses (``predictor_builder.audio_start_position =
50.0``; ``_build_visual_position_trial`` runs "from sound_onset to y=500").
Aligning to it is therefore the correct cross-context alignment.

Because it is a *position* landmark, the number of frames from trial start to
onset is a behavioural variable: it differs between contexts (animals reach
position 50 later in audio blocks), so it must be carried as a covariate for any
pre-stimulus comparison.  It is stored per trial as ``sound_onset``.

Why this exists
---------------
The saved epoch files (``neural_activity_windows_dff.npz`` / ``_deconv.npz``)
contain a ``baseline`` block that is **trial-start-locked, not stimulus-locked**:
it is ``trial_data[0:15]``, while ``sound_onset`` has a median of ~9 frames.  On
most trials the "baseline" therefore overlaps the stimulus.  Those files cannot
be used to measure pre-stimulus activity.

At 15 Hz a 1 s pre-stimulus window is 15 frames, but stimulus onset is only ~9
frames into the trial, so the pre-stimulus period lies mostly in the **tail of
the previous trial's ITI**.  This script therefore *stitches* trial ``n-1`` onto
trial ``n`` and slices in stitched frame space.  Stitching is only valid when the
two trials are temporally contiguous, which is enforced via
``trial_id[i] - trial_id[i-1] == 1``.

Contiguity was verified at the source: in ``imaging.pkl.gz`` the ViRMEn iteration
indices satisfy ``start_it[n] == iti_end_it[n-1] + 1`` for every consecutive pair
(416/416 in IS-2-1L/2025-03-10), i.e. the session is one continuous stream that
trials tile without gaps.

Outputs (per session, next to the source data)
----------------------------------------------
``{out_root}/{mouse_ID}/{date}/stim_locked_windows.npz``
    dff      : (n_trials, n_window, n_neurons) float32
    deconv   : (n_trials, n_window, n_neurons) float32
    movement : (n_trials, n_window, 5)         float32
    t        : (n_window,) float32, seconds relative to stimulus onset (t[PRE]=0)
    valid    : (n_trials,) bool
    plus self-describing metadata (frame_rate, pre, post, movement_channels, ...)

``{out_root}/{mouse_ID}/{date}/stim_locked_trials.csv``
    one row per trial, in the same order as the array rows.

Missing samples are ``np.nan`` — never zero.  Zeros are indistinguishable from
real low activity and would bias means; always aggregate with ``nanmean``.

CLI
---
    python -m prestim.build_stim_locked_cache --task avc \
        --mouse-id IS-2-1L --date 2025-03-10

    python -m prestim.build_stim_locked_cache --task avc --workers 3
"""

from __future__ import annotations

import argparse
import gc
import logging
import os
import sys
import time
import traceback
from datetime import datetime

import numpy as np
import pandas as pd

# Ensure GLM_encoding_model/ is importable regardless of the caller's cwd.
_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
_GLM_DIR = os.path.dirname(_MODULE_DIR)
if _GLM_DIR not in sys.path:
    sys.path.insert(0, _GLM_DIR)

from core.session_pipeline import BASE_DATA_PATH, extract_data  # noqa: E402


def _load_glm_data_dict(mouse_ID, date, data_root):
    """
    Load ``glm_data_dict.pkl.gz`` for a session.

    Delegates to ``core.session_pipeline.extract_data`` for the normal case;
    honours ``data_root`` when the caller points somewhere other than
    ``BASE_DATA_PATH`` (``extract_data`` hardcodes that constant).
    """
    if os.path.abspath(data_root) == os.path.abspath(BASE_DATA_PATH):
        return extract_data(mouse_ID, date)

    import gzip
    import pickle
    path = os.path.join(data_root, mouse_ID, date, 'glm_data_dict.pkl.gz')
    with gzip.open(path, 'rb') as f:
        return pickle.load(f)

# ── Constants ────────────────────────────────────────────────────────────────

#: Imaging frame rate (Hz).  Verified from ``suite2p/plane0/ops.npy`` ``fs``
#: (= 15.0 exactly).  Note ``builder_params['sampling_rate'] = 15.6`` in
#: ``session_pipeline.save_glm_data`` is stale and must not be used.
FRAME_RATE = 15.0

#: Movement channel order stored on the third axis of ``movement``.
MOVEMENT_CHANNELS = ['y_position', 'x_position', 'y_velocity', 'x_velocity',
                     'view_angle']

#: Signals available in ``glm_data_dict[i]['neural']``.
AVAILABLE_SIGNALS = ('dff', 'deconv', 'z_dff')

WINDOWS_FNAME = 'stim_locked_windows.npz'
TRIALS_FNAME = 'stim_locked_trials.csv'

LOG_DIR = os.path.join(_MODULE_DIR, 'logs')
BUILD_LOG_CSV = os.path.join(_MODULE_DIR, 'cache_build_log.csv')

#: Warn if a session retains fewer than this fraction of trials.
MIN_FRAC_VALID = 0.80

logger = logging.getLogger('prestim.build_cache')


# ── Session registries ───────────────────────────────────────────────────────

def get_registry(task):
    """
    Return the ``{mouse_ID: [date, ...]}`` registry for a task.

    Parameters
    ----------
    task : {'avc', 'avc_priming', 'vacant'}
        Which session set to build.

    Returns
    -------
    dict
        Mapping of mouse_ID to list of date strings.
    """
    if task == 'avc':
        from config.session_registry import PPC_AVC
        return PPC_AVC
    if task == 'avc_priming':
        from config.session_registry_multisensory import PPC_AVC_PRIMING
        return PPC_AVC_PRIMING
    if task == 'vacant':
        from config.session_registry_multisensory import PPC_VACANT
        return PPC_VACANT
    raise ValueError(f'unknown task {task!r}')


# ── Frame-rate verification ──────────────────────────────────────────────────

def infer_frame_rate(session_dir, iti_frames=None):
    """
    Empirically infer the imaging frame rate for a session.

    The authoritative source is suite2p's ``ops['fs']``.  If suite2p output is
    unavailable, fall back to the ITI-duration heuristic described in the spec
    (ITI frame count / nominal ITI duration in seconds).

    Parameters
    ----------
    session_dir : str
        Path to ``{BASE_DATA_PATH}/{mouse_ID}/{date}``.
    iti_frames : array-like of int, optional
        Per-trial ``trial_length - iti_start`` frame counts, used only for the
        fallback estimate.

    Returns
    -------
    fs : float or nan
        Inferred frame rate in Hz (nan if it could not be inferred).
    source : str
        Where the estimate came from ('suite2p_ops', 'iti_heuristic', 'none').
    """
    ops_path = os.path.join(session_dir, 'suite2p', 'plane0', 'ops.npy')
    if os.path.exists(ops_path):
        try:
            ops = np.load(ops_path, allow_pickle=True).item()
            fs = float(ops['fs'])
            if np.isfinite(fs) and fs > 0:
                return fs, 'suite2p_ops'
        except Exception:  # corrupt / unreadable ops — fall through
            pass

    if iti_frames is not None and len(iti_frames):
        # In the AVC sessions checked the ITI is a constant ~5 s (≈299 ViRMEn
        # iterations at 60 Hz), independent of outcome.  This is a coarse
        # cross-check only.
        med = float(np.nanmedian(np.asarray(iti_frames, dtype=float)))
        if np.isfinite(med) and med > 0:
            return med / 5.0, 'iti_heuristic'

    return float('nan'), 'none'


# ── Trial table ──────────────────────────────────────────────────────────────

def build_trials_table(glm_data_dict):
    """
    Build the per-trial metadata table, in the same order as the data dict.

    ``prev_*`` fields refer to the immediately preceding *pruned* trial and are
    set to NaN when that trial is not temporally contiguous (or does not exist).
    ``block_id`` is a run-length index over the ``context`` column, incrementing
    on every context change; congruent (context 0) blocks are included so that
    block boundaries reflect the true session structure.

    Parameters
    ----------
    glm_data_dict : list of dict
        Output of ``core.session_pipeline.extract_data`` — pruned trials, in
        order, with ``trial_id`` preserved.

    Returns
    -------
    pandas.DataFrame
        One row per trial with the columns documented in the module docstring.
    """
    rows = []
    for i, tr in enumerate(glm_data_dict):
        ev = tr['events']
        rows.append({
            'Trial':               int(tr['trial_id']),
            'context':             int(tr['context']),
            'choice':              tr['choice'],
            'outcome':             tr['outcome'],
            'trial_type':          tr['trial_type'],
            'Visual_Stim':         tr['Visual_Stim'],
            'Audio_Stim':          tr['Audio_Stim'],
            'sound_onset':         int(ev['sound_onset']),
            'iti_start':           int(ev['iti_start']),
            'trial_length':        int(ev['trial_length']),
            'session_trial_index': i,
        })
    df = pd.DataFrame(rows)

    # Previous-trial fields — only meaningful when trials are contiguous.
    contiguous = np.zeros(len(df), dtype=bool)
    contiguous[1:] = np.diff(df['Trial'].to_numpy()) == 1
    for src, dst in [('choice', 'prev_choice'), ('outcome', 'prev_outcome'),
                     ('context', 'prev_context')]:
        prev = df[src].shift(1)
        df[dst] = prev.where(contiguous)

    # Block structure: run-length index over context.
    ctx = df['context'].to_numpy()
    changed = np.zeros(len(ctx), dtype=bool)
    changed[1:] = ctx[1:] != ctx[:-1]
    df['block_id'] = np.cumsum(changed)
    df['block_context'] = df['context']
    df['trial_in_block'] = df.groupby('block_id').cumcount()

    return df


# ── Core extraction ──────────────────────────────────────────────────────────

def extract_windows(glm_data_dict, trials_df, signals, pre, post):
    """
    Slice stimulus-locked windows out of stitched (previous + current) trials.

    For trial ``i`` the previous trial's array is concatenated onto the current
    trial's and the slice ``[onset_global - pre : onset_global + post + 1]`` is
    taken, where ``onset_global = len(neural[i-1]) + sound_onset[i]``.

    A trial is marked invalid (and its row left as NaN) when the previous trial
    is missing or non-contiguous, or when the window would run off either end of
    the stitched array.  Nothing is ever zero-padded.

    Parameters
    ----------
    glm_data_dict : list of dict
        Pruned trials, in order.
    trials_df : pandas.DataFrame
        Output of :func:`build_trials_table`.
    signals : sequence of str
        Neural signals to extract, e.g. ``('dff', 'deconv')``.
    pre, post : int
        Frames before / after stimulus onset.  ``n_window = pre + post + 1``.

    Returns
    -------
    arrays : dict
        ``{signal: (n_trials, n_window, n_neurons) float32}`` plus
        ``'movement': (n_trials, n_window, 5) float32``.
    valid : ndarray of bool, shape (n_trials,)
    n_prev_used : ndarray of int, shape (n_trials,)
        Number of window frames drawn from the previous trial (-1 if invalid).
    n_neurons : int
    """
    n_trials = len(glm_data_dict)
    n_window = pre + post + 1

    n_neurons = glm_data_dict[0]['neural'][signals[0]].shape[1]
    for i, tr in enumerate(glm_data_dict):
        for sig in signals:
            if tr['neural'][sig].shape[1] != n_neurons:
                raise ValueError(
                    f'n_neurons not constant: trial {i} signal {sig} has '
                    f'{tr["neural"][sig].shape[1]}, expected {n_neurons}')

    arrays = {sig: np.full((n_trials, n_window, n_neurons), np.nan,
                           dtype=np.float32) for sig in signals}
    arrays['movement'] = np.full((n_trials, n_window, len(MOVEMENT_CHANNELS)),
                                 np.nan, dtype=np.float32)

    valid = np.zeros(n_trials, dtype=bool)
    n_prev_used = np.full(n_trials, -1, dtype=np.int32)

    trial_ids = trials_df['Trial'].to_numpy()
    onsets = trials_df['sound_onset'].to_numpy()

    for i in range(1, n_trials):
        if trial_ids[i] - trial_ids[i - 1] != 1:
            continue  # not temporally contiguous — stitching would be wrong

        prev, cur = glm_data_dict[i - 1], glm_data_dict[i]
        n_prev = prev['neural'][signals[0]].shape[0]
        n_cur = cur['neural'][signals[0]].shape[0]

        onset_global = n_prev + int(onsets[i])
        start = onset_global - pre
        stop = onset_global + post + 1
        if start < 0 or stop > n_prev + n_cur:
            continue  # window runs off the stitched array — do not pad

        for sig in signals:
            stitched = np.concatenate([prev['neural'][sig], cur['neural'][sig]],
                                      axis=0)
            arrays[sig][i] = stitched[start:stop].astype(np.float32)
            del stitched

        for c, ch in enumerate(MOVEMENT_CHANNELS):
            stitched_mv = np.concatenate([np.asarray(prev['movement'][ch]).ravel(),
                                          np.asarray(cur['movement'][ch]).ravel()])
            arrays['movement'][i, :, c] = stitched_mv[start:stop].astype(np.float32)

        valid[i] = True
        n_prev_used[i] = int(np.clip(n_prev - start, 0, n_window))

        # Trial i-1 will never be needed again — release it as we go so peak
        # memory stays close to the size of the loaded dict rather than 2x.
        glm_data_dict[i - 1]['neural'] = None
        glm_data_dict[i - 1]['movement'] = None

    return arrays, valid, n_prev_used, n_neurons


# ── Per-session driver ───────────────────────────────────────────────────────

def _atomic_savez(path, compress, **arrays):
    """Write an .npz atomically: temp file in the same dir, then os.replace."""
    tmp = f'{path}.tmp{os.getpid()}.npz'
    try:
        with open(tmp, 'wb') as fh:
            if compress:
                np.savez_compressed(fh, **arrays)
            else:
                np.savez(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise


def build_session(mouse_ID, date, window=2.0, signals=('dff', 'deconv'),
                  overwrite=False, out_root=None, data_root=None,
                  compress=False):
    """
    Build the stimulus-locked cache for one session.

    Parameters
    ----------
    mouse_ID, date : str
        Session identifiers.
    window : float, default 2.0
        Half-width of the cached window in seconds (±window around onset).
    signals : sequence of str, default ('dff', 'deconv')
        Neural signals to extract.
    overwrite : bool, default False
        Rebuild even if the cache already exists.
    out_root : str, optional
        Where to write.  Defaults to ``data_root``.
    data_root : str, optional
        Where to read.  Defaults to ``BASE_DATA_PATH``.
    compress : bool, default False
        Use ``np.savez_compressed``.  Much slower; deconv compresses well.

    Returns
    -------
    dict
        One row for ``cache_build_log.csv``.
    """
    data_root = data_root or BASE_DATA_PATH
    out_root = out_root or data_root
    session_id = f'{mouse_ID}_{date}'
    src_dir = os.path.join(data_root, mouse_ID, date)
    dst_dir = os.path.join(out_root, mouse_ID, date)
    npz_path = os.path.join(dst_dir, WINDOWS_FNAME)
    csv_path = os.path.join(dst_dir, TRIALS_FNAME)

    row = {'session_id': session_id, 'mouse_ID': mouse_ID, 'date': date,
           'n_trials': np.nan, 'n_valid': np.nan, 'frac_valid': np.nan,
           'n_neurons': np.nan, 'inferred_frame_rate': np.nan,
           'frame_rate_source': '', 'n_window': np.nan, 'window_s': window,
           'size_mb': np.nan, 'elapsed_s': np.nan, 'error': '',
           'skipped': False}
    t0 = time.time()

    if (not overwrite) and os.path.exists(npz_path) and os.path.exists(csv_path):
        row['skipped'] = True
        row['size_mb'] = os.path.getsize(npz_path) / 1024 ** 2
        row['elapsed_s'] = 0.0
        logger.info('%s: cache exists, skipping (use --overwrite to rebuild)',
                    session_id)
        return row

    try:
        pre = post = int(round(window * FRAME_RATE))
        n_window = pre + post + 1

        logger.info('%s: loading glm_data_dict ...', session_id)
        glm_data_dict = _load_glm_data_dict(mouse_ID, date, data_root)
        n_trials = len(glm_data_dict)

        # Free unrequested signals immediately — they are ~1 GB each.
        for tr in glm_data_dict:
            for sig in AVAILABLE_SIGNALS:
                if sig not in signals and sig in tr['neural']:
                    del tr['neural'][sig]

        trials_df = build_trials_table(glm_data_dict)

        fs, fs_src = infer_frame_rate(
            src_dir, trials_df['trial_length'] - trials_df['iti_start'])
        logger.info('%s: inferred frame rate = %.4f Hz (%s); using %.1f Hz',
                    session_id, fs, fs_src, FRAME_RATE)
        if np.isfinite(fs) and abs(fs - FRAME_RATE) > 0.5:
            logger.warning('%s: inferred frame rate %.3f Hz differs from '
                           'FRAME_RATE=%.1f Hz by > 0.5 Hz (%s)',
                           session_id, fs, FRAME_RATE, fs_src)

        arrays, valid, n_prev_used, n_neurons = extract_windows(
            glm_data_dict, trials_df, list(signals), pre, post)

        del glm_data_dict
        gc.collect()

        trials_df['n_prev_frames_used'] = n_prev_used
        trials_df['valid'] = valid

        col_order = ['Trial', 'context', 'choice', 'outcome', 'trial_type',
                     'Visual_Stim', 'Audio_Stim', 'prev_choice', 'prev_outcome',
                     'prev_context', 'block_id', 'block_context',
                     'trial_in_block', 'session_trial_index', 'sound_onset',
                     'iti_start', 'trial_length', 'n_prev_frames_used', 'valid']
        trials_df = trials_df[col_order]

        t = ((np.arange(n_window) - pre) / FRAME_RATE).astype(np.float32)
        assert t[pre] == 0.0, 't[pre] must be exactly 0'

        payload = dict(arrays)
        payload.update(
            t=t,
            valid=valid,
            movement_channels=np.array(MOVEMENT_CHANNELS),
            frame_rate=np.float32(FRAME_RATE),
            inferred_frame_rate=np.float32(fs),
            pre=np.int32(pre),
            post=np.int32(post),
            n_neurons=np.int32(n_neurons),
            signals=np.array(list(signals)),
            mouse_ID=np.array(mouse_ID),
            date=np.array(date),
        )

        os.makedirs(dst_dir, exist_ok=True)
        _atomic_savez(npz_path, compress, **payload)

        tmp_csv = f'{csv_path}.tmp{os.getpid()}'
        trials_df.to_csv(tmp_csv, index=False)
        os.replace(tmp_csv, csv_path)

        n_valid = int(valid.sum())
        frac_valid = n_valid / n_trials if n_trials else np.nan
        size_mb = os.path.getsize(npz_path) / 1024 ** 2

        row.update(n_trials=n_trials, n_valid=n_valid, frac_valid=frac_valid,
                   n_neurons=n_neurons, inferred_frame_rate=fs,
                   frame_rate_source=fs_src, n_window=n_window, size_mb=size_mb,
                   elapsed_s=time.time() - t0)

        logger.info('%s: %d/%d valid (%.1f%%) | %d neurons | %d frames | '
                    '%.0f MB | %.1f s', session_id, n_valid, n_trials,
                    100 * frac_valid, n_neurons, n_window, size_mb,
                    row['elapsed_s'])
        if frac_valid < MIN_FRAC_VALID:
            logger.warning('!!! %s retains only %.1f%% of trials (< %.0f%%) — '
                           'check trial contiguity !!!',
                           session_id, 100 * frac_valid, 100 * MIN_FRAC_VALID)

        del arrays, payload
        gc.collect()

    except Exception as exc:
        row['error'] = f'{type(exc).__name__}: {exc}'
        row['elapsed_s'] = time.time() - t0
        logger.error('%s FAILED: %s\n%s', session_id, row['error'],
                     traceback.format_exc())

    return row


def _worker(args):
    """Pool entry point.  Configures logging in the child process."""
    (mouse_ID, date, window, signals, overwrite, out_root, data_root,
     compress, log_path) = args
    _setup_logging(log_path)
    try:
        return build_session(mouse_ID, date, window=window, signals=signals,
                             overwrite=overwrite, out_root=out_root,
                             data_root=data_root, compress=compress)
    finally:
        gc.collect()


# ── Logging / CLI ────────────────────────────────────────────────────────────

def _setup_logging(log_path=None, level=logging.INFO):
    root = logging.getLogger('prestim')
    root.setLevel(level)
    root.handlers.clear()
    fmt = logging.Formatter('%(asctime)s %(levelname)-7s %(message)s',
                            '%H:%M:%S')
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(sh)
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        fh = logging.FileHandler(log_path)
        fh.setFormatter(fmt)
        root.addHandler(fh)


def _append_build_log(rows, path=BUILD_LOG_CSV):
    """Append rows to cache_build_log.csv, keeping the newest row per session."""
    new = pd.DataFrame(rows)
    new['built_at'] = datetime.now().isoformat(timespec='seconds')
    if os.path.exists(path):
        old = pd.read_csv(path)
        new = pd.concat([old, new], ignore_index=True)
    new = new.drop_duplicates(subset='session_id', keep='last')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new.to_csv(path, index=False)
    return new


def main(argv=None):
    """
    CLI entry point: build stimulus-locked caches for a registry of sessions.

    Parameters
    ----------
    argv : list of str, optional
        Argument vector; defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        Process exit code — 0 if every session built or was skipped, 1 if any
        session failed.
    """
    p = argparse.ArgumentParser(
        description='Build stimulus-onset-locked activity caches.')
    p.add_argument('--task', default='avc',
                   choices=['avc', 'avc_priming', 'vacant'])
    p.add_argument('--mouse-id', default=None,
                   help='restrict to one mouse (default: all in registry)')
    p.add_argument('--date', default=None,
                   help='restrict to one date (requires --mouse-id)')
    p.add_argument('--window', type=float, default=2.0,
                   help='half-width of the cached window in seconds')
    p.add_argument('--signals', default='dff,deconv',
                   help='comma-separated subset of dff,deconv,z_dff')
    p.add_argument('--workers', type=int, default=1,
                   help='parallel sessions (capped at 4 — each holds a ~3 GB dict)')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--compress', action='store_true',
                   help='np.savez_compressed (smaller, much slower)')
    p.add_argument('--data-root', default=BASE_DATA_PATH)
    p.add_argument('--out-root', default=None,
                   help='where to write caches (default: --data-root)')
    args = p.parse_args(argv)

    signals = [s.strip() for s in args.signals.split(',') if s.strip()]
    bad = [s for s in signals if s not in AVAILABLE_SIGNALS]
    if bad:
        p.error(f'unknown signal(s) {bad}; choose from {AVAILABLE_SIGNALS}')
    if args.date and not args.mouse_id:
        p.error('--date requires --mouse-id')

    registry = get_registry(args.task)
    sessions = [(m, d) for m, dates in registry.items() for d in dates
                if (args.mouse_id is None or m == args.mouse_id)
                and (args.date is None or d == args.date)]
    if not sessions:
        p.error('no sessions matched the given filters')

    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_path = os.path.join(LOG_DIR, f'build_cache_{args.task}_{stamp}.log')
    _setup_logging(log_path)

    n_workers = max(1, min(args.workers, 4))
    if args.workers > 4:
        logger.warning('--workers capped at 4 (each worker holds a ~3 GB dict)')

    pre = int(round(args.window * FRAME_RATE))
    logger.info('task=%s | %d sessions | window=±%.2f s (%d frames) | '
                'signals=%s | workers=%d | frame_rate=%.1f Hz',
                args.task, len(sessions), args.window, 2 * pre + 1,
                ','.join(signals), n_workers, FRAME_RATE)
    logger.info('reading from  %s', args.data_root)
    logger.info('writing to    %s', args.out_root or args.data_root)
    logger.info('log file      %s', log_path)

    job_args = [(m, d, args.window, tuple(signals), args.overwrite,
                 args.out_root, args.data_root, args.compress, log_path)
                for m, d in sessions]

    t0 = time.time()
    if n_workers == 1:
        rows = [_worker(a) for a in job_args]
    else:
        import multiprocessing as mp
        ctx = mp.get_context('spawn')
        with ctx.Pool(n_workers) as pool:
            rows = pool.map(_worker, job_args, chunksize=1)

    log_df = _append_build_log(rows)

    ok = [r for r in rows if not r['error'] and not r['skipped']]
    skipped = [r for r in rows if r['skipped']]
    failed = [r for r in rows if r['error']]
    total_mb = float(np.nansum([r['size_mb'] for r in rows]))

    logger.info('=' * 68)
    logger.info('built %d | skipped %d | failed %d | %.1f min',
                len(ok), len(skipped), len(failed), (time.time() - t0) / 60)
    logger.info('total cache size: %.2f GB', total_mb / 1024)
    if ok:
        fv = np.array([r['frac_valid'] for r in ok])
        logger.info('frac_valid: mean %.3f | min %.3f | %d session(s) < %.0f%%',
                    fv.mean(), fv.min(), int((fv < MIN_FRAC_VALID).sum()),
                    100 * MIN_FRAC_VALID)
    for r in failed:
        logger.error('  FAILED %s: %s', r['session_id'], r['error'])
    logger.info('build log: %s (%d rows)', BUILD_LOG_CSV, len(log_df))

    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
