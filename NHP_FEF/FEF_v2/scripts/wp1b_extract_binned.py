"""
WP1b — binned movement-locked spike counts for the coding-direction analysis.

Adds the time base the single-window epochs lack: per correct trial, spike
counts in 25 ms bins from -400 to +400 ms around movement onset (saccadeOnset /
pursuitOnset, per task) — 32 bins per trial per unit. Approved by Akhil
2026-08-11 for the CD projection time courses (WP3b).

CRITICAL INVARIANT: the trial loop reproduces wp1_extract_epochs.extract_probe's
iteration EXACTLY (same blocks, same correct-trial filter, same
finite-t0-and-target skip), so row i of counts_move_binned is the SAME trial as
row i of the epochs npz. Verified after each save against the epochs file, and
the run aborts on any mismatch.

Trials whose movement onset was never detected get -1 in every bin (same
convention as the single-window files).

    python scripts/wp1b_extract_binned.py [--sessions NAME ...] [--skip-existing]
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fef import config as C                      # noqa: E402
from fef.io import open_session                  # noqa: E402
from fef.io.convert import _scalar_col           # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTDIR = os.path.join(C.RESULTS_DIR, 'epochs_binned')
EPOCHDIR = os.path.join(C.RESULTS_DIR, 'epochs')
FS = 30000.0

BIN_MS = 25.0
WIN_MS = (-400.0, 400.0)
EDGES_MS = np.arange(WIN_MS[0], WIN_MS[1] + BIN_MS, BIN_MS)   # 33 edges, 32 bins
N_BINS = len(EDGES_MS) - 1


def extract_probe_binned(m, spike_s, clu, n_units):
    """Binned movement-locked counts, trial order identical to WP1's."""
    out = []
    for blk in m.blocks():
        if blk.startswith('rfmp'):
            continue
        is_sac = blk.startswith(C.SACCADE_BLOCK_PREFIX)
        tbl = m.read_table(blk)
        n = m.n_trials(blk)
        ok = np.array([r == C.RESULT_CORRECT for r in tbl['result']])
        imec = np.asarray(tbl['imec_sec'], float)
        t0 = imec[:, 0] if imec.ndim == 2 else imec.ravel()
        targ = _scalar_col(tbl, 'TARG_ON' if is_sac else 'PURSUIT_TARG_ON', n)
        move = _scalar_col(tbl, 'saccadeOnset' if is_sac else 'pursuitOnset', n)

        for tr in np.flatnonzero(ok):
            if not (np.isfinite(t0[tr]) and np.isfinite(targ[tr])):
                continue
            if not np.isfinite(move[tr]):
                out.append(np.full((n_units, N_BINS), -1, np.int16))
                continue
            edges_s = t0[tr] + (move[tr] + EDGES_MS) / 1e3
            idx = np.searchsorted(spike_s, edges_s)
            c = np.zeros((n_units, N_BINS), np.int16)
            for b in range(N_BINS):
                if idx[b + 1] > idx[b]:
                    c[:, b] = np.bincount(
                        clu[idx[b]:idx[b + 1]].astype(np.int64),
                        minlength=n_units)[:n_units].astype(np.int16)
            out.append(c)
    return np.stack(out) if out else np.zeros((0, n_units, N_BINS), np.int16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sessions', nargs='*', default=None)
    ap.add_argument('--skip-existing', action='store_true')
    args = ap.parse_args()

    os.makedirs(OUTDIR, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(C.SESSIONS_DIR, C.SESSION_GLOB)))
    if args.sessions:
        paths = [p for p in paths
                 if any(s in os.path.basename(p) for s in args.sessions)]

    failures = []
    for k, path in enumerate(paths, 1):
        try:
            with open_session(path) as m:
                for pi, lab in enumerate(m.probe_labels):
                    out = os.path.join(OUTDIR, f'{m.sess_name}_{lab}.npz')
                    if args.skip_existing and os.path.exists(out):
                        print(f'[{k:2d}] {m.sess_name} {lab} skip')
                        continue
                    t0 = time.time()
                    st = m.sorting_field('spike_times', pi).ravel() / FS
                    cl = m.sorting_field('spike_clusters', pi).ravel().astype(np.int64)
                    n_units = int(m.n_units(pi))
                    binned = extract_probe_binned(m, st, cl, n_units)

                    # trial-alignment check against the WP1 epochs file
                    ep = np.load(os.path.join(EPOCHDIR,
                                              f'{m.sess_name}_{lab}.npz'),
                                 allow_pickle=True)
                    n_ep = len(ep['trial_context'])
                    if binned.shape[0] != n_ep:
                        raise RuntimeError(
                            f'TRIAL MISMATCH {m.sess_name} {lab}: '
                            f'binned {binned.shape[0]} vs epochs {n_ep}')
                    # spot-check: sum of the bins spanning [-50,+50) must equal
                    # the single-window movement count on that task's trials
                    b0 = int((-50 - WIN_MS[0]) / BIN_MS)
                    b1 = int((50 - WIN_MS[0]) / BIN_MS)
                    win = binned[:, :, b0:b1].astype(np.int64).sum(2)
                    win = np.where(binned[:, :, 0] < 0, -1, win)
                    ctx = ep['trial_context']
                    for cval, key in ((C.CTX_SACCADE, 'counts_saccade'),
                                      (C.CTX_PURSUIT, 'counts_pursuit')):
                        mask = ctx == cval
                        ref = ep[key][mask].astype(np.int64)
                        got = win[mask]
                        val = ref >= 0
                        if not np.array_equal(got[val], ref[val]):
                            raise RuntimeError(
                                f'COUNT MISMATCH {m.sess_name} {lab} {key}')

                    np.savez_compressed(
                        out, counts_move_binned=binned,
                        bin_edges_ms=EDGES_MS, n_units=n_units,
                        probe=lab, sess_name=m.sess_name,
                        monkey=('S' if m.monkey == 'scrappy' else 'Y'))
                    print(f'[{k:2d}] {m.sess_name:22s} {lab:5s} '
                          f'{binned.shape[0]:5d} trials x {n_units:4d}u x '
                          f'{N_BINS} bins  VERIFIED  ({time.time() - t0:.0f}s)')
        except Exception as exc:                              # noqa: BLE001
            failures.append(f'{os.path.basename(path)}: '
                            f'{type(exc).__name__}: {exc}')
            print(f'FAILED {os.path.basename(path)}: {exc}')

    print(f'\ndone; {len(failures)} failures')
    for f in failures:
        print(' ', f)


if __name__ == '__main__':
    main()
