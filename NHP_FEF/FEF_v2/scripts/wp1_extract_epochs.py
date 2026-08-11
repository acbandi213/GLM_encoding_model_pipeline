"""
WP1 — epoch extraction and the trial table.

One tidy per-trial x per-unit record per session x probe: the workhorse artifact
every no-GLM analysis (WP2, WP3, WP12a) reads.

Spike counting does NOT go through `matio.trial_spiketimes`, which would need
n_trials x n_units HDF5 dereferences per probe (~750k on a big probe, over SMB).
Instead it uses the flat, time-sorted `sorting.spike_times` + `spike_clusters`
already validated in WP0.5, converts each trial's event times into that same imec
clock via `imec_sec`, and takes one searchsorted pair + one bincount per epoch.

Trial filter, in order:
  1. correct trials only
  2. RECORDING TRUNCATION -- drop trials whose onset is past this probe's last
     spike (WP0.5 Result 6). Primary. v1's DROP_DEAD_TRIALS is recorded as a
     cross-check column, not applied.
  3. both pursuit step directions kept

No unit is dropped here. Every post-QC unit is written with its QC flags as
columns, so the bin decisions in WP2 stay reversible
(THRESHOLDS.json -> task_relevance.two_kinds_of_dependence).

    python scripts/wp1_extract_epochs.py [--sessions NAME ...] [--skip-existing]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fef import config as C                      # noqa: E402
from fef.io import open_session                  # noqa: E402
from fef.io.convert import _scalar_col           # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTDIR = os.path.join(C.RESULTS_DIR, 'epochs')
FS = 30000.0

#: Epoch windows, ms relative to their anchor event. From THRESHOLDS.json ->
#: task_relevance.epochs_ms, which matches fef/config.py EPOCH_*.
EPOCHS = {
    'visual':   ('target_on', C.EPOCH_VISUAL),     # saccade task only
    'saccade':  ('move_onset', C.EPOCH_SACCADE),
    'pursuit':  ('move_onset', C.EPOCH_PURSUIT),
    'baseline': ('target_on', C.EPOCH_BASELINE),
}

#: Steady-state pursuit window for measuring the eye's actual ramp direction,
#: ms after pursuit onset. Starts at +100 to clear the initial catch-up saccade
#: (100% of forward-step trials show one, median 125 ms -- fef/config.py).
PURSUIT_DIR_WIN = (100.0, 400.0)


def _wrap180(deg):
    """Signed angular difference in (-180, 180]."""
    return (np.asarray(deg) + 180.0) % 360.0 - 180.0


def _eye_direction(eye_pos, i_ms, j_ms):
    """
    Direction (deg) of eye displacement between two 1 ms sample indices.

    Returns (nan, nan) when either bound is non-finite or outside the trace.
    Both happen on real trials: a CORRECT trial can still carry a NaN
    `saccadeOnset` / `pursuitOnset` when the detector found no movement onset,
    and those trials must survive extraction with a missing direction rather
    than kill the session.
    """
    if not (np.isfinite(i_ms) and np.isfinite(j_ms)):
        return np.nan, np.nan
    n = eye_pos.shape[0]
    i, j = int(round(i_ms)), int(round(j_ms))
    if not (0 <= i < n and 0 <= j < n):
        return np.nan, np.nan
    d = eye_pos[j] - eye_pos[i]
    return float(np.degrees(np.arctan2(d[C.EYE_V], d[C.EYE_H]))), \
        float(np.hypot(d[C.EYE_H], d[C.EYE_V]))


def extract_probe(m, probe, spike_s, clu, n_units, last_spike_s):
    """Per-trial epoch counts + trial metadata for one probe."""
    trials, counts = [], {k: [] for k in EPOCHS}

    for blk in m.blocks():
        if blk.startswith('rfmp'):
            continue
        is_sac = blk.startswith(C.SACCADE_BLOCK_PREFIX)
        tbl = m.read_table(blk)
        n = m.n_trials(blk)
        ok = np.array([r == C.RESULT_CORRECT for r in tbl['result']])

        imec = np.asarray(tbl['imec_sec'], float)
        t0 = imec[:, 0] if imec.ndim == 2 else imec.ravel()

        # anchors, ms from START_TRIAL
        if is_sac:
            targ = _scalar_col(tbl, 'TARG_ON', n)
            move = _scalar_col(tbl, 'saccadeOnset', n)
            move_off = _scalar_col(tbl, 'saccadeOffset', n)
            go = _scalar_col(tbl, 'FIX_OFF', n)
        else:
            targ = _scalar_col(tbl, 'PURSUIT_TARG_ON', n)
            move = _scalar_col(tbl, 'pursuitOnset', n)
            move_off = np.full(n, np.nan)
            go = np.full(n, np.nan)

        ang = _scalar_col(tbl, 'angle', n)
        jump = _scalar_col(tbl, 'jump', n) if 'jump' in tbl else np.full(n, np.nan)
        dist = _scalar_col(tbl, 'distance', n) if 'distance' in tbl else np.full(n, np.nan)
        speed = _scalar_col(tbl, 'speed', n) if 'speed' in tbl else np.full(n, np.nan)
        delay = _scalar_col(tbl, 'delay', n) if 'delay' in tbl else np.full(n, np.nan)

        for tr in np.flatnonzero(ok):
            if not (np.isfinite(t0[tr]) and np.isfinite(targ[tr])):
                continue
            truncated = bool(t0[tr] > last_spike_s)

            # --- movement direction, measured from the eye, not assumed -------
            ep = np.asarray(tbl['eyePos'][tr], float)
            if is_sac:
                md, amp = _eye_direction(ep, move[tr], move_off[tr])
            else:
                md, amp = _eye_direction(ep, move[tr] + PURSUIT_DIR_WIN[0],
                                         move[tr] + PURSUIT_DIR_WIN[1])
            md360 = np.nan if not np.isfinite(md) else md % 360.0

            rec = dict(
                block=blk, trial=int(tr), context=(C.CTX_SACCADE if is_sac
                                                   else C.CTX_PURSUIT),
                imec_sec=float(t0[tr]), truncated=truncated,
                angle=float(ang[tr]), jump=float(jump[tr]),
                distance=float(dist[tr]), speed=float(speed[tr]),
                delay=float(delay[tr]),
                target_on_ms=float(targ[tr]), move_onset_ms=float(move[tr]),
                go_cue_ms=float(go[tr]),
                movement_direction=md360, movement_amplitude=amp,
                # where the target APPEARS: `angle` on forward-step, angle+180 on
                # backward-step. Distinct from movement_direction by design.
                step_direction=(float(ang[tr]) if (is_sac or jump[tr] > 0)
                                else float((ang[tr] + 180.0) % 360.0)),
            )
            trials.append(rec)

            for name, (anchor, (lo, hi)) in EPOCHS.items():
                # `visual` is defined off the saccade task's target flash only
                if name == 'visual' and not is_sac:
                    counts[name].append(np.full(n_units, -1, np.int32))
                    continue
                if name == 'saccade' and not is_sac:
                    counts[name].append(np.full(n_units, -1, np.int32))
                    continue
                if name == 'pursuit' and is_sac:
                    counts[name].append(np.full(n_units, -1, np.int32))
                    continue
                ev = targ[tr] if anchor == 'target_on' else move[tr]
                if not np.isfinite(ev):
                    counts[name].append(np.full(n_units, -1, np.int32))
                    continue
                a = t0[tr] + (ev + lo) / 1e3
                b = t0[tr] + (ev + hi) / 1e3
                i0, i1 = np.searchsorted(spike_s, (a, b))
                c = np.bincount(clu[i0:i1].astype(np.int64),
                                minlength=n_units)[:n_units]
                counts[name].append(c.astype(np.int32))

    return trials, {k: (np.stack(v) if v else np.zeros((0, n_units), np.int32))
                    for k, v in counts.items()}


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

    summary, failures = [], []
    for k, path in enumerate(paths, 1):
        name = os.path.basename(path)
        try:
            with open_session(path) as m:
                mk = 'S' if m.monkey == 'scrappy' else 'Y'
                for pi, lab in enumerate(m.probe_labels):
                    out = os.path.join(OUTDIR, f'{m.sess_name}_{lab}.npz')
                    if args.skip_existing and os.path.exists(out):
                        print(f'[{k:2d}/{len(paths)}] {m.sess_name} {lab} skip')
                        continue
                    t0 = time.time()
                    st = m.sorting_field('spike_times', pi).ravel() / FS
                    clu = m.sorting_field('spike_clusters', pi).ravel().astype(np.int64)
                    n_units = int(m.n_units(pi))
                    depths, uniq = m.unit_depths(pi)
                    last = float(st[-1])

                    trials, counts = extract_probe(m, pi, st, clu, n_units, last)
                    if not trials:
                        failures.append(f'{m.sess_name} {lab}: no trials')
                        continue

                    keys = list(trials[0])
                    meta = {kk: np.array([t[kk] for t in trials]) for kk in keys}
                    kept = ~meta['truncated'].astype(bool)
                    np.savez_compressed(
                        out,
                        n_units=n_units, probe=lab, monkey=mk,
                        sess_name=m.sess_name, last_spike_s=last,
                        unit_depth_um=depths, unit_cluster_id=uniq,
                        **{f'counts_{a}': b for a, b in counts.items()},
                        **{f'trial_{a}': b for a, b in meta.items()})

                    ctx = meta['context']
                    ns = int(((ctx == C.CTX_SACCADE) & kept).sum())
                    npu = int(((ctx == C.CTX_PURSUIT) & kept).sum())
                    # Correct trials whose movement onset was never detected:
                    # kept, but with no direction and no movement-locked counts.
                    # Logged rather than silently absorbed (S8).
                    no_onset = ~np.isfinite(meta['move_onset_ms'])
                    no_dir = ~np.isfinite(meta['movement_direction'])
                    summary.append(dict(session=m.sess_name, monkey=mk, probe=lab,
                                        n_units=n_units, sac_kept=ns,
                                        pur_kept=npu,
                                        dropped_truncation=int((~kept).sum()),
                                        no_move_onset=int((no_onset & kept).sum()),
                                        no_direction=int((no_dir & kept).sum())))
                    print(f'[{k:2d}/{len(paths)}] {m.sess_name:22s} {lab:5s} '
                          f'{n_units:5d}u  sac {ns:5d}  pur {npu:5d}  '
                          f'trunc-drop {int((~kept).sum()):5d}  '
                          f'({time.time() - t0:.0f}s)')
        except Exception as exc:                              # noqa: BLE001
            failures.append(f'{name}: {type(exc).__name__}: {exc}')
            print(f'[{k:2d}/{len(paths)}] {name} FAILED {exc}')
            traceback.print_exc()

    with open(os.path.join(ROOT, 'results', 'WP1_extraction_summary.json'), 'w') as fh:
        json.dump({'summary': summary, 'failures': failures}, fh, indent=1)
    print(f'\n{len(summary)} probes written to {OUTDIR}')
    print(f'failures: {len(failures)}')
    for f in failures:
        print('  ' + f)


if __name__ == '__main__':
    main()
