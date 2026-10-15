"""
Per-trial behaviour table for the macaque FEF sessions (supplementary behaviour figure).

One row per trial, ALL outcomes kept (the failure-type panel needs the errors).
Reads only the columns it needs: the stock `read_table` dereferences every
per-trial cell including both probes' spike cells, which over SMB costs minutes
per session and is what the drive dropped out on.

Columns written (NaN where a measure does not apply to the task / trial):
  session, monkey, task ('saccade' | 'pursuit'), block, trial, result, t_sec
  angle        target direction; for pursuit the RAMP (motion) direction
  distance     saccade target eccentricity (deg)
  speed, jump  pursuit ramp speed (deg/s), step direction (-1 backward, +1 forward)
  latency_ms   saccade: saccadeLatency (go cue -> onset); pursuit: onset - target on
  dir_err      signed direction error of the launched movement (deg):
               saccade = primary-saccade vector (onset -> eye-speed end) vs target; pursuit = mean eye
               velocity in [onset, onset + 100 ms] (catch-up saccades cut out) vs ramp
  gain         saccade = amplitude / eccentricity; pursuit = steady-state eye speed
               along the ramp / ramp speed, [onset + 300 ms, target off], desaccaded
  endpoint_err saccade endpoint distance from the target (deg)
  peak_vel     saccade peak eye speed (deg/s)
  n_catchup    pursuit catch-up saccades during the ramp
  dtheta_tbl, drho_tbl, dist_tbl   the authors' own saccadeOffset_* columns (cross-check)

    python analysis/behavior_supp/extract_monkey.py [--sessions 0136a ...] [--skip-existing]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FEF_ROOT = os.path.abspath(os.path.join(HERE, '..', '..', 'NHP_FEF', 'FEF_v2'))
sys.path.insert(0, FEF_ROOT)

from fef import config as C                                   # noqa: E402
from fef.io.matio import NHPMatFile, _is_mcos_ref, _required_columns, _is_empty_cell  # noqa: E402
from fef.io.convert import _scalar_col                         # noqa: E402

import h5py                                                    # noqa: E402

OUT_DIR = os.path.join(HERE, 'cache', 'monkey')

OPEN_LOOP_MS = (0.0, 100.0)        # pursuit open-loop window after onset
STEADY_START_MS = 300.0            # steady-state pursuit window start after onset
SACC_PAD_MS = 10                   # samples cut either side of a catch-up saccade
SAC_PEAK_VEL, SAC_END_VEL = 100.0, 30.0   # deg/s, primary-saccade end detection

# cell columns we actually expand per trial
CELL_COLS = {'eyePos', 'eyeVel', 'saccades'}
SCALARISH = ['angle', 'distance', 'delay', 'speed', 'jump', 'FIX_OFF', 'TARG_ON',
             'saccadeOnset', 'saccadeOffset', 'saccadeLatency',
             'saccadeOffset_dTheta', 'saccadeOffset_dRho', 'saccadeOffset_dist',
             'PURSUIT_TARG_ON', 'PURSUIT_TARG_OFF', 'pursuitOnset', 'pursuitLatency']


class LeanMat(NHPMatFile):
    def read_columns(self, block):
        """`read_table`, but per-trial cells are expanded only for CELL_COLS."""
        n_rows = self.n_trials(block)
        names, col_refs = self._find_table(n_rows, _required_columns(block), block=block)
        cat_pairs = self._categorical_pairs(n_rows)
        out, cat_i = {}, 0
        for name, ref in zip(names, col_refs):
            obj = self._deref(ref)
            if isinstance(obj, h5py.Group):
                continue
            if _is_mcos_ref(obj):                  # categorical: keep the order count
                labels, codes = cat_pairs[cat_i]
                cat_i += 1
                out[name] = [labels[c - 1] if 1 <= c <= len(labels) else None for c in codes]
                continue
            if obj.dtype == object:
                if name in CELL_COLS or name in SCALARISH:
                    out[name] = [np.asarray(self._deref(r)) for r in np.asarray(obj).ravel()]
                continue
            arr = np.asarray(obj)
            out[name] = arr.ravel() if arr.shape[0] == 1 else arr.T
        return out

    def saccade_list(self, cell):
        refs = np.asarray(cell).ravel()
        res = []
        for r in refs:
            try:
                d = self._deref(r)
                if _is_empty_cell(d):
                    continue
                a = np.asarray(d, float).ravel()
            except (KeyError, ValueError, TypeError):
                continue
            if a.size >= 2:
                res.append(a[:2])
        return np.asarray(res, float) if res else np.empty((0, 2))


def wrap180(d):
    return (np.asarray(d, float) + 180.0) % 360.0 - 180.0


def _xy(trace):
    a = np.asarray(trace, float)
    return a if a.ndim == 2 and a.shape[1] == 2 else a.T


def _col(tbl, name, n):
    return _scalar_col(tbl, name, n) if name in tbl else np.full(n, np.nan)


def _velocity_end(sp, i):
    """
    Primary-saccade end: first sample under SAC_END_VEL after speed has exceeded
    SAC_PEAK_VEL within 60 ms of onset. The table's `saccadeOffset` is NOT used:
    on 0136a it lands anywhere from mid-flight (26 ms, eye at 13 of 20 deg) to
    140 ms after landing.
    """
    k = np.flatnonzero(sp[i:i + 60] > SAC_PEAK_VEL)
    if not k.size:
        return None
    k = i + k[0]
    e = np.flatnonzero(sp[k:k + 200] < SAC_END_VEL)
    return k + e[0] if e.size else None


def saccade_rows(m, blk, tbl, n):
    on = _col(tbl, 'saccadeOnset', n)
    ang, dist = _col(tbl, 'angle', n), _col(tbl, 'distance', n)
    rows = []
    for tr in range(n):
        r = dict(dir_err=np.nan, gain=np.nan, endpoint_err=np.nan, peak_vel=np.nan,
                 amp=np.nan, duration_ms=np.nan)
        if np.isfinite(on[tr]) and 'eyePos' in tbl and 'eyeVel' in tbl:
            ep, ev = _xy(tbl['eyePos'][tr]), _xy(tbl['eyeVel'][tr])
            i = int(round(on[tr]))
            sp = np.hypot(ev[:, 0], ev[:, 1])
            j = _velocity_end(sp, i) if 5 <= i < len(sp) else None
            if j is not None and j < ep.shape[0]:
                d = ep[j] - ep[i - 5]
                amp = float(np.hypot(*d))
                direc = np.degrees(np.arctan2(d[C.EYE_V], d[C.EYE_H]))
                tgt = dist[tr] * np.array([np.cos(np.radians(ang[tr])), np.sin(np.radians(ang[tr]))])
                r.update(amp=amp, dir_err=float(wrap180(direc - ang[tr])),
                         gain=amp / dist[tr] if dist[tr] > 0 else np.nan,
                         endpoint_err=float(np.hypot(*(ep[j] - tgt))),
                         peak_vel=float(np.nanmax(sp[i:j + 1])), duration_ms=float(j - i))
        rows.append(r)
    df = pd.DataFrame(rows)
    df['latency_ms'] = _col(tbl, 'saccadeLatency', n)
    df['distance'] = dist
    df['delay'] = _col(tbl, 'delay', n)
    df['dtheta_tbl'] = _col(tbl, 'saccadeOffset_dTheta', n)
    df['drho_tbl'] = _col(tbl, 'saccadeOffset_dRho', n)
    df['dist_tbl'] = _col(tbl, 'saccadeOffset_dist', n)
    return df


def pursuit_rows(m, blk, tbl, n):
    t_on, t_off = _col(tbl, 'PURSUIT_TARG_ON', n), _col(tbl, 'PURSUIT_TARG_OFF', n)
    p_on, ang, spd = _col(tbl, 'pursuitOnset', n), _col(tbl, 'angle', n), _col(tbl, 'speed', n)
    rows = []
    for tr in range(n):
        r = dict(dir_err=np.nan, gain=np.nan, n_catchup=np.nan, open_loop_speed=np.nan)
        sac = m.saccade_list(tbl['saccades'][tr]) if 'saccades' in tbl else np.empty((0, 2))
        if np.isfinite(t_on[tr]) and np.isfinite(t_off[tr]):
            r['n_catchup'] = int(np.sum((sac[:, 0] >= t_on[tr]) & (sac[:, 0] <= t_off[tr]))) if len(sac) else 0
        if np.isfinite(p_on[tr]) and 'eyeVel' in tbl:
            ev = _xy(tbl['eyeVel'][tr])
            keep = np.ones(ev.shape[0], bool)
            for a, b in sac:
                if np.isfinite(a) and np.isfinite(b):
                    keep[max(0, int(a) - SACC_PAD_MS):int(b) + SACC_PAD_MS + 1] = False
            u = np.array([np.cos(np.radians(ang[tr])), np.sin(np.radians(ang[tr]))])
            a0, a1 = int(p_on[tr] + OPEN_LOOP_MS[0]), int(p_on[tr] + OPEN_LOOP_MS[1])
            if 0 <= a0 < a1 <= ev.shape[0]:
                w = ev[a0:a1][keep[a0:a1]]
                if len(w) >= 30:
                    v = np.nanmean(w, axis=0)
                    r['dir_err'] = float(wrap180(np.degrees(np.arctan2(v[C.EYE_V], v[C.EYE_H])) - ang[tr]))
                    r['open_loop_speed'] = float(np.hypot(*v))
            s0, s1 = int(p_on[tr] + STEADY_START_MS), int(t_off[tr]) if np.isfinite(t_off[tr]) else -1
            if 0 <= s0 < s1 <= ev.shape[0] and spd[tr] > 0:
                w = ev[s0:s1][keep[s0:s1]]
                if len(w) >= 100:
                    r['gain'] = float(np.nanmean(w @ u) / spd[tr])
        rows.append(r)
    df = pd.DataFrame(rows)
    lat = _col(tbl, 'pursuitLatency', n)
    df['latency_ms'] = np.where(np.isfinite(lat), lat, p_on - t_on)
    df['speed'] = spd
    df['jump'] = _col(tbl, 'jump', n)
    return df


def extract_session(path):
    m = LeanMat(path)
    try:
        sess = m.sess_name.replace('kendra_scrappy_', '')
        monkey = 'S' if 'scrappy' in path else 'Y'
        parts = []
        for blk in m.blocks():
            if blk.startswith('rfmp'):
                continue
            is_sac = blk.startswith(C.SACCADE_BLOCK_PREFIX)
            tbl = m.read_columns(blk)
            n = m.n_trials(blk)
            df = (saccade_rows if is_sac else pursuit_rows)(m, blk, tbl, n)
            df.insert(0, 'trial', np.arange(n))
            df.insert(0, 'block', blk)
            df.insert(0, 'task', 'saccade' if is_sac else 'pursuit')
            df.insert(0, 'monkey', monkey)
            df.insert(0, 'session', sess)
            df['result'] = tbl['result']
            df['angle'] = _col(tbl, 'angle', n)
            ts = np.asarray(tbl['time_sec'], float)
            df['t_sec'] = ts[:, 0] if ts.ndim == 2 else ts.ravel()
            parts.append(df)
        return pd.concat(parts, ignore_index=True)
    finally:
        m.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sessions', nargs='*')
    ap.add_argument('--skip-existing', action='store_true')
    a = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    paths = C.session_files()
    if a.sessions:
        paths = [p for p in paths if any(s in os.path.basename(p) for s in a.sessions)]
    for p in paths:
        name = os.path.basename(p).split('_g0-')[0].replace('kendra_scrappy_', '')
        out = os.path.join(OUT_DIR, f'{name}.csv')
        if a.skip_existing and os.path.exists(out):
            continue
        t0 = time.time()
        try:
            df = extract_session(p)
            df.to_csv(out, index=False)
            print(f'{name}: {len(df)} trials, {time.time() - t0:.0f} s', flush=True)
        except Exception:
            print(f'{name}: FAILED after {time.time() - t0:.0f} s', flush=True)
            traceback.print_exc()


if __name__ == '__main__':
    main()
