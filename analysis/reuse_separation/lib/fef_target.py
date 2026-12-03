"""Target-onset-locked binned spike counts for FEF (the stored binned epochs are movement-locked only).

Same extraction as NHP_FEF/FEF_v2/scripts/wp1b_extract_binned.py — same blocks, same correct-trial filter, same
finite-t0-and-target skip, so row i is the same trial as row i of the epochs npz — with the anchor moved from movement
onset to target onset (TARG_ON in the saccade task, PURSUIT_TARG_ON in the pursuit task): 25-ms bins from -400 to +600 ms.

Verified per probe against the stored epochs file: the four bins spanning [-100, 0) ms must sum to `counts_baseline`
(the pipeline's -100..0 ms pre-target window) for every trial and unit; the run aborts on any mismatch.

Raw session files are read-only; output goes to ~/scratch/reuse_separation/fef_target_binned/<session>_<probe>.npz.
"""
from __future__ import annotations

import glob
import os
import sys
import time

import numpy as np

from analysis.reuse_separation.lib import paths as P

FEF_V2 = os.path.join(P.ROOT, 'NHP_FEF', 'FEF_v2')
if FEF_V2 not in sys.path:
    sys.path.insert(0, FEF_V2)

OUT = os.path.join(P.SCRATCH, 'fef_target_binned')
FS = 30000.0
BIN_MS = 25.0
WIN_MS = (-400.0, 600.0)
EDGES_MS = np.arange(WIN_MS[0], WIN_MS[1] + BIN_MS, BIN_MS)        # 41 edges, 40 bins
N_BINS = len(EDGES_MS) - 1


def _extract_probe(m, C, _scalar_col, spike_s, clu, n_units):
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
        for tr in np.flatnonzero(ok):
            if not (np.isfinite(t0[tr]) and np.isfinite(targ[tr])):
                continue
            edges_s = t0[tr] + (targ[tr] + EDGES_MS) / 1e3
            idx = np.searchsorted(spike_s, edges_s)
            c = np.zeros((n_units, N_BINS), np.int16)
            for b in range(N_BINS):
                if idx[b + 1] > idx[b]:
                    c[:, b] = np.bincount(clu[idx[b]:idx[b + 1]].astype(np.int64), minlength=n_units)[:n_units].astype(np.int16)
            out.append(c)
    return np.stack(out) if out else np.zeros((0, n_units, N_BINS), np.int16)


def extract_session(path, overwrite=False):
    """One raw session file -> one npz per probe. Returns [(name, seconds, n_trials, n_units, max |bins - baseline|)]."""
    from fef import config as C
    from fef.io import open_session
    from fef.io.convert import _scalar_col
    epochdir = os.path.join(C.RESULTS_DIR, 'epochs')
    os.makedirs(OUT, exist_ok=True)
    res = []
    with open_session(path) as m:
        for pi, lab in enumerate(m.probe_labels):
            out = os.path.join(OUT, f'{m.sess_name}_{lab}.npz')
            if os.path.exists(out) and not overwrite:
                res.append((f'{m.sess_name}_{lab}', 0.0, -1, -1, 0)); continue
            t0 = time.time()
            st = m.sorting_field('spike_times', pi).ravel() / FS
            cl = m.sorting_field('spike_clusters', pi).ravel().astype(np.int64)
            n_units = int(m.n_units(pi))
            binned = _extract_probe(m, C, _scalar_col, st, cl, n_units)
            ep = np.load(os.path.join(epochdir, f'{m.sess_name}_{lab}.npz'), allow_pickle=True)
            if binned.shape[0] != len(ep['trial_context']):
                raise RuntimeError(f'TRIAL MISMATCH {m.sess_name} {lab}: {binned.shape[0]} vs {len(ep["trial_context"])}')
            b0, b1 = int((-100 - WIN_MS[0]) / BIN_MS), int((0 - WIN_MS[0]) / BIN_MS)
            got = binned[:, :, b0:b1].astype(np.int64).sum(2); ref = ep['counts_baseline'].astype(np.int64)
            diff = int(np.abs(got - ref).max()) if got.size else 0
            if diff != 0:
                raise RuntimeError(f'COUNT MISMATCH {m.sess_name} {lab}: max |bins - counts_baseline| = {diff}')
            np.savez_compressed(out, counts_targ_binned=binned, bin_edges_ms=EDGES_MS, n_units=n_units, probe=lab, sess_name=m.sess_name)
            res.append((f'{m.sess_name}_{lab}', time.time() - t0, binned.shape[0], n_units, diff))
    return res


def session_files():
    from fef import config as C
    return sorted(glob.glob(os.path.join(C.SESSIONS_DIR, C.SESSION_GLOB)))


def path_for(sess):
    """Raw file of a session id as used in the store ('0136a', 'Ya_250619_s412')."""
    hits = [p for p in session_files() if f'{sess}_g0' in os.path.basename(p)]
    assert len(hits) == 1, (sess, hits)
    return hits[0]


def load(probe_key):
    """probe_key as in the epochs folder ('kendra_scrappy_0136a_lFEF', 'Ya_250619_s412_lFEF')."""
    z = np.load(os.path.join(OUT, f'{probe_key}.npz'), allow_pickle=True)
    return z['counts_targ_binned'], z['bin_edges_ms']
