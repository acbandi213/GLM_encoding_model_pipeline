"""Shared cache, FEF: 10-ms spike counts of the direction (choice) neurons of one session around every task event,
cut from the raw spike trains, plus eye position / velocity on the same bins.

The stored derived files have 25-ms movement-locked bins only (target-locked bins exist for 4 of 48 probes), so the
counts are re-extracted from `sorting.spike_times` of the raw session file. Trials are the pipeline's trials (correct,
not truncated on either probe, left / right hemifield by the measured eye direction; rows of the session store) and
events come from the epochs files the pipeline uses, so trial k here is trial k of the store.

    X_<align>    (trials of that task, n, bins) uint8     counts in 10-ms bins; alignments in paths.FEF_ALIGN
    ix_<align>   (trials of that task,)                   index of each row into the pipeline trials of the session
    eye_<align>  (trials of that task, bins, 4) float32   horizontal / vertical eye position (deg) and velocity (deg/s),
                                                          mean over each bin; NaN where the bin is outside the trial record
    y, ctx, dir8, block, tsec, jump, angle, speed, delay, target_on_ms, go_cue_ms, move_onset_ms, latency_ms, target_side
    label, decode   boolean masks over pipeline trials: the canonical split (labels on A, readouts on B)
    X_move       (trials, n) float32                      the pipeline's decode window (store X: -50..+50 ms around movement onset)
    n_*          per neuron: orig (column of the concatenated-probes matrix), probe, unit, depth, the label-half
                 snCCGP / sn_within / cls / d1 / d2 / strength, snCCGP_dec / cls_dec, activity (label-half rate, Hz)

Checked on every session, exactly: the ten bins spanning [-50, +50) ms of the movement-aligned counts equal the pipeline's
decode-window matrix, and the ten bins spanning [-100, 0) ms of the target-aligned counts equal its pre-target matrix.
"""
from __future__ import annotations

import os
import time

import numpy as np

from analysis.adapted_methods.lib import paths as P
from analysis.adapted_methods.lib import labels as LB

FS = 30000.0
TRIAL_KEYS = ('trial_context', 'trial_block', 'trial_trial', 'trial_imec_sec', 'trial_target_on_ms', 'trial_move_onset_ms',
              'trial_go_cue_ms', 'trial_jump', 'trial_angle', 'trial_speed', 'trial_delay', 'trial_distance')


def epoch_file(probe_key):
    from fef import config as C
    sess, hemi = probe_key.rsplit('_', 1)
    name = sess if sess.startswith('Ya_') else f'kendra_scrappy_{sess}'
    return os.path.join(C.RESULTS_DIR, 'epochs', f'{name}_{hemi}.npz')


def raw_file(sid):
    import glob
    from fef import config as C
    hits = [p for p in sorted(glob.glob(os.path.join(C.SESSIONS_DIR, C.SESSION_GLOB))) if f'{sid}_g0' in os.path.basename(p)]
    assert len(hits) == 1, (sid, hits)
    return hits[0]


def _count(st, gp, n, t_start, n_bins):
    """Counts (n, n_bins) of the spikes (times st, neuron positions gp) in 10-ms bins from t_start (bin = [edge, next edge))."""
    edges = t_start + np.arange(n_bins + 1) * (P.BIN_MS / 1e3)
    return _count_edges(st, gp, n, edges)


def _count_edges(st, gp, n, edges):
    idx = np.searchsorted(st, edges)
    out = np.zeros((n, len(edges) - 1), np.int32)
    if idx[-1] > idx[0]:
        b = np.repeat(np.arange(len(edges) - 1), np.diff(idx))
        np.add.at(out, (gp[idx[0]:idx[-1]], b), 1)
    return out


def _eye_bins(sig, a_ms, n_bins):
    """Mean of a 1-kHz trace (n_ms, 2) in 10-ms bins starting a_ms after trial start; NaN outside the record."""
    out = np.full((n_bins, sig.shape[1]), np.nan, np.float32)
    a = int(round(a_ms)); spb = P.BIN_MS
    for b in range(n_bins):
        i, j = a + b * spb, a + (b + 1) * spb
        if i >= 0 and j <= len(sig):
            out[b] = sig[i:j].mean(0)
    return out


def build(sid, overwrite=False, eye=True):
    f = P.cache_file('fef', sid)
    if os.path.exists(f) and not overwrite:
        return dict(sid=sid, seconds=0.0, skipped=True)
    from fef import config as C
    from fef.io import open_session
    t_start = time.time()
    e = P.RSD.load('fef', sid, cache=False)
    rows = e['rows'].astype(int); cols = e['cand'][e['group']].astype(int); n = len(cols)
    probes = [str(p) for p in e['probes']]
    Z = [np.load(epoch_file(p), allow_pickle=True) for p in probes]
    n_units = [int(z['counts_saccade'].shape[1]) for z in Z]
    offs = np.r_[0, np.cumsum(n_units)]
    tr = {k[6:]: np.asarray(Z[0][k])[rows] for k in TRIAL_KEYS}
    ctx = tr['context'].astype(int)
    assert np.array_equal(ctx, e['ctx']) and np.allclose(tr['target_on_ms'], e['target_on_ms'], equal_nan=True) \
        and np.allclose(tr['move_onset_ms'], e['move_onset_ms'], equal_nan=True), f'{sid}: epochs rows differ from the store'
    n_probe = np.searchsorted(offs, cols, side='right') - 1
    n_unit = cols - offs[n_probe]
    depth = np.concatenate([np.asarray(z['unit_depth_um'], float) for z in Z])[cols] if all('unit_depth_um' in z.files for z in Z) else np.full(n, np.nan)

    t0 = tr['imec_sec'].astype(float)
    out = {}
    counts = {a: np.zeros((int((ctx == task).sum()), n, (hi - lo) // P.BIN_MS), np.uint8) for a, (task, _, lo, hi) in P.FEF_ALIGN.items()}
    eyes = {a: np.full((int((ctx == task).sum()), (hi - lo) // P.BIN_MS, 4), np.nan, np.float32) for a, (task, _, lo, hi) in P.FEF_ALIGN.items()}
    with open_session(raw_file(sid)) as m:
        labs = list(m.probe_labels)
        for pi, pk in enumerate(probes):
            hemi = pk.rsplit('_', 1)[1]
            mi = labs.index(hemi)
            assert int(m.n_units(mi)) == n_units[pi], f'{sid} {pk}: unit count differs from the epochs file'
            sel = np.flatnonzero(n_probe == pi)
            if not len(sel):
                continue
            st = m.sorting_field('spike_times', mi).ravel() / FS
            cl = m.sorting_field('spike_clusters', mi).ravel().astype(np.int64)
            lut = np.full(n_units[pi], -1, np.int64); lut[n_unit[sel]] = sel
            keep = (cl < n_units[pi]); pos = np.full(len(cl), -1, np.int64); pos[keep] = lut[cl[keep]]
            keep = pos >= 0
            st, gp = st[keep], pos[keep]
            for a, (task, field, lo, hi) in P.FEF_ALIGN.items():
                nb = (hi - lo) // P.BIN_MS
                for k, i in enumerate(np.flatnonzero(ctx == task)):
                    ev = tr[field][i]
                    if not (np.isfinite(ev) and np.isfinite(t0[i])):
                        continue
                    edges = t0[i] + (ev + lo + P.BIN_MS * np.arange(nb + 1)) / 1e3
                    c = _count_edges(st, gp, n, edges)
                    counts[a][k] += np.minimum(c, 255).astype(np.uint8)
        if eye:
            blocks = np.asarray(tr['block']).astype(str); tnum = tr['trial'].astype(int)
            for blk in np.unique(blocks):
                tbl = m.read_table(blk)
                for i in np.flatnonzero(blocks == blk):
                    ep = np.asarray(tbl['eyePos'][tnum[i]], float); ev_ = np.asarray(tbl['eyeVel'][tnum[i]], float)
                    if ep.ndim != 2 or ev_.ndim != 2:
                        continue
                    if ep.shape[0] == 2 and ep.shape[1] != 2:
                        ep, ev_ = ep.T, ev_.T
                    sig = np.column_stack([ep[:, C.EYE_H], ep[:, C.EYE_V], ev_[:, C.EYE_H], ev_[:, C.EYE_V]])
                    for a, (task, field, lo, hi) in P.FEF_ALIGN.items():
                        if ctx[i] != task or not np.isfinite(tr[field][i]):
                            continue
                        k = int(np.searchsorted(np.flatnonzero(ctx == task), i))
                        eyes[a][k] = _eye_bins(sig, tr[field][i] + lo, (hi - lo) // P.BIN_MS)

    # exact checks against the pipeline's matrices
    Xg = e['X'][:, e['group']]; Xpre = e['Xpre'][:, e['group']]
    chk = {}
    for a, ref, w in (('sac_move', Xg, (-50, 50)), ('pur_move', Xg, (-50, 50)), ('sac_targ', Xpre, (-100, 0)), ('pur_targ', Xpre, (-100, 0))):
        task, _, lo, hi = P.FEF_ALIGN[a]
        b0, b1 = (w[0] - lo) // P.BIN_MS, (w[1] - lo) // P.BIN_MS
        got = counts[a][:, :, b0:b1].astype(np.int64).sum(2)
        chk[f'maxdiff_{a}'] = int(np.abs(got - ref[ctx == task]).max()) if got.size else 0
    bad = {k: v for k, v in chk.items() if v != 0}
    if bad:
        raise RuntimeError(f'{sid}: binned counts differ from the pipeline matrices: {bad}')

    y = e['y'].astype(int)
    jump = tr['jump'].astype(float)
    target_side = np.where((ctx == 2) & (jump < 0), 1 - y, y).astype(int)        # where the target appears (step side in pursuit)
    latency = np.where(ctx == 1, tr['move_onset_ms'] - tr['go_cue_ms'], tr['move_onset_ms'] - tr['target_on_ms'])
    A, B = LB.halves(y, ctx)
    lab = LB.session_labels('fef', sid, n)
    act = LB.activity(Xg.astype(float) * 10.0, y, ctx, A)                          # spikes in 100 ms -> Hz
    for a in P.FEF_ALIGN:
        out[f'X_{a}'] = counts[a]; out[f'ix_{a}'] = np.flatnonzero(ctx == P.FEF_ALIGN[a][0]); out[f'eye_{a}'] = eyes[a]
    out.update(y=y, ctx=ctx, dir8=e['dir8'].astype(int), block=e['block'].astype(int), block_name=np.asarray(tr['block']).astype(str),
               tsec=t0, jump=jump, angle=tr['angle'].astype(float), speed=tr['speed'].astype(float), delay=tr['delay'].astype(float),
               target_on_ms=tr['target_on_ms'].astype(float), go_cue_ms=tr['go_cue_ms'].astype(float),
               move_onset_ms=tr['move_onset_ms'].astype(float), latency_ms=latency.astype(float), target_side=target_side,
               rows=rows, label=A, decode=B, X_move=np.asarray(Xg, np.float32), n_orig=cols, n_probe=n_probe.astype(int),
               n_unit=n_unit.astype(int), n_depth=depth, n_activity=act.astype(np.float32), probes=np.array(probes),
               animal=str(e['animal']), sid=sid, has_eye=bool(eye), **{f'n_{k}': v for k, v in lab.items()})
    os.makedirs(P.CACHE, exist_ok=True)
    np.savez(f, **out)
    sat = {a: int((counts[a] == 255).sum()) for a in counts}
    return dict(sid=sid, seconds=time.time() - t_start, skipped=False, trials=len(rows), n=n, n_sac=int((ctx == 1).sum()),
                n_pur=int((ctx == 2).sum()), saturated_bins=int(sum(sat.values())), **chk)
