"""AM5 — does choice selectivity appear earlier in TD neurons than in TI neurons, inside one task?

The simplest form of the timing question of AM4, asked neuron by neuron and without a readout. Inside one task TD and
TI neurons can serve the same purpose (both tell left from right); they differ only in what they do in the other task.
If task-specific choice information comes first, the left / right difference should appear earlier in TD neurons.

Per session, per task, on the DECODE half of the trials (TD / TI and each neuron's preferred side come from the label half):

  selectivity   s_i(t) = [mean activity on the neuron's preferred side - mean on the other side] at every time step, in
                units of the neuron's own SD (one z-score per neuron over the decode-half trials and time steps of the
                task). Preferred side = sign of the label-half d' of that task in the choice epoch, so s is positive
                when the neuron does on these trials what it did on the others, and averages to 0 without selectivity.
  group curve   mean of s_i(t) over the TD neurons, and over the TI neurons, of the session.
  latency       time at which a curve reaches HALF of its peak (base = its mean before the event), taken as the start
                of the last continuous stretch above half that runs up to the peak. It depends on the shape of the
                curve, not on its height, so a stronger signal is not "earlier" for that reason alone.
  valid         a session and task enter only if the TD curve and the TI curve both peak above the 95th percentile of
                the peaks of N_SHUF label-shuffled curves (sides shuffled once per shuffle, inside the task).

Sets compared (latency of TD minus latency of TI; negative = TD earlier):
  equal   PRIMARY. n = min(n_TD, n_TI) neurons drawn from each tail (N_DRAWS draws, latency averaged), so both curves
          are averages over the same number of neurons.
  full    every TD and every TI neuron of the session.
  pairs   TI-TD pairs matched for label-half tuning strength (within 0.1 d'; am4.tuning_pairs), sessions with >= 6 pairs.
  split   two random halves of the TI neurons (N_DRAWS splits): the same ensemble, so the difference must be 0.
  neuron  each neuron's own latency (curve smoothed over SMOOTH steps; neurons whose peak beats their own shuffle peaks);
          the session value is the median over the qualifying neurons of a tail (>= MIN_NEURON of them).

Two further descriptions of the same curves (added after the first look at the average curves showed that the two sets
start together but then differ in shape; the half-peak time mixes the two):
  onset   'start': the first time after the event at which a curve is above the 95th percentile of its label-shuffled
          versions (at that time step) and stays there for two window widths. It depends on signal strength, so it is
          read on the tuning-matched pairs and beside the equal-size sets.
  early / late   mean selectivity of a set in an early window (mouse: first second after cue onset; macaque: 50-150 ms
          after target onset) and in a late window (mouse: 3.4-4.4 s; macaque: 250-375 ms). late / early says how much
          the signal grows (mouse) or how much of it is left (macaque); it is computed on the session means.

Other measures, same sets: 'cv' = selectivity with a time-specific sign (sign from one random half of the trials applied
to the other half, both ways; positive whenever the neuron prefers either side reliably at that time), and 'activity' =
the response itself (trial-mean activity minus its level before the event, signed by the label-half response), i.e.
"does the neuron respond earlier", regardless of side.

Alignments: 'event' (PRIMARY: mouse cue onset; macaque target onset, target-motion onset in pursuit) and 'move' (mouse
turn onset; macaque movement onset; base = 0 because there is no period before the signal on that axis).
Time steps: mouse 200-ms windows stepped 67 ms; macaque 50-ms windows stepped 10 ms.

Seeds: subsets.rng_for(tag, sid, 5, salt): 1 draws, 2 TI halves, 3 label shuffles, 4 trial halves of 'cv'.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from analysis.adapted_methods.lib import paths as P
from analysis.adapted_methods.lib import am4 as A4, cache as CA, stats as SS, subsets as SU, timeres as TR

AM, K = 'am5', 5
ALIGN = {'mouse': {'event': ('cue', 'cue'), 'move': ('turn', 'turn')}, 'fef': {'event': ('sac_targ', 'pur_targ'), 'move': ('sac_move', 'pur_move')}}
WIN = {'mouse': (P.WIN_F, P.STEP_F), 'fef': (50, 10)}
HALF_W = {'mouse': P.WIN_F / P.FS / 2, 'fef': 0.025}
SMOOTH = {'mouse': 5, 'fef': 5}                 # steps of the boxcar applied to single-neuron curves
MEASURES = ('sel', 'cv', 'act')
N_DRAWS, N_SHUF, N_CV = 20, 100, 10
MIN_PAIRS, MIN_NEURON = 6, 5
SALT = dict(draws=1, split=2, shuffle=3, cv=4)
NAN = float('nan')
HOLD = {'mouse': 6, 'fef': 10}                  # steps a curve must stay above its shuffle level (two window widths)
EARLY = {'mouse': (0.0, 1.0), 'fef': (0.05, 0.15)}       # s after the event: the first second / the first response
LATE = {'mouse': (3.4, 4.4), 'fef': (0.25, 0.375)}       # the last second before the window ends / the late part


def first_above(t, y, thr, search, hold):
    """First searched time at which y exceeds thr and stays above it for `hold` consecutive steps (NaN if never)."""
    ab = (y > thr) & search
    run = 0
    for i in range(len(t)):
        run = run + 1 if ab[i] else 0
        if run >= hold:
            return float(t[i - hold + 1])
    return NAN


def half_time(t, y, base, search):
    """Time at which y reaches half of its peak inside `search` (boolean mask over t): the start of the last continuous
    stretch above half that runs up to the peak, with linear interpolation. Returns (time, peak, time of peak, at_start);
    time is NaN when the peak is not above base; at_start = the curve is above half from the first searched step."""
    idx = np.flatnonzero(search)
    seg = y[idx]
    if not np.isfinite(seg).all():
        return NAN, NAN, NAN, False
    ip = int(np.argmax(seg)); peak = float(seg[ip])
    if not peak > base:
        return NAN, peak, float(t[idx[ip]]), False
    half = base + 0.5 * (peak - base)
    j = ip
    while j - 1 >= 0 and seg[j - 1] >= half:
        j -= 1
    if j == 0:
        return float(t[idx[0]]), peak, float(t[idx[ip]]), True
    a, b = seg[j - 1], seg[j]
    return float(t[idx[j - 1]] + (half - a) / (b - a) * (t[idx[j]] - t[idx[j - 1]])), peak, float(t[idx[ip]]), False


def _boxcar(Y, k):
    """Running mean over k steps along the last axis (edges: the mean of the steps available)."""
    if k <= 1:
        return Y
    pad = k // 2
    c = np.cumsum(np.concatenate([np.zeros(Y.shape[:-1] + (1,)), Y], -1), -1)
    n = Y.shape[-1]; lo = np.clip(np.arange(n) - pad, 0, n); hi = np.clip(np.arange(n) + pad + 1, 0, n)
    return (c[..., hi] - c[..., lo]) / (hi - lo)


def _diff(Z, y):
    return Z[y == 1].mean(0) - Z[y == 0].mean(0)


def _curves(Z, y, sgn, rng):
    """Per-neuron curves (n, B) of the three measures on the decode-half trials Z (trials, n, B), sides y."""
    sel = sgn[:, None] * _diff(Z, y)
    cv = np.zeros_like(sel)
    for _ in range(N_CV):                                            # sign from one half of the trials, size from the other
        a = np.zeros(len(y), bool)
        for k in (0, 1):
            i = rng.permutation(np.flatnonzero(y == k)); a[i[:len(i) // 2]] = True
        da, db = _diff(Z[a], y[a]), _diff(Z[~a], y[~a])
        cv += 0.5 * (np.sign(da) * db + np.sign(db) * da)
    return sel, cv / N_CV


def _latencies(t, Y, base_mask, search, tag, base0):
    """Half-peak latency of every row of Y (..., B)."""
    out = np.full(Y.shape[:-1], NAN); pk = np.full(Y.shape[:-1], NAN)
    for i in np.ndindex(*Y.shape[:-1]):
        base = 0.0 if base0 else float(Y[i][base_mask].mean())
        out[i], pk[i], _, _ = half_time(t, Y[i], base, search)
    return out, pk


def session(tag, sid):
    t0 = time.time()
    c = CA.load(tag, sid, memo=False)
    ti, td, _ = SU.classes(c); n = min(len(ti), len(td))
    rows, nrows, curves = [], [], {}
    out = dict(tag=tag, sid=sid, animal=c['animal'], n_TI=len(ti), n_TD=len(td))
    if n < P.MIN_UNITS:
        return dict(out, skipped=f'fewer than {P.MIN_UNITS} TI or TD neurons', seconds=time.time() - t0), rows, nrows, curves
    pti, ptd = A4.tuning_pairs(c)
    rd, rs, rsh, rcv = (SU.rng_for(tag, sid, K, SALT[k]) for k in ('draws', 'split', 'shuffle', 'cv'))
    draws = dict(TD=np.stack([td if len(td) == n else rd.choice(td, n, replace=False) for _ in range(N_DRAWS)]),
                 TI=np.stack([ti if len(ti) == n else rd.choice(ti, n, replace=False) for _ in range(N_DRAWS)]))
    splits = [rs.permutation(ti) for _ in range(N_DRAWS)]; h = len(ti) // 2
    for kind in ('event', 'move'):
        for task in (1, 2):
            align = ALIGN[tag][kind][task - 1]
            X, t, ix, _ = CA.aligned(c, align, win=WIN[tag][0], step=WIN[tag][1])
            m_dec = (c['ctx'][ix] == task) & c['decode'][ix]; m_lab = (c['ctx'][ix] == task) & c['label'][ix]
            y = c['y'][ix][m_dec].astype(int)
            key = dict(tag=tag, sid=sid, animal=c['animal'], task=task, kind=kind)
            if not TR.floor_ok(y):
                rows.append(dict(key, set='-', measure='-', note='fewer than 8 decode-half trials on one side')); continue
            Xd = X[m_dec].astype(float)
            mu = Xd.mean((0, 2), keepdims=True); sd = Xd.std((0, 2), keepdims=True); sd = np.where(sd == 0, 1.0, sd)
            Z = (Xd - mu) / sd
            sgn = np.sign(c['n_d1'] if task == 1 else c['n_d2']).astype(float)
            pre = (t + HALF_W[tag]) <= 1e-9                       # windows that end at or before the event
            search = (t - HALF_W[tag]) >= -1e-9 if kind == 'event' else np.ones(len(t), bool)
            base0 = kind == 'move'
            sel, cv = _curves(Z, y, sgn, rcv)
            # response: trial mean minus its level before the event, signed by the label-half response
            Zl = (X[m_lab].astype(float) - mu) / sd
            if kind == 'event' and len(Zl):
                rl = Zl.mean(0); sg_act = np.sign(rl[:, search].mean(1) - rl[:, pre].mean(1))
                rdv = Z.mean(0); act = sg_act[:, None] * (rdv - rdv[:, pre].mean(1, keepdims=True))
            else:
                act = np.full_like(sel, np.nan)
            M = dict(sel=sel, cv=cv, act=act)
            # label-shuffle null of the group curves (sides shuffled inside the task)
            perms = np.stack([rsh.permutation(len(y)) for _ in range(N_SHUF)])
            D_sh = np.stack([_diff(Z, y[p]) for p in perms]) * sgn[None, :, None]                      # (shuffles, n, B)
            pk_null = {g: np.percentile(D_sh[:, idx].mean(1)[:, search].max(1), 95) for g, idx in (('TD', td), ('TI', ti))}
            pk_obs = {g: float(sel[idx].mean(0)[search].max()) for g, idx in (('TD', td), ('TI', ti))}
            valid = all(pk_obs[g] > pk_null[g] for g in ('TD', 'TI'))
            for name, Y in M.items():
                if not np.isfinite(Y).all():
                    continue
                g_full = {g: Y[idx].mean(0) for g, idx in (('TD', td), ('TI', ti))}
                curves[f'{kind}__{task}__{name}'] = np.stack([g_full['TD'], g_full['TI']]).astype(np.float32)
                curves[f'{kind}__{task}__t'] = t
                sets = dict(full=(g_full['TD'][None], g_full['TI'][None]),
                            equal=(Y[draws['TD']].mean(1), Y[draws['TI']].mean(1)),
                            split=(np.stack([Y[s[:h]].mean(0) for s in splits]), np.stack([Y[s[h:]].mean(0) for s in splits])))
                if len(pti) >= MIN_PAIRS:
                    sets['pairs'] = (Y[ptd].mean(0)[None], Y[pti].mean(0)[None])
                if name == 'sel' and kind == 'event':             # start above the shuffle level; early and late windows
                    idx_sets = dict(full=([td], [ti]), equal=(list(draws['TD']), list(draws['TI'])))
                    if len(pti) >= MIN_PAIRS:
                        idx_sets['pairs'] = ([ptd], [pti])
                    we = (t >= EARLY[tag][0]) & (t < EARLY[tag][1]); wl = (t >= LATE[tag][0]) & (t <= LATE[tag][1])
                    for sname, (ia, ib) in idx_sets.items():
                        on = []
                        for group in (ia, ib):
                            o = [first_above(t, Y[g].mean(0), np.percentile(D_sh[:, g].mean(1), 95, axis=0), search, HOLD[tag]) for g in group]
                            on.append((float(np.nanmean(o)) if np.isfinite(o).any() else NAN, float(np.mean(np.isfinite(o)))))
                        ya, yb = np.mean([Y[g].mean(0) for g in ia], 0), np.mean([Y[g].mean(0) for g in ib], 0)
                        rows.append(dict(key, set=sname, measure='onset', lat_a=on[0][0], lat_b=on[1][0], frac_a=on[0][1], frac_b=on[1][1],
                                         early_a=float(ya[we].mean()), late_a=float(ya[wl].mean()), early_b=float(yb[we].mean()), late_b=float(yb[wl].mean()),
                                         valid=bool(valid), n_trials=int(len(y)), n_left=int((y == 0).sum()), n_right=int((y == 1).sum())))
                for sname, (Ya, Yb) in sets.items():
                    (la, pa), (lb, pb) = _latencies(t, Ya, pre, search, tag, base0), _latencies(t, Yb, pre, search, tag, base0)
                    rows.append(dict(key, set=sname, measure=name, lat_a=float(np.nanmean(la)) if np.isfinite(la).any() else NAN,
                                     lat_b=float(np.nanmean(lb)) if np.isfinite(lb).any() else NAN, peak_a=float(np.nanmean(pa)), peak_b=float(np.nanmean(pb)),
                                     n_a=int(dict(full=len(td), pairs=len(ptd), split=h, equal=n)[sname]),
                                     n_b=int(dict(full=len(ti), pairs=len(pti), split=len(ti) - h, equal=n)[sname]),
                                     valid=bool(valid), n_trials=int(len(y)), n_left=int((y == 0).sum()), n_right=int((y == 1).sum())))
            # single neurons: latency of each TD / TI neuron whose smoothed selectivity peak beats its own shuffle peaks
            S = _boxcar(sel, SMOOTH[tag]); S_sh = _boxcar(D_sh, SMOOTH[tag])
            thr = np.percentile(S_sh[:, :, search].max(2), 95, axis=0)
            lat, pk = _latencies(t, S, pre, search, tag, base0)
            for g, idx in (('TD', td), ('TI', ti)):
                for i in idx:
                    nrows.append(dict(key, set=g, pos=int(i), peak=float(pk[i]), thr=float(thr[i]), qualifies=bool(pk[i] > thr[i]),
                                      latency=float(lat[i]), snCCGP=float(c['n_snCCGP'][i]), strength=float(c['n_strength'][i])))
    return dict(out, n_equal=n, n_pairs=int(len(pti)), seconds=time.time() - t0), rows, nrows, curves


def checkpoint(tag, sid):
    return P.scratch(AM, tag, sid + '.joblib')


def session_job(tag, sid, overwrite=False):
    import joblib
    f = checkpoint(tag, sid)
    if os.path.exists(f) and not overwrite:
        return joblib.load(f)
    r = session(tag, sid)
    joblib.dump(r, f, compress=3)
    return r


def compute(n_jobs=P.N_JOBS, overwrite=False):
    jobs = [(t, s) for t in P.SPECIES for s in P.sessions(t)]
    return Parallel(n_jobs=min(n_jobs, len(jobs)), backend='loky')(delayed(session_job)(t, s, overwrite) for t, s in jobs)


# ═══ statistics ══════════════════════════════════════════════════════════════════════════════════════════════════════
LABEL = dict(onset='start of choice selectivity (first time above its shuffled level)', sel='choice selectivity (preferred minus other side)', cv='choice selectivity, sign free at every time step',
             act='response (activity relative to before the event)')
SET_LABEL = dict(equal='equal numbers of TD and TI neurons', full='all TD and all TI neurons', pairs='TD-TI pairs matched for tuning strength',
                 split='two halves of the TI neurons (must be 0)', neuron='single neurons, session median')


def session_table(R, N):
    """One row per (session, kind, measure, set): latency of a (TD) and b (TI) averaged over the tasks that are valid."""
    R = R[R.set != '-']
    Rw = R
    R = R[R.valid & R.lat_a.notna() & R.lat_b.notna()]
    S = R.groupby(['tag', 'sid', 'animal', 'kind', 'measure', 'set'], as_index=False).agg(a=('lat_a', 'mean'), b=('lat_b', 'mean'), n_tasks=('task', 'size'))
    if 'early_a' in Rw:                                               # early / late windows: every session with the trial floor
        W = Rw[Rw.measure == 'onset'].groupby(['tag', 'sid', 'animal', 'kind', 'set'], as_index=False)[['early_a', 'late_a', 'early_b', 'late_b']].mean()
        S = S.merge(W.assign(measure='onset'), on=['tag', 'sid', 'animal', 'kind', 'set', 'measure'], how='outer')
    if len(N):
        q = N[N.qualifies & N.latency.notna()]
        g = q.groupby(['tag', 'sid', 'animal', 'kind', 'task', 'set']).latency.agg(['median', 'size']).reset_index()
        g = g[g['size'] >= MIN_NEURON].pivot_table(index=['tag', 'sid', 'animal', 'kind', 'task'], columns='set', values='median').dropna().reset_index()
        if len(g):
            g = g.groupby(['tag', 'sid', 'animal', 'kind'], as_index=False).agg(a=('TD', 'mean'), b=('TI', 'mean'), n_tasks=('task', 'size'))
            S = pd.concat([S, g.assign(measure='sel', set='neuron')], ignore_index=True)
    return S


def tests(S):
    rows = []
    for (tag, kind, measure, sname), d in S.dropna(subset=['a', 'b']).groupby(['tag', 'kind', 'measure', 'set'], sort=False):
        r = SS.paired(d.rename(columns={'a': 'TD', 'b': 'TI'}), 'TD', 'TI', label=f'{LABEL[measure]}; {SET_LABEL[sname]}', sign=-1)
        prim = kind == 'event' and measure == 'sel' and sname == 'equal'
        rows.append(dict(id=f'{kind}.{measure}.{sname}', primary=prim, species=P.SPECIES_LABEL[tag], tag=tag, kind=kind, measure=measure, set=sname,
                         unit='s', **{k: r[k] for k in ('test', 'n', 'mean_a', 'mean_b', 'effect', 'ci_lo', 'ci_hi', 'p', 'frac_sessions', 'n_animals', 'per_animal')}))
    T = pd.DataFrame(rows)
    return T.sort_values(['primary', 'tag'], ascending=[False, True], kind='stable').reset_index(drop=True) if len(T) else T


def ratio_tests(S, n_boot=5000, seed=0):
    """late / early of the session-mean selectivity, per set of neurons, with a hierarchical bootstrap (animals, then
    sessions; with two animals sessions are resampled inside each). Returns one row per species and neuron set."""
    rows = []
    for (tag, sname), d in S[(S.measure == 'onset') & (S.kind == 'event')].dropna(subset=['early_a', 'late_a', 'early_b', 'late_b']).groupby(['tag', 'set'], sort=False):
        V = d[['early_a', 'late_a', 'early_b', 'late_b']].to_numpy(); an = d.animal.to_numpy(); ids = np.unique(an)
        groups = [np.flatnonzero(an == i) for i in ids]
        rng = np.random.default_rng([P.SEED, 79, seed, P.TAG_CODE[tag]])

        def stat(M):
            m = M.mean(0)
            return np.array([m[1] / m[0], m[3] / m[2], np.log(m[1] / m[0]) - np.log(m[3] / m[2])]) if (m > 0).all() else np.full(3, np.nan)
        obs = stat(V); B = np.empty((n_boot, 3))
        for b in range(n_boot):
            pick = rng.integers(0, len(ids), len(ids)) if len(ids) >= 3 else np.arange(len(ids))
            B[b] = stat(V[np.concatenate([groups[i][rng.integers(0, len(groups[i]), len(groups[i]))] for i in pick])])
        lo, hi = np.nanpercentile(B, [2.5, 97.5], axis=0)
        m = V.mean(0)
        rows.append(dict(species=P.SPECIES_LABEL[tag], tag=tag, set=sname, n=len(d), early_TD=m[0], late_TD=m[1], early_TI=m[2], late_TI=m[3],
                         ratio_TD=obs[0], ratio_TD_lo=lo[0], ratio_TD_hi=hi[0], ratio_TI=obs[1], ratio_TI_lo=lo[1], ratio_TI_hi=hi[1],
                         log_ratio_diff=obs[2], diff_lo=lo[2], diff_hi=hi[2]))
    return pd.DataFrame(rows)


def collect():
    import joblib
    info, R, N, C = [], [], [], {}
    for tag in P.SPECIES:
        for sid in P.sessions(tag):
            f = checkpoint(tag, sid)
            if not os.path.exists(f):
                continue
            o, rows, nrows, curves = joblib.load(f)
            info.append(o); R += rows; N += nrows
            for k, v in curves.items():
                C[f'{tag}__{sid}__{k}'] = v
    return pd.DataFrame(info), pd.DataFrame(R), pd.DataFrame(N), C


def stats():
    I, R, N, C = collect()
    S = session_table(R, N); T = tests(S)
    I.to_csv(P.results(AM, 'sessions.csv'), index=False); R.to_csv(P.results(AM, 'latencies_by_task.csv'), index=False)
    S.to_csv(P.results(AM, 'latencies.csv'), index=False); T.to_csv(P.results(AM, 'tests.csv'), index=False)
    ratio_tests(S).to_csv(P.results(AM, 'early_late.csv'), index=False)
    N.to_csv(P.results(AM, 'neurons.csv.gz'), index=False)
    # session-stacked group curves (mean over the two tasks, on the time steps both tasks share)
    out = {}
    for tag in P.SPECIES:
        sids = [s for s in I[I.tag == tag].sid if f'{tag}__{s}__event__1__sel' in C or f'{tag}__{s}__event__2__sel' in C]
        out[f'{tag}__sids'] = np.array(sids)
        for kind in ('event', 'move'):
            for name in MEASURES:
                per = []
                tref = None
                for s in sids:
                    cur = []
                    for task in (1, 2):
                        k = f'{tag}__{s}__{kind}__{task}__{name}'
                        if k in C:
                            cur.append((C[f'{tag}__{s}__{kind}__{task}__t'], C[k]))
                    if not cur:
                        per.append(None); continue
                    tc = cur[0][0]
                    for tt, _ in cur[1:]:
                        tc = tc[np.isin(np.round(tc, 6), np.round(tt, 6))]
                    per.append((tc, np.mean([y[:, np.isin(np.round(tt, 6), np.round(tc, 6))] for tt, y in cur], axis=0)))
                    tref = tc if tref is None or len(tc) < len(tref) else tref
                if tref is None:
                    continue
                Y = np.full((len(sids), 2, len(tref)), np.nan, np.float32)
                for i, p in enumerate(per):
                    if p is not None:
                        Y[i] = p[1][:, np.isin(np.round(p[0], 6), np.round(tref, 6))]
                out[f'{tag}__{kind}__{name}'] = Y; out[f'{tag}__{kind}__t'] = tref
    np.savez(P.results(AM, 'curves.npz'), **out)
    return T
