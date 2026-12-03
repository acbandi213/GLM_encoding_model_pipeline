"""AM2 — cross-temporal, cross-task decoding (Tafazoli 2025 Fig. 2e,h; Osako 2026 Fig. 3): computation and statistics.

Everything is computed per session on the DECODE half (TI / TD are the label-half quartile tails of snCCGP), with the
pipeline readout (class-mean difference, unit norm, midpoint threshold; lib/readout.py), one readout per train bin scored
on every test bin. No readout is refitted for a null: significance is a sign-flip cluster-mass test across sessions.

Score. Every accuracy is computed twice from the same predictions:
    balanced accuracy   the mean of the accuracy on right-choice trials and on left-choice trials. This is the number
                        called "accuracy" in every figure, test against 0.5 and cluster test. Reason: with unequal side
                        counts the midpoint threshold lies on the minority side of the grand mean, so the readout calls the
                        majority side more often and the plain accuracy of a label-shuffled readout exceeds 0.5 (mouse:
                        0.64 within task in a smoke session with 24% right-choice trials). Balanced accuracy has chance
                        0.5 for any side counts and any bias of the predictions.
    plain accuracy      the pipeline's score (cd_decode), kept beside it: 'plain__' maps in the checkpoints,
                        'mean_plain__' session-mean maps, '<column>_plain' in the tables and '<id>.plain' rows of
                        tests.csv (primary tests and decode-window numbers). With equal side counts the two coincide.

1. Cross-temporal maps, for every alignment pair of timeres.ALIGN_PAIRS (task-1 alignment, task-2 alignment):
       w1, w2      within-task accuracy: 5-fold cross-validated, train at t, test at t' on held-out trials of the task
       a12, a21    across-task accuracy (transfer): the readout trained on all trials of one task at t is applied
                   unchanged to all trials of the other task at t' (rows = train bin, columns = test bin)
   Neuron sets: 'full' = all choice neurons (sessions with >= 12); 'TI', 'TD', 'random' = n = min(n_TI, n_TD) neurons
   (sessions with n >= 6), mean over the first 20 draws (fold seed 42 + draw index).
   Baseline handling: 'ztask' (primary) = every neuron z-scored within its task at every bin = the pipeline's convention
   and Tafazoli's per-task mean subtraction; 'zfixed' (secondary, 'full' only) = one mean and SD per neuron over both
   tasks and all bins: the readout is applied truly unchanged. The fixed scale keeps the task baseline AND the
   time-varying mean response, so zfixed - ztask isolates what the per-task z-score removes (task baseline or drift) only
   where train and test bins match. That difference is therefore tested on the map diagonal ('diag__zfixed-ztask', pairs
   whose two alignments are the same kind of event) and at the decode-window entry, not on the whole map.
   Derived per session: transfer to the decode window as a function of train time ('curve'), and the decode-window
   entry of every map (mouse: bins inside -2..-1 s before the turn anchor, same train and test bin; FEF: the +-50 ms bin).

2. Macaque FEF targeted tests: a fixed-window readout trained on saccade trials (window response z-scored per neuron
   over the saccade decode-half trials) and applied to pursuit trials (z-scored per neuron, per bin, over the pursuit
   trials that enter the test). Scored against the movement hemifield and against the target (step) side, on all pursuit
   trials, on backward-step trials (target side = 1 - hemifield) and on forward-step trials (target side = hemifield;
   Monkey S only). Neuron sets: full, TI, TD, random, tuning-matched to TD (20 draws for time courses, 50 for windows).
       T1  target position   train: saccade visual epoch (50-200 ms after target onset)
                             test: pursuit time course from target-motion onset; window 50-120 ms after motion onset;
                             both on trials with pursuit latency > 120 ms (primary) and on all latencies
       T2  direction plan    train: saccade delay epoch (last 300 ms before the go cue)
                             test: pursuit time course around pursuit onset; window -50..+50 ms
       T3  movement          train: saccade movement epoch (+-50 ms around saccade onset)
                             test: both pursuit time courses; window -50..+50 ms around pursuit onset (the existing transfer)

3. Mouse summary: within-task accuracy, across-task accuracy, their difference and the cosine between the coding
   directions of the two tasks in the early cue window (0-1 s after cue onset) and in the decode window (-2..-1 s before
   the turn anchor), one readout per window, per-task z-score, 50 draws, on the decode-half trials at least T_min long
   that have both windows (the trials of the turn-aligned maps). Whether the early signal transfers is read from the
   fraction (across - 0.5) / (within - 0.5) of the session means, not from the raw difference within - across, which
   cannot exceed within - 0.5.

Primary tests (pre-specified; every other row of tests.csv is exploratory):
   P4a  FEF T1, all choice neurons, accuracy against the movement hemifield vs 0.5      } backward-step trials with pursuit
   P4b  FEF T1, TI - TD                                                                 } latency > 120 ms, 50-120 ms window
   P5a  FEF T2, all choice neurons, accuracy at pursuit onset vs 0.5 (all pursuit trials);   P5b  FEF T2, TI - TD
   P6   mouse, across-task accuracy, early cue window - decode window, all choice neurons
P4 uses backward-step trials because only there is the target side opposite to the movement, which is the configuration
the prediction ("below 0.5 if the readout follows target position") is about; with forward and backward steps mixed
(Monkey S) the prediction for all trials is undefined. Verdict rules are in verdicts().

Mouse turn anchor: paths.MOUSE_ANCHOR. 'iti' (ITI start, the paper's turn onset) is the primary run and writes to am2/;
'entry' (the animal enters the turn; T_min 3.5 s) is the sensitivity run of RUNLOG choice 6 (run_am2.py --anchor entry,
mouse only) and writes to am2_entry/ (scratch, results and figures), so it never overwrites the primary run.

Results files (results/am2/): maps_<species>_<pair>.npz and targeted_fef.npz hold the session stacks (maps as float16 to
keep results/ small; every statistic is computed from the float32 checkpoints), session means and cluster masks.

Seeds: neuron draws rng_for(tag, sid, 2, SALT_DRAWS = 1) (one SU.draw call of 50 draws; the first 20 serve the
time-resolved quantities); cross-validation folds 42 + draw index; cluster-mass sign flips [20261011, 77, crc32(name)].
"""
from __future__ import annotations

import json
import os
import time
import warnings
import zlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from analysis.adapted_methods.lib import paths as P
from analysis.adapted_methods.lib import cache as CA, readout as RO, stats as ST, subsets as SU, timeres as TR

AM, AM_NUM, SALT_DRAWS = 'am2', 2, 1
FORMAT = 2                                             # checkpoint layout; a checkpoint of another layout is recomputed
MAP_SETS = ('full', 'TI', 'TD', 'random')
TT_SETS = ('full', 'TI', 'TD', 'random', 'matchTD')
KINDS = ('w1', 'w2', 'a12', 'a21')                    # within task 1 / 2, train task 1 -> test task 2, train 2 -> test 1
STEPS = ('all', 'backward', 'forward')                 # pursuit trials: all, backward step, forward step
LATS = ('above120', 'any')                             # pursuit latency > LAT_MS, all latencies
LABELS = ('hemifield', 'target')                       # what a targeted test is scored against
LAT_MS = 120.0                                         # T1: pursuit must start after the test window
TESTS = {'T1': dict(train='sac_visual', courses=('pur_targ',), window=('pur_targ', 50, 120), lat=LATS),
         'T2': dict(train='sac_delay', courses=('pur_move',), window=('pur_move', -50, 50), lat=('any',)),
         'T3': dict(train='sac_move', courses=('pur_targ', 'pur_move'), window=('pur_move', -50, 50), lat=('any',))}
MOUSE_WINDOWS = ('early_cue', 'dec')
MOUSE_DEC = tuple(f / P.FS for f in P.MOUSE_EPOCHS['dec'][1:])      # decode window, s from the turn anchor
ALPHA, MIN_N = 0.05, 6                                 # verdicts: a Wilcoxon test cannot reach 0.05 below 6 sessions

WINDOW_TEXT = {'T1': 'saccade visual-epoch readout applied to pursuit 50-120 ms after target-motion onset',
               'T2': 'saccade delay-epoch readout applied to pursuit -50..+50 ms around pursuit onset',
               'T3': 'saccade movement-epoch readout applied to pursuit -50..+50 ms around pursuit onset'}
STEP_TEXT = {'all': 'all pursuit trials', 'backward': 'backward-step trials', 'forward': 'forward-step trials'}
LAT_TEXT = {'above120': 'pursuit latency > 120 ms', 'any': 'all pursuit latencies'}
SET_TEXT = {'full': 'all choice neurons', 'TI': 'TI', 'TD': 'TD', 'random': 'random', 'matchTD': 'tuning-matched to TD'}
PRIMARY = {'T1.backward.above120.full': 'P4a', 'T1.backward.above120.TI-TD': 'P4b', 'T2.all.any.full': 'P5a',
           'T2.all.any.TI-TD': 'P5b', 'mouse.full.across.early-dec': 'P6'}


def am():
    """Output folder of the run: 'am2', or 'am2_entry' for the turn-entry sensitivity run."""
    return AM if P.MOUSE_ANCHOR == 'iti' else f'{AM}_{P.MOUSE_ANCHOR}'


def turn_event():
    return TR.EVENT_LABEL[P.MOUSE_ANCHOR]


def _nanmean(a, axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(a, axis=axis)


def pair_key(a1, a2):
    return f'{a1}-{a2}'


def kind_aligns(kind, a1, a2):
    """(train alignment, test alignment) of one map kind."""
    return {'w1': (a1, a1), 'w2': (a2, a2), 'a12': (a1, a2), 'a21': (a2, a1)}[kind]


def decode_bins(tag, align, t):
    """Bins of one alignment that lie inside the decode window (mouse: windows within -2..-1 s before the turn anchor;
    FEF: the window centred on movement onset, +-50 ms), or None when the alignment does not contain it."""
    if tag == 'mouse':
        h = P.WIN_F / (2 * P.FS)
        return np.flatnonzero((t - h >= MOUSE_DEC[0] - 1e-9) & (t + h <= MOUSE_DEC[1] + 1e-9)) if align == 'turn' else None
    return np.array([TR.bin_at(t, 0.0)]) if align in ('sac_move', 'pur_move') else None


def matched_bins(a1, a2, t1, t2):
    """(index into t1, index into t2) of the bins at the same time from the same kind of event in the two tasks (the
    diagonal of the maps), or None when the pair joins two different events (FEF target onset x pursuit onset)."""
    if a1.split('_')[-1] != a2.split('_')[-1]:
        return None
    same = np.isclose(t1[:, None], t2[None, :])
    return np.flatnonzero(same.any(1)), np.flatnonzero(same.any(0))


# ═══ scoring ═════════════════════════════════════════════════════════════════════════════════════════════════════════
def _acc(pred, y):
    """Balanced and plain accuracy of the predictions pred (trials, ...) (True = right) against the labels y: (2, ...).
    Balanced = mean of the accuracies on the right and on the left trials (NaN when a side has no trial)."""
    r = np.asarray(y) == 1
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        bal = 0.5 * (pred[r].mean(0) + 1.0 - pred[~r].mean(0))
    return np.stack([bal, (pred == r.reshape((-1,) + (1,) * (pred.ndim - 1))).mean(0)])


def score(R, X, y):
    """Accuracy (2 = balanced / plain, B_train, B_test) of the train-bin readouts R = RO.fit(...) on the trials X
    (trials, n, B_test). NaN where a readout has no direction. The plain layer is RO.score_ct."""
    W, thr, ok = R
    acc = _acc(RO.project(W, thr, X) > 0, y)
    acc[:, ~ok] = np.nan
    return acc


def within_ct(X, y, seed):
    """5-fold cross-validated accuracy inside one task, (2, B, B): the folds and the fold averaging of RO.within_ct."""
    folds = StratifiedKFold(RO.N_FOLDS, shuffle=True, random_state=seed).split(X[:, :, 0], y)
    return _nanmean([score(RO.fit(X[tr], y[tr]), X[te], y[te]) for tr, te in folds])


# ═══ per session ═════════════════════════════════════════════════════════════════════════════════════════════════════
def neuron_sets(c):
    """{set: list of position arrays, one per draw}, match quality. 'full' only with >= MIN_GROUP neurons; the subsets
    only with min(n_TI, n_TD) >= MIN_UNITS (50 draws; time-resolved quantities use the first 20). The quality rows carry
    the number of DISTINCT sets among the draws: a tail with exactly n neurons is one fixed set, and the set
    tuning-matched to it then varies only with the order in which its neurons are matched."""
    sets, qual = SU.draw(c, SU.rng_for(c['tag'], c['sid'], AM_NUM, SALT_DRAWS), P.N_DRAWS_WINDOW, pool='nonTD', kinds=TT_SETS[1:])
    for k, v in sets.items():
        d = [len({tuple(sorted(x)) for x in part}) for part in (v, v[:P.N_DRAWS_TIME])]
        qual[k].update(n_draws=len(v), n_distinct=d[0], n_distinct_first20=d[1])
    sets = {k: list(v) for k, v in sets.items()}
    if len(c['n_cls']) >= P.MIN_GROUP:
        sets['full'] = [np.arange(len(c['n_cls']))]
    return sets, qual


def ct_maps(X1, y1, X2, y2, draws):
    """The four cross-temporal maps of one alignment pair, mean over the neuron draws: {kind: (2 = balanced / plain,
    B_train, B_test)}."""
    out = {k: [] for k in KINDS}
    for i, cols in enumerate(draws):
        A, B = X1[:, cols], X2[:, cols]
        out['w1'].append(within_ct(A, y1, 42 + i)); out['w2'].append(within_ct(B, y2, 42 + i))
        out['a12'].append(score(RO.fit(A, y1), B, y2)); out['a21'].append(score(RO.fit(B, y2), A, y1))
    return {k: _nanmean(v).astype(np.float32) for k, v in out.items()}


def pair_maps(c, a1, a2, sets):
    """Maps of one alignment pair: ({'t1', 't2', '<norm>__<set>__<kind>' (balanced accuracy), 'plain__<norm>__<set>__<kind>'},
    trial counts, skip reason or None)."""
    d1, d2 = TR.task_data(c, 1, a1), TR.task_data(c, 2, a2)
    n = {'n1': len(d1['y']), 'n2': len(d2['y'])}
    if not (TR.floor_ok(d1['y']) and TR.floor_ok(d2['y'])):
        return {}, n, f'fewer than {P.MIN_PER} decode-half trials on one side of a task in this alignment'
    out = {'t1': d1['t'], 't2': d2['t']}

    def put(norm, s, maps):
        for k, v in maps.items():
            out[f'{norm}__{s}__{k}'], out[f'plain__{norm}__{s}__{k}'] = v
    for s in MAP_SETS:
        if s in sets:
            put('ztask', s, ct_maps(d1['X'], d1['y'], d2['X'], d2['y'], sets[s][:P.N_DRAWS_TIME]))
    if 'full' in sets:
        z1, z2 = TR.fixed_scale(TR.task_data(c, 1, a1, norm='none')['X'], TR.task_data(c, 2, a2, norm='none')['X'])
        put('zfixed', 'full', ct_maps(z1, d1['y'], z2, d2['y'], sets['full']))
    return out, n, None


# ── FEF targeted tests ───────────────────────────────────────────────────────────────────────────────────────────────
def fef_window(c, align, lo, hi):
    """Spike counts in [lo, hi) ms from the event of one alignment, cut exactly from the cached 10-ms bins: (trials of
    that task, n), index into the pipeline trials. ('pur_move', -50, 50) is CA.epoch(c, 'pur_move')."""
    b0, b1 = ((v - P.FEF_ALIGN[align][2]) // P.BIN_MS for v in (lo, hi))
    return c[f'X_{align}'][:, :, b0:b1].sum(2).astype(np.float64), c[f'ix_{align}'].astype(int)


def trial_sets(c, ix, lat):
    """{step type: mask over the pursuit trials ix} (order of STEPS); lat 'above120' keeps only the trials whose pursuit
    latency exceeds LAT_MS."""
    j = c['jump'][ix]
    keep = c['latency_ms'][ix] > LAT_MS if lat == 'above120' else np.ones(len(ix), bool)
    return {'all': keep, 'backward': keep & (j < 0), 'forward': keep & (j > 0)}


def readouts(Z, y, draws):
    """Pipeline readouts of the neuron draws on one training window, embedded in the full neuron axis (weight 0 outside
    the draw) so that all draws are applied with one product: W (draws, N), thr (draws,), ok (draws,)."""
    W = np.zeros((len(draws), Z.shape[1])); thr = np.zeros(len(draws)); ok = np.zeros(len(draws), bool)
    for i, cols in enumerate(draws):
        w, t, o = RO.fit(Z[:, cols], y)
        W[i, cols], thr[i], ok[i] = w[0], t[0], o[0]
    return W, thr, ok


def apply_fixed(R, Z, y, side):
    """Accuracy of the fixed readouts R = (W, thr, ok) on Z (trials, N, B), mean over draws: (2 = against the movement
    hemifield / against the target side, 2 = balanced / plain, B)."""
    W, thr, ok = R
    if not ok.any():
        return np.full((2, 2, Z.shape[2]), np.nan)
    pred = RO.project(W[ok], thr[ok], Z) > 0                           # (trials, draws, B)
    return np.stack([_acc(pred, lab).mean(1) for lab in (y, side)])


def targeted(c, sets):
    """T1-T3 of one FEF session: {'tt__<test>__<align>__<latency set>': (set, step, label, B) balanced accuracy,
    'tt_t__<align>'}, window rows (balanced and plain accuracy), skips."""
    dec, side = c['decode'], c['target_side']
    curves, rows, skips = {}, [], []
    for test, spec in TESTS.items():
        X, ix = CA.epoch(c, spec['train'])
        tr = dec[ix]
        Z = RO.zpool(X[tr])                                            # per neuron over the saccade decode-half trials
        R = {s: readouts(Z, c['y'][ix][tr], sets[s]) for s in TT_SETS if s in sets}
        for align in spec['courses']:
            d = TR.task_data(c, 2, align, norm='none')
            curves[f'tt_t__{align}'] = d['t']
            for lat in spec['lat']:
                acc = np.full((len(TT_SETS), len(STEPS), len(LABELS), len(d['t'])), np.nan, np.float32)
                for j, m in enumerate(trial_sets(c, d['ix'], lat).values()):
                    if TR.floor_ok(d['y'][m]):
                        Zs = RO.zpool(d['X'][m])                       # per neuron and bin over the trials of this test
                        for i, s in enumerate(TT_SETS):
                            if s in R:
                                acc[i, j] = apply_fixed([r[:P.N_DRAWS_TIME] for r in R[s]], Zs, d['y'][m], side[d['ix']][m])[:, 0]
                curves[f'tt__{test}__{align}__{lat}'] = acc
        Xw, ixw = fef_window(c, *spec['window'])
        Xw, ixw = Xw[dec[ixw]], ixw[dec[ixw]]
        for lat in spec['lat']:
            for step, m in trial_sets(c, ixw, lat).items():
                y = c['y'][ixw][m]
                ok = TR.floor_ok(y)
                if not ok:
                    skips.append(dict(part=f'{test} test window, {STEP_TEXT[step]}, {LAT_TEXT[lat]}',
                                      reason=f'fewer than {P.MIN_PER} trials on one side ({int((y == 0).sum())} left, {int((y == 1).sum())} right)'))
                Zs = RO.zpool(Xw[m])[:, :, None] if ok else None
                for s in R:
                    a = apply_fixed(R[s], Zs, y, side[ixw][m])[:, :, 0] if ok else np.full((2, 2), np.nan)
                    rows.append(dict(test=test, set=s, step=step, lat=lat, n_trials=int(m.sum()), n_left=int((y == 0).sum()),
                                     n_right=int((y == 1).sum()), acc_hemifield=float(a[0, 0]), acc_target=float(a[1, 0]),
                                     acc_hemifield_plain=float(a[0, 1]), acc_target_plain=float(a[1, 1])))
    return curves, rows, skips


def latency_info(c):
    """Pursuit latency of the decode-half pursuit trials by step type and latency set: median and trial count."""
    ix = np.flatnonzero(c['decode'] & (c['ctx'] == 2)); ms = c['latency_ms'][ix]
    out = {}
    for lat in LATS:
        for step, m in trial_sets(c, ix, lat).items():
            out.update({f'lat_median_{step}_{lat}': float(np.median(ms[m])) if m.any() else np.nan, f'n_pursuit_{step}_{lat}': int(m.sum())})
    return out


# ── mouse summary ────────────────────────────────────────────────────────────────────────────────────────────────────
def summary_window(c, name):
    """Single-window response of one of the two summary windows: CA.epoch, except that the turn-entry sensitivity run
    cuts the decode window before turn entry (CA.epoch is fixed to ITI start)."""
    anchor, lo, hi = P.MOUSE_EPOCHS[name]
    if anchor == 'cue' or P.MOUSE_ANCHOR == 'iti':
        return CA.epoch(c, name)
    X, valid, _ = CA.mouse_frames(c, 'turn', lo, hi)
    rows = c['rows']
    ix = np.flatnonzero(valid & (c[f'r_{P.MOUSE_ANCHOR}'][rows] + lo >= c['r_so'][rows]))    # the window starts after cue onset
    return X[ix].mean(2).astype(np.float32), ix


def single(X, y, ctx, seed):
    """One window (the quantities of RO.single): within-task and across-task accuracy (mean of the two tasks / the two
    directions), balanced then plain, and the cosine between the coding directions of the two tasks; None when a task
    has no coding direction."""
    Z = [X[ctx == k][:, :, None] for k in (1, 2)]; Y = [y[ctx == k] for k in (1, 2)]
    f = [RO.fit(z, v) for z, v in zip(Z, Y)]
    if not (f[0][2][0] and f[1][2][0]):
        return None
    within = np.mean([within_ct(z, v, seed)[:, 0, 0] for z, v in zip(Z, Y)], 0)
    across = 0.5 * (score(f[0], Z[1], Y[1])[:, 0, 0] + score(f[1], Z[0], Y[0])[:, 0, 0])
    return (*within, *across, float(f[0][0][0] @ f[1][0][0])) if np.isfinite(within).all() else None


def mouse_summary(c, sets):
    """Single-window readouts in the early cue window and the decode window: rows (set, window, within, across, gap,
    cos, plain versions), number of trials used, skip reason or None."""
    keep = c['decode'] & (CA.trials(c)[f'cue_to_{P.MOUSE_ANCHOR}'].to_numpy() >= P.T_MIN_F[P.MOUSE_ANCHOR])
    E = {w: summary_window(c, w) for w in MOUSE_WINDOWS}
    for X, ix in E.values():
        keep &= np.isin(np.arange(len(keep)), ix)
    y, ctx = c['y'][keep], c['ctx'][keep]
    if not RO.can_decode(y, ctx, P.MIN_PER):
        return [], int(keep.sum()), f'fewer than {P.MIN_PER} decode-half trials (at least T_min long) on one side of a task'
    rows = []
    for w, (X, ix) in E.items():
        Z = RO.ztask(X[np.searchsorted(ix, np.flatnonzero(keep))], ctx)
        for s in MAP_SETS:
            if s in sets:
                r = [single(Z[:, cols], y, ctx, 42 + i) for i, cols in enumerate(sets[s])]
                r = np.array([x for x in r if x is not None])
                if len(r):
                    wi, wi_p, ac, ac_p, cos = (float(v) for v in r.mean(0))
                    rows.append(dict(set=s, window=w, within=wi, across=ac, gap=wi - ac, cos=cos, within_plain=wi_p,
                                     across_plain=ac_p, gap_plain=wi_p - ac_p, n_draws=len(r)))
    return rows, int(keep.sum()), None


def session_job(tag, sid, overwrite=False, anchor='iti'):
    """All AM2 quantities of one session -> checkpoint scratch/am2/<tag>/<sid>.npz. Returns (tag, sid, seconds, resumed)."""
    P.MOUSE_ANCHOR = anchor                                            # a loky worker imports lib/paths.py afresh
    f = P.scratch(am(), tag, sid + '.npz')
    if os.path.exists(f) and not overwrite:
        meta = json.loads(str(np.load(f)['meta']))
        if meta.get('format') == FORMAT:
            return dict(tag=tag, sid=sid, seconds=meta['info']['seconds'], resumed=True)
    t0 = time.time()
    c = CA.load(tag, sid, memo=False)
    sets, qual = neuron_sets(c)
    ti, td, _ = SU.classes(c)
    info = dict(n_neurons=len(c['n_cls']), n_TI=len(ti), n_TD=len(td), n_sub=min(len(ti), len(td)), has_full='full' in sets,
                has_sub='TI' in sets, has_matchTD='matchTD' in sets,
                **{f'n_dec_{k}': int((c['decode'] & (c['ctx'] == k)).sum()) for k in (1, 2)})
    arrays, skips = {}, []
    if not info['has_full']:
        skips.append(dict(part='all choice neurons', reason=f'{info["n_neurons"]} choice neurons (< {P.MIN_GROUP})'))
    if not info['has_sub']:
        skips.append(dict(part='TI / TD / random subsets', reason=f'min(n_TI, n_TD) = {info["n_sub"]} (< {P.MIN_UNITS})'))
    windows, summary = [], []
    if sets:
        for a1, a2 in TR.ALIGN_PAIRS[tag]:
            pk = pair_key(a1, a2)
            maps, n, why = pair_maps(c, a1, a2, sets)
            info.update({f'{k}_{pk}': v for k, v in n.items()})
            arrays.update({f'{pk}__{k}': v for k, v in maps.items()})
            if why:
                skips.append(dict(part=f'maps {pk}', reason=why))
        if tag == 'fef':
            curves, windows, sk = targeted(c, sets)
            arrays.update(curves); skips += sk; info.update(latency_info(c))
        else:
            summary, info['n_summary_trials'], why = mouse_summary(c, sets)
            if why:
                skips.append(dict(part='early cue vs decode window', reason=why))
    info['seconds'] = time.time() - t0
    meta = dict(format=FORMAT, tag=tag, sid=sid, animal=c['animal'], info=info, skipped=skips, windows=windows, summary=summary,
                quality=[dict(set=k, **v) for k, v in qual.items()])
    tmp = f[:-4] + '.tmp.npz'
    np.savez(tmp, meta=json.dumps(meta), **arrays)
    os.replace(tmp, f)
    return dict(tag=tag, sid=sid, seconds=info['seconds'], resumed=False)


def compute(tags, sids=None, n_jobs=P.N_JOBS, overwrite=False):
    jobs = [(t, s) for t in tags for s in P.sessions(t) if sids is None or s in sids]
    return Parallel(n_jobs=n_jobs, backend='loky')(delayed(session_job)(t, s, overwrite, P.MOUSE_ANCHOR) for t, s in jobs)


# ═══ across sessions ═════════════════════════════════════════════════════════════════════════════════════════════════
def checkpoints(tag):
    """[(sid, npz, meta)] of the sessions of one species that have a checkpoint of this layout, in the paper's order."""
    out = []
    for sid in P.sessions(tag):
        f = P.scratch(am(), tag, sid + '.npz')
        if os.path.exists(f):
            z = np.load(f, allow_pickle=False)
            meta = json.loads(str(z['meta']))
            if meta.get('format') == FORMAT:
                out.append((sid, z, meta))
    return out


def _cluster(name, D):
    """One cluster-mass test (worker): D = (sessions, ...) of value - chance. Not permuted below 5 sessions."""
    flips = P.N_FLIPS if (np.isfinite(D).sum(0) >= 5).any() else 0
    with warnings.catch_warnings():                                    # a bin with one session has no variance
        warnings.simplefilter('ignore', RuntimeWarning)
        return name, ST.cluster_signflip(D, n_flips=flips, alpha=ALPHA, seed=zlib.crc32(name.encode()))


def stack_pair(tag, a1, a2, cps):
    """Session stacks of one alignment pair. Returns (arrays for the results file, {key: (D, chance, axes)} cluster
    inputs, decode-window rows); None when no session has the pair."""
    pk = pair_key(a1, a2)
    have = [(sid, z, m) for sid, z, m in cps if f'{pk}__t1' in z.files]
    if not have:
        return None
    t = {a1: have[0][1][f'{pk}__t1'], a2: have[0][1][f'{pk}__t2']}
    out = dict(t1=t[a1], t2=t[a2], sid=np.array([h[0] for h in have]), animal=np.array([h[2]['animal'] for h in have]))
    db = {a: decode_bins(tag, a, t[a]) for a in (a1, a2)}
    mb = matched_bins(a1, a2, t[a1], t[a2])
    if mb is not None:
        mb = dict(zip((a1, a2), mb)); out['t_diag'] = t[a1][mb[a1]]
    S, jobs, dw = {}, {}, []
    for norm, sets in (('ztask', MAP_SETS), ('zfixed', ('full',))):
        for s in sets:
            for k in KINDS:
                key = f'{norm}__{s}__{k}'
                tr, te = kind_aligns(k, a1, a2)
                blank = np.full((len(t[tr]), len(t[te])), np.nan, np.float32)
                M, Mp = (np.stack([z[f'{pk}__{pre}{key}'] if f'{pk}__{pre}{key}' in z.files else blank for _, z, _ in have])
                         for pre in ('', 'plain__'))
                S[key] = M
                out[f'sess__{key}'] = M.astype(np.float16)              # archive; statistics use the float32 values
                out[f'mean_plain__{key}'] = _nanmean(Mp).astype(np.float16)
                jobs[key] = (M - 0.5, 0.5, (t[tr], t[te]))
                if db[te] is not None:                                  # test at the decode window, as a function of train time
                    out[f'curve__{key}'] = _nanmean(M[:, :, db[te]], 2).astype(np.float32)
                    jobs[f'curve__{key}'] = (out[f'curve__{key}'] - 0.5, 0.5, (t[tr],))
                if db[a1] is not None and db[a2] is not None:           # train and test in the decode window
                    dw += [dict(tag=tag, sid=h[0], animal=h[2]['animal'], pair=pk, norm=norm, set=s, kind=k, acc=float(v), acc_plain=float(vp))
                           for h, v, vp in zip(have, _nanmean(M[:, db[tr], db[te]], 1), _nanmean(Mp[:, db[tr], db[te]], 1)) if np.isfinite(v)]
    for k in KINDS:                                                     # differences, tested against 0
        tr, te = kind_aligns(k, a1, a2)
        jobs[f'ztask__TI-TD__{k}'] = (S[f'ztask__TI__{k}'] - S[f'ztask__TD__{k}'], 0.0, (t[tr], t[te]))
        if f'curve__ztask__TI__{k}' in out:
            jobs[f'curve__ztask__TI-TD__{k}'] = (out[f'curve__ztask__TI__{k}'] - out[f'curve__ztask__TD__{k}'], 0.0, (t[tr],))
        if mb is not None:                                              # fixed scale - per-task z-score at matched bins only
            key = f'diag__zfixed-ztask__full__{k}'
            out[key] = (S[f'zfixed__full__{k}'] - S[f'ztask__full__{k}'])[:, mb[tr], mb[te]]
            jobs[key] = (out[key], 0.0, (out['t_diag'],))
    return out, jobs, dw


def stack_targeted(cps):
    """Session stacks of the FEF targeted time courses and their cluster inputs (accuracy against the movement
    hemifield - 0.5, per test, alignment, latency set, neuron set and step type)."""
    have = [(sid, z, m) for sid, z, m in cps if any(k.startswith('tt__') for k in z.files)]
    if not have:
        return None
    out = dict(sid=np.array([h[0] for h in have]), animal=np.array([h[2]['animal'] for h in have]), sets=np.array(TT_SETS),
               steps=np.array(STEPS), labels=np.array(LABELS),
               **{f'lat_median__{lat}': np.array([[h[2]['info'][f'lat_median_{s}_{lat}'] for s in STEPS] for h in have], float) for lat in LATS})
    jobs = {}
    for test, spec in TESTS.items():
        for align in spec['courses']:
            out[f't__{align}'] = have[0][1][f'tt_t__{align}']
            for lat in spec['lat']:
                A = np.stack([z[f'tt__{test}__{align}__{lat}'] for _, z, _ in have])       # (sessions, set, step, label, B)
                out[f'acc__{test}__{align}__{lat}'] = A
                for i, s in enumerate(TT_SETS):
                    for j, st in enumerate(STEPS):
                        jobs[f'{test}__{align}__{lat}__{s}__{st}'] = (A[:, i, j, 0] - 0.5, 0.5, (out[f't__{align}'],))
    return out, jobs


def _cluster_rows(where, key, r, chance, axes):
    """Rows of clusters.csv for one test: every cluster with p < ALPHA, or the largest one when none is significant."""
    cl = [c for c in r['clusters'] if c['p'] < ALPHA] or r['clusters'][:1]
    rows = []
    for c in cl:
        m = r['labels'] == c['id']
        ext = {}
        for name, ax, other in zip(('train', 'test'), axes, range(len(axes))[::-1]):
            on = m.any(axis=other) if m.ndim == 2 else m
            ext.update({f'{name}_from_s': float(ax[on].min()), f'{name}_to_s': float(ax[on].max())})
        rows.append(dict(file=where, key=key, n_sessions=int(np.nanmax(r['n'])), sign=c['sign'], mass=c['mass'], size_bins=c['size'],
                         p=c['p'], mean_in_cluster=float(r['mean'][m].mean() + chance), **ext))
    return rows


def collect(n_jobs=P.N_JOBS):
    """Checkpoints -> results/am2: session tables; one array file per species and alignment pair (and targeted_fef) with
    the session stacks ('sess__' / 'curve__' / 'diag__' / 'acc__'), their session mean ('mean__'), the cluster mask
    ('sig__': member of a cluster with p < 0.05) and the number of sessions ('n__'); clusters.csv."""
    T = {k: [] for k in ('sessions', 'skipped', 'match_quality', 'targeted_windows', 'mouse_summary', 'decode_window')}
    files, jobs = {}, {}
    for tag in P.SPECIES:
        cps = checkpoints(tag)
        for sid, z, m in cps:
            base = dict(tag=tag, sid=sid, animal=m['animal'])
            T['sessions'].append({**base, **m['info']})
            for name, key in (('skipped', 'skipped'), ('match_quality', 'quality'), ('targeted_windows', 'windows'), ('mouse_summary', 'summary')):
                T[name] += [{**base, **r} for r in m[key]]
        stacks = {f'maps_{tag}_{pair_key(*p)}': stack_pair(tag, *p, cps) for p in TR.ALIGN_PAIRS[tag]}
        if tag == 'fef':
            stacks['targeted_fef'] = stack_targeted(cps)
        for name, st in stacks.items():
            if st is not None:
                files[name] = st[0]; jobs.update({(name, k): v for k, v in st[1].items()})
                T['decode_window'] += st[2] if len(st) == 3 else []
    res = dict(Parallel(n_jobs=n_jobs, backend='loky')(delayed(_cluster)('|'.join(k), v[0]) for k, v in jobs.items()))
    clusters = []
    for (name, key), (D, chance, axes) in jobs.items():
        r = res[f'{name}|{key}']
        files[name].update({f'mean__{key}': (r['mean'] + chance).astype(np.float32), f'sig__{key}': r['sig'],
                            f'n__{key}': np.int16(np.nanmax(r['n']))})
        clusters += _cluster_rows(name, key, r, chance, axes)
    for name, arrays in files.items():
        np.savez_compressed(P.results(am(), name + '.npz'), **arrays)
    T['clusters'] = clusters
    for name, rows in T.items():
        pd.DataFrame(rows).to_csv(P.results(am(), name + '.csv'), index=False)
    return {k: len(v) for k, v in T.items()}


# ═══ tests and verdicts ══════════════════════════════════════════════════════════════════════════════════════════════
def _table(name):
    """One of the session tables written by collect(); empty when no session contributed a row."""
    try:
        return pd.read_csv(P.results(am(), name + '.csv'))
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def _sel(L, sel):
    m = np.ones(len(L), bool)
    for k, v in sel.items():
        m &= (L[k] == v).to_numpy()
    return L[m]


def _one(L, sel, col, mu):
    return ST.one_sample(_sel(L, sel).rename(columns={col: 'a'}), 'a', mu=mu)


def _two(L, sel_a, sel_b, col):
    a, b = _sel(L, sel_a), _sel(L, sel_b)
    W = a[['sid', 'animal', col]].merge(b[['sid', col]], on='sid', suffixes=('_a', '_b'))
    return ST.paired(W, f'{col}_a', f'{col}_b')


def _fraction(M, s):
    """Fraction of the within-task signal that transfers, (across - 0.5) / (within - 0.5), early cue window (a) against
    decode window (b), as one results row. The ratio is taken of the session means (in a single session within-task
    accuracy can sit at 0.5), so there is no per-session test: the CI is the hierarchical bootstrap of the difference of
    the two ratios and p, frac_sessions stay empty."""
    W = [_sel(M, dict(set=s, window=w)).set_index('sid') for w in MOUSE_WINDOWS]
    sid = W[0].index.intersection(W[1].index)
    V = np.array([[w.loc[sid, c].to_numpy() for w in W] for c in ('across', 'within')]) - 0.5      # (2, windows, sessions)
    animal = W[0].loc[sid, 'animal'].to_numpy()

    def frac(i):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return V[0][:, i].mean(1) / V[1][:, i].mean(1)
    f = frac(slice(None))
    lo, hi = ST.hier_boot_ci(np.arange(len(sid)), animal, stat=lambda i: np.subtract(*frac(i.astype(int))))
    per = '; '.join(f'{a}: {np.subtract(*frac(animal == a)):+.3f} (n={int((animal == a).sum())})' for a in pd.unique(animal))
    return dict(test='', n=len(sid), mean_a=f[0], mean_b=f[1], effect=f[0] - f[1], ci_lo=lo, ci_hi=hi, p=np.nan, frac_sessions=np.nan,
                n_animals=len(set(animal)), per_animal=per)


def tests():
    """tests.csv: one row per test (session = unit; Wilcoxon signed-rank; hierarchical-bootstrap CI of the effect;
    per-animal means). Accuracies are balanced accuracies; rows '<id>.plain' repeat a test on plain accuracy. Primary
    rows carry the ids P4a, P4b, P5a, P5b, P6; every other row is exploratory."""
    rows = []

    def add(id_, tag, family, text, fn, plain=False):
        """One row from fn('') (balanced accuracy). Primary tests, and rows asked for with plain=True, get a second,
        exploratory row '<id>.plain' from fn('_plain') (the pipeline's plain accuracy)."""
        for suf in ('', '_plain')[:1 + (plain or id_ in PRIMARY)]:
            res = dict(fn(suf)); res.pop('test')
            rows.append(dict(id=PRIMARY.get(id_, id_) + suf.replace('_', '.'), primary=id_ in PRIMARY and not suf, species=P.SPECIES_LABEL[tag],
                             family=family, test=text + (' [plain accuracy]' if suf else ''), **res))

    L = _table('targeted_windows')
    for test, spec in (TESTS.items() if len(L) else ()):
        for lat in spec['lat']:
            for step in STEPS:
                sel = dict(test=test, step=step, lat=lat)
                where = f'{test}: {WINDOW_TEXT[test]}; {STEP_TEXT[step]}, {LAT_TEXT[lat]}'
                for s in TT_SETS:
                    add(f'{test}.{step}.{lat}.{s}', 'fef', f'{test} window', f'{where}; accuracy against movement hemifield, {SET_TEXT[s]}, vs 0.5',
                        lambda u: _one(L, dict(sel, set=s), 'acc_hemifield' + u, 0.5))
                for a, b in (('TI', 'TD'), ('TD', 'matchTD'), ('TD', 'random'), ('TI', 'random')):
                    add(f'{test}.{step}.{lat}.{a}-{b}', 'fef', f'{test} window', f'{where}; accuracy against movement hemifield, {SET_TEXT[a]} - {SET_TEXT[b]}',
                        lambda u: _two(L, dict(sel, set=a), dict(sel, set=b), 'acc_hemifield' + u))
            sel = dict(test=test, lat=lat)
            where = f'{test}: {WINDOW_TEXT[test]}, {LAT_TEXT[lat]}'
            for s in TT_SETS:       # on one step type the target-side accuracy is 1 - (backward) or = (forward) the hemifield accuracy
                add(f'{test}.all.{lat}.{s}.target', 'fef', f'{test} window', f'{where}; all pursuit trials; accuracy against target side, {SET_TEXT[s]}, vs 0.5',
                    lambda u: _one(L, dict(sel, step='all', set=s), 'acc_target' + u, 0.5))
            for s in ('full', 'TI', 'TD'):
                add(f'{test}.forward-backward.{lat}.{s}', 'fef', f'{test} window',
                    f'{where}; accuracy against movement hemifield, {SET_TEXT[s]}, forward-step - backward-step trials',
                    lambda u: _two(L, dict(sel, step='forward', set=s), dict(sel, step='backward', set=s), 'acc_hemifield' + u))

    M = _table('mouse_summary')
    if len(M):
        fam = 'early cue vs decode window'
        names = {'early_cue': 'early cue window (0-1 s after cue onset)', 'dec': f'decode window (-2..-1 s before {turn_event()})'}
        cols = {'across': ('across-task accuracy', 0.5), 'within': ('within-task accuracy', 0.5), 'gap': ('within - across', 0.0),
                'cos': ('cosine between the coding directions of the two tasks', 0.0)}
        for s in MAP_SETS:
            for col, (ctext, mu) in cols.items():
                plain = s == 'full' and col != 'cos'
                add(f'mouse.{s}.{col}.early-dec', 'mouse', fam, f'{ctext}, {SET_TEXT[s]}: early cue window - decode window',
                    lambda u: _two(M, dict(set=s, window='early_cue'), dict(set=s, window='dec'), col + u), plain)
                for w in MOUSE_WINDOWS:
                    add(f'mouse.{s}.{col}.{w}', 'mouse', fam, f'{ctext}, {SET_TEXT[s]}, {names[w]}, vs {mu}',
                        lambda u: _one(M, dict(set=s, window=w), col + u, mu), plain)
            add(f'mouse.{s}.fraction.early-dec', 'mouse', fam, 'fraction of the within-task signal that transfers, (across - 0.5) / (within - 0.5) of the '
                f'session means, {SET_TEXT[s]}: early cue window - decode window (bootstrap CI of the difference; no per-session test)',
                lambda u: _fraction(M, s))
        for w in MOUSE_WINDOWS:
            for a, b in (('TI', 'TD'), ('TD', 'random'), ('TI', 'random')):
                for col in ('across', 'gap', 'cos'):
                    add(f'mouse.{a}-{b}.{col}.{w}', 'mouse', fam, f'{cols[col][0]}, {names[w]}: {SET_TEXT[a]} - {SET_TEXT[b]}',
                        lambda u: _two(M, dict(set=a, window=w), dict(set=b, window=w), col))

    D = _table('decode_window')
    if len(D):                                                         # both species: the decode-window entry of the maps
        fam = 'decode window of the maps'
        W = D.pivot_table(index=['tag', 'sid', 'animal', 'pair', 'norm', 'set'], columns='kind', values=['acc', 'acc_plain'])
        D = pd.DataFrame({f'{col}{u}': W[v].reindex(columns=kinds).mean(1, skipna=False) for u, v in (('', 'acc'), ('_plain', 'acc_plain'))
                          for col, kinds in (('within', ['w1', 'w2']), ('across', ['a12', 'a21']))})
        for u in ('', '_plain'):
            D[f'gap{u}'] = D[f'within{u}'] - D[f'across{u}']
        D = D.reset_index()
        text = {'across': 'across-task accuracy', 'within': 'within-task accuracy', 'gap': 'within - across'}
        for (tag, pk), d in D.groupby(['tag', 'pair'], sort=False):
            where = f'maps {pk}, train and test in the decode window'
            for norm, s in [('ztask', s) for s in MAP_SETS] + [('zfixed', 'full')]:
                for col in text:
                    mu = 0.0 if col == 'gap' else 0.5
                    add(f'{tag}.dw.{pk}.{norm}.{s}.{col}', tag, fam, f'{where}; {text[col]}, {SET_TEXT[s]}, {norm}, vs {mu}',
                        lambda u: _one(d, dict(norm=norm, set=s), col + u, mu), plain=s == 'full')
            for col in ('across', 'within'):                           # matched bins: what the per-task z-score removes
                add(f'{tag}.dw.{pk}.full.{col}.zfixed-ztask', tag, fam, f'{where}; {text[col]}, all choice neurons: fixed scale - per-task z-score',
                    lambda u: _two(d, dict(norm='zfixed', set='full'), dict(norm='ztask', set='full'), col))
            add(f'{tag}.dw.{pk}.ztask.TI-TD.across', tag, fam, f'{where}; across-task accuracy, TI - TD, ztask',
                lambda u: _two(d, dict(norm='ztask', set='TI'), dict(norm='ztask', set='TD'), 'across'))
    T = pd.DataFrame(rows)
    T.to_csv(P.results(am(), 'tests.csv'), index=False)
    return T


def _fmt(r, chance=None):
    """One test row in words: the mean (one-sample) or the effect (paired), CI of the effect, p, n."""
    lead = f'{r.mean_a:.3f} (difference from {chance}: ' if chance is not None else f'{r.effect:+.3f} ('
    ci = f'95% CI [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]' if np.isfinite(r.ci_lo) else 'no CI'
    return f"{lead}{ci}, {f'p = {r.p:.3g}' if np.isfinite(r.p) else 'no test'}, n = {int(r.n)})"


def _p4_trials(L):
    """Trial counts behind P4 (T1 window, backward-step trials, pursuit latency > 120 ms), sessions that pass the floor."""
    d = _sel(L, dict(test='T1', step='backward', lat='above120', set='full')).dropna(subset=['acc_hemifield']) if len(L) else L
    if not len(d):
        return 'no eligible session'
    small = d[['n_left', 'n_right']].min(1)
    return (f'{len(d)} session(s), trials per session: median {d.n_trials.median():.0f} (range {d.n_trials.min()} to {d.n_trials.max()}), '
            f'on the smaller side: median {small.median():.0f} (range {small.min()} to {small.max()})')


def verdicts(T):
    """verdicts.csv: one row per primary test of the AM2 section. Rule, fixed before any full-run result. A component
        holds          when its effect has the predicted sign with Wilcoxon p < 0.05 across sessions;
        is opposite    when the effect has the other sign with p < 0.05, or its bootstrap CI excludes the predicted sign;
        not decided    otherwise (a non-significant result is not counted against a prediction);
        not testable   with fewer than 6 sessions or no p value.
    All components hold -> 'supports'; some hold -> 'partly'; none holds and at least one is opposite -> 'against'; none
    holds and none is opposite -> 'not decided'; any component not testable -> 'not testable'.
        P4  T1 window, backward-step trials, pursuit latency > 120 ms: all choice neurons below 0.5 (P4a); TI - TD > 0,
            i.e. TD lower (P4b)
        P5  T2 window, all pursuit trials: all choice neurons above 0.5 (P5a); TI - TD > 0 (P5b)
        P6  mouse, all choice neurons: across-task accuracy lower in the early cue window than in the decode window
    Statements. P4 follows the guardrail of the task: 'consistent with a target-position code' only when both components
    hold and TD is below 0.5; 'not explained by the visual target response' when the all-neuron and the TD-only T1
    accuracy are not below 0.5 while TD-only transfer at pursuit onset (T3, backward-step trials) is; an all-neuron T1
    accuracy above 0.5 is stated as the readout following the movement side. P6 adds, without changing the verdict,
    whether the early within-task signal transfers: the early accuracies against 0.5 and the transfer fraction
    (across - 0.5) / (within - 0.5) of the session means in the two windows (row mouse.full.fraction.early-dec)."""
    t = T.set_index('id') if len(T) else pd.DataFrame()

    def state(id_, sign):
        if id_ not in t.index or t.loc[id_, 'n'] < MIN_N or not np.isfinite(t.loc[id_, 'p']):
            return 'not testable'
        r = t.loc[id_]
        if r.p < ALPHA and np.sign(r.effect) == sign:
            return 'holds'
        return 'opposite' if (r.p < ALPHA and np.sign(r.effect) == -sign) or sign * (r.ci_hi if sign > 0 else r.ci_lo) < 0 else 'not decided'

    def verdict(comps):
        if 'not testable' in comps:
            return 'not testable'
        n = comps.count('holds')
        return 'supports' if n == len(comps) else 'partly' if n else 'against' if 'opposite' in comps else 'not decided'

    def obs(parts):
        return '; '.join(f'{label}: {_fmt(t.loc[i], ch)}' for label, i, ch in parts if i in t.index) or 'no eligible session'

    def row(id_, prediction, comps, mouse, fef, deciding, say):
        return dict(id=id_, prediction=prediction, observed_mouse=mouse, observed_fef=fef, verdict=verdict(list(comps.values())),
                    components='; '.join(f'{k}: {v}' for k, v in comps.items()), deciding_number=deciding, statement=say)

    na = {'fef': 'not applicable (mouse test)', 'mouse': 'not applicable (FEF test)'}
    rows = []
    c4 = {'P4a, all choice neurons below 0.5': state('P4a', -1), 'P4b, TD lower than TI': state('P4b', +1)}
    full, diff = c4.values()
    td1, td3 = state('T1.backward.above120.TD', -1), state('T3.backward.any.TD', -1)
    if 'not testable' in c4.values():
        say = 'Too few sessions to test.'
    elif full == diff == td1 == 'holds':
        say = 'T1 is below 0.5 and carried by TD: the FEF TD reversal is consistent with a target-position code.'
    elif full == 'opposite':
        say = ('T1 is above 0.5 on backward-step trials: the saccade visual-epoch readout follows the movement side, not the target side, '
               'which speaks against a target-position account of the reversal.')
    elif full == 'not decided' and td1 != 'holds' and td3 == 'holds':
        say = ('T1 is not different from 0.5 while TD-only transfer at pursuit onset is below 0.5: the reversal is not explained by the visual '
               'target response. T1 rests on few trials per session (see the trial counts), so its confidence interval states how large an '
               'effect is not excluded.')
    else:
        say = (f'No guardrail case applies: all choice neurons below 0.5: {full}; TD lower than TI: {diff}; TD below 0.5 in the T1 window: {td1}; '
               f'TD below 0.5 at pursuit onset (T3): {td3}.')
    rows.append(row('P4', 'FEF T1 (target position): accuracy against the movement hemifield is below 0.5 in 50-120 ms after target-motion onset '
                          '(backward-step trials, pursuit latency > 120 ms), carried by TD (TD lower than TI)', c4, na['mouse'],
                    obs([('all choice neurons', 'P4a', 0.5), ('TI - TD', 'P4b', None), ('TD', 'T1.backward.above120.TD', 0.5),
                         ('TD at pursuit onset (T3)', 'T3.backward.any.TD', 0.5)]) + '; trials in the test: ' + _p4_trials(_table('targeted_windows')),
                    obs([('all choice neurons', 'P4a', 0.5)]), say))

    c5 = {'P5a, all choice neurons above 0.5': state('P5a', +1), 'P5b, TI higher than TD': state('P5b', +1)}
    full, diff = c5.values()
    if 'not testable' in c5.values():
        say = 'Too few sessions to test.'
    else:
        say = {'holds': 'The delay-epoch readout transfers to pursuit onset (above 0.5)', 'opposite': 'The delay-epoch readout is below 0.5 at pursuit onset',
               'not decided': 'The delay-epoch readout is not distinguishable from 0.5 at pursuit onset'}[full] + \
              {'holds': ' and TI carries more of it than TD', 'opposite': ', and TD carries more of it than TI',
               'not decided': '; TI and TD are not distinguished'}[diff] + (': consistent with a shared direction plan.' if full == diff == 'holds' else '.')
    rows.append(row('P5', 'FEF T2 (direction plan): the saccade delay-epoch readout applied at pursuit onset is above 0.5, carried by TI (TI higher than TD)',
                    c5, na['mouse'], obs([('all choice neurons', 'P5a', 0.5), ('TI - TD', 'P5b', None), ('TI', 'T2.all.any.TI', 0.5), ('TD', 'T2.all.any.TD', 0.5)]),
                    obs([('all choice neurons', 'P5a', 0.5)]), say))

    c6 = {'P6, across-task accuracy lower early': state('P6', -1)}
    if 'not testable' in c6.values():
        say = 'Too few sessions to test.'
    else:
        word = {'holds': 'above', 'opposite': 'below', 'not decided': 'not distinguishable from', 'not testable': 'not testable against'}
        say = {'holds': 'Across-task accuracy is lower in the early cue window than in the decode window.',
               'opposite': 'Across-task accuracy is higher in the early cue window than in the decode window.',
               'not decided': 'Across-task accuracy does not differ detectably between the two windows.'}[c6['P6, across-task accuracy lower early']]
        say += (f" In the early cue window within-task accuracy is {word[state('mouse.full.within.early_cue', +1)]} 0.5 and across-task accuracy is "
                f"{word[state('mouse.full.across.early_cue', +1)]} 0.5.")
        fr = t.loc['mouse.full.fraction.early-dec']
        if np.isfinite(fr.ci_lo) and np.isfinite(fr.effect):
            say += (f' The fraction of the within-task signal that transfers, (across - 0.5) / (within - 0.5) of the session means, is {fr.mean_a:.2f} in the '
                    f'early cue window and {fr.mean_b:.2f} in the decode window (difference {fr.effect:+.2f}, 95% CI [{fr.ci_lo:+.2f}, {fr.ci_hi:+.2f}]): ')
            say += ('the early choice signal transfers less, so the transfer gap is early.' if fr.ci_hi < 0 else
                    'the early choice signal transfers more.' if fr.ci_lo > 0 else 'the two windows are not distinguished on this measure.')
        say += ' The raw difference within - across cannot exceed within-task accuracy minus 0.5, so it is reported as a number and not compared between the windows.'
    frac = [f'transfer fraction {w}: {t.loc["mouse.full.fraction.early-dec", c]:.2f}' for w, c in (('early', 'mean_a'), ('decode', 'mean_b'))
            if 'mouse.full.fraction.early-dec' in t.index]
    rows.append(row('P6', 'Mouse: across-task accuracy is lower in the early cue window than in the decode window', c6,
                    '; '.join([obs([('across, early cue - decode', 'P6', None), ('across early', 'mouse.full.across.early_cue', 0.5),
                                    ('across decode', 'mouse.full.across.dec', 0.5), ('within early', 'mouse.full.within.early_cue', 0.5),
                                    ('within decode', 'mouse.full.within.dec', 0.5), ('cosine, early cue - decode', 'mouse.full.cos.early-dec', None),
                                    ('within - across, early cue - decode', 'mouse.full.gap.early-dec', None)])] + frac),
                    na['fef'], obs([('across, early cue - decode', 'P6', None)]), say))
    V = pd.DataFrame(rows)
    V.to_csv(P.results(am(), 'verdicts.csv'), index=False)
    return V


def write_timing(stage_seconds, n_jobs):
    """timing.json: seconds per session by species (from the checkpoints) and the projected wall time of the full run."""
    out = dict(smoke=P.smoke(), anchor=P.MOUSE_ANCHOR, n_jobs=n_jobs, stage_seconds=stage_seconds, seconds_per_session={}, summary={})
    f = P.results(am(), 'timing.json')
    if os.path.exists(f):
        with open(f) as fh:
            out['stage_seconds'] = {**json.load(fh).get('stage_seconds', {}), **stage_seconds}
    cpu = 0.0
    for tag in P.SPECIES:
        s = {sid: round(m['info']['seconds'], 2) for sid, _, m in checkpoints(tag)}
        out['seconds_per_session'][tag] = s
        if s:
            v = np.array(list(s.values())); n_all = len(P.RSD.sessions(tag))
            out['summary'][tag] = dict(n=len(v), mean=float(v.mean()), median=float(np.median(v)), max=float(v.max()), n_sessions_full_run=n_all,
                                       projected_cpu_seconds_full_run=float(v.mean() * n_all))
            cpu += v.mean() * n_all
    longest = max((d['max'] for d in out['summary'].values()), default=0.0)
    out['projected_compute_wall_seconds_20_workers'] = float(max(cpu / 20.0, longest))
    with open(f, 'w') as fh:
        json.dump(out, fh, indent=1)
    return out
