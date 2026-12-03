"""AM3 - how readouts with different goals weight neurons along the generalisation index (after Osako et al. 2026,
Fig. 5c-f: absolute readout weights per functional group, over time).

What is computed, per session, on the DECODE half, with all choice neurons of the session (>= paths.MIN_GROUP neurons and
>= paths.MIN_PER decode-half trials in every task x side cell; anything below is skipped and counted):

  single window   mouse 'dec' (PRIMARY: the choice epoch, -2..-1 s before turn onset; Akhil's decision at STOP 1,
                  2026-10-11) and 'fig3f' (the window snCCGP itself comes from; a second row of every table); FEF 'move'
                  (+-50 ms around movement onset).
                  Every neuron is z-scored with its decode-half mean and SD over BOTH tasks (readout.zpool), so the task
                  main effect stays in the data, which the pooled and XOR readouts need.
  four readouts   w1 / w2   choice within task 1 / task 2 (sides balanced)
                  pooled    choice over both tasks, the four task x side cells balanced: one readout that has to work in
                            both tasks
                  xor       {T1-left, T2-right} vs {T1-right, T2-left}, cells balanced: the task x side interaction
  readout types   logit     L2-regularised logistic readout, lambda = 1/20 in the mean-loss parameterisation (PRIMARY;
                            the pipeline readout has no multivariate weights), with lambda x 0.1 (logit_lo) and x 10
                            (logit_hi) as controls
                  cd        the pipeline readout (class-mean difference, unit norm): its weight on a neuron is that
                            neuron's own mean difference
                  pat       activation pattern of the primary logistic readout (Haufe et al. 2014), cov(X) w / var(X w)
                            on the trials the readout was trained on: the encoding view beside the decoding view
                  Weights and patterns are averaged over N_SUB balanced subsamples of the decode-half trials; 5-fold
                  cross-validated accuracy (folds stratified on the balancing cells) is the mean over the subsamples
                  and is kept for all test trials and for the trials of each task separately.
  *_zt            the same subsamples and folds with every task z-scored on its own (readout.ztask) instead of over both
                  tasks (exploratory). With one z-score over both tasks the XOR weight of a neuron is its choice
                  difference in task 1 minus that in task 2 in common units, so it follows the task with the larger
                  choice modulation (FEF: the saccade); z-scoring per task puts the two tasks on a d-prime-like scale.
  label shuffle   N_SHUF shuffles of the side labels within task (one permutation of the session per shuffle, shared by
                  the four readouts), one balanced subsample and the same cross-validation per shuffle -> null of every
                  readout's accuracy (logit and cd). A session's readout "works" when its accuracy exceeds the null at
                  p < 0.05 (conservative: the null comes from one subsample, the accuracy is the mean of N_SUB).
  stability       N_BOOT_W bootstrap replicates of the REPORTED weights (logit and cd): the trials of every task x side
                  cell are resampled with replacement at the cell's own size and the estimator (mean over N_SUB balanced
                  subsamples) is repeated -> 95% interval; a weight is "stable" when the interval excludes 0.
  time-resolved   the pooled, XOR and within-task-1 readouts at every bin of the movement-aligned windows (mouse 'turn',
                  3 frames stepped 1; FEF 'sac_move' + 'pur_move', 100 ms stepped 20 ms, one shared time axis), z-scored
                  per bin over both tasks, N_SUB_TIME balanced subsamples per bin (the same trials at every bin);
                  cross-validated accuracy for all trials and per task. In FEF the pursuit target starts to move one
                  pursuit latency before t = 0 (percentiles kept), so earlier bins hold no pursuit direction signal.

Derived per neuron (stats stage): normalised weight w / mean|w| within session and readout; signed weight = normalised
weight x the sign of the neuron's own label-half preferred side (d' right - left: task 1 for w1, task 2 for w2, d1 + d2
for pooled; for XOR the sign of the label-half interaction d1 - d2), so positive = the readout uses the neuron the way
its own label-half tuning says; a neuron whose sign is exactly 0 has no signed weight (NaN, counted in n_sign0).
Per session: Spearman rho between each measure and label-half snCCGP (raw, partial on label-half tuning strength and mean
activity, on stable neurons only, among intermediate neurons only), group share of |weight| against the share of neurons
for the TI / intermediate / TD parts of the index, means in 20 within-session quantile bins of snCCGP.

The pooled signed weight of TD neurons (P8) is >= 0 BY CONSTRUCTION: neurons in the TD tail have, almost by definition,
opposite label-half preferred sides in the two tasks, so sign(d1 + d2) is the side of the task that dominates in the
label half and the quantity measures whether the decode-half weight follows that task (split-half reliability). The
pre-specified row is kept and, beside it (exploratory, added before the full run): the weight signed by each task's
preferred side separately (sw1, sw2: which task the pooled readout sides with; sw12, their mean, is exactly 0 for a
neuron with opposite preferred sides), and TD against tuning-matched neurons
outside the TD tail (N_MATCH nearest-neighbour draws on label-half tuning strength and mean activity, the "tuning-matched
to TD" set of AM2; |weight| does not use a label-half sign, so this comparison can come out either way). The pool is
every choice neuron outside the TD tail, not the intermediate neurons only: in FEF the intermediate neurons cannot reach
the tuning strength of the TD neurons (a label-half fact; the match quality of both pools is written to meta.json).

Seeds: subsets.rng_for(tag, sid, 3, salt[, window index]); salts 1 = balanced subsamples and CV folds of the
single-window readouts, 2 = bootstrap replicates, 3 = balanced subsamples and CV folds of the time-resolved readouts
(window index 0), 4 = label shuffles, 5 = tuning-matched draws (no window index). Cluster-mass sign flips use
stats.cluster_signflip(seed = 300 + running index); the hierarchical bootstrap uses the library default (seed 0).

Every joblib job function (session_job, _test_job) is defined here, so loky workers import lib/paths.py first.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold

from analysis.adapted_methods.lib import paths as P
from analysis.adapted_methods.lib import cache as CA, readout as RO, stats as ST, subsets as SU, timeres as TR

AM = 'am3'
LAM = 1.0 / 20                                                    # Osako; mean log-loss + (LAM / 2) |w|^2
LAMS = {'logit': LAM, 'logit_lo': LAM * 0.1, 'logit_hi': LAM * 10}
KINDS = ('logit', 'logit_lo', 'logit_hi', 'cd')                   # readout types that are fitted
MEAS = KINDS + ('pat',)                                           # per-neuron measures kept (pat = pattern of 'logit')
VIEWS = ('logit', 'cd', 'pat')                                    # the three views shown side by side
CI_KINDS = ('logit', 'cd')                                        # readout types with a bootstrap interval and a shuffle null
ZT = tuple(f'{m}_zt' for m in VIEWS)                              # the views with every task z-scored on its own
READOUTS = ('w1', 'w2', 'pooled', 'xor')
GROUPS = ('TI', 'Int', 'TD')
WINDOWS = {'mouse': ('dec', 'fig3f'), 'fef': ('move',)}           # the first one is primary (STOP 1: the choice epoch)
TIME_ALIGN = {'mouse': ('turn', 'turn'), 'fef': ('sac_move', 'pur_move')}   # (task-1, task-2) alignment, one time axis
TIME_READOUTS = ('pooled', 'xor', 'w1')
TIME_MEAS = ('logit', 'cd', 'pat')
N_SUB, N_SUB_TIME, N_BOOT_W, N_SHUF, N_MATCH, N_BINS = 20, P.N_DRAWS_TIME, 100, 100, P.N_DRAWS_WINDOW, 20
SALT = {'sub': 1, 'boot': 2, 'time': 3, 'null': 4, 'match': 5}
LOWESS_FRAC = 0.4
ALPHA = 0.05
CK_VERSION = 3                                                    # checkpoint layout; an older checkpoint is recomputed, not resumed

# Departures from the prompt and from RUNLOG.md "Pre-specified choices" (written to results/am3/meta.json for RUNLOG.md)
DEVIATIONS = (
    'Weights come from an L2-logistic readout (lambda = 1/20, mean-loss parameterisation; primary) because the pipeline readout has no '
    'regularisation parameter and no multivariate weights; the pipeline (coding-direction) weights are reported beside them (RUNLOG choice 3).',
    'Mouse window: the choice epoch (-2..-1 s before turn onset) is primary and the window snCCGP comes from (fig3f) is a second row of every '
    'table (decided by Akhil at STOP 1, before any full run; the smoke test had them the other way round).',
    'Tail limits drawn in the figures are the label-half ones (largest TD and smallest TI snCCGP in the data), not the all-trial cuts of the '
    'prompt (RUNLOG choice 2).',
    'Sessions need >= 12 choice neurons and >= 8 decode-half trials in every task x side cell; group quantities need >= 6 neurons of that '
    'part of the index, so TI, intermediate and TD means can rest on different sessions (counts in meta.json and under every group).',
    'Activation patterns are computed on the trials of each balanced subsample (the trials the readout was trained on) and averaged, '
    'not on all decode-half trials at once.',
    'Accuracy is 5-fold cross-validated inside every balanced subsample (folds stratified on task x side) and averaged over the 20 subsamples.',
    'Weight stability: stratified bootstrap (trials resampled within task x side cell at the cell size), the estimator (mean over 20 '
    'balanced subsamples) repeated on each of the 100 replicates; rho on stable neurons needs >= 12 of them.',
    'Partial Spearman = correlation of rank residuals after the ranks of tuning strength and mean activity are regressed out of both.',
    'LOWESS (frac 0.4, no robustness iterations) is fitted on the neurons of all sessions together; binned means are averaged over sessions.',
    'Time-resolved part: shared cache (movement-aligned windows; mouse trials at least T_min long), z-score per bin over both tasks, 20 '
    'balanced subsamples per bin, default bin step (no cut needed); FEF saccade and pursuit trials are aligned to their own movement onset.',
    'Time-resolved cluster tests are run on share / size - 1 per group and on rho(|weight|, snCCGP) against 0.',
    'Verdict rules fixed before any result: P7 = 4 components, each holds when the hierarchical-bootstrap CI excludes 0 on the predicted '
    'side (supports 4 of 4, against 0 of 4, partly otherwise); P8 = against when the CI is above 0, supports when the mean is <= 0, partly '
    'otherwise; fewer than 5 sessions = not testable. The same rules are applied to the activation patterns, which lead when the views differ.',
    'P8 as pre-specified (sign of d1 + d2) is >= 0 by construction for TD neurons; the row and its rule are kept, leading_verdict is set to '
    '"not testable". Its replacement P8b (agreed at STOP 1, before any full run) is primary: in the pooled readout the mean normalised '
    '|weight| of FEF TD neurons is lower than that of tuning-matched neurons outside the TD tail (supports = CI below 0, against = CI '
    'above 0, not decided otherwise). Exploratory rows added before the full run: the weight signed by each task separately, TD against '
    'tuning-matched neurons outside the TD tail (50 nearest-neighbour draws on label-half tuning strength and mean activity; pool chosen '
    'on label-half match quality), lambda x 0.1 / x 10 for the P8 quantity.',
    'XOR readout (added before the full run, exploratory): accuracy per task (single window and time-resolved), a label-shuffle null of '
    'the accuracy (100 shuffles), rho in the sessions whose XOR readout exceeds it, r(|weight|, |within-task weight|), and all four '
    'readouts repeated with every task z-scored on its own.',
    'Neurons whose label-half sign is exactly 0 (FEF, no spike in one task) have no signed weight and are left out of signed-weight means.',
    'Figures: Figures 2 and 3 show the tuning-matched neurons beside the three parts of the index and the number of sessions under '
    'every group; Figure 3 adds the pooled weight signed by each task; Figure 4 shows accuracy per task and the median pursuit '
    'target-motion onset; Figure 5 adds the per-task z-score to the tuning-strength column.',
)


# ═══ readout designs, balanced subsamples, fits ══════════════════════════════════════════════════════════════════════
def design(y, ctx, r):
    """Trials, binary target and balancing cells of one readout. Cells: 0 T1-left, 1 T1-right, 2 T2-left, 3 T2-right.
    XOR target 1 = {T1-right, T2-left}, so a positive weight goes with a positive interaction (R1 - L1) - (R2 - L2)."""
    cell = 2 * (ctx - 1) + y
    if r in ('w1', 'w2'):
        return np.flatnonzero(ctx == (1 if r == 'w1' else 2)), y.astype(int), cell
    return np.arange(len(y)), (y if r == 'pooled' else np.where(ctx == 1, y, 1 - y)).astype(int), cell


def balanced(idx, cell, rng, n_sub):
    """(n_sub, cells x n_bal) trial indices: n_bal = size of the smallest cell among `idx`, the same number drawn
    without replacement from every cell."""
    groups = [idx[cell[idx] == k] for k in np.unique(cell[idx])]
    nb = min(len(g) for g in groups)
    return np.stack([np.concatenate([rng.choice(g, nb, replace=False) for g in groups]) for _ in range(n_sub)])


def fit_all(Z, t, kinds=KINDS):
    """{readout type: (w, intercept)} on one set of trials; decision = Z @ w + intercept > 0."""
    out = {}
    for k in kinds:
        if k == 'cd':
            W, thr, _ = RO.fit(Z, t)
            out[k] = (W[0], -float(thr[0]))
        else:
            out[k] = RO.logit_fit(Z, t, LAMS[k])
    return out


def weights(Z, t, kinds=KINDS):
    """(len(kinds) + 1, n): the weights of every readout type on one set of trials, then the activation pattern of 'logit'."""
    f = fit_all(Z, t, kinds)
    return np.stack([f[k][0] for k in kinds] + [RO.haufe(Z, f['logit'][0])])


def cv_hits(Z, t, strat, seed, kinds=KINDS):
    """(types, trials) correctness of the 5-fold cross-validated predictions; folds stratified on `strat`."""
    hit = np.zeros((len(kinds), len(t)), bool)
    for tr, te in StratifiedKFold(RO.N_FOLDS, shuffle=True, random_state=seed).split(Z, strat):
        for k, (w, b) in enumerate(fit_all(Z[tr], t[tr], kinds).values()):
            hit[k, te] = ((Z[te] @ w + b) > 0) == (t[te] == 1)
    return hit


def by_task(hit, ctx):
    """(..., trials) correctness -> (..., 3) accuracy on all trials, on task-1 trials and on task-2 trials (NaN when the
    readout has no trial of that task)."""
    nan = np.full(hit.shape[:-1], np.nan)
    return np.stack([hit.mean(-1)] + [hit[..., ctx == q].mean(-1) if (ctx == q).any() else nan for q in (1, 2)], -1)


def boot_weights(Z, t, idx, cell, rng):
    """(N_BOOT_W, logit / cd, n) bootstrap replicates of the reported weights: the trials of every balancing cell are
    resampled with replacement at the cell's own size, then the estimator (mean over N_SUB balanced subsamples) is repeated."""
    groups = [idx[cell[idx] == k] for k in np.unique(cell[idx])]
    out = np.zeros((N_BOOT_W, len(CI_KINDS), Z.shape[1]))
    for b in range(N_BOOT_W):
        res = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        for s in balanced(res, cell, rng, N_SUB):
            out[b] += np.stack([w for w, _ in fit_all(Z[s], t[s], CI_KINDS).values()]) / N_SUB
    return out


def null_acc(Z, y, ctx, rng):
    """(readout, logit / cd, N_SHUF) label-shuffle null of the cross-validated accuracy. The side labels are permuted
    within task once per shuffle (cell sizes unchanged; the same permutation for the four readouts), then one balanced
    subsample is cross-validated exactly as the data are."""
    out = np.zeros((len(READOUTS), len(CI_KINDS), N_SHUF))
    for q in range(N_SHUF):
        yp = y.copy()
        for k in (1, 2):
            yp[ctx == k] = rng.permutation(y[ctx == k])
        for i, r in enumerate(READOUTS):
            idx, t, cell = design(yp, ctx, r)
            s = balanced(idx, cell, rng, 1)[0]
            out[i, :, q] = cv_hits(Z[s], t[s], cell[s], int(rng.integers(2 ** 31 - 1)), CI_KINDS).mean(1)
    return out


# ═══ one session ═════════════════════════════════════════════════════════════════════════════════════════════════════
def window_part(c, name, wi):
    """The four readouts on one single window. Returns (dict of arrays, None) or (None, reason for skipping)."""
    X, ix = CA.epoch(c, name)
    dec = c['decode'][ix]
    y, ctx = c['y'][ix][dec].astype(int), c['ctx'][ix][dec].astype(int)
    if not all(TR.floor_ok(y[ctx == k]) for k in (1, 2)):
        return None, f'decode-half trial floor ({P.MIN_PER} per task x side); cells {np.bincount(2 * (ctx - 1) + y, minlength=4).tolist()}'
    Z, Zt = RO.zpool(X[dec]), RO.ztask(X[dec], ctx)                    # one z-score over both tasks (primary); one per task
    rs, rb, rn = (SU.rng_for(c['tag'], c['sid'], 3, SALT[k], wi) for k in ('sub', 'boot', 'null'))
    n = Z.shape[1]
    W = np.zeros((len(READOUTS), len(MEAS), n)); WZ = np.zeros((len(READOUTS), len(ZT), n))   # mean over subsamples, raw units
    CI = np.zeros((len(READOUTS), len(CI_KINDS), 2, n))                # (readout, logit / cd, lo / hi, neuron)
    ACC = np.zeros((len(READOUTS), len(KINDS), 3)); ACCZ = np.zeros((len(READOUTS), len(CI_KINDS), 3))   # all, task-1, task-2 trials
    NTR = np.zeros(len(READOUTS), int)
    for i, r in enumerate(READOUTS):
        idx, t, cell = design(y, ctx, r)
        subs = balanced(idx, cell, rs, N_SUB)
        NTR[i] = subs.shape[1]
        for s in subs:
            seed = int(rs.integers(2 ** 31 - 1))                       # the same folds for both normalisations
            W[i] += weights(Z[s], t[s]) / N_SUB
            ACC[i] += by_task(cv_hits(Z[s], t[s], cell[s], seed), ctx[s]) / N_SUB
            WZ[i] += weights(Zt[s], t[s], CI_KINDS) / N_SUB
            ACCZ[i] += by_task(cv_hits(Zt[s], t[s], cell[s], seed, CI_KINDS), ctx[s]) / N_SUB
        CI[i] = np.percentile(boot_weights(Z, t, idx, cell, rb), [2.5, 97.5], axis=0).transpose(1, 0, 2)
    return dict(W=W, WZ=WZ, CI=CI, ACC=ACC, ACCZ=ACCZ, NULL=null_acc(Z, y, ctx, rn).astype(np.float32), NTR=NTR,
                n_trials=np.bincount(2 * (ctx - 1) + y, minlength=4)), None


def time_part(c):
    """The pooled, XOR and within-task-1 readouts at every bin of the movement-aligned windows. Returns (dict, None)
    or (None, reason). W_time (readout, measure, bin, neuron); ACC_time (readout, logit / cd, bin, [all trials, task-1
    trials, task-2 trials]), 5-fold cross-validated; pur_latency_s = 5th / 50th / 95th percentile of the pursuit latency
    (FEF: the pursuit target starts to move that long before t = 0; NaN in the mouse)."""
    tag = c['tag']
    d = [TR.task_data(c, k + 1, a, half='decode', norm='none') for k, a in enumerate(TIME_ALIGN[tag])]
    assert np.allclose(d[0]['t'], d[1]['t']), 'the two alignments must share one time axis'
    y = np.concatenate([q['y'] for q in d]); ctx = np.repeat([1, 2], [len(q['y']) for q in d])
    if not all(TR.floor_ok(q['y']) for q in d):
        return None, f'decode-half trial floor in the time-resolved windows; cells {np.bincount(2 * (ctx - 1) + y, minlength=4).tolist()}'
    Z = np.ascontiguousarray(RO.zpool(np.concatenate([q['X'] for q in d])).transpose(2, 0, 1))     # (bin, trials, n), z per bin
    B, _, n = Z.shape
    rng = SU.rng_for(tag, c['sid'], 3, SALT['time'], 0)
    W = np.zeros((len(TIME_READOUTS), len(TIME_MEAS), B, n)); ACC = np.zeros((len(TIME_READOUTS), 2, B, 3))
    for i, r in enumerate(TIME_READOUTS):
        idx, t, cell = design(y, ctx, r)
        for s in balanced(idx, cell, rng, N_SUB_TIME):
            Zs, ts = Z[:, s], t[s]
            W[i, 1] += RO.fit(Zs.transpose(1, 2, 0), ts)[0]
            for b in range(B):
                w, _ = RO.logit_fit(Zs[b], ts, LAM)
                W[i, 0, b] += w; W[i, 2, b] += RO.haufe(Zs[b], w)
            hit = np.zeros((2, B, len(ts)), bool)                      # (logit / cd, bin, trial)
            for tr, te in StratifiedKFold(RO.N_FOLDS, shuffle=True, random_state=int(rng.integers(2 ** 31 - 1))).split(ts, cell[s]):
                Wc, thr, _ = RO.fit(Zs[:, tr].transpose(1, 2, 0), ts[tr])
                hit[1][:, te] = ((np.einsum('bn,bjn->bj', Wc, Zs[:, te]) - thr[:, None]) > 0) == (ts[te] == 1)
                for b in range(B):
                    w, b0 = RO.logit_fit(Zs[b, tr], ts[tr], LAM)
                    hit[0, b, te] = ((Zs[b, te] @ w + b0) > 0) == (ts[te] == 1)
            ACC[i] += by_task(hit, ctx[s]) / N_SUB_TIME
    lat = np.nanpercentile(c['latency_ms'][d[1]['ix']], [5, 50, 95]) / 1e3 if tag == 'fef' else np.full(3, np.nan)
    return dict(W_time=(W / N_SUB_TIME).astype(np.float32), ACC_time=ACC, t=d[0]['t'], pur_latency_s=lat,
                n_trials_time=np.bincount(2 * (ctx - 1) + y, minlength=4)), None


def session_job(tag, sid, overwrite=False):
    """One session -> checkpoint scratch/am3/<tag>/<sid>.npz (resumed unless overwrite). Returns a status dict."""
    f = P.scratch(AM, tag, sid + '.npz')
    if os.path.exists(f) and not overwrite:
        z = np.load(f, allow_pickle=False)
        if 'ck_version' in z.files and int(z['ck_version']) == CK_VERSION:
            return dict(tag=tag, sid=sid, seconds=float(z['seconds']), cached=True)
    t0 = time.time()
    c = CA.load(tag, sid, memo=False)
    n = len(c['n_cls'])
    out = dict(tag=tag, sid=sid, animal=c['animal'], cls=c['n_cls'], snCCGP=c['n_snCCGP'], d1=c['n_d1'], d2=c['n_d2'],
               strength=c['n_strength'], activity=c['n_activity'], windows=np.array(WINDOWS[tag]), ck_version=CK_VERSION)
    skip = []
    parts = [(name, lambda name=name, wi=wi: window_part(c, name, wi)) for wi, name in enumerate(WINDOWS[tag])] + [('time', lambda: time_part(c))]
    for name, fn in parts:
        t1 = time.time()
        res, why = (None, f'fewer than {P.MIN_GROUP} choice neurons (n = {n})') if n < P.MIN_GROUP else fn()
        out[f'ok_{name}'] = res is not None
        out[f'seconds_{name}'] = time.time() - t1
        if res is None:
            skip.append((name, why))
        else:
            out.update(res if name == 'time' else {f'{k}_{name}': v for k, v in res.items()})
    out['skip_part'] = np.array([s[0] for s in skip], dtype=str); out['skip_reason'] = np.array([s[1] for s in skip], dtype=str)
    out['seconds'] = time.time() - t0
    np.savez_compressed(f[:-4] + '.tmp.npz', **out)
    os.replace(f[:-4] + '.tmp.npz', f)
    return dict(tag=tag, sid=sid, seconds=out['seconds'], cached=False)


def compute(jobs, n_jobs=P.N_JOBS, overwrite=False):
    """jobs: [(tag, sid)]. One session in memory per worker."""
    return Parallel(n_jobs=n_jobs, backend='loky')(delayed(session_job)(t, s, overwrite) for t, s in jobs)


def load_all(tags=tuple(P.SPECIES)):
    """Checkpoints of every session of P.sessions(tag) that has one, in the paper's session order."""
    out = []
    for tag in tags:
        for sid in P.sessions(tag):
            f = P.scratch(AM, tag, sid + '.npz')
            if os.path.exists(f):
                z = np.load(f, allow_pickle=False)
                out.append({k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files})
    return out


# ═══ per-neuron measures and per-session summaries ═══════════════════════════════════════════════════════════════════
def _sgn(d):
    """Sign of a label-half d-prime; NaN where it is exactly 0 (no preferred side, e.g. no spike in that task)."""
    s = np.sign(np.asarray(d, float)); s[s == 0] = np.nan
    return s


def pref_sign(d1, d2, r):
    """Sign of the neuron's own label-half preference that a positive weight of readout r agrees with (NaN: none)."""
    return _sgn({'w1': d1, 'w2': d2, 'pooled': d1 + d2, 'xor': d1 - d2}[r])


def normalise(w):
    """w / mean |w| along the neuron axis (last)."""
    m = np.abs(w).mean(-1, keepdims=True)
    return np.divide(w, m, out=np.zeros_like(w, dtype=float), where=m > 0)


def qbins(x, n_bins=N_BINS):
    """Within-session quantile bin (0 .. n_bins - 1) of every neuron, from ordinal ranks; -1 where x is not finite."""
    ok = np.isfinite(x); q = np.full(len(x), -1)
    q[ok] = (rankdata(x[ok], method='ordinal') - 1) * n_bins // max(ok.sum(), 1)
    return q


def _corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) >= 4 and a.std() > 0 and b.std() > 0 else np.nan


def _gmean(v, m, floor=P.MIN_UNITS):
    """Mean of the finite values of v[m] (m: mask or positions); NaN with fewer than `floor` of them."""
    x = v[m]; x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) >= max(floor, 1) else np.nan


def spearman(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    return _corr(rankdata(x[ok]), rankdata(y[ok])) if ok.sum() >= 4 else np.nan


def partial_spearman(x, y, C):
    """Spearman correlation of x and y after the ranks of the columns of C are regressed out of both rank vectors."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(C).all(1)
    C = C[:, [j for j in range(C.shape[1]) if np.ptp(C[ok, j]) > 0]] if ok.any() else C
    if ok.sum() < C.shape[1] + 5:
        return np.nan
    R = np.column_stack([np.ones(ok.sum())] + [rankdata(C[ok, j]) for j in range(C.shape[1])])
    res = lambda v: v - R @ np.linalg.lstsq(R, v, rcond=None)[0]
    return _corr(res(rankdata(x[ok])), res(rankdata(y[ok])))


def tail_match(ck, pool='nonTD'):
    """N_MATCH draws of (TD-tail neurons, tuning-matched neurons outside the TD tail) of one session: one neuron per TD
    neuron, nearest neighbour without replacement on label-half tuning strength and mean activity (subsets.nn_match2
    with the pool of AM2's "tuning-matched to TD" set; pool='Int' = intermediate neurons only, kept to document the
    match quality). If the pool is smaller than the TD tail, a random subset of the TD neurons is matched in each
    draw. Returns ([(TD positions, matched positions)], match quality), or (None, {}) below MIN_UNITS pairs. Quality:
    standardised mean difference TD - matched of the two matching variables, and the fraction of the matched neurons
    that lie in the TI tail."""
    st, act = ck['strength'].astype(float), ck['activity'].astype(float)
    Fz, valid = SU.features(dict(n_strength=st, n_activity=act))
    is_td = ck['cls'] == 'TD'
    td, pool = (np.intersect1d(np.flatnonzero(m), valid) for m in (is_td, ~is_td if pool == 'nonTD' else ck['cls'] == 'Int'))
    m = min(len(td), len(pool))
    if m < P.MIN_UNITS:
        return None, {}
    rng = SU.rng_for(ck['tag'], ck['sid'], 3, SALT['match'])
    pairs = []
    for _ in range(N_MATCH):
        tg = td if m == len(td) else rng.choice(td, m, replace=False)
        pairs.append((tg, SU.nn_match2(tg, pool, Fz, rng)))

    def smd(v):
        d = [(v[a].mean() - v[b].mean()) / max(np.sqrt(.5 * (v[a].var(ddof=1) + v[b].var(ddof=1))), 1e-12) for a, b in pairs]
        return float(np.mean(d))
    return pairs, dict(n_match=m, match_smd_strength=smd(st), match_smd_activity=smd(act),
                       match_frac_TI=float(np.mean([(ck['cls'][b] == 'TI').mean() for _, b in pairs])))


def derive(ck):
    """Per-neuron long table and per-session rows (one per window x readout x measure) of one checkpoint."""
    base = dict(tag=ck['tag'], sid=ck['sid'], animal=ck['animal'])
    sn, cls = ck['snCCGP'].astype(float), ck['cls']
    n = len(cls); cov = np.column_stack([ck['strength'], ck['activity']]).astype(float); qb = qbins(sn)
    s1, s2 = _sgn(ck['d1']), _sgn(ck['d2'])                            # label-half preferred side in task 1 / task 2
    opp = s1 * s2 < 0                                                  # opposite preferred sides in the two tasks
    pairs, quality = tail_match(ck)
    as_int = lambda s: np.nan_to_num(s).astype(int)                    # 0 = no preferred side
    neu, ses = [], []
    for name in ck['windows']:
        if not ck[f'ok_{name}']:
            continue
        W, WZ, CI, ACC, ACCZ, NULL, NTR = (ck[f'{k}_{name}'] for k in ('W', 'WZ', 'CI', 'ACC', 'ACCZ', 'NULL', 'NTR'))
        WN = [dict(zip(MEAS + ZT, np.concatenate([normalise(W[i]), normalise(WZ[i])]))) for i in range(len(READOUTS))]
        for i, r in enumerate(READOUTS):
            sgn = pref_sign(ck['d1'], ck['d2'], r)
            stable = {m: (CI[i, j, 0] > 0) | (CI[i, j, 1] < 0) for j, m in enumerate(CI_KINDS)}
            acc = {**dict(zip(KINDS, ACC[i])), **dict(zip(ZT, ACCZ[i]))}
            null = dict(zip(CI_KINDS, NULL[i]))
            p_acc = {m: float((1 + (null[m] >= acc[m][0]).sum()) / (1 + null[m].size)) for m in CI_KINDS}
            p_acc['pat'] = p_acc['logit']                              # the pattern belongs to the logistic readout
            neu.append(pd.DataFrame(dict(**base, window=name, readout=r, pos=np.arange(n), cls=cls, snCCGP=sn, qbin=qb, sgn=as_int(sgn),
                                         sgn1=as_int(s1), sgn2=as_int(s2), **{f'w_{m}': WN[i][m] for m in MEAS},
                                         stable_logit=stable['logit'], stable_cd=stable['cd'])))
            for m, w in WN[i].items():
                a, s = np.abs(w), w * sgn
                pat = 'pat_zt' if m in ZT else 'pat'
                row = dict(**base, window=name, readout=r, kind=m, n=n, ntr=int(NTR[i]), n_sign0=int(np.isnan(sgn).sum()),
                           rho_abs=spearman(a, sn), rho_signed=spearman(s, sn), prho_abs=partial_spearman(a, sn, cov),
                           prho_signed=partial_spearman(s, sn, cov), r_w_pat=_corr(w, WN[i][pat]) if m != pat else np.nan, **quality)
                mi = cls == 'Int'                                       # does the weight follow the index outside the tails?
                row['rho_abs_int'] = spearman(a[mi], sn[mi]) if mi.sum() >= P.MIN_GROUP else np.nan
                if m in acc:
                    row.update(acc=acc[m][0], acc_t1=acc[m][1], acc_t2=acc[m][2])
                if m in null:
                    row.update(acc_null95=float(np.percentile(null[m], 95)), acc_p=p_acc[m])
                if m in p_acc:                                          # rho only where the readout works at all
                    row['rho_abs_work'] = row['rho_abs'] if p_acc[m] < ALPHA else np.nan
                if m in stable:
                    st = stable[m]
                    row.update(frac_stable=float(st.mean()), n_stable=int(st.sum()),
                               rho_abs_stable=spearman(a[st], sn[st]) if st.sum() >= P.MIN_GROUP else np.nan)
                if r in ('pooled', 'xor'):                              # how close is the readout to a within-task choice readout?
                    row.update(r_abs_w1=_corr(a, np.abs(WN[0][m])), r_abs_w2=_corr(a, np.abs(WN[1][m])))
                for g in GROUPS:                                       # group quantities need >= MIN_UNITS neurons of the group
                    mg = cls == g; ng = int(mg.sum())
                    row.update({f'n_{g}': ng, f'n_opp_{g}': int((opp & mg).sum()), f'size_{g}': ng / n,
                                f'share_{g}': float(a[mg].sum() / a.sum()) if a.sum() > 0 else np.nan,
                                f'ratio_{g}': _gmean(a, mg), f'sw_{g}': _gmean(s, mg), f'sw_{g}_any': _gmean(s, mg, 1),
                                f'sw1_{g}': _gmean(w * s1, mg), f'sw2_{g}': _gmean(w * s2, mg), f'sw12_{g}': _gmean(w * (s1 + s2) / 2, mg)})
                if pairs:                                              # TD against tuning-matched neurons outside the TD tail
                    mean = lambda v, k: float(np.mean([_gmean(v, p[k], 1) for p in pairs]))
                    row.update(ratio_TDm=mean(a, 0), ratio_matchTD=mean(a, 1), sw_TDm=mean(s, 0), sw_matchTD=mean(s, 1))
                ses.append(row)
    return (pd.concat(neu, ignore_index=True) if neu else pd.DataFrame()), ses


def skipped(cks):
    rows = [dict(tag=k['tag'], sid=k['sid'], animal=k['animal'], part=p, reason=r, n_neurons=len(k['cls']))
            for k in cks for p, r in zip(np.atleast_1d(k['skip_part']), np.atleast_1d(k['skip_reason']))]
    return pd.DataFrame(rows, columns=['tag', 'sid', 'animal', 'part', 'reason', 'n_neurons'])


def cuts(cks):
    """Label-half tail limits per species: the largest TD and the smallest TI snCCGP over all cached sessions."""
    out = {}
    for tag in P.SPECIES:
        sn = np.concatenate([k['snCCGP'] for k in cks if k['tag'] == tag] or [np.zeros(0)])
        cl = np.concatenate([k['cls'] for k in cks if k['tag'] == tag] or [np.zeros(0, str)])
        if (cl == 'TD').any() and (cl == 'TI').any():
            out[tag] = dict(TD=float(sn[cl == 'TD'].max()), TI=float(sn[cl == 'TI'].min()), p01=float(np.percentile(sn, 1)), p99=float(np.percentile(sn, 99)))
    return out


def group_sessions(S):
    """{species: {window: {group: {animal: sessions with >= MIN_UNITS neurons of that part of the index}}}}: the sessions
    behind every group quantity (they differ between groups; 'matchTD' = TD against tuning-matched neurons)."""
    out = {}
    if not len(S):
        return out
    d = S[(S.readout == 'pooled') & (S.kind == 'logit')]
    for (tag, win), q in d.groupby(['tag', 'window'], sort=False):
        cols = {**{g: f'ratio_{g}' for g in GROUPS}, 'matchTD': 'ratio_matchTD', 'all': 'rho_abs'}
        out.setdefault(tag, {})[win] = {g: {str(a): int(v) for a, v in q[q[c].notna()].groupby('animal').size().items()} if c in q else {}
                                        for g, c in cols.items()}
    return out


def match_quality(cks):
    """{species: {pool: mean over the eligible sessions of the match quality}} for the pool that is used (every neuron
    outside the TD tail) and for intermediate neurons only: label-half quantities, no readout involved."""
    out = {}
    for tag in P.SPECIES:
        for pool in ('nonTD', 'Int'):
            q = pd.DataFrame([x for x in (tail_match(k, pool)[1] for k in cks if k['tag'] == tag and k[f'ok_{WINDOWS[tag][0]}']) if x])
            if len(q):
                out.setdefault(tag, {})[pool] = dict(n_sessions=len(q), **{c: float(v) for c, v in q.mean().items()})
    return out


def curves(N):
    """Weight against the index. Binned: means in the 20 within-session quantile bins of snCCGP, then mean and SEM
    over sessions. LOWESS (statsmodels, frac 0.4, no robustness iterations so that it estimates a mean like the bins)
    on the neurons of all sessions together (weights are normalised within session), on a 60-point grid between the
    1st and 99th percentile of snCCGP. Measures: 'abs' = normalised |weight|, 'signed' = normalised signed weight;
    for the pooled readout also 'signed_t1' / 'signed_t2' = the weight signed by the preferred side in task 1 / task 2."""
    from statsmodels.nonparametric.smoothers_lowess import lowess
    bins, low = [], []
    if not len(N):
        return pd.DataFrame(), pd.DataFrame()
    sign = lambda s: s.where(s != 0)                                   # 0 = no preferred side -> no signed weight
    for (tag, win, r), d in N[N.qbin >= 0].groupby(['tag', 'window', 'readout'], sort=False):
        grid = np.linspace(*np.percentile(d.snCCGP, [1, 99]), 60)
        for m in VIEWS:
            meas = [('abs', d[f'w_{m}'].abs()), ('signed', d[f'w_{m}'] * sign(d.sgn))]
            if r == 'pooled':
                meas += [('signed_t1', d[f'w_{m}'] * sign(d.sgn1)), ('signed_t2', d[f'w_{m}'] * sign(d.sgn2))]
            for name, v in meas:
                q = d.assign(v=v).groupby(['sid', 'qbin'])[['snCCGP', 'v']].mean().reset_index()
                g = q.groupby('qbin').agg(x=('snCCGP', 'mean'), mean=('v', 'mean'), sem=('v', 'sem'), n_sessions=('v', 'count')).reset_index()
                bins.append(g.assign(tag=tag, window=win, readout=r, kind=m, measure=name))
                ok = v.notna().to_numpy()
                low.append(pd.DataFrame(dict(tag=tag, window=win, readout=r, kind=m, measure=name, x=grid,
                                             y=lowess(v.to_numpy()[ok], d.snCCGP.to_numpy()[ok], frac=LOWESS_FRAC, it=0, xvals=grid))))
    return pd.concat(bins, ignore_index=True), pd.concat(low, ignore_index=True)


# ═══ time-resolved summary ═══════════════════════════════════════════════════════════════════════════════════════════
def _rho_bins(A, sn):
    """Spearman rho along the last (neuron) axis between A (..., n) and sn (n,)."""
    ra = rankdata(A, axis=-1); rs = rankdata(sn)
    ra = ra - ra.mean(-1, keepdims=True); rs = rs - rs.mean()
    with np.errstate(invalid='ignore', divide='ignore'):
        return (ra * rs).sum(-1) / np.sqrt((ra ** 2).sum(-1) * (rs ** 2).sum())


def time_summary(cks, tag):
    """Group share of |weight| over time for one species. Returns (dict of arrays for time_<tag>.npz, cluster rows).
    ratio = share of |weight| / share of neurons = mean normalised |weight| of the group (NaN when the group has fewer
    than MIN_UNITS neurons, so the groups can rest on different sessions: n_group); rho = Spearman(|weight|, snCCGP)
    per bin; acc (session, readout, logit / cd, bin, [all, task-1, task-2 trials]). Cluster-mass tests (sign flip
    across sessions): ratio - 1 for every group, and rho against 0."""
    ok = [k for k in cks if k['tag'] == tag and k['ok_time']]
    if not ok:
        return None, []
    t = ok[0]['t']; S, R, M, B = len(ok), len(TIME_READOUTS), len(TIME_MEAS), len(t)
    share = np.full((S, R, M, 3, B), np.nan); ratio = np.full_like(share, np.nan); size = np.zeros((S, 3)); rho = np.full((S, R, M, B), np.nan)
    for s, k in enumerate(ok):
        A = np.abs(k['W_time'].astype(float)); tot = A.sum(-1)
        for g, name in enumerate(GROUPS):
            m = k['cls'] == name; size[s, g] = m.mean()
            with np.errstate(invalid='ignore', divide='ignore'):
                share[s, :, :, g] = A[..., m].sum(-1) / tot
            if m.sum() >= P.MIN_UNITS:
                ratio[s, :, :, g] = share[s, :, :, g] / size[s, g]
        rho[s] = _rho_bins(A, k['snCCGP'].astype(float))
    sig_ratio = np.zeros((R, M, 3, B), bool); sig_rho = np.zeros((R, M, B), bool); rows = []; seed = 300

    def test(D, quantity, r, m):
        nonlocal seed
        seed += 1
        o = ST.cluster_signflip(D, seed=seed)
        for cl in o['clusters']:
            b = np.flatnonzero(o['labels'] == cl['id'])
            rows.append(dict(tag=tag, readout=TIME_READOUTS[r], kind=TIME_MEAS[m], quantity=quantity, sign=cl['sign'], t_start=float(t[b[0]]),
                             t_end=float(t[b[-1]]), mass=cl['mass'], size=cl['size'], p=cl['p'], n_sessions=int(np.isfinite(D).all(1).sum())))
        return o['sig']
    for r in range(R):
        for m in range(M):
            for g, name in enumerate(GROUPS):
                sig_ratio[r, m, g] = test(ratio[:, r, m, g] - 1.0, f'share of |weight| / share of neurons - 1, {name}', r, m)
            sig_rho[r, m] = test(rho[:, r, m], 'rho(|weight|, snCCGP)', r, m)
    return dict(t=t, share=share, ratio=ratio, size=size, rho=rho, acc=np.stack([k['ACC_time'] for k in ok]), sig_ratio=sig_ratio,
                sig_rho=sig_rho, sids=np.array([k['sid'] for k in ok]), animals=np.array([k['animal'] for k in ok]),
                n_group=np.array([[int((k['cls'] == g).sum()) for g in GROUPS] for k in ok]),
                pur_latency_s=np.stack([k['pur_latency_s'] for k in ok]),
                readouts=np.array(TIME_READOUTS), meas=np.array(TIME_MEAS), groups=np.array(GROUPS)), rows


# ═══ tests and verdicts ══════════════════════════════════════════════════════════════════════════════════════════════
QUANTITY = {'rho_abs': 'Spearman rho(|weight|, snCCGP)', 'rho_signed': 'Spearman rho(signed weight, snCCGP)',
            'prho_abs': 'partial rho(|weight|, snCCGP | tuning strength, activity)', 'rho_abs_stable': 'rho(|weight|, snCCGP), stable neurons only',
            'rho_abs_int': 'rho(|weight|, snCCGP), intermediate neurons only',
            'rho_abs_work': 'rho(|weight|, snCCGP), sessions whose readout exceeds its label-shuffle null only',
            'frac_stable': 'fraction of neurons whose weight interval excludes 0', 'acc': '5-fold cross-validated accuracy',
            'acc_t1': 'cross-validated accuracy, task-1 trials', 'acc_t2': 'cross-validated accuracy, task-2 trials',
            'r_w_pat': 'Pearson r across neurons between this measure and the activation pattern',
            'r_abs_w1': 'Pearson r across neurons between |weight| and |weight| of the task-1 choice readout',
            'r_abs_w2': 'Pearson r across neurons between |weight| and |weight| of the task-2 choice readout',
            'sw_TD-sw_TI': 'mean signed weight, TD - TI',
            'sw1_TD-sw2_TD': 'mean weight of TD neurons, signed by the task-1 preferred side - by the task-2 preferred side',
            'ratio_TDm-ratio_matchTD': 'mean normalised |weight|, TD - tuning-matched to TD',
            'sw_TDm-sw_matchTD': 'mean signed weight, TD - tuning-matched to TD',
            'rho_abs-rho_abs': 'rho(|weight|, snCCGP): weights - activation patterns'}
QUANTITY.update({f'ratio_{g}': f'share of |weight| / share of neurons, {g}' for g in GROUPS})
QUANTITY.update({f'sw_{g}': f'mean signed weight, {g}' for g in GROUPS})
QUANTITY.update({f'sw_{g}_any': f'mean signed weight, {g} (no minimum group size)' for g in GROUPS})
QUANTITY.update({f'sw{k}_{g}': f'mean weight signed by the task-{k} preferred side, {g}' for g in GROUPS for k in (1, 2)})
QUANTITY.update({f'sw12_{g}': f'mean weight signed by each task in turn (mean of the two signings), {g}' for g in GROUPS})
MU = {'acc': 0.5, 'acc_t1': 0.5, 'acc_t2': 0.5, 'frac_stable': 0.05, 'ratio_TI': 1.0, 'ratio_Int': 1.0, 'ratio_TD': 1.0}
PREDICTION = {('rho_abs', 'pooled'): '> 0', ('rho_abs', 'xor'): '< 0', ('sw_TD', 'pooled'): '<= 0', ('ratio_TDm-ratio_matchTD', 'pooled'): '< 0'}


def _test_job(spec, a, b, animals):
    """One row of tests.csv: one-sample (b is None) or paired test with the session as the unit."""
    W = pd.DataFrame(dict(a=a, animal=animals))
    if b is None:
        row = ST.one_sample(W, 'a', mu=spec['reference'], label=spec['quantity'])
    else:
        row = ST.paired(W.assign(b=b), 'a', 'b', label=spec['quantity'])
    return {**spec, **{k: row[k] for k in ('n', 'mean_a', 'mean_b', 'effect', 'ci_lo', 'ci_hi', 'p', 'frac_sessions', 'n_animals', 'per_animal')}}


def tests(S, n_jobs=P.N_JOBS):
    """tests.csv. Primary: P7_pooled, P7_xor (both species), P8 (FEF; fixed by construction, kept for the record) and
    P8b (FEF; TD against tuning-matched neurons, its replacement agreed at STOP 1); everything else is exploratory.
    effect = mean over sessions of (value - reference) or of the paired difference; CI = hierarchical bootstrap of that
    mean; p = Wilcoxon signed-rank across sessions; frac_sessions = fraction of sessions with a positive difference."""
    if not len(S):
        return pd.DataFrame()
    jobs = []

    def add(d, col, kind, col_b=None, kind_b=None):
        a = d[d.kind == kind].set_index('sid')
        if col not in a or a[col].notna().sum() == 0:
            return
        tag, win, r = a.tag.iloc[0], a.window.iloc[0], a.readout.iloc[0]
        first = win == WINDOWS[tag][0] and kind == 'logit' and kind_b is None
        key = col if col_b is None else f'{col}-{col_b}'
        tid = {('rho_abs', 'pooled'): 'P7_pooled', ('rho_abs', 'xor'): 'P7_xor', ('sw_TD', 'pooled'): 'P8',
               ('ratio_TDm-ratio_matchTD', 'pooled'): 'P8b'}.get((key, r)) if first else None
        primary = tid is not None and (tid not in ('P8', 'P8b') or tag == 'fef')
        spec = dict(test_id=tid if primary else f'{col}{"-" + col_b if col_b else ""}|{r}|{kind}{"-" + kind_b if kind_b else ""}|{win}',
                    primary=primary, species=tag, window=win, readout=r, kind=kind if kind_b is None else f'{kind} - {kind_b}',
                    quantity=QUANTITY[key], prediction=PREDICTION.get((key, r), ''),
                    reference=MU.get(col, 0.0) if col_b is None else np.nan)
        b = None if col_b is None else d[d.kind == (kind_b or kind)].set_index('sid')[col_b].reindex(a.index).to_numpy()
        jobs.append((spec, a[col].to_numpy(), b, a.animal.to_numpy()))
    for (tag, win, r), d in S.groupby(['tag', 'window', 'readout'], sort=False):
        for m in MEAS + ZT:
            add(d, 'rho_abs', m)
        for m in VIEWS + ZT:
            add(d, 'prho_abs', m)
        for m in VIEWS:
            add(d, 'rho_signed', m); add(d, 'rho_abs_int', m); add(d, 'rho_abs_work', m)
            for g in GROUPS:
                add(d, f'ratio_{g}', m); add(d, f'sw_{g}', m)
            add(d, 'sw_TD', m, col_b='sw_TI')
            add(d, 'ratio_TDm', m, col_b='ratio_matchTD'); add(d, 'sw_TDm', m, col_b='sw_matchTD')
        for m in CI_KINDS:
            add(d, 'rho_abs_stable', m); add(d, 'frac_stable', m); add(d, 'r_w_pat', m)
            add(d, 'rho_abs', m, col_b='rho_abs', kind_b='pat')
        for m in KINDS + ZT[:2]:
            add(d, 'acc', m)
        if r in ('pooled', 'xor'):
            for m in VIEWS:
                add(d, 'r_abs_w1', m); add(d, 'r_abs_w2', m)
            for m in ('logit', 'cd', 'logit_zt', 'cd_zt'):
                add(d, 'acc_t1', m); add(d, 'acc_t2', m)
            add(d, 'sw_TD_any', 'logit')
        if r == 'pooled':                                               # the P8 quantity and what stands beside it
            for m in ('logit_lo', 'logit_hi') + ZT:
                add(d, 'sw_TD', m)
            for m in VIEWS:
                for g in GROUPS:
                    add(d, f'sw1_{g}', m); add(d, f'sw2_{g}', m); add(d, f'sw12_{g}', m)
                add(d, 'sw1_TD', m, col_b='sw2_TD')
    rows = Parallel(n_jobs=min(n_jobs, max(1, len(jobs) // 8)), backend='loky')(delayed(_test_job)(*j) for j in jobs)
    T = pd.DataFrame(rows).rename(columns={'mean_a': 'mean', 'mean_b': 'mean_b_or_reference', 'p': 'p_wilcoxon', 'frac_sessions': 'frac_sessions_positive'})
    return T.sort_values('primary', ascending=False, kind='stable').reset_index(drop=True)


def _pick(T, tag, col, r, kind):
    """The primary-window row of one quantity (a key of QUANTITY) for one readout and kind (None if absent)."""
    if not len(T):
        return None
    d = T[(T.species == tag) & (T.window == WINDOWS[tag][0]) & (T.readout == r) & (T.kind == kind) & (T.quantity == QUANTITY[col])]
    return d.iloc[0] if len(d) else None


def _state(row, sign):
    """'holds' (CI of the mean excludes 0 on the predicted side), 'reversed', 'null', or None (fewer than 5 sessions)."""
    if row is None or row.n < 5 or not np.isfinite([row.ci_lo, row.ci_hi]).all():
        return None
    lo, hi = sorted((sign * row.ci_lo, sign * row.ci_hi))
    return 'holds' if lo > 0 else ('reversed' if hi < 0 else 'null')


def _fmt(row, what):
    if row is None:
        return f'{what}: no eligible session'
    ci = f' [{row.ci_lo:+.3f}, {row.ci_hi:+.3f}], p = {row.p_wilcoxon:.2g}' if np.isfinite([row.ci_lo, row.ci_hi, row.p_wilcoxon]).all() else ''
    return f'{what} = {row.effect:+.3f}{ci}, {row.frac_sessions_positive:.0%} of {int(row.n)} sessions > 0'


def _primary(S, tag, r, kind='logit'):
    """Session rows of one readout in the primary window of one species."""
    return S[(S.tag == tag) & (S.window == WINDOWS[tag][0]) & (S.readout == r) & (S.kind == kind)] if len(S) else S


def _p7(T, S, kind):
    comp = {(tag, r): _pick(T, tag, 'rho_abs', r, kind) for tag in P.SPECIES for r in ('pooled', 'xor')}
    st = {k: _state(v, +1 if k[1] == 'pooled' else -1) for k, v in comp.items()}
    obs = {tag: '; '.join(_fmt(comp[(tag, r)], f'{r} rho') for r in ('pooled', 'xor')) for tag in P.SPECIES}
    if any(v is None for v in st.values()):
        return obs, 'not testable', 'fewer than 5 eligible sessions in at least one species'
    n_hold = sum(v == 'holds' for v in st.values())
    verdict = 'supports' if n_hold == 4 else ('against' if n_hold == 0 else 'partly')
    # the component that decides: the one whose CI bound on the predicted side is lowest
    k = min(comp, key=lambda q: (1 if q[1] == 'pooled' else -1) * (comp[q].ci_lo if q[1] == 'pooled' else comp[q].ci_hi))
    return obs, verdict, f'{k[1]} readout, {P.SPECIES_LABEL[k[0]]}: rho = {comp[k].effect:+.3f} [{comp[k].ci_lo:+.3f}, {comp[k].ci_hi:+.3f}] ({st[k]}); ' \
                         f'{n_hold} of 4 components hold'


def _p7_beside(T, S, kind):
    """What stands beside the XOR component of P7 (exploratory): is the XOR readout a working readout of the
    interaction, and does its rho survive when tuning strength is taken out?"""
    out = {}
    for tag in P.SPECIES:
        d = _primary(S, tag, 'xor', 'logit')
        works = f'XOR accuracy above its label-shuffle null in {int((d.acc_p < ALPHA).sum())} of {len(d)} sessions' if len(d) else 'no eligible session'
        out[tag] = '; '.join([works, _fmt(_pick(T, tag, 'rho_abs_work', 'xor', kind), 'XOR rho in those sessions'),
                              _fmt(_pick(T, tag, 'prho_abs', 'xor', kind), 'XOR partial rho (tuning strength, activity)'),
                              _fmt(_pick(T, tag, 'rho_abs', 'xor', f'{kind}_zt'), 'XOR rho, each task z-scored on its own'),
                              _fmt(_pick(T, tag, 'r_abs_w1', 'xor', kind), 'r(|XOR weight|, |task-1 choice weight|)'),
                              _fmt(_pick(T, tag, 'r_abs_w2', 'xor', kind), 'r(|XOR weight|, |task-2 choice weight|)')])
    return out


def _p8(T, S, kind):
    row = {tag: _pick(T, tag, 'sw_TD', 'pooled', kind) for tag in P.SPECIES}
    obs = {tag: _fmt(row[tag], 'TD signed weight') for tag in P.SPECIES}
    r = row['fef']
    if r is None or r.n < 5 or not np.isfinite([r.ci_lo, r.ci_hi]).all():
        return obs, 'not testable', 'fewer than 5 eligible FEF sessions'
    verdict = 'against' if r.ci_lo > 0 else ('supports' if r.effect <= 0 else 'partly')
    return obs, verdict, f'Macaque FEF: mean TD signed weight = {r.effect:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}], {1 - r.frac_sessions_positive:.0%} of ' \
                         f'{int(r.n)} sessions <= 0 (>= 0 by construction: this outcome of the pre-specified rule is mechanical, see by_construction)'


def _p8b(T, S, kind):
    """The replacement of P8 (agreed at STOP 1): in the pooled readout, is the mean normalised |weight| of TD neurons
    lower than that of tuning-matched neurons outside the TD tail? |weight| uses no label-half sign, so it can come out
    either way."""
    row = {tag: _pick(T, tag, 'ratio_TDm-ratio_matchTD', 'pooled', kind) for tag in P.SPECIES}
    obs = {tag: _fmt(row[tag], 'pooled |weight|, TD - tuning-matched') for tag in P.SPECIES}
    r = row['fef']; st = _state(r, -1)
    if st is None:
        return obs, 'not testable', 'fewer than 5 eligible FEF sessions'
    verdict = {'holds': 'supports', 'reversed': 'against', 'null': 'not decided'}[st]
    return obs, verdict, f'Macaque FEF: TD - tuning-matched = {r.effect:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}], ' \
                         f'{1 - r.frac_sessions_positive:.0%} of {int(r.n)} sessions below 0'


def _p8_beside(T, S, kind):
    """What stands beside P8 (exploratory): do the two tasks' preferred sides of TD neurons hold in the decode half
    (within-task readouts), which task the pooled readout sides with, and TD against tuning-matched neurons outside the TD tail."""
    out = {}
    for tag in P.SPECIES:
        out[tag] = '; '.join([_fmt(_pick(T, tag, 'sw_TD', 'w1', kind), 'TD, task-1 readout signed by the task-1 preferred side'),
                              _fmt(_pick(T, tag, 'sw_TD', 'w2', kind), 'TD, task-2 readout signed by the task-2 preferred side'),
                              _fmt(_pick(T, tag, 'sw1_TD', 'pooled', kind), 'TD, pooled readout signed by the task-1 preferred side'),
                              _fmt(_pick(T, tag, 'sw2_TD', 'pooled', kind), 'by the task-2 preferred side'),
                              _fmt(_pick(T, tag, 'sw12_TD', 'pooled', kind), 'mean of the two signings'),
                              _fmt(_pick(T, tag, 'ratio_TDm-ratio_matchTD', 'pooled', kind), 'pooled |weight|, TD - tuning-matched neurons outside the TD tail'),
                              _fmt(_pick(T, tag, 'sw_TDm-sw_matchTD', 'pooled', kind), 'pooled signed weight, TD - tuning-matched')])
    return out


def _opposite(S, tag):
    """'x of y (z%)' TD neurons with opposite label-half preferred sides, in the sessions behind the P8 quantity."""
    d = _primary(S, tag, 'pooled'); d = d[d.sw_TD.notna()] if len(d) else d
    return f'{int(d.n_opp_TD.sum())} of {int(d.n_TD.sum())} ({d.n_opp_TD.sum() / d.n_TD.sum():.0%})' if len(d) and d.n_TD.sum() else 'no eligible session'


def verdicts(T, S):
    """verdicts.csv: one row per primary test. Decision rules (fixed before any result):
    P7  four components (pooled > 0, XOR < 0, in each species); a component holds when the hierarchical-bootstrap CI of
        the mean per-session rho excludes 0 on the predicted side. supports = 4 of 4, against = 0 of 4, partly otherwise.
    P8  FEF, mean signed weight of TD neurons in the pooled readout (sessions with >= MIN_UNITS TD neurons).
        against = CI above 0; supports = mean <= 0; partly = mean > 0 with a CI that includes 0. Fixed by construction.
    P8b FEF, mean normalised |weight| of TD neurons minus that of tuning-matched neurons, pooled readout.
        supports = CI below 0; against = CI above 0; not decided otherwise.
    The same rules are applied to the activation patterns (columns *_patterns). leading_verdict is the one to read: the
    pattern verdict when the two views differ (weights of correlated populations can be large for neurons that cancel
    noise), and 'not testable' when a view is not testable or when the pre-specified quantity is fixed by construction
    (P8). by_construction says what is expected before any data; beside_* hold the exploratory quantities added before
    the full run that can come out either way."""
    opp = {tag: _opposite(S, tag) for tag in P.SPECIES}
    rows = []
    for tid, pred, fn, beside, fixed, built, note in (
            ('P7', 'rho(|weight|, snCCGP) > 0 for the pooled readout and < 0 for the XOR readout, in both species', _p7, _p7_beside, False,
             'Pooled component: partly expected (snCCGP is high when a neuron keeps its preferred side, which is what a pooled choice readout '
             'needs). XOR component: with one z-score over both tasks the XOR weight is the choice difference in task 1 minus that in task 2 '
             'in common units, so where one task has the larger choice modulation (FEF: the saccade at movement onset) |XOR weight| follows '
             'the tuning strength in that task, which rises with snCCGP; this pushes the XOR rho towards >= 0.',
             'Read the XOR component with the partial rho, the per-task z-score row and the per-task accuracy of the XOR readout (beside_*). '
             'FEF: task identity is confounded with time in session in 24 of 26 sessions.'),
            ('P8', 'Macaque FEF: mean signed weight of TD neurons in the pooled readout <= 0 (their preferred sides conflict across tasks)', _p8, _p8_beside, True,
             f'Yes, >= 0: {opp["fef"]} FEF TD neurons (mouse {opp["mouse"]}) have opposite label-half preferred sides in the two tasks. For '
             'such a neuron the pooled weight signed by the task-1 side is the exact negative of the weight signed by the task-2 side, and '
             'sign(d1 + d2) picks the task that dominates in the label half. The quantity therefore measures whether the decode-half weight '
             'follows the label-half dominant task (split-half reliability); it can be <= 0 only through noise.',
             'The outcome of the pre-specified rule is not evidence about the prediction. Sign from the label half, weights from the decode '
             'half. beside_*: the weight signed by each task separately (which task the pooled readout sides with) and TD against '
             'tuning-matched neurons outside the TD tail (|weight| uses no label-half sign). Mouse values for reference only.'),
            ('P8b', 'Macaque FEF: in the pooled readout, TD neurons get a lower mean |weight| than tuning-matched neurons outside the TD tail '
                    '(replacement of P8, agreed at STOP 1)', _p8b, _p8_beside, False,
             'Not mechanically: |weight| uses no label-half sign, and the matched neurons have the same label-half tuning strength and mean '
             'activity. A lower |weight| is nevertheless the expected outcome if the opposite preferred sides that TD neurons show in the '
             'label half are real, because such a neuron gives conflicting evidence to a readout that has to work in both tasks; the test '
             'asks whether this holds on the independent decode-half trials.',
             'Tuning-matched = nearest neighbours on label-half tuning strength and mean activity among neurons outside the TD tail (about '
             '40% of the FEF matches lie in the TI tail, because intermediate neurons alone cannot reach the tuning strength of TD neurons). '
             'Mouse values for reference only.')):
        (ow, vw, dw), (op, vp, dp) = fn(T, S, 'logit'), fn(T, S, 'pat')
        testable = 'not testable' not in (vw, vp)
        bw, bp = beside(T, S, 'logit'), beside(T, S, 'pat')
        rows.append(dict(id=tid, prediction=pred, observed_mouse=ow['mouse'], observed_fef=ow['fef'], verdict=vw, deciding_number=dw,
                         observed_mouse_patterns=op['mouse'], observed_fef_patterns=op['fef'], verdict_patterns=vp, deciding_number_patterns=dp,
                         weights_and_patterns_agree=(vw == vp) if testable else np.nan,
                         leading_verdict=vp if (testable and not fixed) else 'not testable', by_construction=built,
                         beside_mouse=bw['mouse'], beside_fef=bw['fef'], beside_mouse_patterns=bp['mouse'], beside_fef_patterns=bp['fef'], note=note))
    return pd.DataFrame(rows)


def timing(cks):
    """Seconds per session by species, and the projected wall time of the full run at 20 workers (one job per session:
    the larger of the longest session and total / 20, with the measured mean scaled to all sessions of the species)."""
    out = {}; tot = 0.0; longest = 0.0
    for tag in P.SPECIES:
        d = {k['sid']: dict(seconds=round(float(k['seconds']), 2), **{p: round(float(k[f'seconds_{p}']), 2) for p in WINDOWS[tag] + ('time',)},
                            n_neurons=len(k['cls'])) for k in cks if k['tag'] == tag}
        if not d:
            continue
        s = np.array([v['seconds'] for v in d.values()]); n_all = len(P.RSD.sessions(tag))
        out[tag] = dict(sessions=d, n=len(s), mean_s=float(s.mean()), median_s=float(np.median(s)), max_s=float(s.max()),
                        n_sessions_full_run=n_all, projected_cpu_s_full_run=float(s.mean() * n_all))
        tot += s.mean() * n_all; longest = max(longest, s.max())
    out['projected_wall_s_full_run_20_workers'] = float(max(longest, tot / 20))
    return out
