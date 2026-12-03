"""AM4 — order of task-specific and shared choice signals (Part A) and single-trial lead-lag (Part B).

Adapted from Tafazoli et al. 2025 (onset: Fig. 2g; trial-by-trial transfer between subspaces: Fig. 3c-e). Everything is
read from the shared cache; the readout is the pipeline readout (class-mean difference, unit norm, midpoint threshold).

PART A, population timing (decode half, per-task z-score per bin; mouse cue-aligned, FEF target-aligned)
    curves    within-task accuracy over time (5-fold, the fold rule of readout.within_ct) of all choice neurons, of TI
              and TD subsets with n = min(n_TI, n_TD) neurons (20 draws, curve = mean over draws) and of tuning-matched
              TI-TD pairs (label-half tuning strength within 0.1 d', closest pairs first, each neuron once; sessions
              with >= 6 pairs); across-task accuracy of all choice neurons (readout trained in the OTHER task at the same
              time from the event, applied unchanged). FEF across-task curves exist on the bins common to the two target
              alignments.
    score     BALANCED accuracy (mean of the two per-side hit rates) is primary; plain accuracy (the pipeline's score) is
              the sensitivity. With unequal numbers of left and right trials the plain within-task curve and its shuffle
              null sit near the majority rate while the across-task curve sits near 0.5, so the two curves of a comparison
              would have different chance levels and pre-event levels; balanced accuracy has chance 0.5 for every curve.
    null      100 label shuffles per session (labels permuted once per shuffle inside each task; every curve of the
              session is recomputed with those labels).
    rule      a curve has an onset only if its post-event peak exceeds the 95th percentile of the shuffle PEAKS (maximum
              over the post-event bins) by 0.03 (primary rule; it allows for the peak being picked among all bins).
              Sensitivity ('pointwise'): the 95th percentile of the null at the peak bin, plus 0.03.
    onset     primary: half-rise time mu of acc(t) = base + amp * Phi((t - mu) / sigma) fitted to the RISING PHASE only
              (first bin -> post-event peak), with base fixed at the mean of the pre-event bins, 0 <= amp <= peak - base,
              sigma >= one bin and mu between the first bin and the peak. Nothing after the peak enters the fit, so a
              transient curve and a sustained curve are fitted on the same part of their time course. Not an onset, and
              counted: mu at or before the event; mu within one bin of the peak (still rising at the peak: 'edge'); a
              fit that explains less than half of the variance of the fitted bins.
              secondary, shape-free: the half-peak crossing, i.e. the first post-event time at which the curve reaches
              base + (peak - base) / 2 and stays there for one window width (linear interpolation between bins);
              secondary: first bin of the first significant cluster above the shuffle null (reuse_separation
              cluster_latency).
              Time base: within vs across on the common bins; TD vs TI on the task's own alignment (the same bins for
              the two curves of every comparison).
    mouse     dF/F (pipeline signal) is primary; the whole part is repeated on deconvolved activity (sensitivity).

PART B, single-trial lead-lag (sessions with >= 8 TI and >= 8 TD neurons; trial floors per task, see `units`)
    axes      per task X: coding direction of the TD neurons and of the TI neurons (disjoint sets), trained on LABEL-half
              trials of task X in the decode window (mouse -2..-1 s before turn onset, FEF +-50 ms around movement onset).
              Each neuron is z-scored with the mean and SD of those label-half trials and the same constants are applied
              to every decode-half bin (FEF counts are converted to rates first). Nothing of the decode half enters an
              axis. A fixed axis is a LATE axis: outside the decode window its projection need not separate the two
              choices, so the area under the ROC curve (right vs left) of both projections is stored for every bin.
    signal    decode-half correct trials of task X: d = distance to the hyperplane, s = d x (+1 right, -1 left),
              r = s minus its mean within condition at every bin; the covariates of the same bin (mouse: forward and
              lateral running velocity, view angle unless constant; FEF: eye position and velocity, movement latency),
              centred within condition, are regressed out. (The sign of s is constant within a choice side, so it cancels
              in every product r_TD * r_TI; it is kept for fidelity to the source.)
    condition mouse: choice (turn) side. FEF: movement direction x step type (primary). With hemifield as the only
              condition the 3 directions and, in pursuit, the 2 step types of a hemifield stay in r as stimulus-locked
              means, which produce a lag asymmetry that the within-hemifield trial shuffle removes as well; the
              hemifield-only version is kept as the variant 'hemifield'.
    covariate mouse movement covariates have NaN frames (about 3 %, clustered before turn onset). A window is the mean
              of its FINITE frames (mouse_cov; cache.aligned has done the same since the smoke-test review and gives
              identical windows, checked on all sessions on 2026-10-11); a window without a finite frame takes the mean
              of its condition at that bin (zero after centring). Cells filled are counted.
    C(t, t')  Pearson correlation across trials of r_TD(t) and r_TI(t'); lag profile C_lag(tau) = mean_t C(t, t + tau),
              tau > 0: TD precedes TI; asymmetry index AI = mean over the lag range of C_lag(+tau) - C_lag(-tau)
              (mouse 0.2-1.0 s, FEF 20-150 ms). The sign of C between two disjoint neuron sets is not constrained (a
              fluctuation shared by all neurons projects on each axis with the sign of its weight sum), so a lead can
              give AI of either sign: AI_sgn = AI x sign(mean C_lag inside the lag range) is reported beside AI
              (exploratory). AI_w weights every lag by its number of bin pairs (exploratory; it differs from AI only in
              short windows). Peak lag: Gaussian fitted to C_lag within twice the lag range, on the lags that at least
              5 bin pairs contribute to, sigma between half a window width and the upper lag; reported only with
              R2 >= 0.5 and the peak inside the lag range of the index and inside the fitted lags.
    controls  wrong-task TD axis (same neurons, axis of the other task, trained under that task's own label-half z-score
              = the pipeline's transfer convention, applied to task X data on task X's scale; raw and orthogonalised to
              the right-task axis); matched random axis (intermediate neurons matched to the drawn TD neurons on
              label-half tuning strength and activity, 20 draws; subsets.draw gives n = min(n_TI, n_TD) neurons, so the
              TD subsample of the same draw is its size-matched reference); TI split-half (20 splits); trial-shuffle
              null (r_TD permuted across trials within condition, 200 shuffles).
    history   for every lag, r_TI(t + tau) is predicted from r_TI at t and the two preceding bins, then r_TD at the same
              bins is added; gain in cross-validated R^2 (5 folds over trials, bins stacked; summary = lags pooled; a
              lag with fewer than 5 stacked bins is not evaluated); the reverse direction; the same trial-shuffle null.
              The raw gain carries an overfitting penalty that grows with the unexplained variance of the target, so it
              differs between the two directions whenever the two residuals differ in persistence. The quantity compared
              between directions (P11) is therefore the gain MINUS the mean of its own trial-shuffle null (dR2_corr); the
              raw difference is kept as an exploratory row. A second version uses history bins one window apart, so that
              no two bins share data ('nonoverlap'). Autocorrelation time constants of r_TD and r_TI: single exponential
              on the lags >= one window.
    variants  'fixed' (primary), 'timespec' (axes trained per bin on the label half with per-bin label-half constants),
              'alltrials' (mouse: correct and error trials, condition = cue side x turn), 'hemifield' (FEF: fixed axes,
              condition = hemifield only).
    units     one unit = one task in one window (mouse: cue onset -> +T_min and -T_min -> turn onset; FEF: saccade
              0..630 ms after target onset, pursuit 0..200 ms after target-motion onset; saccade -400..0 ms before
              movement onset is a secondary window). A bin enters a window only if its whole width lies inside it.
              One floor rule per task: >= 8 label-half trials per side in the decode window (the axis) and >= 8
              decode-half trials per side among the trials projected. A session keeps a task that passes; the session
              value of every quantity is the mean over its primary units (skipped units are listed in skipped.csv, the
              number of units per session in sessions.csv).

Seeds: every generator is subsets.rng_for(tag, sid, 4, salt, ...) with the salts in SALT below
    1 Part A neuron draws | 2 Part A label shuffles (+ signal index) | 3 Part B matched-random draws
    4 Part B TI split halves | 5 Part B trial shuffles (+ task, unit index, variant index) | 6 own-history folds
The 5-fold splits of the within-task curves use readout.within_ct's seed (42).
"""
from __future__ import annotations

import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import ndtr
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold

from analysis.adapted_methods.lib import paths as P
from analysis.adapted_methods.lib import cache as CA, readout as RO, stats as SS, subsets as SU, timeres as TR
from analysis.reuse_separation.lib.stats import cluster_latency

AM, K = 'am4', 4
SALT = dict(A_draws=1, A_shuffle=2, B_draws=3, B_split=4, B_shuffle=5, B_folds=6)
N_DRAWS = P.N_DRAWS_TIME                    # 20 neuron draws / splits
N_SHUF_A, N_SHUF_B = 100, 200               # label shuffles (Part A), trial shuffles (Part B)
PEAK_MARGIN = 0.03                          # a curve has an onset only if its peak exceeds the null 95th percentile by this
MIN_R2 = 0.5                                # ... and the fit explains at least half of the variance of the fitted bins
CALIPER, MIN_PAIRS = 0.1, 6                 # tuning-matched TI-TD pairs: d' caliper, pairs required
MIN_LL, MIN_COND = 8, 3                     # Part B: TI and TD neurons required; trials required in a condition
MIN_HIST_BINS = 5                           # own-history test: stacked bins required at a lag

SIGNALS = {'mouse': ('dff', 'deconv'), 'fef': ('spikes',)}                  # first = primary
A_SCORES = ('balanced', 'plain')                                            # first = primary
A_ALIGN = {'mouse': ('cue', 'cue'), 'fef': ('sac_targ', 'pur_targ')}        # Part A alignment of task 1, task 2
A_CURVES = ('within_all', 'across_all', 'within_TI', 'within_TD', 'within_pairTI', 'within_pairTD')
A_HALF_W = {'mouse': P.WIN_F / P.FS / 2, 'fef': P.FEF_WIN['am2'][0] / 2e3}  # half a Part A window, s
A_WIN_BINS = {'mouse': P.WIN_F // P.STEP_F, 'fef': P.FEF_WIN['am2'][0] // P.FEF_WIN['am2'][1]}   # bins per window
FIT_STATE = {'ok': 'onset', 'before': 'no onset (half-rise at or before the event)', 'edge': 'fit on the edge (still rising at the peak)',
             'poor': 'poor fit (R2 < 0.5)'}
NO_PEAK = 'no onset (peak below the null of shuffle peaks + 0.03)'

T_MIN = P.T_MIN_F[P.MOUSE_ANCHOR] / P.FS                                    # 67 frames = 4.467 s
# Part B units: (task, alignment, window start s, window end s, primary)
B_UNITS = {'mouse': ((1, 'cue', 0.0, T_MIN, True), (1, 'turn', -T_MIN, 0.0, True), (2, 'cue', 0.0, T_MIN, True), (2, 'turn', -T_MIN, 0.0, True)),
           'fef': ((1, 'sac_targ', 0.0, 0.63, True), (1, 'sac_move', -0.4, 0.0, False), (2, 'pur_targ', 0.0, 0.2, True))}
B_WIN = {'mouse': (P.WIN_F, P.STEP_F), 'fef': P.FEF_WIN['am4']}             # window, step (frames / ms)
DT = {'mouse': P.STEP_F / P.FS, 'fef': P.FEF_WIN['am4'][1] / 1e3}           # s per bin step
HALF_W = {'mouse': P.WIN_F / P.FS / 2, 'fef': P.FEF_WIN['am4'][0] / 2e3}    # half a window, s
WIN_BINS = {'mouse': P.WIN_F // P.STEP_F, 'fef': P.FEF_WIN['am4'][0] // P.FEF_WIN['am4'][1]}   # steps over which windows share data
AI_BINS = {'mouse': (3, 15), 'fef': (2, 15)}                                # lag range of the asymmetry index, in steps
L_PROF = 30                                                                 # lag profile: +-30 steps = twice the upper lag (mouse 2 s, FEF 300 ms)
AXIS_EPOCH = {'mouse': 'dec', 'fef': 'move'}
EPOCH_RATE = {'mouse': 1.0, 'fef': 1.0 / 0.1}                               # FEF: counts in 100 ms -> Hz
WIN_RATE = {'mouse': 1.0, 'fef': 1e3 / P.FEF_WIN['am4'][0]}                 # FEF: counts in 50 ms -> Hz
VARIANTS = {'mouse': ('fixed', 'timespec', 'alltrials'), 'fef': ('fixed', 'timespec', 'hemifield')}
VARIANT_NAME = dict(fixed='fixed axes', timespec='time-specific axes', alltrials='all trials, condition = cue side x turn',
                    hemifield='fixed axes, condition = hemifield only')
B_CONDS = ('main', 'wrong_raw', 'wrong_orth', 'td_draw', 'match', 'split')
NAN = float('nan')


# ═══ Part A: accuracy curves of many neuron sets at once ═════════════════════════════════════════════════════════════
def _acc_sets(Xtr, ytr, Xte, yte, M):
    """Accuracy (score, sets, B), scores = A_SCORES (balanced, plain), of the pipeline readout restricted to every neuron
    set (rows of the 0/1 matrix M), trained on (Xtr, ytr) and applied to the test trials. The readout of a subset is the
    class-mean difference of its neurons, so its decision value is the sum over the subset of d_i * (x_i - m_i)
    (d = difference, m = midpoint of the two class means): same sign as W.x - thr."""
    mu1, mu0 = Xtr[ytr == 1].mean(0), Xtr[ytr == 0].mean(0)                 # (n, B)
    d = mu1 - mu0
    dec = np.tensordot(M, d[None] * (Xte - 0.5 * (mu1 + mu0)[None]), axes=([1], [1]))     # (sets, trials, B)
    hit = (dec > 0) == (yte[None, :, None] == 1)
    acc = np.stack([0.5 * (hit[:, yte == 1].mean(1) + hit[:, yte == 0].mean(1)), hit.mean(1)])
    acc[:, (M @ d ** 2) <= 0] = np.nan                                      # no direction (readout.fit: ok = False)
    return acc


def within_sets(X, y, M, seed=42):
    """5-fold cross-validated within-task accuracy (score, sets, B); the fold rule and seed of readout.within_ct."""
    acc = [_acc_sets(X[tr], y[tr], X[te], y[te], M)
           for tr, te in StratifiedKFold(RO.N_FOLDS, shuffle=True, random_state=seed).split(X[:, :, 0], y)]
    with np.errstate(invalid='ignore'):
        return np.nanmean(acc, axis=0)


def tuning_pairs(c):
    """TI-TD pairs whose label-half tuning strengths differ by at most CALIPER d': the closest pair first, each neuron
    used once. Returns (TI positions, TD positions)."""
    ti, td, _ = SU.classes(c); s = c['n_strength'].astype(float)
    ti, td = ti[np.isfinite(s[ti])], td[np.isfinite(s[td])]
    a, b = [], []
    if len(ti) and len(td):
        D = np.abs(s[ti][:, None] - s[td][None, :])
        while True:
            i, j = np.unravel_index(np.argmin(D), D.shape)
            if not D[i, j] <= CALIPER:
                break
            a.append(ti[i]); b.append(td[j]); D[i, :] = np.inf; D[:, j] = np.inf
    return np.array(a, int), np.array(b, int)


def rise(t, acc, half_w, n_win):
    """Rising phase of one accuracy curve (no NaN; t = 0 is the event).

    base = mean of the pre-event bins (whole window before the event); peak = maximum of the post-event bins.
    Gaussian-CDF fit acc(t) = base + amp * Phi((t - mu) / sigma) on the bins from the first one to the peak (the decay
    of a transient curve is left out: it would pull the plateau down and the half-rise earlier), base fixed,
    0 <= amp <= peak - base, sigma >= one bin, mu between the first bin and the peak; mu is the half-rise time.
    fit_state: 'ok', 'before' (mu at or before the event), 'edge' (mu within one bin of the peak), 'poor' (R2 < MIN_R2
    on the fitted bins, or no rise above base).
    cross = half-peak crossing: first post-event bin from which the curve stays at or above base + (peak - base) / 2
    for n_win bins, linearly interpolated from the bin before (<= 0 when the curve is there at the event; NaN if never)."""
    t, a = np.asarray(t, float), np.asarray(acc, float)
    pre, post = t + half_w <= 1e-9, t > 1e-9
    base = float(a[pre].mean()); p = int(np.flatnonzero(post)[np.argmax(a[post])]); peak = float(a[p])
    out = dict(base=base, t_peak=float(t[p]), fit_mu=NAN, fit_sigma=NAN, fit_amp=NAN, fit_r2=NAN, fit_state='poor', cross=NAN)
    if not peak > base:
        return out
    half = base + 0.5 * (peak - base)
    stay = post & np.array([(a[i:i + n_win] >= half).all() for i in range(len(a))])
    if stay.any():
        j = int(np.flatnonzero(stay)[0])
        out['cross'] = float(t[j - 1] if a[j - 1] >= half else t[j - 1] + (half - a[j - 1]) / (a[j] - a[j - 1]) * (t[j] - t[j - 1]))
    tt, aa = t[:p + 1], a[:p + 1]
    dt, span = float(np.median(np.diff(tt))), float(tt[-1] - tt[0])
    best = None
    for mu0 in np.linspace(tt[0], t[p], 7)[1:-1]:
        for s0 in (2 * dt, span / 6):
            r = least_squares(lambda q: base + q[0] * ndtr((tt - q[1]) / q[2]) - aa, [0.9 * (peak - base), mu0, float(np.clip(s0, dt, span))],
                              bounds=([0.0, tt[0], dt], [peak - base, t[p], span]))
            if best is None or r.cost < best.cost:
                best = r
    amp, mu, sigma = (float(v) for v in best.x)
    sst = float(((aa - aa.mean()) ** 2).sum())
    r2 = 1 - 2 * best.cost / sst if sst > 0 else NAN
    state = 'poor' if not r2 >= MIN_R2 else ('edge' if mu >= t[p] - dt else ('before' if mu <= 0 else 'ok'))
    out.update(fit_mu=mu, fit_sigma=sigma, fit_amp=amp, fit_r2=r2, fit_state=state)
    return out


def onset(t, obs, null, tag):
    """Onset of one accuracy curve against its label-shuffle null (shuffles, B); see the module docstring.
    has_onset: the primary rule (peak above the 95th percentile of the shuffle peaks + PEAK_MARGIN); pointwise: the
    sensitivity rule (95th percentile of the null at the peak bin). half / cross / cluster are filled for every curve that
    passes the pointwise rule (a superset), so both rules can be tabulated; NaN where there is no valid onset."""
    obs, null = np.nan_to_num(obs, nan=0.5), np.nan_to_num(null, nan=0.5)   # a bin without a readout direction is at chance
    post = t > 1e-9
    b = int(np.flatnonzero(post)[np.argmax(obs[post])]); peak = float(obs[b])
    n95p, n95 = float(np.percentile(null[:, post].max(1), 95)), float(np.percentile(null[:, b], 95))
    out = dict(peak=peak, null95_peak=n95p, null95=n95, has_onset=bool(peak > n95p + PEAK_MARGIN), pointwise=bool(peak > n95 + PEAK_MARGIN),
               half=NAN, cluster=NAN, **rise(t, obs, A_HALF_W[tag], A_WIN_BINS[tag]))
    keep = out['pointwise']
    out.update(half=out['fit_mu'] if keep and out['fit_state'] == 'ok' else NAN, cross=out['cross'] if keep and out['cross'] > 0 else NAN,
               cluster=cluster_latency(obs, null, t)['latency'] if keep else NAN)
    return out


def _common(t1, t2):
    """Indices of the bins present in both time bases."""
    i1 = np.array([i for i, v in enumerate(t1) if np.abs(t2 - v).min() < 1e-9], int)
    return i1, np.array([int(np.argmin(np.abs(t2 - t1[i]))) for i in i1], int)


def part_a(c, signal, si, out, T):
    """Curves, nulls and onsets of one session on one signal; arrays into `out`, rows into T['onsets']."""
    tag, sid, N = c['tag'], c['sid'], len(c['n_cls'])
    d = [TR.task_data(c, k + 1, A_ALIGN[tag][k], signal=None if tag == 'fef' else signal) for k in (0, 1)]
    if not all(TR.floor_ok(x['y']) for x in d):
        T['skipped'].append(dict(part='A', unit=signal, reason='fewer than %d decode-half trials on one side of a task' % P.MIN_PER))
        return
    cm = _common(d[0]['t'], d[1]['t'])
    xc = [d[k]['X'][:, :, cm[k]] for k in (0, 1)]                           # the bins the two tasks share
    one = np.ones((1, N))
    sets = {'all': one} if N >= P.MIN_GROUP else {}
    if not sets:
        T['skipped'].append(dict(part='A', unit=f'{signal}: all choice neurons', reason=f'fewer than {P.MIN_GROUP} choice neurons ({N})'))
    draws, _ = SU.draw(c, SU.rng_for(tag, sid, K, SALT['A_draws']), N_DRAWS, kinds=('TI', 'TD'))
    if not draws:
        T['skipped'].append(dict(part='A', unit=f'{signal}: TI and TD subsets', reason=f'fewer than {P.MIN_UNITS} TI or TD neurons'))
    pti, ptd = tuning_pairs(c)
    if len(pti) >= MIN_PAIRS:
        draws = dict(draws, pairTI=pti[None], pairTD=ptd[None])
    for name, pos in draws.items():
        m = np.zeros((len(pos), N)); np.put_along_axis(m, pos, 1.0, axis=1); sets[name] = m
    if not sets:
        return
    names = list(sets); own = np.concatenate([np.full(len(sets[k]), i) for i, k in enumerate(names)])
    Mu, inv = np.unique(np.concatenate([sets[k] for k in names]), axis=0, return_inverse=True)   # identical draws once
    inv = np.asarray(inv).ravel()

    def curves(y1, y2):
        """{curve: [task 1, task 2]}, each (score, B)."""
        w = [within_sets(d[0]['X'], y1, Mu)[:, inv], within_sets(d[1]['X'], y2, Mu)[:, inv]]
        with np.errstate(invalid='ignore'):
            W = {f'within_{n}': [np.nanmean(w[k][:, own == i], 1) for k in (0, 1)] for i, n in enumerate(names)}
        if 'all' in sets:                # test task 1: readout of task 2 at the same time from the event, and vice versa
            W['across_all'] = [_acc_sets(xc[1], y2, xc[0], y1, one)[:, 0], _acc_sets(xc[0], y1, xc[1], y2, one)[:, 0]]
        return W

    obs = curves(d[0]['y'], d[1]['y'])
    if 'all' in sets:                    # the batched set path against the library readout (plain accuracy): recorded
        dev = [obs['within_all'][k][1] - RO.within_ct(d[k]['X'], d[k]['y'], diag_only=True) for k in (0, 1)]
        dev += [obs['across_all'][k][1] - RO.across_ct(xc[1 - k], d[1 - k]['y'], xc[k], d[k]['y'], diag_only=True) for k in (0, 1)]
        T['check'][signal] = float(np.max(np.abs(np.nan_to_num(np.concatenate(dev)))))
        if T['check'][signal] > 1.0 / min(len(x['y']) for x in d):          # more than one trial
            T['skipped'].append(dict(part='A', unit=f'{signal}: check (results kept)',
                                     reason=f'batched set readout differs from lib/readout.py by more than one trial (max |difference| {T["check"][signal]:.4f})'))
    rng = SU.rng_for(tag, sid, K, SALT['A_shuffle'], si)
    null = {n: ([], []) for n in obs}
    for _ in range(N_SHUF_A):
        W = curves(rng.permutation(d[0]['y']), rng.permutation(d[1]['y']))
        for n in W:
            for k in (0, 1):
                null[n][k].append(W[n][k])
    for k in (0, 1):
        out[f'A__{signal}__t__{k + 1}'] = d[k]['t']; out[f'A__{signal}__common__{k + 1}'] = cm[k]
    for n in obs:
        for k in (0, 1):
            o, nl = np.asarray(obs[n][k], float), np.asarray(null[n][k], float)       # (score, B), (shuffles, score, B)
            t = d[k]['t'][cm[k]] if n == 'across_all' else d[k]['t']
            out[f'A__{signal}__{n}__{k + 1}'] = o.astype(np.float32)
            out[f'A__{signal}__{n}__{k + 1}__null95'] = np.nanpercentile(nl, 95, axis=0).astype(np.float32)
            if n == 'within_all':        # compared with the across-task curve on the common bins
                o, nl, t = o[:, cm[k]], nl[:, :, cm[k]], t[cm[k]]
            nb = np.bincount(d[k]['y'], minlength=2)
            for j, score in enumerate(A_SCORES):
                T['onsets'].append(dict(signal=signal, score=score, task=k + 1, curve=n, n_neurons=int(sets[n[7:]].sum(1)[0]) if n != 'across_all' else N,
                                        n_trials=int(nb.sum()), n_left=int(nb[0]), n_right=int(nb[1]), t_first=float(t[0]), t_last=float(t[-1]),
                                        **onset(t, o[j], nl[:, j], tag)))


# ═══ Part B: projections, residuals, correlation maps ════════════════════════════════════════════════════════════════
def mouse_cov(c, align, ix):
    """Windowed movement covariates of the mouse (trials, bins, 5: y position, x position, y velocity, x velocity, view
    angle), each window the mean of its FINITE frames and NaN where it has none (a window mean over zero-filled NaN
    frames would shrink the covariates of those windows by one or two thirds). The windows are built here from
    cache.mouse_frames with the frame range and trial rule of cache._mouse_aligned; cache.aligned(with_cov=True) now
    returns the same windows. ix: the trials of cache.aligned(c, align), which the rows must reproduce."""
    a = P.MOUSE_ANCHOR if align == 'turn' else align
    lo, hi, tmin = (-P.PRE_CUE_F, P.T_MIN_F[P.MOUSE_ANCHOR], P.MOUSE_ANCHOR) if a == 'cue' else (-P.T_MIN_F[a], P.POST_F, a)
    _, valid, cov = CA.mouse_frames(c, align, lo, hi, anchor_tmin=tmin, with_cov=True)
    if not np.array_equal(np.flatnonzero(valid), ix):
        raise ValueError(f'mouse_cov: the trials of the {align} alignment differ from cache.aligned')
    cov = cov[valid].transpose(0, 2, 1); fin = np.isfinite(cov)
    s, n = (CA.slide(v, *B_WIN['mouse'], how='sum')[0] for v in (np.where(fin, cov, 0.0), fin))
    return np.where(n > 0, s / np.maximum(n, 1), np.nan).transpose(0, 2, 1)


def _axis(Z, y, idx, N):
    """Unit-norm coding direction of the neurons idx on the trials given, embedded in the session's neuron axis."""
    w = np.full(N, np.nan)
    W, _, ok = RO.fit(Z[:, idx], y)
    if ok[0]:
        w[:] = 0.0; w[idx] = W[0]
    return w


def auc_bins(p, y):
    """Area under the ROC curve, right vs left, of a projection at every bin: p (trials, B) -> (B,)."""
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    return (rankdata(p, axis=0)[y == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def cond_demean(A, cond):
    """A (..., trials, B): subtract the mean over the trials of each condition, per bin."""
    A = np.array(A, float, copy=True)
    for v in np.unique(cond):
        m = cond == v
        A[..., m, :] -= A[..., m, :].mean(-2, keepdims=True)
    return A


def cov_basis(Kc, cond, tol=1e-8):
    """Kc (trials, B, k) covariates -> Q (B, trials, k): per bin, an orthonormal basis of the covariates centred within
    condition (columns of numerically zero variance dropped), so that e - Q Q'e is the residual of the regression of e
    on condition and covariates. A missing value takes the mean of its condition at that bin (zero after centring, no
    leverage). Returns (Q, number of trial x bin cells with a missing covariate)."""
    Kd = np.array(Kc, float).transpose(2, 0, 1)                             # (k, trials, B)
    miss = ~np.isfinite(Kd)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)                     # a condition without a finite value at a bin
        for v in np.unique(cond):
            m = cond == v
            Kd[:, m] -= np.nanmean(Kd[:, m], axis=1, keepdims=True)
    Kd[~np.isfinite(Kd)] = 0.0
    U, s, _ = np.linalg.svd(Kd.transpose(2, 1, 0), full_matrices=False)     # (B, trials, k)
    return U * (s > tol * np.maximum(s.max(1, keepdims=True), 1e-300))[:, None, :], int(miss.any(0).sum())


def residual_unit(proj, cond, sign, Q):
    """proj (axes, trials, B) distances -> r of the module docstring, scaled to unit norm over trials at every bin
    (so that C = U_a' U_b is a Pearson correlation). The readout threshold drops out with the condition mean."""
    e = cond_demean(proj, cond)
    if Q is not None and Q.shape[2]:
        e = e - np.einsum('brk,abk->arb', Q, np.einsum('brk,arb->abk', Q, e))
    e = e * sign[None, :, None]
    nrm = np.linalg.norm(e, axis=1, keepdims=True)
    return np.divide(e, nrm, out=np.zeros_like(e), where=nrm > 1e-12)


def lag_profile(C, L=L_PROF):
    """C (..., B, B) -> (..., 2L + 1): mean of the k-th diagonal for k = -L..L (k > 0: the column, i.e. the second signal,
    is later than the row). NaN where the map has no such diagonal."""
    out = np.full(C.shape[:-2] + (2 * L + 1,), np.nan)
    for j, k in enumerate(range(-L, L + 1)):
        if abs(k) < C.shape[-1]:
            out[..., j] = np.diagonal(C, offset=k, axis1=-2, axis2=-1).mean(-1)
    return out


def asym(prof, tag, n_bins=None, L=L_PROF):
    """Asymmetry index: mean over the lag range of C_lag(+tau) - C_lag(-tau). Positive: the first signal precedes.
    With n_bins (the size of the map) every lag is weighted by its number of bin pairs, n_bins - lag (exploratory; it
    matters only when the window is not much longer than the longest lag, as in the 200-ms pursuit window)."""
    ks = np.arange(AI_BINS[tag][0], AI_BINS[tag][1] + 1)
    d = prof[..., L + ks] - prof[..., L - ks]
    if n_bins is None:
        return np.mean(d, axis=-1)
    w = np.maximum(n_bins - ks, 0).astype(float)
    return (d * w).sum(-1) / w.sum()


def gauss_peak(lag_s, prof, tag, n_bins):
    """Gaussian fit prof(tau) = base + amp * exp(-(tau - mu)^2 / (2 sigma^2)) on the lags within twice the upper lag of
    the asymmetry index that at least MIN_HIST_BINS bin pairs of the (n_bins x n_bins) map contribute to (the longest
    lags of a short window rest on one or two pairs); amp of either sign (the better fit; the sign of the correlation is
    not constrained), sigma between half a window width (overlapping windows smooth the profile with a triangle of that
    scale, so nothing narrower is a peak) and the upper lag, mu inside the fitted lags. ok: R2 >= MIN_R2, |mu| <= the
    upper lag (a peak inside the lag range of the index) and mu not on the end of the fitted lags; only then is mu
    reported as a peak lag. Returns dict(mu, sigma, amp, base, r2, ok)."""
    hi_lag, lo_sig = AI_BINS[tag][1] * DT[tag], WIN_BINS[tag] * DT[tag] / 2
    far = min(2 * hi_lag, (n_bins - MIN_HIST_BINS) * DT[tag])
    m = np.isfinite(prof) & (np.abs(lag_s) <= far + 1e-9); x, y = np.asarray(lag_s, float)[m], np.asarray(prof, float)[m]
    if len(x) < 7:
        return dict(mu=NAN, sigma=NAN, amp=NAN, base=NAN, r2=NAN, ok=False)
    best = None
    for sgn in (1.0, -1.0):
        lo, hi = ([-1, 0, x[0], lo_sig], [1, 2, x[-1], hi_lag]) if sgn > 0 else ([-1, -2, x[0], lo_sig], [1, 0, x[-1], hi_lag])
        b0 = float(np.clip(np.min(sgn * y) * sgn, -.99, .99)); a0 = float(np.clip(sgn * max(np.ptp(y), 1e-6), lo[1] + 1e-9, hi[1] - 1e-9))
        for s0 in (hi_lag / 4, hi_lag / 1.5):
            r = least_squares(lambda p: p[0] + p[1] * np.exp(-(x - p[2]) ** 2 / (2 * p[3] ** 2)) - y, [b0, a0, float(x[np.argmax(sgn * y)]), s0], bounds=(lo, hi))
            if best is None or r.cost < best.cost:
                best = r
    base, amp, mu, sigma = (float(v) for v in best.x)
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - 2 * best.cost / sst if sst > 0 else NAN
    return dict(mu=mu, sigma=sigma, amp=amp, base=base, r2=r2, ok=bool(r2 >= MIN_R2 and abs(mu) <= min(hi_lag, far - DT[tag] / 2) + 1e-9))


def exp_tau(lag_s, ac, x0):
    """Time constant of an autocorrelation profile: single exponential amp * exp(-(tau - x0) / tc) fitted to the lags
    >= x0 (the lags at which two windows share no data). Returns dict(tau, amp, edge); edge = tc on a bound (the profile
    does not decay inside the fitted range, or decays within half a step)."""
    m = np.isfinite(ac) & (lag_s >= x0 - 1e-9); x, y = lag_s[m] - x0, ac[m]
    if m.sum() < 5:
        return dict(tau=NAN, amp=NAN, edge=True)
    span, dt = float(x[-1]), float(x[1] - x[0])
    hi = 20 * span
    r = least_squares(lambda p: p[0] * np.exp(-x / p[1]) - y, [float(np.clip(y[0], 1e-3, 1.9)), span], bounds=([0, dt / 2], [2, hi]))
    return dict(tau=float(r.x[1]), amp=float(r.x[0]), edge=bool(r.x[1] > 0.99 * hi or r.x[1] < 0.51 * dt))


def perm_within(cond, rng, n):
    """n permutations of the trial order that keep every trial inside its condition: (n, trials)."""
    out = np.tile(np.arange(len(cond)), (n, 1))
    groups = [np.flatnonzero(cond == v) for v in np.unique(cond)]
    for s in range(n):
        for g in groups:
            out[s, g] = rng.permutation(g)
    return out


def history_gain(target, source, lags, g, folds):
    """Own-history test. For every lag k (steps): the target at t + k is predicted from the target at t, t - g, t - 2g
    (reduced model) and, in addition, from the source at the same three bins (full model); ordinary least squares with
    an intercept, bins stacked, 5 folds over trials. A lag with fewer than MIN_HIST_BINS stacked bins is not evaluated.
    Returns (n_lags, 5): gain in cross-validated R^2 (full - reduced), R^2 of the reduced model, and the three sums they
    come from (SSE reduced - SSE full, SSE reduced, SST), so that lags can be pooled.
    target, source: (trials, B); folds: list of test-trial index arrays."""
    r, B = target.shape
    out = np.full((len(lags), 5), np.nan)
    for j, k in enumerate(lags):
        t0 = np.arange(2 * g, B - k)
        if len(t0) < MIN_HIST_BINS:
            continue
        Z = np.stack([np.ones((r, len(t0)))] + [a[:, t0 - i * g] for a in (target, source) for i in range(3)], -1)   # (r, n_t, 7)
        yv = target[:, t0 + k]
        Zf = [Z[f].reshape(-1, 7) for f in folds]; yf = [yv[f].ravel() for f in folds]
        G = np.stack([z.T @ z for z in Zf]); b = np.stack([z.T @ v for z, v in zip(Zf, yf)])
        yy = np.array([v @ v for v in yf]); ys = np.array([v.sum() for v in yf]); nn = np.array([len(v) for v in yf])
        Gtr, btr = G.sum(0)[None] - G, b.sum(0)[None] - b
        sse = []
        for p in (4, 7):
            try:
                beta = np.linalg.solve(Gtr[:, :p, :p], btr[:, :p, None])[..., 0]
            except np.linalg.LinAlgError:
                beta = np.einsum('fpq,fq->fp', np.linalg.pinv(Gtr[:, :p, :p]), btr[:, :p])
            sse.append(float((yy - 2 * np.einsum('fp,fp->f', beta, b[:, :p]) + np.einsum('fp,fpq,fq->f', beta, G[:, :p, :p], beta)).sum()))
        ybar = (ys.sum() - ys) / (nn.sum() - nn)
        sst = float((yy - 2 * ybar * ys + nn * ybar ** 2).sum())
        if sst > 0:
            out[j] = ((sse[0] - sse[1]) / sst, 1 - sse[0] / sst, sse[0] - sse[1], sse[0], sst)
    return out


def _pool(h):
    """Lags pooled: (gain in R^2, R^2 of the reduced model) from the sums of history_gain (..., lags, 5)."""
    with np.errstate(invalid='ignore', divide='ignore'):
        sst = np.nansum(h[..., 4], -1)
        return np.where(sst > 0, np.nansum(h[..., 2], -1) / sst, np.nan), np.where(sst > 0, 1 - np.nansum(h[..., 3], -1) / sst, np.nan)


def lead_lag(U, lay, cond, side, tag, rng, fold_seed, pre, out, rows):
    """Everything computed from the unit-norm residuals U (axes, trials, B) of one unit and variant.
    lay: {'TD': row, 'TI': row, optional 'wrong_raw', 'wrong_orth': row, 'td_draw', 'match', 'split_a', 'split_b': slice}.
    Arrays go to out[pre + ...]; table rows are appended to rows['ai'], rows['hist'], rows['ac'] (with `rows['key']`)."""
    td, ti = U[lay['TD']], U[lay['TI']]
    lag_s = np.arange(-L_PROF, L_PROF + 1) * DT[tag]
    C = {'main': td.T @ ti}
    for k in ('wrong_raw', 'wrong_orth'):
        if k in lay:
            C[k] = U[lay[k]].T @ ti
    for k in ('td_draw', 'match'):                               # C is linear in the first signal: mean over draws first
        if k in lay:
            C[k] = U[lay[k]].mean(0).T @ ti
    if 'split_a' in lay:
        C['split'] = np.einsum('krb,krc->bc', U[lay['split_a']], U[lay['split_b']]) / (lay['split_a'].stop - lay['split_a'].start)
    perms = perm_within(cond, rng, N_SHUF_B)
    prof_n = lag_profile(np.einsum('srb,rc->sbc', td[perms], ti))
    ai_n = asym(prof_n, tag)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)                     # lags longer than the window are all-NaN
        out[pre + 'lagnull_mean'] = np.nanmean(prof_n, 0).astype(np.float32)
        out[pre + 'lagnull_p95'] = np.nanpercentile(prof_n, 95, axis=0).astype(np.float32)
    k1 = AI_BINS[tag][1]
    for k, Ck in C.items():
        prof = lag_profile(Ck); ai = float(asym(prof, tag)); f = gauss_peak(lag_s, prof, tag, Ck.shape[0])
        cm = float(np.mean(prof[L_PROF - k1:L_PROF + k1 + 1]))                # mean correlation inside the lag range, both sides
        out[pre + 'C_' + k] = Ck.astype(np.float32); out[pre + 'lag_' + k] = prof.astype(np.float32)
        row = dict(rows['key'], cond=k, AI=ai, AI_sgn=ai * float(np.sign(cm)), AI_w=float(asym(prof, tag, n_bins=Ck.shape[0])),
                   c_lag0=float(prof[L_PROF]), c_range_mean=cm,
                   peak_lag=f['mu'] if f['ok'] else NAN, fit_mu=f['mu'], fit_amp=f['amp'], fit_sigma=f['sigma'], fit_r2=f['r2'], fit_ok=f['ok'])
        if k == 'main':
            row.update(null_mean=float(ai_n.mean()), null_sd=float(ai_n.std(ddof=1)), null_p95=float(np.percentile(ai_n, 95)),
                       null_p=float((1 + (ai_n >= ai).sum()) / (1 + len(ai_n))))
        rows['ai'].append(row)
    # own history, both directions, as written (g = 1) and with history bins that share no data (g = window width)
    folds = [te for _, te in StratifiedKFold(RO.N_FOLDS, shuffle=True, random_state=fold_seed).split(side, side)]
    k0, k1 = AI_BINS[tag]
    for name, g in (('adjacent', 1), ('nonoverlap', WIN_BINS[tag])):
        lags = np.arange(max(k0, g), k1 + 1)
        obs = np.stack([history_gain(ti, td, lags, g, folds), history_gain(td, ti, lags, g, folds)])        # (direction, lags, 5)
        nul = np.stack([np.stack([history_gain(ti, td[p], lags, g, folds), history_gain(td, ti[p], lags, g, folds)]) for p in perms])
        out[pre + f'hist_{name}'] = obs[..., :2].astype(np.float32); out[pre + f'hist_{name}_lags'] = lags * DT[tag]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)             # lags that are not evaluated are all-NaN
            out[pre + f'hist_{name}_nullmean'] = np.nanmean(nul[..., 0], 0).astype(np.float32)
            out[pre + f'hist_{name}_null95'] = np.nanpercentile(nul[..., 0], 95, axis=0).astype(np.float32)
        (m, own), mn = _pool(obs), _pool(nul)[0]                        # lags pooled: (2,), (2,), (shuffles, 2)
        for i, direction in enumerate(('TD_to_TI', 'TI_to_TD')):
            ok = bool(np.isfinite(m[i])); nm = float(mn[:, i].mean()) if ok else NAN
            rows['hist'].append(dict(rows['key'], spacing=name, direction=direction, dR2=float(m[i]), null_mean=nm, dR2_corr=float(m[i]) - nm,
                                     R2_own=float(own[i]), n_lags=int(np.isfinite(obs[i, :, 0]).sum()),
                                     null_p95=float(np.percentile(mn[:, i], 95)) if ok else NAN,
                                     null_p=float((1 + (mn[:, i] >= m[i]).sum()) / (1 + len(mn))) if ok else NAN))
    # autocorrelation of each signal across lags (symmetric profile of its own map)
    pos = np.arange(L_PROF + 1) * DT[tag]
    for name, u in (('TD', td), ('TI', ti)):
        pr = lag_profile(u.T @ u); ac = 0.5 * (pr[L_PROF:] + pr[L_PROF::-1])
        f = exp_tau(pos, ac, WIN_BINS[tag] * DT[tag])
        out[pre + 'ac_' + name] = ac.astype(np.float32)
        rows['ac'].append(dict(rows['key'], axis=name, tau=NAN if f['edge'] else f['tau'], tau_edge=f['edge'], ac_amp=f['amp'],
                               ac_range_mean=float(np.mean(ac[AI_BINS[tag][0]:AI_BINS[tag][1] + 1]))))


def _conditions(c, variant, ix):
    """Condition label of the trials ix for one variant. Mouse: choice side ('alltrials': cue side x choice side).
    FEF: movement direction x step type ('hemifield': hemifield only)."""
    y = c['y'][ix].astype(int)
    if c['tag'] == 'mouse':
        return c['cue'][ix].astype(int) * 2 + y if variant == 'alltrials' else y
    if variant == 'hemifield':
        return y
    return np.unique(np.stack([c['dir8'][ix], np.nan_to_num(c['jump'][ix], nan=0.0)], 1), axis=0, return_inverse=True)[1].ravel()


def part_b(c, out, T):
    """Lead-lag analysis of one session; arrays into `out`, rows into T['ai'], T['hist'], T['ac'], T['units']."""
    tag, sid, N = c['tag'], c['sid'], len(c['n_cls'])
    ti, td, _ = SU.classes(c)
    if min(len(ti), len(td)) < MIN_LL:
        T['skipped'].append(dict(part='B', unit='session', reason=f'fewer than {MIN_LL} TI or TD neurons (TI {len(ti)}, TD {len(td)})'))
        return
    y, ctx = c['y'].astype(int), c['ctx'].astype(int)
    correct = (c['oc'] == 1) if tag == 'mouse' else np.ones(len(y), bool)
    E, ixE = CA.epoch(c, AXIS_EPOCH[tag]); E = E.astype(float) * EPOCH_RATE[tag]
    lab = {k: (E[(ctx[ixE] == k) & c['label'][ixE]], y[ixE][(ctx[ixE] == k) & c['label'][ixE]]) for k in (1, 2)}
    lab_ok = {k: TR.floor_ok(lab[k][1]) for k in (1, 2)}                    # the axis of a task needs its label-half floor
    al = {}
    for a in dict.fromkeys(u[1] for u in B_UNITS[tag]):
        X, t, ix, cov = CA.aligned(c, a, win=B_WIN[tag][0], step=B_WIN[tag][1], with_cov=tag == 'fef')
        al[a] = (X, t, ix, mouse_cov(c, a, ix) if tag == 'mouse' else cov)
    draws, qual = SU.draw(c, SU.rng_for(tag, sid, K, SALT['B_draws']), N_DRAWS, pool='Int', kinds=('TD', 'matchTD'))
    rs = SU.rng_for(tag, sid, K, SALT['B_split']); h = len(ti) // 2
    splits = [rs.permutation(ti) for _ in range(N_DRAWS)]
    if 'matchTD' not in draws:
        T['skipped'].append(dict(part='B', unit='matched random axis', reason='fewer intermediate neurons than min(n_TI, n_TD)'))
    view_const = tag == 'mouse' and not np.nanstd(c['mov'][:, 4]) > 1e-6
    T['match'] = {k: v for k, v in qual.get('matchTD', {}).items()}

    for ui, (task, align, lo, hi, primary) in enumerate(B_UNITS[tag]):
        if not lab_ok[task]:
            T['skipped'].append(dict(part='B', unit=f'task {task} {align}',
                                     reason=f'fewer than {P.MIN_PER} label-half trials on one side in the decode window ({np.bincount(lab[task][1], minlength=2).tolist()})'))
            continue
        X, t, ix, cov = al[align]
        bins = np.flatnonzero((t - HALF_W[tag] >= lo - 1e-9) & (t + HALF_W[tag] <= hi + 1e-9))
        XL, yL = lab[task]; XO, yO = lab[3 - task]
        mu, sd = XL.mean(0), XL.std(0); sd = np.where(sd == 0, 1.0, sd)
        ZL = (XL - mu) / sd
        # fixed axes of this task: TD, TI, wrong-task TD (raw, orthogonalised), draws, TI halves
        W = [_axis(ZL, yL, td, N), _axis(ZL, yL, ti, N)]
        lay = dict(TD=0, TI=1)
        ww = _axis(RO.zpool(XO), yO, td, N) if lab_ok[3 - task] else np.full(N, np.nan)   # the other task's TD axis under its own z-score
        wo = ww - (ww @ W[0]) * W[0]
        if np.isfinite(ww).all():
            lay['wrong_raw'] = len(W); W.append(ww)
            if np.linalg.norm(wo) > 1e-9:
                lay['wrong_orth'] = len(W); W.append(wo / np.linalg.norm(wo))
        for name, key in (('td_draw', 'TD'), ('match', 'matchTD')):
            if key in draws:
                lay[name] = slice(len(W), len(W) + N_DRAWS); W += [_axis(ZL, yL, s, N) for s in draws[key]]
        for name, half in (('split_a', slice(0, h)), ('split_b', slice(h, None))):
            lay[name] = slice(len(W), len(W) + N_DRAWS); W += [_axis(ZL, yL, s[half], N) for s in splits]
        W = np.stack(W)
        cos_wrong = float(ww @ W[0]) if np.isfinite(ww).all() else NAN
        if not np.isfinite(W).all():
            T['skipped'].append(dict(part='B', unit=f'task {task} {align}', reason='an axis has no direction (zero class-mean difference)'))
            continue

        for vi, variant in enumerate(VARIANTS[tag]):
            sel = (ctx[ix] == task) & c['decode'][ix] & (correct[ix] if variant != 'alltrials' else True)
            cond = _conditions(c, variant, ix[sel])
            keep = np.isin(cond, [v for v in np.unique(cond) if (cond == v).sum() >= MIN_COND])
            sel = np.flatnonzero(sel)[keep]; cond = cond[keep]
            ys = y[ix[sel]]
            key = dict(variant=variant, task=task, align=align, primary_unit=bool(primary))
            if not TR.floor_ok(ys):
                T['skipped'].append(dict(part='B', unit=f'task {task} {align} {variant}',
                                         reason=f'fewer than {P.MIN_PER} decode-half trials on one side among the trials projected ({np.bincount(ys, minlength=2).tolist()})'))
                continue
            Xd = X[sel][:, :, bins].astype(float) * WIN_RATE[tag]
            if tag == 'mouse':                                    # forward velocity, lateral velocity, view angle
                Kc = cov[sel][:, bins][:, :, [2, 3] if view_const else [2, 3, 4]]
            else:                                                 # eye position and velocity (h, v), movement latency
                Kc = np.concatenate([cov[sel][:, bins], np.broadcast_to(c['latency_ms'][ix[sel]][:, None, None], (len(sel), len(bins), 1))], 2)
            Q, n_fill = cov_basis(Kc, cond)
            sign = 2.0 * ys - 1.0
            if variant == 'timespec':                             # axes trained per bin on the label half
                mL = (ctx[ix] == task) & c['label'][ix]
                XLt, yLt = X[mL][:, :, bins].astype(float) * WIN_RATE[tag], y[ix[mL]]
                if not TR.floor_ok(yLt):
                    T['skipped'].append(dict(part='B', unit=f'task {task} {align} {variant}', reason='label-half floor in the time-resolved window'))
                    continue
                mt, st = XLt.mean(0), XLt.std(0); st = np.where(st == 0, 1.0, st)
                ZLt, Zd = (XLt - mt) / st, (Xd - mt) / st
                proj = np.stack([np.einsum('bn,rnb->rb', RO.fit(ZLt[:, s], yLt)[0], Zd[:, s]) for s in (td, ti)])
                lay_v = dict(TD=0, TI=1)
            else:
                proj = np.einsum('an,rnb->arb', W, (Xd - mu[None, :, None]) / sd[None, :, None]); lay_v = lay
            auc = np.stack([auc_bins(proj[lay_v[k]], ys) for k in ('TD', 'TI')])          # does each axis separate the choice at this bin?
            U = residual_unit(proj, cond, sign, Q)
            pre = f'B__{variant}__{task}__{align}__'
            out[pre + 't'] = t[bins]; out[pre + 'auc'] = auc.astype(np.float32)
            rows = dict(key=key, ai=T['ai'], hist=T['hist'], ac=T['ac'])
            lead_lag(U, lay_v, cond, ys, tag, SU.rng_for(tag, sid, K, SALT['B_shuffle'], task, ui, vi), SALT['B_folds'], pre, out, rows)
            T['units'].append(dict(key, n_trials=int(len(ys)), n_left=int((ys == 0).sum()), n_right=int((ys == 1).sum()),
                                   n_conditions=int(len(np.unique(cond))), n_label=int(len(yL)), n_bins=int(len(bins)),
                                   n_cov=int((np.abs(Q).sum(1) > 0).sum(1).max()), n_cov_filled=n_fill, frac_cov_filled=n_fill / (len(ys) * len(bins)),
                                   view_angle_constant=bool(view_const), n_TD=int(len(td)), n_TI=int(len(ti)), n_draw=int(SU.n_matched(c)),
                                   cos_wrong_right=cos_wrong, **{f'auc_{k}_{q}': float(f(auc[i])) for i, k in enumerate(('TD', 'TI'))
                                                                 for q, f in (('median', np.median), ('min', np.min), ('max', np.max))}))


# ═══ session job ═════════════════════════════════════════════════════════════════════════════════════════════════════
def checkpoint(tag, sid):
    return P.scratch(AM, tag, sid + '.npz')


def error_file(tag, sid):
    return P.scratch(AM, tag, sid + '.error.txt')


def _tmin_counts(c):
    """Mouse: decode-half trials, those shorter than T_min (cue -> turn onset; not in the time-resolved windows) and the
    trials each alignment keeps (it also needs a complete window)."""
    if c['tag'] != 'mouse':
        return {}
    tr = CA.trials(c); dec = tr.decode.to_numpy(bool)
    n = {a: int(dec[CA.aligned(c, a)[2]].sum()) for a in ('cue', 'turn')}
    return dict(n_decode=int(dec.sum()), n_decode_short=int((dec & (tr.cue_to_iti < P.T_MIN_F[P.MOUSE_ANCHOR]).to_numpy()).sum()),
                n_decode_cue=n['cue'], n_decode_turn=n['turn'])


def _compute(tag, sid):
    """Both parts of one session: (arrays, tables)."""
    t0 = time.time()
    c = CA.load(tag, sid, memo=False)
    ti, td, it = SU.classes(c)
    out, T = {}, dict(onsets=[], ai=[], hist=[], ac=[], units=[], skipped=[], match={}, check={})
    for si, signal in enumerate(SIGNALS[tag]):
        part_a(c, signal, si, out, T)
    tA = time.time() - t0
    part_b(c, out, T)
    T['meta'] = dict(tag=tag, sid=sid, animal=c['animal'], n_neurons=int(len(c['n_cls'])), n_TI=int(len(ti)), n_TD=int(len(td)),
                     n_Int=int(len(it)), n_trials=int(len(c['y'])), n_tuning_pairs=int(len(tuning_pairs(c)[0])), **_tmin_counts(c),
                     **{f'check_{k}': v for k, v in T.pop('check').items()}, seconds_A=tA, seconds=time.time() - t0)
    return out, T


def session_job(tag, sid, overwrite=False):
    """One session, both parts; writes the checkpoint and returns dict(tag, sid, seconds, cached[, error]). A session
    that raises does not stop the run: the message is kept beside the checkpoints and listed in skipped.csv."""
    f, fe = checkpoint(tag, sid), error_file(tag, sid)
    if os.path.exists(f) and not overwrite:
        return dict(tag=tag, sid=sid, seconds=float(json.loads(str(np.load(f)['tables']))['meta']['seconds']), cached=True)
    for p in (f, fe):
        if os.path.exists(p):
            os.remove(p)
    t0 = time.time()
    try:
        out, T = _compute(tag, sid)
    except Exception as e:                                                  # noqa: BLE001
        msg = f'{type(e).__name__}: {e}'
        with open(fe, 'w') as fh:
            fh.write(msg)
        return dict(tag=tag, sid=sid, seconds=time.time() - t0, cached=False, error=msg)
    np.savez_compressed(f, tables=np.array(json.dumps(T, default=float)), **out)
    return dict(tag=tag, sid=sid, seconds=T['meta']['seconds'], cached=False)


# ═══ group level: tables, tests, verdicts (run_am4.py --stage stats) ═════════════════════════════════════════════════
TABLES = ('onsets', 'ai', 'hist', 'ac', 'units', 'skipped')
_EMPTY = dict(n=0, mean_a=NAN, mean_b=NAN, effect=NAN, ci_lo=NAN, ci_hi=NAN, p=NAN, frac_sessions=NAN, n_animals=0, per_animal='')
UNIT_NAME = {(1, 'cue'): 'visual, cue-aligned', (1, 'turn'): 'visual, turn-aligned', (2, 'cue'): 'auditory, cue-aligned',
             (2, 'turn'): 'auditory, turn-aligned', (1, 'sac_targ'): 'saccade, target-aligned', (1, 'sac_move'): 'saccade, movement-aligned',
             (2, 'pur_targ'): 'pursuit, target-motion-aligned'}


def collect(species):
    """Every checkpoint of the sessions in scope -> ({table: DataFrame with tag / sid / animal}, {(tag, sid): arrays})."""
    D = {k: [] for k in ('meta',) + TABLES}; Z = {}
    for tag in species:
        for sid in P.sessions(tag):
            if not os.path.exists(checkpoint(tag, sid)):
                if os.path.exists(error_file(tag, sid)):
                    with open(error_file(tag, sid)) as fh:
                        D['skipped'].append(dict(tag=tag, sid=sid, animal='', part='A and B', unit='session', reason='computation failed: ' + fh.read()))
                continue
            z = np.load(checkpoint(tag, sid)); T = json.loads(str(z['tables'])); m = T['meta']
            idc = dict(tag=tag, sid=sid, animal=m['animal'])
            D['meta'].append(dict(m, **{f'match_{k}': v for k, v in T['match'].items()}, part_A=bool(T['onsets']),
                                  part_B_units=sum(u['variant'] == 'fixed' and u['primary_unit'] for u in T['units'])))
            for k in TABLES:
                D[k] += [dict(idc, **r) for r in T[k]]
            Z[(tag, sid)] = {k: z[k] for k in z.files if k != 'tables'}
    return {k: pd.DataFrame(v) for k, v in D.items()}, Z


def _sel(D, **eq):
    """Rows of D with the given column values (an empty frame passes through)."""
    for k, v in eq.items():
        if len(D):
            D = D[D[k] == v]
    return D


def onset_pairs(O, a, b, method='half', task=None):
    """Per session, the onsets of curves a and b averaged over the tasks in which both curves have one.
    O: onset rows of one species, signal, score and no-onset rule."""
    d = O[O.curve.isin([a, b])] if len(O) else O
    d = d if task is None else _sel(d, task=task)
    if not len(d) or d.curve.nunique() < 2:
        return pd.DataFrame(columns=['sid', 'animal', a, b])
    V = d.set_index(['sid', 'animal', 'task', 'curve'])[method].unstack('curve').dropna()
    return V.groupby(['sid', 'animal']).mean().reset_index()


def session_table(D, value, by, units='primary', **filt):
    """Per session, `value` averaged over the units of the session (the primary units, or one (task, alignment)); one
    column per level of `by`."""
    d = _sel(D, **filt)
    if len(d):
        d = d[d.primary_unit] if units == 'primary' else d[(d.task == units[0]) & (d['align'] == units[1])]
    if not len(d):
        return pd.DataFrame(columns=['sid', 'animal'])
    return d.groupby(['sid', 'animal', by])[value].mean().unstack(by).reset_index()


def _with_null(A):
    """AI rows plus one pseudo-condition 'shuffle' per unit: the mean of the trial-shuffle null of TD vs TI."""
    return pd.concat([A, A[A.cond == 'main'].assign(cond='shuffle', AI=lambda d: d.null_mean, AI_sgn=np.nan, AI_w=np.nan)], ignore_index=True)


def _paired(W, a, b, sign=1, **kw):
    """One tests.csv row: a - b across sessions (paired Wilcoxon, hierarchical bootstrap CI, per-animal means)."""
    W = W[[a, b, 'animal']].dropna() if (a in W and b in W) else []
    r = {k: v for k, v in SS.paired(W, a, b, sign=sign).items() if k != 'test'} if len(W) else dict(_EMPTY)
    return dict(kw, pred_sign=sign, **r)


def _one(W, a, **kw):
    """One tests.csv row: a against 0 across sessions."""
    W = W[[a, 'animal']].dropna() if a in W else []
    r = {k: v for k, v in SS.one_sample(W, a, mu=0.0).items() if k != 'test'} if len(W) else dict(_EMPTY)
    return dict(kw, pred_sign=1, **r)


A_COMPS = (('P9a', 'within_TD', 'within_TI', -1, 'within-task onset: TD subset minus TI subset (size-matched)', 'TD earlier than TI (difference < 0)'),
           ('P9b', 'across_all', 'within_all', 1, 'onset of across-task minus within-task accuracy, all choice neurons', 'across-task later than within-task (difference > 0)'),
           ('P9a.pairs', 'within_pairTD', 'within_pairTI', -1, 'within-task onset: TD minus TI, tuning-matched pairs', 'TD earlier than TI (difference < 0)'))
A_METHODS = (('half', '', 'half-rise of a Gaussian-CDF fit to the rising phase'), ('cross', '.halfpeak', 'half-peak crossing'),
             ('cluster', '.cluster', 'first significant cluster'))


def tests_a(O, tag):
    """Part A rows. Primary: P9a (TD vs TI within-task onset, size-matched) and P9b (across vs within onset) on the
    primary signal, balanced accuracy, the half-rise onset and the shuffle-peak rule. Exploratory: the half-peak crossing
    and the cluster onset, the second signal, tuning-matched pairs, single tasks, the pointwise rule, plain accuracy."""
    rows = []
    Ot = _sel(O, tag=tag)
    for si, signal in enumerate(SIGNALS[tag]):
        Os = _sel(Ot, signal=signal, score=A_SCORES[0], has_onset=True)
        for method, msfx, mname in A_METHODS:
            for pid, a, b, sign, desc, pred in A_COMPS:
                for task in (None, 1, 2):
                    if task is not None and (si or method != 'half' or '.' in pid):
                        continue
                    sfx = ('' if not si else '.' + signal) + msfx + ('' if task is None else f'.task{task}')
                    rows.append(_paired(onset_pairs(Os, a, b, method, task), a, b, sign, id=pid + sfx, primary=(pid + sfx) in ('P9a', 'P9b'), part='A',
                                        test=f'{desc}; {mname}; balanced accuracy; signal {signal}' + ('' if task is None else f'; {P.TASKS[tag][task - 1]} task'),
                                        prediction=pred, unit='s'))
    sens = (('.pointwise', dict(score=A_SCORES[0], pointwise=True), 'balanced accuracy; no-onset rule: 95th percentile of the null at the peak bin + 0.03'),
            ('.plain', dict(score=A_SCORES[1], has_onset=True), 'plain accuracy (the pipeline score)'))
    for sfx, filt, txt in sens:          # sensitivities on the primary signal, half-rise onset
        for pid, a, b, sign, desc, pred in A_COMPS[:2]:
            rows.append(_paired(onset_pairs(_sel(Ot, signal=SIGNALS[tag][0], **filt), a, b, 'half'), a, b, sign, id=pid + sfx, primary=False, part='A',
                                test=f'{desc}; half-rise; {txt}; signal {SIGNALS[tag][0]}', prediction=pred, unit='s'))
    return rows


def tests_b(Dt, tag):
    """Part B rows. Primary (fixed axes, primary units): P10a AI(TD -> TI) vs 0, P10b vs the orthogonalised wrong-task
    axis, P10c the size-matched TD subsample vs the matched random axis, P11 null-corrected own-history gain TD -> TI vs
    TI -> TD. Everything else is exploratory."""
    A, H = Dt['ai'], Dt['hist']
    A = _with_null(A[A.tag == tag]) if len(A) else A; H = _sel(H, tag=tag)
    rows = []
    add = lambda r: rows.append(dict(r, part='B'))
    pos = 'greater than 0'

    def p10(S, sfx, vn, prim, timespec=False):
        """P10a-c from one per-session table of AI by condition."""
        add(_one(S, 'main', id='P10a' + sfx, primary=prim, test=f'AI(TD -> TI); {vn}', prediction=pos, unit='correlation'))
        if timespec:
            return
        add(_paired(S, 'main', 'wrong_orth', id='P10b' + sfx, primary=prim, test=f'AI(TD -> TI) minus AI(wrong-task TD axis, orthogonalised); {vn}',
                    prediction='TD -> TI greater', unit='correlation'))
        add(_paired(S, 'td_draw', 'match', id='P10c' + sfx, primary=prim, unit='correlation', prediction='TD greater',
                    test=f'AI(TD subsample of n = min(n_TI, n_TD) -> TI) minus AI(matched random axis of intermediate neurons -> TI); {vn}'))

    for variant in VARIANTS[tag]:
        sfx = '' if variant == 'fixed' else '.' + variant
        vn = VARIANT_NAME[variant]
        S = session_table(A, 'AI', 'cond', variant=variant)
        p10(S, sfx, vn, variant == 'fixed', timespec=variant == 'timespec')
        if variant == 'timespec':
            continue
        add(_paired(S, 'main', 'wrong_raw', id='P10b.raw' + sfx, primary=False, test=f'AI(TD -> TI) minus AI(wrong-task TD axis, raw); {vn}',
                    prediction='TD -> TI greater', unit='correlation'))
        add(_paired(S, 'main', 'match', id='P10c.allTD' + sfx, primary=False, test=f'AI(all TD -> TI) minus AI(matched random axis -> TI); {vn}',
                    prediction='TD greater', unit='correlation'))
        add(_one(S, 'split', id='P10.split' + sfx, primary=False, test=f'AI(TI half -> TI half); {vn}', prediction='about 0', unit='correlation'))
        add(_paired(S, 'main', 'shuffle', id='P10a.null' + sfx, primary=False, test=f'AI(TD -> TI) minus the mean of its trial-shuffle null; {vn}',
                    prediction='greater than the null', unit='correlation'))
        G = session_table(A, 'AI_sgn', 'cond', variant=variant)
        add(_one(G, 'main', id='P10a.sgn' + sfx, primary=False, test=f'sign-corrected AI(TD -> TI) (AI x sign of the mean lagged correlation); {vn}',
                 prediction=pos, unit='correlation'))
        add(_paired(G, 'main', 'wrong_orth', id='P10b.sgn' + sfx, primary=False, test=f'sign-corrected AI: TD -> TI minus wrong-task orthogonalised; {vn}',
                    prediction='TD -> TI greater', unit='correlation'))
        add(_paired(G, 'td_draw', 'match', id='P10c.sgn' + sfx, primary=False, test=f'sign-corrected AI: TD subsample minus matched random axis; {vn}',
                    prediction='TD greater', unit='correlation'))
        add(_one(session_table(A, 'AI_w', 'cond', variant=variant), 'main', id='P10a.weighted' + sfx, primary=False, prediction=pos, unit='correlation',
                 test=f'AI(TD -> TI) with every lag weighted by its number of bin pairs; {vn}'))
    for task, align, _, _, primary in B_UNITS[tag]:                       # one unit at a time, fixed axes (units differ in bins and lags)
        p10(session_table(A, 'AI', 'cond', units=(task, align), variant='fixed'), f'.{align}{task}',
            f'fixed axes; {UNIT_NAME[(task, align)]}' + ('' if primary else ' (secondary window)'), False)
    add(_one(session_table(_sel(A, variant='fixed', cond='main'), 'peak_lag', 'cond'), 'main', id='P10.peaklag', primary=False, unit='s',
             prediction='greater than 0 (TD precedes)', test='peak lag of the Gaussian fit to C_lag (fits with R2 >= 0.5 and the peak inside the lag range of the index)'))
    for variant in VARIANTS[tag]:
        for spacing in ('adjacent', 'nonoverlap'):
            sfx = ('' if variant == 'fixed' else '.' + variant) + ('' if spacing == 'adjacent' else '.nonoverlap')
            vn = f'{VARIANT_NAME[variant]}; history bins {"t, t-1, t-2" if spacing == "adjacent" else "one window apart (no shared data)"}'
            S = session_table(H, 'dR2_corr', 'direction', variant=variant, spacing=spacing)
            add(_paired(S, 'TD_to_TI', 'TI_to_TD', id='P11' + sfx, primary=not sfx, unit='R2', prediction='TD -> TI greater',
                        test=f'own-history gain in cross-validated R2, each minus the mean of its trial-shuffle null: TD -> TI minus TI -> TD; {vn}'))
            add(_paired(session_table(H, 'dR2', 'direction', variant=variant, spacing=spacing), 'TD_to_TI', 'TI_to_TD', id='P11.raw' + sfx, primary=False,
                        unit='R2', prediction='TD -> TI greater', test='raw own-history gain (not null-corrected: its overfitting penalty differs '
                        f'between the two directions): TD -> TI minus TI -> TD; {vn}'))
            for d in ('TD_to_TI', 'TI_to_TD'):
                add(_one(S, d, id=f'P11.{d}.null' + sfx, primary=False, unit='R2', prediction='greater than the null',
                         test=f'own-history gain {d.replace("_to_", " -> ")} minus the mean of its trial-shuffle null; {vn}'))
    return rows


def _state(r):
    """Outcome of ONE part of a primary test in one species (the rule of the other adapted-methods analyses):
    'holds' = the predicted sign with p < 0.05 (session-level Wilcoxon); 'opposite' = the other sign with p < 0.05, or a
    bootstrap CI that excludes the predicted sign; 'not decided' otherwise (a non-significant result is not counted
    against a prediction); 'not testable' without a p value (fewer than 5 sessions)."""
    if not np.isfinite(r['p']):
        return 'not testable'
    s = r['pred_sign']
    if r['p'] < .05 and r['effect'] * s > 0:
        return 'holds'
    return 'opposite' if (r['p'] < .05 and r['effect'] * s < 0) or s * (r['ci_hi'] if s > 0 else r['ci_lo']) < 0 else 'not decided'


def _status(rows):
    """Outcome of the parts of one primary test in one species: every part holds = 'supports'; some hold = 'partly';
    none holds and at least one is opposite = 'against'; none holds and none is opposite = 'not decided'."""
    st = [_state(r) for r in rows]
    if not st or all(x == 'not testable' for x in st):
        return 'not testable'
    n = st.count('holds')
    return 'supports' if n == len(st) else ('partly' if n else ('against' if 'opposite' in st else 'not decided'))


def _combine(st):
    """The testable species together: all support = 'supports'; any support or partial support = 'partly'; all against =
    'against'; otherwise 'not decided'."""
    v = [x for x in st if x != 'not testable']
    if not v:
        return 'not testable'
    if all(x == 'supports' for x in v):
        return 'supports'
    if any(x in ('supports', 'partly') for x in v):
        return 'partly'
    return 'against' if all(x == 'against' for x in v) else 'not decided'


def verdicts(Tst, D):
    """One row per primary test. A species 'supports' a test when every part is significant (p < 0.05, session-level
    Wilcoxon) in the predicted direction, 'partly' when some parts are, 'against' when none is and at least one part is
    significant in the opposite direction, 'not decided' when no part is significant in either direction, and 'not
    testable' with fewer than 5 sessions (_state, _status). The verdict combines the testable species (_combine).
    Notes are built from the data (D)."""
    spec = (('P9', ('P9a', 'P9b'), 'Within-task onset of the TD subset is earlier than that of the TI subset, and across-task onset is later than within-task onset.'),
            ('P10', ('P10a', 'P10b', 'P10c'), 'AI(TD -> TI) > 0, greater than the orthogonalised wrong-task control and greater than the matched random control.'),
            ('P11', ('P11',), 'Own-history gain in R2 (minus its trial-shuffle null) is greater for TD -> TI than for TI -> TD.'))
    part = lambda tag, ids: [r for r in Tst if r['tag'] == tag and r['id'] in ids]
    rows, st_all = [], {}
    for pid, parts, pred in spec:
        obs, st, dec = {}, {}, {}
        for tag in ('mouse', 'fef'):
            R = part(tag, parts)
            st[tag] = _status(R)
            obs[tag] = '; '.join(f"{r['id']}: {r['effect']:+.4g} {r['unit']} [{r['ci_lo']:+.3g}, {r['ci_hi']:+.3g}], p = {r['p']:.3g}, n = {r['n']}" for r in R) or 'no sessions'
            fin = [r for r in R if np.isfinite(r['p'])]
            w = max(fin, key=lambda r: r['p']) if fin else None                  # the weakest part decides
            dec[tag] = f"{P.SPECIES_LABEL[tag]} {w['id']}: {w['effect']:+.4g} {w['unit']}, p = {w['p']:.3g}" if w else f'{P.SPECIES_LABEL[tag]}: n < 5 sessions'
        st_all[pid] = st
        rows.append(dict(id=pid, prediction=pred, observed_mouse=f"{st['mouse']}. {obs['mouse']}", observed_fef=f"{st['fef']}. {obs['fef']}",
                         verdict=_combine(st.values()), deciding_number='; '.join(dec.values()), note=''))
    lead = '; '.join(f"{P.SPECIES_LABEL[t]}: {'lead claimed' if a == b == 'supports' else ('not testable' if 'not testable' in (a, b) else 'no lead claimed')} (P10 {a}, P11 {b})"
                     for t, (a, b) in ((t, (st_all['P10'][t], st_all['P11'][t])) for t in ('mouse', 'fef')))
    fb = D['meta'][(D['meta'].tag == 'fef') & (D['meta'].part_B_units > 0)] if len(D['meta']) else D['meta']
    monk = (f"FEF Part B sessions: {len(fb)} (" + ', '.join(f'Monkey {a}: {n}' for a, n in fb.animal.value_counts().sort_index().items()) + ').') if len(fb) else 'FEF Part B sessions: 0.'
    sign = []
    for tag in ('mouse', 'fef'):                                             # the sign of the TD-TI correlation, and the sign-corrected index
        m = _sel(D['ai'], tag=tag, variant='fixed', cond='main', primary_unit=True)
        sign.append(f"{P.SPECIES_LABEL[tag]}: negative mean lagged correlation in {int((m.c_range_mean < 0).sum()) if len(m) else 0} of {len(m)} units, "
                    f"sign-corrected index (P10a.sgn, P10b.sgn, P10c.sgn; exploratory) {_status(part(tag, ('P10a.sgn', 'P10b.sgn', 'P10c.sgn')))}")
    confound = ' FEF: task identity is confounded with time in session.'
    note = {'P9': 'Relative onsets only: GCaMP6s kinetics in the mouse; TI and TD are different neurons.' + confound,
            'P10': f'A lead is claimed only if P10 and P11 agree. {lead}. The sign of the TD-TI correlation is not fixed, so a lead can give AI of either '
                   f'sign. {"; ".join(sign)}. {monk}' + confound,
            'P11': f'A lead is claimed only if P10 and P11 agree. {lead}. {monk}'}
    for r in rows:
        r['note'] = note[r['id']]
    return pd.DataFrame(rows)


# plain-language description of every part of the primary tests: (part, test it belongs to, what was tested, prediction)
PARTS = (('P9a', 'P9', 'Within one task, does choice information appear earlier in the TD subset than in the TI subset? '
          'Onset of within-task accuracy, TD subset minus TI subset (equal numbers of neurons).', 'TD earlier: difference below 0'),
         ('P9b', 'P9', 'Does across-task accuracy rise later than within-task accuracy? Onset of across-task accuracy minus onset of '
          'within-task accuracy, all choice neurons.', 'across-task later: difference above 0'),
         ('P10a', 'P10', 'On single trials, is the TD signal more strongly correlated with the LATER TI signal than with the EARLIER one? '
          'Asymmetry index, against 0.', 'above 0'),
         ('P10b', 'P10', "Is that asymmetry specific to the task's own TD axis? Asymmetry index of the TD axis minus that of the same TD "
          "neurons read along the other task's axis (made orthogonal to the first).", 'above 0: the relation is task-specific'),
         ('P10c', 'P10', 'Is that asymmetry specific to TD neurons? Asymmetry index of a TD subsample minus that of the same number of '
          'tuning-matched neurons from the middle of the index.', 'above 0: the TD tail is special in this respect'),
         ('P11', 'P11', "Does the past of the TD signal improve the prediction of the TI signal beyond the TI signal's own past, more "
          'than the reverse? Gain in cross-validated explained variance (each minus its value with trials shuffled), '
          'TD-to-TI minus TI-to-TD.', 'above 0'))
ANIMAL_NAME = {'mouse': ('mouse', 'mice'), 'fef': ('monkey', 'monkeys')}


def _plain(r, tag, short=False):
    """One tests.csv row in words: effect [95% CI], p, n sessions and animals (onsets of the macaque in ms)."""
    if r is None or not r['n']:
        return 'no eligible session'
    sc, un, f = (1e3, ' ms', '+.0f') if (r['unit'] == 's' and tag == 'fef') else {'s': (1, ' s', '+.2f'), 'correlation': (1, '', '+.3f')}.get(r['unit'], (1, '', '+.4f'))
    eff = f"{r['effect'] * sc:{f}}{un}"
    if not np.isfinite(r['p']):
        return f"{eff}, n = {r['n']} sessions (too few to test)"
    if short:                                # a significant p with a bootstrap interval (animals, then sessions) that includes 0 is flagged
        return f"{eff}, p = {r['p']:.2g}" + (' (interval over animals includes 0)' if r['p'] < .05 and r['ci_lo'] < 0 < r['ci_hi'] else '')
    k = int(r['n_animals'])
    per = [(a.split(':')[0], a.split('n=')[1].rstrip(')')) for a in r['per_animal'].split('; ')]          # (animal, sessions)
    who = f'{k} {ANIMAL_NAME[tag][k != 1]}' if tag == 'mouse' else (f'Monkey {per[0][0]} only' if k == 1 else ', '.join(f'{n} from Monkey {a}' for a, n in per))
    return (f"{eff} [{r['ci_lo'] * sc:{f}}, {r['ci_hi'] * sc:{f}}], p = {r['p']:.2g}, n = {r['n']} sessions ({who}), "
            f"{100 * r['frac_sessions']:.0f}% of sessions in the predicted direction")


def verdict_table(Tst, V):
    """verdict_table.csv: one row per PART of the primary tests, in plain language (the notebook prints it as it is).
    The verdict of a part in one species follows _status applied to that part alone; the last column is the verdict of the
    pre-specified test the part belongs to (verdicts.csv)."""
    row = lambda tag, pid: next((r for r in Tst if r['tag'] == tag and r['id'] == pid), None)
    overall = dict(zip(V.id, V.verdict))
    out = []
    for pid, test, what, pred in PARTS:
        r = {tag: row(tag, pid) for tag in ('mouse', 'fef')}
        st = {tag: _status([r[tag]]) if r[tag] is not None else 'not testable' for tag in r}
        out.append({'part': pid, 'what was tested': what, 'prediction': pred, 'observed in the mouse': _plain(r['mouse'], 'mouse'),
                    'observed in the macaque': _plain(r['fef'], 'fef'), 'verdict, mouse': st['mouse'], 'verdict, macaque': st['fef'],
                    'deciding number': f"mouse {_plain(r['mouse'], 'mouse', short=True)}; macaque {_plain(r['fef'], 'fef', short=True)}",
                    'verdict of the whole test': f'{test}: {overall.get(test, "")}'})
    return pd.DataFrame(out)


def _stack(Z, tag, sids, key):
    """(sessions, ...) float32 array of one checkpoint key; NaN rows for sessions without it; None if no session has it."""
    have = [Z[(tag, s)][key] for s in sids if key in Z[(tag, s)]]
    if not have:
        return None
    out = np.full((len(sids),) + have[0].shape, np.nan, np.float32)
    for i, s in enumerate(sids):
        if key in Z[(tag, s)]:
            out[i] = Z[(tag, s)][key]
    return out


def _first(Z, tag, sids, key):
    return next((Z[(tag, s)][key] for s in sids if key in Z[(tag, s)]), None)


def _cat(frames, cols):
    """Row-bind the non-empty frames (an empty table with the columns `cols` if there is none)."""
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True)[cols] if frames else pd.DataFrame(columns=cols)


def _unit_mean(parts):
    """Session value of a profile: mean over the units of each session (parts: (sessions, ...) arrays, NaN rows where a
    session lacks the unit), kept only where EVERY unit the session has is finite (units differ in the lags they reach)."""
    Pm = np.stack(parts)
    has = np.isfinite(Pm).any(tuple(range(2, Pm.ndim)), keepdims=True)
    M = np.nanmean(Pm, 0); M[(has & ~np.isfinite(Pm)).any(0)] = np.nan
    return M


def stats(species=tuple(P.SPECIES)):
    """Aggregate the checkpoints into results/am4/ (tables, tests.csv, verdicts.csv and the arrays the figures draw)."""
    warnings.simplefilter('ignore', RuntimeWarning)                         # all-NaN columns of sessions without a unit
    D, Z = collect(species)
    if not len(D['meta']):
        raise SystemExit('AM4: no checkpoints found; run --stage compute first')
    res = lambda *p: P.results(AM, *p)
    D['meta'].to_csv(res('sessions.csv'), index=False)
    for k, name in (('onsets', 'partA_onsets.csv'), ('ai', 'partB_ai.csv'), ('hist', 'partB_history.csv'), ('ac', 'partB_autocorr.csv'),
                    ('units', 'partB_units.csv'), ('skipped', 'skipped.csv')):
        (D[k] if len(D[k]) else pd.DataFrame(columns=['tag', 'sid', 'animal'])).to_csv(res(name), index=False)
    O, A, H, AC = D['onsets'], D['ai'], D['hist'], D['ac']

    # ── Part A: onset counts, per-session pairs, curves with cluster tests of the two differences ──
    if len(O):
        O = O.assign(has_onset=O.has_onset.astype(bool), pointwise=O.pointwise.astype(bool))
        state = np.where(O.has_onset, O.fit_state.map(FIT_STATE), NO_PEAK)
        g = O.assign(state=state, onset_pointwise_rule=O.half.notna(), halfpeak_onset=O.has_onset & O.cross.notna(),
                     cluster_onset=O.has_onset & O.cluster.notna()).groupby(['tag', 'signal', 'score', 'curve', 'task'])
        cnt = g.state.value_counts().unstack('state', fill_value=0).reindex(columns=['onset', NO_PEAK] + list(FIT_STATE.values())[1:], fill_value=0).reset_index()
        cnt.insert(5, 'n_curves', g.size().to_numpy())
        for k in ('onset_pointwise_rule', 'halfpeak_onset', 'cluster_onset'):
            cnt[k] = g[k].sum().to_numpy()
        cnt.to_csv(res('partA_counts.csv'), index=False)
    pairs = []
    for tag in species:                      # primary score and no-onset rule; a = first curve, b = second curve of the comparison
        for signal in SIGNALS[tag]:
            Os = _sel(O, tag=tag, signal=signal, score=A_SCORES[0], has_onset=True)
            for method, _, _ in A_METHODS:
                for comp, a, b in (('WA', 'within_all', 'across_all'), ('TDTI', 'within_TD', 'within_TI'), ('pairs', 'within_pairTD', 'within_pairTI')):
                    W = onset_pairs(Os, a, b, method)
                    pairs.append(pd.DataFrame(dict(tag=tag, signal=signal, method=method, comparison=comp, curve_a=a, curve_b=b, sid=W.sid,
                                                   animal=W.animal, a=W[a], b=W[b])))
    _cat(pairs, ['tag', 'signal', 'method', 'comparison', 'curve_a', 'curve_b', 'sid', 'animal', 'a', 'b']).to_csv(res('partA_pairs.csv'), index=False)
    CU = {}
    for tag in species:                      # curves of the primary score (balanced accuracy)
        sids = [s for (t, s) in Z if t == tag]
        CU[f'{tag}__sids'] = np.array(sids)
        for signal in SIGNALS[tag]:
            for k in (1, 2):
                t, cm = _first(Z, tag, sids, f'A__{signal}__t__{k}'), _first(Z, tag, sids, f'A__{signal}__common__{k}')
                if t is None:
                    continue
                CU[f'{tag}__{signal}__t__{k}'] = t; CU[f'{tag}__{signal}__common__{k}'] = cm
                S = {cv: _stack(Z, tag, sids, f'A__{signal}__{cv}__{k}') for cv in A_CURVES}
                S = {cv: None if v is None else v[:, 0] for cv, v in S.items()}
                for cv, v in S.items():
                    if v is not None:
                        CU[f'{tag}__{signal}__{cv}__{k}'] = v
                for name, a, b in (('WA', 'within_all', 'across_all'), ('TDTI', 'within_TD', 'within_TI')):
                    if S[a] is not None and S[b] is not None:
                        CU[f'{tag}__{signal}__{name}__{k}__sig'] = SS.cluster_signflip((S[a][:, cm] if name == 'WA' else S[a]) - S[b], seed=10 + k)['sig']
    np.savez_compressed(res('partA_curves.npz'), **CU)

    # ── Part B: session-level tables, maps, lag profiles, history curves ──
    sess = []
    for tag in species:
        At = _with_null(A[A.tag == tag]) if len(A) else A
        for variant in VARIANTS[tag]:
            for value in ('AI', 'AI_sgn', 'AI_w', 'c_range_mean'):
                S = session_table(At, value, 'cond', variant=variant)
                sess.append(S.melt(id_vars=['sid', 'animal'], var_name='cond', value_name='value').assign(tag=tag, variant=variant, units='primary', quantity=value))
            for task, align, *_ in B_UNITS[tag]:
                S = session_table(At, 'AI', 'cond', units=(task, align), variant=variant)
                sess.append(S.melt(id_vars=['sid', 'animal'], var_name='cond', value_name='value').assign(tag=tag, variant=variant, units=f'{task}_{align}', quantity='AI'))
            Ht = _sel(H, tag=tag)
            for spacing in ('adjacent', 'nonoverlap'):
                for value in ('dR2_corr', 'dR2', 'null_mean', 'R2_own'):
                    S = session_table(Ht, value, 'direction', variant=variant, spacing=spacing)
                    sess.append(S.melt(id_vars=['sid', 'animal'], var_name='cond', value_name='value').assign(tag=tag, variant=variant, units='primary', quantity=f'{value}_{spacing}'))
            for value in ('tau', 'ac_range_mean'):
                S = session_table(_sel(AC, tag=tag), value, 'axis', variant=variant)
                sess.append(S.melt(id_vars=['sid', 'animal'], var_name='cond', value_name='value').assign(tag=tag, variant=variant, units='primary', quantity=value))
    _cat(sess, ['tag', 'sid', 'animal', 'variant', 'units', 'quantity', 'cond', 'value']).to_csv(res('partB_session.csv'), index=False)

    MP, LG, HL, fits = {}, {}, {}, []
    for tag in species:
        sids = [s for (t, s) in Z if t == tag]
        lag_s = np.arange(-L_PROF, L_PROF + 1) * DT[tag]
        LG[f'{tag}__sids'] = np.array(sids); LG[f'{tag}__lags'] = lag_s
        prim = [(task, align) for task, align, _, _, p in B_UNITS[tag] if p]
        for variant in VARIANTS[tag]:
            nb = {}                                                               # bins of every unit's map
            for task, align, *_ in B_UNITS[tag]:
                pre, key = f'B__{variant}__{task}__{align}__', f'{tag}__{variant}__{task}__{align}__'
                t = _first(Z, tag, sids, pre + 't')
                if t is None:
                    continue
                nb[f'{task}__{align}'] = len(t)
                MP[key + 't'] = t; MP[key + 'auc'] = np.nanmean(_stack(Z, tag, sids, pre + 'auc'), 0)       # (TD / TI axis, bins)
                for kind in ('main', 'split', 'wrong_orth', 'match'):
                    S = _stack(Z, tag, sids, pre + 'C_' + kind)
                    if S is None:
                        continue
                    MP[key + kind] = np.nanmean(S, 0); MP[key + kind + '__n'] = np.isfinite(S[:, 0, 0]).sum()
                    if kind == 'main' and variant == 'fixed':
                        MP[key + 'main__sig'] = SS.cluster_signflip(S[np.isfinite(S[:, 0, 0])], seed=20 + task)['sig']
                for cond, src in [(c_, 'lag_' + c_) for c_ in B_CONDS] + [('null', 'lagnull_mean'), ('null95', 'lagnull_p95')]:
                    S = _stack(Z, tag, sids, pre + src)
                    if S is not None:
                        LG[key + cond] = S
            for cond in B_CONDS + ('null', 'null95'):                             # session level: mean over the primary units
                parts = [LG[f'{tag}__{variant}__{task}__{align}__{cond}'] for task, align in prim if f'{tag}__{variant}__{task}__{align}__{cond}' in LG]
                if parts:
                    LG[f'{tag}__{variant}__session__{cond}'] = _unit_mean(parts)
            nb['session'] = min((nb[f'{task}__{align}'] for task, align in prim if f'{task}__{align}' in nb), default=0)
            for unit in nb:                                                       # Gaussian fit to the session-mean profile of every unit
                for cond in B_CONDS:
                    S = LG.get(f'{tag}__{variant}__{unit}__{cond}')
                    if S is not None and np.isfinite(S).any():
                        fits.append(dict(tag=tag, variant=variant, unit=unit, cond=cond, n=int(np.isfinite(S).any(1).sum()),
                                         **gauss_peak(lag_s, np.nanmean(S, 0), tag, nb[unit])))
            S = LG.get(f'{tag}__{variant}__session__main')
            if S is not None:                                                     # cluster test of the asymmetry C_lag(+tau) - C_lag(-tau)
                Dm = S[:, L_PROF + 1:] - S[:, :L_PROF][:, ::-1]
                LG[f'{tag}__{variant}__asym'] = Dm; LG[f'{tag}__{variant}__asym_sig'] = SS.cluster_signflip(Dm[np.isfinite(Dm).any(1)], seed=30)['sig']
            for spacing in ('adjacent', 'nonoverlap'):
                parts = {q: [_stack(Z, tag, sids, f'B__{variant}__{task}__{align}__hist_{spacing}{sfx}') for task, align in prim]
                         for q, sfx in (('obs', ''), ('nullmean', '_nullmean'), ('null95', '_null95'))}
                if all(v is None for v in parts['obs']):
                    continue
                HL[f'{tag}__{variant}__{spacing}__lags'] = _first(Z, tag, sids, f'B__{variant}__{prim[0][0]}__{prim[0][1]}__hist_{spacing}_lags')
                for q, v in parts.items():
                    HL[f'{tag}__{variant}__{spacing}__{q}'] = _unit_mean([x[..., 0] if q == 'obs' else x for x in v if x is not None])   # (sessions, direction, lags)
        for name in ('TD', 'TI'):
            parts = [x for x in (_stack(Z, tag, sids, f'B__fixed__{task}__{align}__ac_{name}') for task, align in prim) if x is not None]
            if parts:
                LG[f'{tag}__ac_{name}'] = _unit_mean(parts)
    np.savez_compressed(res('partB_maps.npz'), **MP); np.savez_compressed(res('partB_lag.npz'), **LG); np.savez_compressed(res('partB_history_lag.npz'), **HL)
    pd.DataFrame(fits).to_csv(res('partB_lagfit.csv'), index=False)

    # ── tests and verdicts ──
    rows = []
    for tag in species:
        rows += [dict(r, tag=tag, species=P.SPECIES_LABEL[tag]) for r in tests_a(O, tag) + tests_b(D, tag)]
    cols = ['id', 'primary', 'species', 'part', 'test', 'prediction', 'unit', 'n', 'mean_a', 'mean_b', 'effect', 'ci_lo', 'ci_hi', 'p', 'frac_sessions',
            'n_animals', 'per_animal']
    Tst = pd.DataFrame(rows)
    Tst['label'] = np.where(Tst.primary, 'primary', 'exploratory')
    Tst[cols + ['label']].to_csv(res('tests.csv'), index=False)
    V = verdicts(rows, D)
    V.to_csv(res('verdicts.csv'), index=False)
    verdict_table(rows, V).to_csv(res('verdict_table.csv'), index=False)
    return Tst, V
