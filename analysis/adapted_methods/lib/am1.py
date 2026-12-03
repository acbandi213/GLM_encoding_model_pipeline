"""AM1 — label-free test of the continuum (adapted from Osako et al. 2026, Fig. 4 and Extended Data Fig. 8).

Two questions: is the TI-TD continuum continuous (no discrete groups along the cross-task generalisation index, snCCGP),
and is the population organised beyond a covariance-matched Gaussian? Neurons are pooled over the sessions of one
species, as in the source; per-animal and per-session checks are added. Species are analysed separately, never pooled.

Stage 1  session_job (parallel over sessions; checkpoint scratch/am1/<species>/<session>.npz)
  Response vector of every choice neuron on the DECODE half (snCCGP and the TI / TD tails come from the label half, so
  the vectors and the index share no trial noise). Feature order: task-major, then side, then epoch / bin.
    primary   2 tasks x 2 sides x 4 epochs. Mouse (mean dF/F): 0..1 s after cue onset; -3..-2 s, -2..-1 s and -1..0 s
              before turn onset. FEF (spike rate in Hz, because the windows differ in length): saccade = visual, delay,
              presaccadic, peri-movement; pursuit = early target motion, pre-pursuit, peri-movement, early pursuit.
              The pursuit epochs are NOT four distinct windows: pursuit starts about 100 ms after motion onset in
              Monkey S, so 'early target motion' and 'peri-movement' share most of their spikes and 'pre-pursuit' starts
              before motion onset (pursuit_timing() measures it per session). Robustness set 'primary14' (FEF, stage 2):
              the same vector without the two 'early target motion' features.
    dir8      FEF only: 2 tasks x 8 directions, +-50 ms around movement onset. The shared cache holds left / right
              hemifield trials only, so this ONE set is read from ~/scratch/ti_nulls/partb_sessions/fef/<sid>.npz, after
              checking that its pipeline rows equal the cached decode-window matrix exactly. The six left / right
              directions use decode-half trials; the two vertical directions use all their trials (in neither half).
    control   2 tasks x 2 upcoming sides x 4 bins before cue onset (mouse) / before target onset (FEF).
  A condition with fewer than 5 trials drops the session from that feature set; a neuron whose vector is constant or
  not finite cannot be z-scored and is dropped. Both are counted (skipped.csv).
  Session-level companions of the pooled tests: ePAIRS (both nulls, and the right - left contrasts) and the dip test
  inside every session with >= 12 neurons.

Stage 2  pooled (one species at a time; null draws and mixture fits are spread over the workers)
  T1 index      Hartigan dip test on label-half snCCGP (species, animal, session); 1-D Gaussian mixture, BIC for
                k = 1..4; split-half reliability = r(label-half, decode-half snCCGP), measurement-noise SD =
                SD(label - decode) / sqrt(2). Power of the dip test against two latent groups plus that noise (1,000
                simulations at the observed n; mixing weight from a 2-component fit), at two separations:
                (a) the prompt's, the TI and TD medians. These are medians of the quartile tails of the NOISY index;
                    two groups that far apart plus the noise are wider than the observed distribution.
                (b) the largest separation the variance allows, sqrt((SD_total^2 - SD_noise^2) / (w (1 - w))): the
                    two-group alternative whose simulated total SD equals the observed one. P1 is read at (b).
                Every scope (species, animal) uses its own n, noise SD, TI / TD medians and mixing weight. The groups
                have no spread of their own, so both powers are upper bounds. Power curve: species, against separation.
  T2 ePAIRS     Osako's version: z-score every neuron across its features; per neuron the median angle to its k = 3
                nearest neighbours; null = n samples of N(0, Sigma), Sigma = (1 / n) R'R of the z-scored matrix, 500
                times, every null sample z-scored per neuron like the data. Reported: median of the data, mean of the
                null medians, percentile of the data median among the null medians (the calibrated p), two-sided
                rank-sum p of data angles against the pooled null angles (anti-conservative at this n; kept because
                the source reports it).
                Calibration. That null is centred and symmetric about the origin, so a population WITHOUT structure
                whose mean vector is not zero already falls below it. Two additions measure and remove this:
                  calibration()   20 populations drawn from one Gaussian with the mean and covariance of the raw data
                                  vectors, each through the test: the effect an unstructured population gives under
                                  Osako's null and under the copula null (species scope).
                  copula null     Gaussian copula with the data's marginals, fitted to the raw vectors and z-scored
                                  like the data (RUNLOG choice 14; fitted by analysis/categorical_structure.py). It
                                  returns no effect for those unstructured populations and is the null the verdict
                                  is read on; it is run at every scope (species, animal, session). Its own offset
                                  is reported too: it is not exactly zero in small samples of nearly collinear
                                  features (the FEF pre-target control).
                Session identity. Pooled nulls are exchangeable across sessions, so anything that makes simultaneously
                recorded neurons alike (shared trials, session-specific timing) counts as organisation. Reported:
                the share of the 3 nearest neighbours that come from the neuron's own session against its chance
                level, and the statistic with neighbours restricted to OTHER sessions and to the SAME session, for
                data and null alike (null samples carry the session sizes of the data).
                Choice structure. 'rl' = the right - left contrasts of the z-scored vector (one per task x epoch;
                angles between the contrast vectors without re-centring, so a neuron's mean preference is kept), null =
                the same contrasts of the copula samples. This is the part of the control the reading rule uses: block
                context is present before the cue, so the control may show task structure but should not show choice
                structure.
                Robustness (species scope): k = 5 and 10; the top-PC space holding 90% of the variance (data and null
                projected on the data's PCs).
  T3 GMM-BIC    Diagonal-covariance Gaussian mixtures on the z-scored primary vectors, k = 1..15, reg_covar 0.35
                (Osako; the primary one) and 1e-3; n_init 20 for the sweep, best of 100 at the selected k;
                BIC = 2 NLL + M log n; 5-fold cross-validated log-likelihood across neurons. FEF: BIC sweep repeated
                on 'primary14'.
  T4 clusters   Clusters (numbered by ascending mean snCCGP) against the index: mutual information between cluster id
                and snCCGP quartile, within-cluster SD of snCCGP over the total SD, TI and TD fraction per cluster, all
                against 10,000 permutations of the index across neurons (and, exploratory, within session).
                Noise correction. Clusters come from decode-half activity and the index from the label half, so no
                grouping can hold more than the split-half reliability r of the index variance (SD ratio >= sqrt(1 - r)).
                Reported next to the raw values: share of the RELIABLE index variance between clusters =
                (1 - SD ratio^2) / r, the SD ratio on that scale, and the mutual information as a fraction of what
                clusters equal to the four latent quartile groups would give at reliability r (simulation).
                Composition. Mutual information of cluster id with session and with animal against permutations, and
                the largest single-session share of every cluster (pooled clusters can be session differences).
                The optional noise-correlation check is not run.
  stability     Exploratory, added in the verification of the full run (stability(); nothing primary changes): the
                mixture at the selected k refitted 16 times from other starting points (how far the deciding number of
                P3 moves), and k = 18..30, beyond the pre-specified range (whether BIC turns when it selected k = 15).
  The t-SNE embedding (scikit-learn; umap-learn is not installed) and the cluster-sorted matrices are for display only.

Reading rules. Two versions are written to verdicts.csv: 'v1' as first fixed from the prompt's wording, and the one the
verdict column uses, fixed after the review of the smoke test and before the full run (the review showed that v1
could not read 'against' for P2 and P3 and read 'supports' for P1 where the dip test had no power).
  P1  against when the dip test rejects (p < 0.05); supports when it does not and its power is >= 0.8; otherwise not
      testable. v1: power at the TI and TD medians. Verdict: power at the largest separation the variance allows.
  P2  ePAIRS tests non-uniformity, not discreteness. v1 (Osako's Gaussian null only): supports when the primary vectors
      are below the null and the control is not; partly when both are; against when the primary vectors are not.
      Verdict (calibrated): against when the primary vectors are not below the copula null. Supports when they are;
      and the departure is not a pooling effect, i.e. it holds with neighbours from other sessions or inside sessions
      (session effects below 0, Wilcoxon p < 0.05, every session against the null fitted to it); and the right - left
      contrasts of the control are below the null in neither of those two tests. Partly otherwise.
      ("below" = effect < 0 with p < 0.05.) The two session tests err on different sides: with sessions that differ,
      other-session neighbours are FARTHER than the pooled null (conservative for the primary vectors, lenient for the
      control); the test inside a session is conservative below about 30 neurons (the null overfits).
  P3  supports when BIC selects k = 1, or the mutual information does not exceed its shuffle, or the within-cluster SD
      of snCCGP is >= 0.9 of the total SD (clusters cut across the index); against when it is <= 0.7 (clusters line
      up with the index); partly in between. v1: the raw SD ratio. Verdict: the SD ratio of the reliable variance.

Seeds. Per session: SU.rng_for(tag, sid, 1, salt). Pooled: default_rng([P.SEED, species code, 999, 1, salt, ...]).
Salts: 11 / 12 session ePAIRS nulls (primary / control); 20 1-D mixture; 21 power simulation; 22 2-component weight of
an animal; 30 ePAIRS (then feature-set index, scope index, stream 0 = Gaussian null, 1 = copula null, 2 = calibration
populations, chunk); 40 mixture sweep; 41 CV folds; 42 final fit; 43 per-animal sweep; 44 sweep on 14 features;
45 / 46 refits at the selected k / k beyond the range; 50 / 51 index permutation across neurons / within session; 52 per-session and per-animal permutations; 53 cluster
composition; 54 mutual-information ceiling; 60 t-SNE; 61 display subsample.
"""
from __future__ import annotations

import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, dump, load

from analysis.adapted_methods.lib import paths as P                         # first: pins the BLAS threads
from analysis.adapted_methods.lib import cache as CA, stats as ST, subsets as SU
from analysis import categorical_structure as CS                            # copula null (fit_null)

import diptest
from scipy.special import ndtr
from scipy.stats import kurtosis, pearsonr, ranksums, skew, spearmanr
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold

AM = 1
VERSION = 2                                      # layout of the checkpoints; one written by another version is recomputed
MIN_TRIALS = 5                                   # trials per condition
KS, K_MAIN = (3, 5, 10), 3                       # nearest neighbours (Osako: 3)
N_NULL, NULL_CHUNK = 500, 25                     # null populations per ePAIRS test; draws per worker job
N_CAL, N_CAL_NULL = 20, 100                      # unstructured populations that calibrate Osako's null; null draws for each
VAR_KEEP = 0.90                                  # top-PC space
ANGLE_BINS = np.arange(0.0, 180.5, 0.5)          # histogram of the pooled null angles (deg)
K_RANGE, REGS, REG_MAIN = tuple(range(1, 16)), (0.35, 1e-3), 0.35
N_FOLDS, MAX_ITER = 5, 500
N_PERM, N_PERM_SESSION = 10000, 1000
N_SIM, POWER_OK = 1000, 0.8
SD_ALIGNED, SD_ACROSS = 0.7, 0.9                 # within-cluster SD / total SD: clusters line up with / cut across the index
N_REFIT, REFIT_INIT = 16, 10                     # exploratory: refits of the mixture at the selected k, each the best of 10 starts
K_BEYOND = (18, 21, 24, 27, 30)                  # exploratory: numbers of clusters beyond the pre-specified range
BIC_FLAT = 0.05                                  # BIC per neuron within which two numbers of clusters fit about equally well
N_DISPLAY = 1000                                 # neurons in the sorted heat map and correlation matrix
MIN_ANIMAL_GMM = 100                             # neurons an animal needs for its own mixture sweep
VERTICAL = (2, 6)                                # dir8 codes of the 90 and 270 deg trials (not pipeline trials)
DIR8_DIR = os.path.expanduser('~/scratch/ti_nulls/partb_sessions/fef')
SALT = dict(sess_primary=11, sess_control=12, gmm1d=20, power=21, weight=22, epairs=30, sweep=40, folds=41, final=42, animal_sweep=43,
            sweep14=44, refit=45, beyond=46, perm=50, perm_within=51, perm_sub=52, composition=53, ceiling=54, tsne=60, display=61)

SETS = {'mouse': ('primary', 'control'), 'fef': ('primary', 'dir8', 'control')}
EPOCHS = {'mouse': (('early_cue', 'm3m2', 'dec', 'm1m0'),) * 2,
          'fef': (('sac_visual', 'sac_delay', 'sac_presac', 'sac_move'), ('pur_early', 'pur_pre', 'pur_move', 'pur_early_pursuit'))}
EPOCH_LABEL = {'early_cue': '0..1 s after cue', 'm3m2': '-3..-2 s before turn', 'dec': '-2..-1 s before turn', 'm1m0': '-1..0 s before turn',
               'sac_visual': 'visual', 'sac_delay': 'delay', 'sac_presac': 'presaccadic', 'sac_move': 'peri-movement',
               'pur_early': 'early target motion', 'pur_pre': 'pre-pursuit', 'pur_move': 'peri-movement', 'pur_early_pursuit': 'early pursuit'}
EPOCH_SHORT = {'early_cue': 'cue', 'm3m2': '-3', 'dec': '-2', 'm1m0': '-1', 'sac_visual': 'vis', 'sac_delay': 'del', 'sac_presac': 'pre',
               'sac_move': 'mov', 'pur_early': 'mot', 'pur_pre': 'pre', 'pur_move': 'mov', 'pur_early_pursuit': 'pur'}
EPOCH_NOTE = {'mouse': 'cue: 0 to 1 s after cue onset; -3, -2, -1: the 1-s window\nthat starts 3, 2, 1 s before turn onset',
              'fef': 'saccade: visual, delay, presaccadic, peri-movement\npursuit: early target motion, pre-pursuit, peri-movement,\n'
                     'early pursuit (mot and mov overlap)'}
VARIANTS = {'k3': (3, 'Gaussian', 'all'), 'k5': (5, 'Gaussian', 'all'), 'k10': (10, 'Gaussian', 'all'), 'pc': (3, 'Gaussian', 'all'),   # k, null, neighbours
            'copula': (3, 'copula', 'all'), 'copula_other': (3, 'copula', 'other sessions'), 'copula_same': (3, 'copula', 'same session'),
            'rl': (3, 'copula', 'all'), 'rl_other': (3, 'copula', 'other sessions')}
SESSION_VARIANTS = ('k3', 'copula', 'rl')                                    # ePAIRS variants computed inside every session
NEURON_KEYS = ('snCCGP', 'snCCGP_dec', 'cls', 'cls_dec', 'd1', 'd2', 'strength', 'activity')


N_INIT = (20, 100)                               # mixture initialisations (sweep, final), as in the prompt


def n_init():
    """(sweep, final) mixture initialisations: the prompt's 20 / 100; 5 / 20 in a smoke test."""
    return (5, 20) if P.smoke() else N_INIT


def _seed(tag, salt, *extra):
    """Seed sequence of a pooled generator (no single session: the session slot holds 999)."""
    return [P.SEED, P.TAG_CODE[tag], 999, AM, int(salt), *[int(e) for e in extra]]


def _int_seed(tag, salt, *extra):
    return int(np.random.default_rng(_seed(tag, salt, *extra)).integers(2 ** 31 - 1))


def _j(ti, s, e):
    """Column of (task index, side, epoch / bin) in a 2 x 2 x 4 response vector."""
    return ti * 8 + s * 4 + e


def _pf(p, floor=None):
    """A p value for a sentence: 'p < 0.001' below that. floor = the smallest value the test can return (2 / (1 + null
    draws) for the percentile p of ePAIRS); a p that sits on it is printed as the bound it is."""
    if floor is not None and p <= floor * (1 + 1e-9):
        return f'p <= {floor:.3f}'
    return 'p < 0.001' if p < 1e-3 else f'p = {p:.3f}'


def mixture_peaks(g):
    """Number of peaks (local maxima) of the density of a 1-D Gaussian mixture; g = a row of the gmm1d table. Two or
    more components do not mean two or more peaks: overlapping components also fit one skewed or peaked hump."""
    w, m, s = (np.array(json.loads(g[c]), float) for c in ('weights', 'means', 'sds'))
    xx = np.linspace(m.min() - 4 * s.max(), m.max() + 4 * s.max(), 20001)
    d = (w * np.exp(-0.5 * ((xx[:, None] - m) / s) ** 2) / s).sum(1)
    return int(((d[1:-1] > d[:-2]) & (d[1:-1] >= d[2:])).sum())


RL = np.zeros((16, 8))                                                      # right - left contrast of every task x epoch
for _ti in (0, 1):
    for _e in range(4):
        RL[_j(_ti, 1, _e), _ti * 4 + _e], RL[_j(_ti, 0, _e), _ti * 4 + _e] = 1.0, -1.0
KEEP14 = [j for j in range(16) if not (j >= 8 and j % 4 == 0)]              # primary vector without 'early target motion' (FEF)


def feature_names(tag, fs):
    t = P.TASKS[tag]
    if fs == 'dir8':
        return [f'{t[ti]} {45 * d} deg' for ti in (0, 1) for d in range(8)]
    slot = (lambda ti, e: EPOCH_LABEL[EPOCHS[tag][ti][e]]) if fs == 'primary' else (lambda ti, e: f'bin {e + 1}')
    return [f'{t[ti]} {P.SIDES[s]} {slot(ti, e)}' for ti in (0, 1) for s in (0, 1) for e in range(4)]


# ═══ stage 1: response vectors of one session ════════════════════════════════════════════════════════════════════════
def _cell(c, ix, task, s):
    return c['decode'][ix] & (c['ctx'][ix] == task) & (c['y'][ix] == s)


def feat_primary(c):
    """2 tasks x 2 sides x 4 epochs on the decode half: (n, 16) condition means, trials per condition."""
    F = np.full((len(c['n_cls']), 16), np.nan); ntr = np.zeros(16, int)
    for ti, task in enumerate((1, 2)):
        for e, ep in enumerate(EPOCHS[c['tag']][ti]):
            X, ix = CA.epoch(c, ep)
            if c['tag'] == 'fef':
                X = X / ((P.FEF_EPOCHS[ep][2] - P.FEF_EPOCHS[ep][1]) / 1e3)      # spike count -> rate (Hz)
            for s in (0, 1):
                m = _cell(c, ix, task, s)
                ntr[_j(ti, s, e)] = m.sum()
                if m.any():
                    F[:, _j(ti, s, e)] = X[m].mean(0, dtype=np.float64)
    return F, ntr, ''


def feat_control(c):
    """2 tasks x 2 upcoming sides x 4 bins before the cue / target, decode half."""
    X, ix = CA.precue(c)
    scale = 1e3 / 50.0 if c['tag'] == 'fef' else 1.0                              # FEF: counts in 50-ms bins -> Hz
    F = np.full((len(c['n_cls']), 16), np.nan); ntr = np.zeros(16, int)
    for ti, task in enumerate((1, 2)):
        for s in (0, 1):
            m = _cell(c, ix, task, s)
            ntr[_j(ti, s, 0):_j(ti, s, 0) + 4] = m.sum()
            if m.any():
                F[:, _j(ti, s, 0):_j(ti, s, 0) + 4] = X[m].mean(0, dtype=np.float64) * scale
    return F, ntr, ''


def feat_dir8(c):
    """FEF: 2 tasks x 8 directions in the peri-movement window (Hz), from the 8-direction session file. The file's
    `group` holds unit ids of the concatenated-probes matrix and `Xfull` has one column per QC unit (`cand`), so the
    choice neurons are the columns where cand == group; the pipeline rows must equal the cached decode-window matrix."""
    n = len(c['n_cls']); F = np.full((n, 16), np.nan); ntr = np.zeros(16, int)
    f = os.path.join(DIR8_DIR, c['sid'] + '.npz')
    if not os.path.exists(f):
        return F, ntr, 'no 8-direction file'
    z = np.load(f, allow_pickle=False)
    cand, grp, pr, d8, ctxf = z['cand'], z['group'], z['pipe_rows'], z['dir8'], z['ctx_full']
    col = np.searchsorted(cand, grp)
    ok = len(grp) == n and len(pr) == len(c['y']) and col.max() < len(cand) and np.array_equal(cand[col], grp)
    X = z['Xfull'][:, col] if ok else None
    if not (ok and np.array_equal(X[pr], c['X_move']) and np.array_equal(d8[pr], c['dir8']) and np.array_equal(ctxf[pr], c['ctx'])
            and not np.isin(c['dir8'], VERTICAL).any()):
        return F, ntr, '8-direction file does not match the cached decode-window matrix'
    dec = np.zeros(len(d8), bool); dec[pr] = c['decode']
    for ti, task in enumerate((1, 2)):
        for d in range(8):
            m = (ctxf == task) & (d8 == d) & (True if d in VERTICAL else dec)
            ntr[ti * 8 + d] = m.sum()
            if m.any():
                F[:, ti * 8 + d] = X[m].mean(0, dtype=np.float64) * 10.0          # counts in 100 ms -> Hz
    return F, ntr, ''


BUILD = {'primary': feat_primary, 'control': feat_control, 'dir8': feat_dir8}


def pursuit_timing(c):
    """FEF: where the pursuit epochs fall, over the pursuit trials of the session. Returns (median pursuit latency in ms
    from target-motion onset; mean overlap in ms of 'early target motion' with 'peri-movement'; mean part in ms of
    'pre-pursuit' that lies before motion onset). NaN in the mouse."""
    if c['tag'] != 'fef':
        return np.full(3, np.nan)
    lat = (c['move_onset_ms'] - c['target_on_ms'])[c['ctx'] == 2].astype(float)
    (a0, a1), (m0, m1), (p0, p1) = (P.FEF_EPOCHS[k][1:] for k in ('pur_early', 'pur_move', 'pur_pre'))
    overlap = np.clip(np.minimum(a1, lat + m1) - np.maximum(a0, lat + m0), 0, None)
    return np.array([np.nanmedian(lat), np.nanmean(overlap), np.nanmean(np.clip(-(lat + p0), 0, p1 - p0))])


def _fresh(f):
    """True when a session checkpoint exists and was written by this code version."""
    if not os.path.exists(f):
        return False
    with np.load(f, allow_pickle=False) as z:
        return 'version' in z.files and int(z['version']) == VERSION


def session_job(tag, sid, overwrite=False):
    """Response vectors and session-level companions of one session -> checkpoint. Returns dict(tag, sid, seconds)."""
    f = P.scratch('am1', tag, sid + '.npz')
    if _fresh(f) and not overwrite:
        return dict(tag=tag, sid=sid, seconds=float(np.load(f)['seconds']), resumed=True)
    t0 = time.time()
    c = CA.load(tag, sid, memo=False)
    n = len(c['n_cls'])
    out = dict(version=VERSION, tag=tag, sid=sid, animal=c['animal'], n=n, pursuit=pursuit_timing(c), **{k: c[f'n_{k}'] for k in NEURON_KEYS})
    for name in SETS[tag]:
        F, ntr, why = BUILD[name](c)
        if not why and ntr.min() < MIN_TRIALS:
            why = f'fewer than {MIN_TRIALS} trials in a condition (minimum {int(ntr.min())})'
        out[f'F_{name}'], out[f'ntr_{name}'], out[f'why_{name}'] = F, ntr, why
    for name in ('primary', 'control'):                                           # ePAIRS inside the session: SESSION_VARIANTS x (n, data, null, p)
        e = np.full((len(SESSION_VARIANTS), 4), np.nan)
        if not out[f'why_{name}'] and zrows(out[f'F_{name}'])[1].sum() >= P.MIN_GROUP:
            q = {r['variant']: r for r in epairs(out[f'F_{name}'], SU.rng_for(tag, sid, AM, SALT[f'sess_{name}']), D=RL)['rows']}
            e = np.array([[q[v][k] for k in ('n', 'angle_data', 'angle_null', 'p_cal')] for v in SESSION_VARIANTS])
        out[f'ep_{name}'] = e
    out['dip'] = np.array(diptest.diptest(c['n_snCCGP'].astype(float)) if n >= P.MIN_GROUP else (np.nan, np.nan))
    out['seconds'] = time.time() - t0
    np.savez(f, **out)
    return dict(tag=tag, sid=sid, seconds=out['seconds'], resumed=False)


# ═══ ePAIRS (Osako's version, its calibration, and the session and choice variants) ══════════════════════════════════
def zrows(F):
    """z-score every neuron (row) across its features. Returns (Z, keep): keep = finite and not constant."""
    F = np.asarray(F, float)
    with np.errstate(invalid='ignore'):
        keep = np.isfinite(F).all(1) & (F.max(1) > F.min(1))
    G = F[keep]
    return (G - G.mean(1, keepdims=True)) / G.std(1, keepdims=True), keep


def _top(S, kmax):
    """The kmax largest cosines of every row as ascending angles (deg): (rows, kmax), NaN where a row has fewer candidates."""
    kk = min(kmax, S.shape[1])
    top = np.sort(np.partition(S, S.shape[1] - kk, axis=1)[:, S.shape[1] - kk:], axis=1)[:, ::-1]
    A = np.full((len(S), kmax), np.nan)
    with np.errstate(invalid='ignore'):
        A[:, :kk] = np.degrees(np.arccos(np.clip(np.where(np.isneginf(top), np.nan, top), -1.0, 1.0)))
    return A


def nn_angles(Z, kmax, group=None, kinds=('all',), chunk=1024):
    """Angle (deg) from every row to each of its kmax nearest rows, ascending -> {kind: (n, kmax)}. Exact, cosine geometry
    (rows are compared by direction only). kinds: 'all' = any other row; 'other' / 'same' = rows of another / of the same
    group, which need group (n,), non-decreasing codes (rows of one session are contiguous). A row of zero length has no
    direction: it gets NaN and is nobody's neighbour."""
    nrm = np.linalg.norm(Z, axis=1)
    if not (nrm > 0).all():
        ok = nrm > 0
        sub = nn_angles(Z[ok], kmax, None if group is None else group[ok], kinds, chunk)
        out = {m: np.full((len(Z), kmax), np.nan) for m in kinds}
        for m in kinds:
            out[m][ok] = sub[m]
        return out
    U = Z / nrm[:, None]
    n = len(U)
    out = {m: np.full((n, kmax), np.nan) for m in kinds}
    starts = np.arange(0, n, chunk) if group is None else np.flatnonzero(np.r_[True, np.diff(group) != 0])
    for a, b in zip(starts, np.r_[starts[1:], n]):
        S = U[a:b] @ U.T
        S[np.arange(b - a), np.arange(a, b)] = -np.inf                           # not its own neighbour
        if 'all' in kinds:
            out['all'][a:b] = _top(S, kmax)
        if 'same' in kinds:
            out['same'][a:b] = _top(S[:, a:b], kmax)
        if 'other' in kinds:                                                      # last: it blanks the block of the own group
            S[:, a:b] = -np.inf
            out['other'][a:b] = _top(S, kmax)
    return out


def nn_stat(A, k):
    """The ePAIRS statistic of every neuron: median of the angles to its k nearest neighbours (NaN when it has none)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(A[:, :k], axis=1)


def same_share(Z, group, k=K_MAIN, chunk=1024):
    """Share of the k nearest neighbours that come from the neuron's own session, and its chance level (the share of
    same-session neurons among all other neurons)."""
    U = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    n = len(U); hits = 0
    for i in range(0, n, chunk):
        S = U[i:i + chunk] @ U.T
        S[np.arange(len(S)), np.arange(i, i + len(S))] = -np.inf
        hits += int((group[np.argpartition(S, n - k, axis=1)[:, n - k:]] == group[i:i + chunk, None]).sum())
    ns = np.bincount(group).astype(float)
    return hits / (n * k), float((ns * (ns - 1)).sum() / (n * (n - 1)))


def _factor(C):
    """L with L L' = C (symmetric, positive semi-definite), from the eigendecomposition. The sign of every eigenvector is
    fixed (largest component positive): LAPACK returns different signs in different processes for the same matrix, and
    the draws of a seeded generator would then depend on which process made them."""
    lam, V = np.linalg.eigh(C)
    V = V * np.sign(V[np.abs(V).argmax(0), np.arange(V.shape[1])])
    return V * np.sqrt(np.clip(lam, 0.0, None))


def gauss_model(Z):
    """The null of the source: N(0, Sigma), Sigma = (1 / n) Z'Z of the z-scored matrix. Returns ('gauss', L)."""
    return ('gauss', _factor(Z.T @ Z / len(Z)))


def copula_model(F):
    """The calibrated null: Gaussian copula fitted to the raw vectors by categorical_structure.fit_null (every feature
    keeps its distribution across neurons; the dependence between features is one Gaussian on the normal scores). A
    feature that is constant across neurons has no normal score: it stays constant and independent of the others.
    Returns ('copula', L of the normal-score correlation, sorted feature columns)."""
    with np.errstate(invalid='ignore', divide='ignore'):
        q, C = CS.fit_null(F, 'copula')
    C = np.nan_to_num(C); np.fill_diagonal(C, 1.0)
    return ('copula', _factor(C), q)


def sample(model, n, rng):
    """One null population of n vectors, before the per-neuron z-scoring. The copula branch is the sampler of
    categorical_structure.sample_null with the factor of the model in place of numpy's own factorisation."""
    X = rng.standard_normal((n, len(model[1]))) @ model[1].T
    if model[0] == 'gauss':
        return X
    q = model[2]; grid = np.linspace(0, 1, len(q) + 2)[1:-1]
    U = ndtr(X)
    return np.column_stack([np.interp(U[:, j], grid, q[:, j]) for j in range(q.shape[1])])


def pc_basis(Z):
    """Leading eigenvectors of Sigma that hold VAR_KEEP of its trace (at least 2): (features, q)."""
    lam, V = np.linalg.eigh(Z.T @ Z / len(Z)); lam, V = lam[::-1], V[:, ::-1]
    return V[:, :max(2, int(np.searchsorted(np.cumsum(lam) / lam.sum(), VAR_KEEP)) + 1)]


def _null_chunk(model, n, draws, seed, ks, B=None, group=None, D=None):
    """`draws` null populations of n neurons, each z-scored per neuron like the data -> {key: (draws, n) statistic}.
    model: gauss_model() or copula_model(). Keys: 'k<k>' (all neighbours); 'pc' with B (PC basis of the data); 'other' /
    'same' with group (session code of every row; the null is exchangeable, so the rows take the codes of the data);
    'rl' (and 'rl_other') with D (contrast matrix applied to the z-scored sample)."""
    rng = np.random.default_rng(seed)
    keys = [f'k{k}' for k in ks] + ['pc'] * (B is not None) + ['other', 'same'] * (group is not None) + ['rl'] * (D is not None) \
        + ['rl_other'] * (D is not None and group is not None)
    out = {key: np.full((draws, n), np.nan, np.float32) for key in keys}
    kinds = ('all',) if group is None else ('all', 'other', 'same')
    for i in range(draws):
        Z, keep = zrows(sample(model, n, rng))
        g = None if group is None else group[keep]
        A = nn_angles(Z, max(ks), g, kinds)
        for k in ks:
            out[f'k{k}'][i, keep] = nn_stat(A['all'], k)
        if B is not None:
            out['pc'][i, keep] = nn_stat(nn_angles(Z @ B, K_MAIN)['all'], K_MAIN)
        for m in kinds[1:]:
            out[m][i, keep] = nn_stat(A[m], K_MAIN)
        if D is not None:
            A = nn_angles(Z @ D, K_MAIN, g, kinds[:2])
            out['rl'][i, keep] = nn_stat(A['all'], K_MAIN)
            if g is not None:
                out['rl_other'][i, keep] = nn_stat(A['other'], K_MAIN)
    return out


def _null_draws(model, n, seed, stream, n_jobs, ks, **kw):
    """N_NULL null populations. seed: a Generator (one chunk, in process) or a seed list (chunks over the workers)."""
    if isinstance(seed, np.random.Generator):
        return _null_chunk(model, n, N_NULL, seed, ks, **kw)
    sizes = [NULL_CHUNK] * (N_NULL // NULL_CHUNK) + [N_NULL % NULL_CHUNK] * bool(N_NULL % NULL_CHUNK)
    parts = Parallel(n_jobs=n_jobs, backend='loky')(delayed(_null_chunk)(model, n, m, list(seed) + [stream, i], ks, **kw) for i, m in enumerate(sizes))
    return {v: np.concatenate([p[v] for p in parts]) for v in parts[0]}


def _epairs_row(variant, d, N, space):
    """Data statistic d (n,) against the null statistic N (draws, n); NaN = a neuron without an eligible neighbour."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        meds = np.nanmedian(N, axis=1)
    d = d[np.isfinite(d)]; obs = float(np.median(d))
    lo = (1 + np.sum(meds <= obs)) / (1 + len(meds)); hi = (1 + np.sum(meds >= obs)) / (1 + len(meds))
    k, null, neighbours = VARIANTS[variant]
    return dict(variant=variant, k=k, space=space, null=null, neighbours=neighbours, n=len(d), n_null=len(meds), angle_data=obs,
                angle_null=float(meds.mean()), null_sd=float(meds.std(ddof=1)), null_lo=float(np.percentile(meds, 2.5)),
                null_hi=float(np.percentile(meds, 97.5)), effect=obs - float(meds.mean()), pctile=100.0 * float(np.mean(meds < obs)),
                p_cal=float(min(1.0, 2 * min(lo, hi))), p_ranksum=float(ranksums(d, N[np.isfinite(N)]).pvalue))


def epairs(F, seed, n_jobs=1, robust=False, group=None, D=None):
    """ePAIRS on a neurons x features matrix of condition means. Returns dict(n, keep, rows, dist, same_share, same_chance).
    rows, one per variant: 'k3' (Osako's Gaussian null) and 'copula' (the calibrated null) always; 'k5', 'k10', 'pc' with
    robust; 'copula_other' / 'copula_same' with group (session code of every neuron, non-decreasing; needs two sessions);
    'rl' (and 'rl_other') with D (the right - left contrast matrix). dist[variant] = data statistic, null medians, pooled
    null histogram."""
    F = np.asarray(F, float)
    Z, keep = zrows(F)
    g = None if group is None else np.asarray(group)[keep]
    g = None if g is None or g[0] == g[-1] else g
    ks = KS if robust else (K_MAIN,)
    kinds = ('all',) if g is None else ('all', 'other', 'same')
    p = Z.shape[1]
    A = nn_angles(Z, max(ks), g, kinds)
    data, space = {f'k{k}': nn_stat(A['all'], k) for k in ks}, {f'k{k}': f'{p} features' for k in ks}
    B = pc_basis(Z) if robust else None
    if robust:
        data['pc'], space['pc'] = nn_stat(nn_angles(Z @ B, K_MAIN)['all'], K_MAIN), f'top {B.shape[1]} PCs ({100 * VAR_KEEP:.0f}% of variance)'
    null = _null_draws(gauss_model(Z), len(Z), seed, 0, n_jobs, ks, B=B)
    extra = _null_draws(copula_model(F[keep]), len(Z), seed, 1, n_jobs, (K_MAIN,), group=g, D=D)
    data['copula'], space['copula'], null['copula'] = data[f'k{K_MAIN}'], f'{p} features', extra[f'k{K_MAIN}']
    for m in kinds[1:]:
        data[f'copula_{m}'], space[f'copula_{m}'], null[f'copula_{m}'] = nn_stat(A[m], K_MAIN), f'{p} features', extra[m]
    if D is not None:
        A = nn_angles(Z @ D, K_MAIN, g, kinds[:2])
        for v, m in (('rl', 'all'), ('rl_other', 'other'))[:len(kinds[:2])]:
            data[v], space[v], null[v] = nn_stat(A[m], K_MAIN), f'{D.shape[1]} right - left contrasts of the {p} features', extra[v]
    rows = [_epairs_row(v, data[v], null[v], space[v]) for v in data]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        dist = {v: dict(data=data[v].astype(np.float32), null_medians=np.nanmedian(null[v], axis=1).astype(np.float32),
                        null_hist=np.histogram(null[v][np.isfinite(null[v])], ANGLE_BINS)[0]) for v in data}
    share = same_share(Z, g) if g is not None else (np.nan, np.nan)
    return dict(n=len(Z), keep=keep, rows=rows, dist=dist, same_share=share[0], same_chance=share[1])


def _calib_job(mu, L, n, seed):
    """One population without structure (n draws of one Gaussian) through the test with each null:
    {variant: (effect, below the null at p < 0.05)} for 'k3' (Osako's null) and 'copula'."""
    rng = np.random.default_rng(seed)
    X = mu + sample(('gauss', L), n, rng)
    Z, keep = zrows(X)
    d = nn_stat(nn_angles(Z, K_MAIN)['all'], K_MAIN)
    out = {}
    for v, model in (('k3', gauss_model(Z)), ('copula', copula_model(X[keep]))):
        q = _epairs_row(v, d, _null_chunk(model, len(Z), N_CAL_NULL, rng, (K_MAIN,))[f'k{K_MAIN}'], '')
        out[v] = (q['effect'], q['effect'] < 0 and q['p_cal'] < .05)
    return out


def calibration(F, seed, n_jobs):
    """What the test returns for a population WITHOUT structure that matches the data in mean and covariance: N_CAL
    populations of len(F) neurons from one Gaussian fitted to the raw vectors F, each tested like the data (N_CAL_NULL
    draws of each null). Returns {variant: mean and SD of the effect (deg), fraction of populations below the null}."""
    mu, L = F.mean(0), _factor(np.cov(F, rowvar=False))
    out = Parallel(n_jobs=n_jobs, backend='loky')(delayed(_calib_job)(mu, L, len(F), list(seed) + [2, i]) for i in range(N_CAL))
    return {v: dict(calib_effect=float(np.mean([o[v][0] for o in out])), calib_sd=float(np.std([o[v][0] for o in out], ddof=1)),
                    calib_below=float(np.mean([o[v][1] for o in out]))) for v in out[0]}


# ═══ stage 2: pooling ════════════════════════════════════════════════════════════════════════════════════════════════
def gather(tag, sids):
    """Pool the session checkpoints of one species: N (one row per neuron), F {set: (neurons, 16), NaN where a neuron
    is not in the set}, S (one row per session), skipped (rows of skipped.csv)."""
    rows, S, skipped = [], [], []
    F = {name: [] for name in SETS[tag]}
    for sid in sids:
        f = P.scratch('am1', tag, sid + '.npz')
        if not _fresh(f):
            skipped.append(dict(species=tag, sid=sid, animal='', feature_set='all', level='session', n_neurons=np.nan, reason='no checkpoint'))
            continue
        z = np.load(f, allow_pickle=False)
        n, animal = int(z['n']), str(z['animal'])
        d = pd.DataFrame({k: z[k] for k in NEURON_KEYS})
        for j, (k, v) in enumerate((('tag', tag), ('animal', animal), ('sid', sid), ('pos', np.arange(n)))):
            d.insert(j, k, v)
        s = dict(tag=tag, sid=sid, animal=animal, n=n, seconds=float(z['seconds']), dip=float(z['dip'][0]), p_dip=float(z['dip'][1]),
                 r_split=float(pearsonr(z['snCCGP'], z['snCCGP_dec'])[0]) if n >= P.MIN_GROUP else np.nan,
                 **dict(zip(('pur_latency_ms', 'pur_overlap_ms', 'pur_pre_before_motion_ms'), z['pursuit'].tolist())))
        for name in SETS[tag]:
            Fs, why = z[f'F_{name}'], str(z[f'why_{name}'])
            valid = zrows(Fs)[1] if not why else np.zeros(n, bool)
            if why:
                skipped.append(dict(species=tag, sid=sid, animal=animal, feature_set=name, level='session', n_neurons=n, reason=why))
            elif not valid.all():
                skipped.append(dict(species=tag, sid=sid, animal=animal, feature_set=name, level='neurons', n_neurons=int((~valid).sum()),
                                    reason='constant or non-finite response vector (cannot be z-scored)'))
            d[f'in_{name}'] = valid
            F[name].append(np.where(valid[:, None], Fs, np.nan))
            s[f'n_{name}'] = int(valid.sum()); s[f'min_trials_{name}'] = int(z[f'ntr_{name}'].min())
        for name in ('primary', 'control'):
            s[f'ep_{name}_n'] = z[f'ep_{name}'][0, 0]
            for v, (_, data, null, p) in zip(SESSION_VARIANTS, z[f'ep_{name}']):
                s.update({f'ep_{name}_data_{v}': data, f'ep_{name}_null_{v}': null, f'ep_{name}_effect_{v}': data - null, f'ep_{name}_p_{v}': p})
        rows.append(d); S.append(s)
    N = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return dict(N=N, F={k: np.concatenate(v) for k, v in F.items()} if rows else {}, S=pd.DataFrame(S), skipped=skipped)


def _companion(values, animals, sign=1):
    """Session-level companion of a pooled test: mean over sessions, hierarchical-bootstrap CI (animals, then sessions),
    Wilcoxon signed-rank p against 0, fraction of sessions with sign * value > 0, per-animal means."""
    v = np.asarray(values, float)
    r = ST.summarize(v, animals, mu=0.0)
    ok = np.isfinite(v)
    return dict(sess_n=r['n'], sess_effect=r['effect'], sess_ci_lo=r['ci_lo'], sess_ci_hi=r['ci_hi'], p_wilcoxon=r['p'],
                frac_sessions=float((sign * v[ok] > 0).mean()) if ok.any() else np.nan, per_animal=r['per_animal'])


# ═══ T1: the index ═══════════════════════════════════════════════════════════════════════════════════════════════════
def gmm1d(x, seed):
    """1-D Gaussian mixtures on the index, k = 1..4: BIC and the components (ascending mean)."""
    rows = []
    for k in range(1, 5):
        g = GaussianMixture(k, n_init=10, random_state=seed + k).fit(x[:, None])
        o = np.argsort(g.means_[:, 0])
        rows.append(dict(k=k, bic=float(g.bic(x[:, None])), weights=json.dumps(g.weights_[o].tolist()), means=json.dumps(g.means_[o, 0].tolist()),
                         sds=json.dumps(np.sqrt(g.covariances_[o, 0, 0]).tolist())))
    return pd.DataFrame(rows)


def two_groups(x, xd, cls, w):
    """The index of one scope (species or animal) and its two-group alternatives. x / xd: label-half / decode-half snCCGP,
    cls: label-half tail of every neuron, w: weight of the upper component of a 2-component fit. separation = TI median -
    TD median (the prompt's alternative); separation_compatible = the largest distance between two groups (weights
    1 - w, w) that, with the measurement noise added, does not exceed the observed total SD."""
    dip, p = diptest.diptest(x)
    noise, total = float(np.std(x - xd, ddof=1) / np.sqrt(2)), float(x.std(ddof=1))
    med = {c: float(np.median(x[cls == c])) if (cls == c).any() else np.nan for c in ('TI', 'TD')}
    return dict(n=len(x), dip=dip, p_dip=p, r_split=float(pearsonr(x, xd)[0]), rho_split=float(spearmanr(x, xd)[0]), noise_sd=noise, total_sd=total,
                median_TI=med['TI'], median_TD=med['TD'], separation=med['TI'] - med['TD'], weight_upper=float(w),
                separation_compatible=float(np.sqrt(max(total ** 2 - noise ** 2, 0.0) / (w * (1 - w)))))


def _weight_upper(x, seed):
    """Weight of the upper component of a 2-component Gaussian mixture on the index."""
    g = GaussianMixture(2, n_init=10, random_state=seed).fit(x[:, None])
    return float(g.weights_[np.argmax(g.means_[:, 0])])


def _power_job(n, sep, w, sd, n_sim, seed):
    """Fraction of simulations in which the dip test rejects unimodality at p < 0.05: n neurons from two latent groups
    `sep` apart (weight w on the upper one), each observed with Gaussian measurement noise of SD sd."""
    if not np.isfinite(sep):
        return np.nan
    rng = np.random.default_rng(seed)
    return float(np.mean([diptest.diptest(sep * (rng.random(n) < w) + rng.normal(0.0, sd, n))[1] < 0.05 for _ in range(n_sim)]))


def index_tests(G, tag, n_jobs):
    N, S = G['N'], G['S']
    x, xd, cls = N.snCCGP.to_numpy(float), N.snCCGP_dec.to_numpy(float), N.cls.to_numpy()
    g1 = gmm1d(x, _int_seed(tag, SALT['gmm1d']))
    scopes = [('species', tag, np.ones(len(N), bool))] + [('animal', a, (N.animal == a).to_numpy()) for a in pd.unique(N.animal)]
    rows = []
    for i, (scope, name, m) in enumerate(s for s in scopes if s[2].sum() >= P.MIN_GROUP):
        w = json.loads(g1.loc[g1.k == 2, 'weights'].iloc[0])[1] if scope == 'species' else _weight_upper(x[m], _int_seed(tag, SALT['weight'], i))
        rows.append(dict(species=tag, scope=scope, id=name, animal=name if scope == 'animal' else '', **two_groups(x[m], xd[m], cls[m], w)))
    sp = rows[0]
    noise = sp['noise_sd']
    grid = np.arange(0.0, min(12.0, max(6.0, 1.25 * max(sp['separation'], sp['separation_compatible']) / noise)) + 1e-9, 0.25) * noise
    jobs = [(sp['n'], s, sp['weight_upper'], noise) for s in grid] + [(r['n'], r[key], r['weight_upper'], r['noise_sd'])
                                                                      for key in ('separation', 'separation_compatible') for r in rows]
    pw = Parallel(n_jobs=n_jobs, backend='loky')(delayed(_power_job)(n, s, w, sd, N_SIM, _seed(tag, SALT['power'], i)) for i, (n, s, w, sd) in enumerate(jobs))
    curve = pd.DataFrame(dict(species=tag, separation=grid, separation_sd=grid / noise, power=pw[:len(grid)], n=sp['n'], n_sim=N_SIM))
    for j, r in enumerate(rows):
        r['power'], r['power_compatible'] = pw[len(grid) + j], pw[len(grid) + len(rows) + j]
    I = pd.DataFrame(rows + [dict(species=tag, scope='session', id=r.sid, animal=r.animal, n=r.n, dip=r.dip, p_dip=r.p_dip, r_split=r.r_split)
                             for r in S.itertuples() if r.n >= P.MIN_GROUP])
    reach = curve.separation[curve.power >= POWER_OK]
    summ = {k: v for k, v in rows[0].items() if k not in ('species', 'scope', 'id', 'animal')}
    summ.update(k_bic_1d=int(g1.loc[g1.bic.idxmin(), 'k']), dbic_1_minus_2=float(g1.bic[g1.k == 1].iloc[0] - g1.bic[g1.k == 2].iloc[0]),
                separation_sd=sp['separation'] / noise, separation_compatible_sd=sp['separation_compatible'] / noise,
                separation_power80=float(reach.min()) if len(reach) else np.nan, cut_TI=float(x[cls == 'TI'].min()), cut_TD=float(x[cls == 'TD'].max()),
                false_positive_rate=float(curve.power.iloc[0]))
    g1.insert(0, 'species', tag)
    return dict(index=I, gmm1d=g1, power_curve=curve, index_summary=summ)


# ═══ T2: ePAIRS on every feature set ═════════════════════════════════════════════════════════════════════════════════
def epairs_tests(G, tag, n_jobs):
    """Species scope: every feature set, with the robustness variants and the calibration of Osako's null (FEF adds the
    14-feature primary vector). Animal scope: primary and control vectors, both nulls, session and choice variants."""
    N, F = G['N'], G['F']
    sess = pd.factorize(N.sid)[0]
    sets = {name: (F[name], N[f'in_{name}'].to_numpy()) for name in SETS[tag]}
    if tag == 'fef':
        sets['primary14'] = (F['primary'][:, KEEP14], sets['primary'][1])
    animals = list(pd.unique(N.animal))
    rows, dist = [], {}
    for i, (fs, (Fm, mask)) in enumerate(sets.items()):
        main = fs in ('primary', 'control')
        scopes = [('species', tag, mask)] + ([('animal', a, mask & (N.animal == a).to_numpy()) for a in animals] if main else [])
        for scope, name, m in scopes:
            if zrows(Fm[m])[1].sum() < P.MIN_GROUP:
                continue
            seed = _seed(tag, SALT['epairs'], i, 0 if scope == 'species' else 1 + animals.index(name))
            r = epairs(Fm[m], seed, n_jobs, robust=scope == 'species' and fs != 'primary14', group=sess[m], D=RL if main else None)
            cal = calibration(Fm[m][r['keep']], seed, n_jobs) if scope == 'species' else {}
            rows += [dict(species=tag, feature_set=fs, scope=scope, id=name, **q, same_share=r['same_share'], same_chance=r['same_chance'],
                          **cal.get(q['variant'], {})) for q in r['rows']]
            if scope == 'species':
                dist[fs] = r['dist']
                if main:
                    col = np.full(len(N), np.nan); col[np.flatnonzero(m)[r['keep']]] = r['dist']['k3']['data']
                    N[f'nn_{fs}'] = col
    return dict(epairs=pd.DataFrame(rows), epairs_dist=dist)


# ═══ T3: mixtures ════════════════════════════════════════════════════════════════════════════════════════════════════
def _gmm_job(Z, k, reg, n_init_, seed, fold=-1, train=None, test=None, full=False):
    """One diagonal-covariance mixture. fold < 0: fit all neurons -> BIC = 2 NLL + M log n; else fit `train`, score `test`."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        g = GaussianMixture(k, covariance_type='diag', reg_covar=reg, n_init=n_init_, max_iter=MAX_ITER, random_state=seed)
        g.fit(Z if train is None else Z[train])
    out = dict(k=k, reg=reg, fold=fold, converged=bool(g.converged_), lower_bound=float(g.lower_bound_))
    if train is None:
        nll = float(-g.score(Z) * len(Z)); M = 2 * k * Z.shape[1] + k - 1
        out.update(nll=nll, n_par=M, bic=2 * nll + M * np.log(len(Z)))
    else:
        out['cv_ll'] = float(g.score(Z[test]))
    if full:
        out.update(labels=g.predict(Z), pmax=g.predict_proba(Z).max(1))
    return out


def bic_sweep(Z, tag, n_jobs, salt, code=0, cv=True):
    """BIC for k = 1..15 at both regularisations (and the 5-fold cross-validated log-likelihood per neuron)."""
    ks = [k for k in K_RANGE if k <= len(Z) * (1 - 1 / N_FOLDS) / 2]
    folds = list(KFold(N_FOLDS, shuffle=True, random_state=_int_seed(tag, SALT['folds'], code)).split(Z)) if cv else []
    jobs = [(k, reg, -1, None, None) for reg in REGS for k in ks] + [(k, reg, f, tr, te) for reg in REGS for k in ks for f, (tr, te) in enumerate(folds)]
    out = Parallel(n_jobs=n_jobs, backend='loky')(delayed(_gmm_job)(Z, k, reg, n_init()[0], _int_seed(tag, salt, code, i), f, tr, te)
                                                   for i, (k, reg, f, tr, te) in enumerate(jobs))
    D = pd.DataFrame(out)
    B = D[D.fold < 0][['reg', 'k', 'bic', 'nll', 'n_par', 'converged']].reset_index(drop=True)
    if cv:
        C = D[D.fold >= 0].groupby(['reg', 'k']).cv_ll.agg(cv_ll='mean', cv_sem=lambda v: v.std(ddof=1) / np.sqrt(len(v))).reset_index()
        B = B.merge(C, on=['reg', 'k'], how='left')
    B['n'] = len(Z)
    B['selected'] = B.groupby('reg').bic.transform(lambda v: v == v.min())
    return B


def final_fit(Z, k, reg, tag, n_jobs):
    """Best of n_init()[1] initialisations at the selected k (batches of 10 over the workers; highest lower bound kept)."""
    nb = int(np.ceil(n_init()[1] / 10))
    out = Parallel(n_jobs=n_jobs, backend='loky')(delayed(_gmm_job)(Z, k, reg, 10, _int_seed(tag, SALT['final'], REGS.index(reg), b), full=True) for b in range(nb))
    return max(out, key=lambda o: o['lower_bound'])


# ═══ T4: clusters against the index ══════════════════════════════════════════════════════════════════════════════════
def mi_bits(a, b, ka, kb):
    """Mutual information (bits) between two integer codes."""
    J = np.bincount(a * kb + b, minlength=ka * kb).reshape(ka, kb) / len(a)
    E = J.sum(1, keepdims=True) @ J.sum(0, keepdims=True)
    nz = J > 0
    return float((J[nz] * np.log2(J[nz] / E[nz])).sum())


def quartile(x):
    return np.searchsorted(np.quantile(x, [.25, .5, .75]), x, side='right')


def cluster_index(lab, x, q, cls, sess, rng, n_perm=N_PERM, within_session=False):
    """Cluster id against the index. Null: the index values (snCCGP, its quartile q, the TI / TD tail) permuted across
    neurons, or within session (sess must be non-decreasing). Returns (summary dict, per-cluster table, null MI)."""
    _, lab = np.unique(lab, return_inverse=True)
    n, K = len(lab), int(lab.max()) + 1
    tails = np.column_stack([cls == 'TI', cls == 'TD']).astype(float)
    nc = np.bincount(lab, minlength=K).astype(float)

    def stat(i):
        xs = x[i]; s1 = np.bincount(lab, xs, K); s2 = np.bincount(lab, xs * xs, K)
        sdr = np.sqrt(max(float((s2 - s1 ** 2 / nc).sum()) / n, 0.0) / x.var())
        return mi_bits(lab, q[i], K, 4), sdr, np.bincount(lab, tails[i, 0], K) / nc, np.bincount(lab, tails[i, 1], K) / nc

    mi, sdr, fti, ftd = stat(np.arange(n))
    null = [stat(np.lexsort((rng.random(n), sess)) if within_session else rng.permutation(n)) for _ in range(n_perm)]
    mi0, sdr0 = np.array([v[0] for v in null]), np.array([v[1] for v in null])
    hq = -sum(p * np.log2(p) for p in np.bincount(q, minlength=4) / n if p > 0)
    summ = dict(n=n, k=K, mi=mi, mi_null=float(mi0.mean()), mi_null_p95=float(np.percentile(mi0, 95)), mi_excess=mi - float(mi0.mean()),
                p_mi=float((1 + np.sum(mi0 >= mi)) / (1 + n_perm)), mi_fraction=mi / hq, sd_ratio=sdr, sd_ratio_null=float(sdr0.mean()),
                p_sd_ratio=float((1 + np.sum(sdr0 <= sdr)) / (1 + n_perm)), n_perm=n_perm)
    T = pd.DataFrame(dict(cluster=np.arange(1, K + 1), n=nc.astype(int), share=nc / n, snCCGP_mean=np.bincount(lab, x, K) / nc,
                          snCCGP_median=[np.median(x[lab == c]) for c in range(K)], snCCGP_sd=[x[lab == c].std() for c in range(K)]))
    for j, (name, f) in enumerate((('TI', fti), ('TD', ftd))):
        f0 = np.array([v[2 + j] for v in null]); e = tails[:, j].mean()
        lo = (1 + (f0 <= f).sum(0)) / (1 + n_perm); hi = (1 + (f0 >= f).sum(0)) / (1 + n_perm)
        T[f'frac_{name}'] = f; T[f'enrich_{name}'] = f / e
        T[f'enrich_{name}_lo'], T[f'enrich_{name}_hi'] = np.percentile(f0, 2.5, axis=0) / e, np.percentile(f0, 97.5, axis=0) / e
        T[f'p_{name}'] = np.minimum(1.0, 2 * np.minimum(lo, hi))
    return summ, T, mi0


def mi_ceiling(r, seed, n=400000):
    """Mutual information (bits) between the quartile of a latent index and the quartile of its measurement when the
    measurement has split-half reliability r (bivariate normal, n draws): what clusters that were exactly the four
    latent quartile groups would give against the measured quartile."""
    if not 0 < r < 1:
        return np.nan
    rng = np.random.default_rng(seed)
    t = rng.standard_normal(n)
    return mi_bits(quartile(t), quartile(np.sqrt(r) * t + np.sqrt(1 - r) * rng.standard_normal(n)), 4, 4)


def noise_corrected(s, r, ceiling):
    """The cluster-index association on the scale of the reliable index variance. The index of one trial half has
    reliability r, so clusters built from the other half can hold at most r of its variance: share_reliable =
    (1 - SD ratio^2) / r (capped at 1), sd_ratio_reliable = sqrt(1 - share_reliable); mi_fraction_ceiling = excess mutual
    information over the value for exact latent quartile groups."""
    share = 1.0 - s['sd_ratio'] ** 2
    rel = float(min(1.0, share / r)) if r > 0 else np.nan
    return dict(r_split=r, share_between=share, share_reliable=rel, sd_ratio_reliable=float(np.sqrt(1.0 - rel)), mi_ceiling=ceiling,
                mi_fraction_ceiling=s['mi_excess'] / ceiling)


def composition(lab, code, name, rng, n_perm=N_PERM_SESSION):
    """Cluster id against a grouping of the neurons (session or animal): mutual information (bits), the mean of
    permutations of the cluster ids, its p and its share of the entropy of the grouping. NaN with a single group."""
    K, Gn = int(lab.max()) + 1, int(code.max()) + 1
    if Gn < 2:
        return {f'{k}_{name}': np.nan for k in ('mi', 'mi_null', 'p_mi', 'mi_fraction')}
    mi = mi_bits(lab, code, K, Gn)
    null = np.array([mi_bits(rng.permutation(lab), code, K, Gn) for _ in range(n_perm)])
    h = -sum(p * np.log2(p) for p in np.bincount(code) / len(code) if p > 0)
    return {f'mi_{name}': mi, f'mi_null_{name}': float(null.mean()), f'p_mi_{name}': float((1 + np.sum(null >= mi)) / (1 + n_perm)), f'mi_fraction_{name}': mi / h}


def session_mi(lab, q, K, rng):
    """Mutual information of one session minus the mean of its own shuffles (small-sample bias removed)."""
    return mi_bits(lab, q, K, 4) - float(np.mean([mi_bits(lab, rng.permutation(q), K, 4) for _ in range(N_PERM_SESSION)]))


def cluster_tests(G, tag, n_jobs):
    N = G['N']
    use = N.in_primary.to_numpy()
    Z, _ = zrows(G['F']['primary'][use])
    M = N[use].reset_index(drop=True)
    x, cls = M.snCCGP.to_numpy(float), M.cls.to_numpy()
    q = quartile(x)
    sess, sids = pd.factorize(M.sid)
    anim = pd.factorize(M.animal)[0]
    r_split = float(pearsonr(x, M.snCCGP_dec.to_numpy(float))[0])
    ceiling = mi_ceiling(r_split, _seed(tag, SALT['ceiling']))
    bic = bic_sweep(Z, tag, n_jobs, SALT['sweep']); bic.insert(0, 'feature_set', 'primary')
    chosen = {reg: int(bic[(bic.reg == reg) & bic.selected].k.iloc[0]) for reg in REGS}
    cv_k = {reg: int(bic[bic.reg == reg].set_index('k').cv_ll.idxmax()) for reg in REGS}
    chosen14 = {}
    if tag == 'fef':                                                             # robustness: without the two 'early target motion' features
        b14 = bic_sweep(zrows(G['F']['primary'][use][:, KEEP14])[0], tag, n_jobs, SALT['sweep14'], cv=False); b14.insert(0, 'feature_set', 'primary14')
        chosen14 = {reg: int(b14[(b14.reg == reg) & b14.selected].k.iloc[0]) for reg in REGS}
        bic = pd.concat([bic, b14], ignore_index=True)
    bic.insert(0, 'species', tag)
    labels, summ, tables, mi_null, comp, pa = {}, [], [], {}, {}, []
    for ri, reg in enumerate(REGS):
        lab = np.zeros(len(Z), int)
        if chosen[reg] > 1:
            lab = final_fit(Z, chosen[reg], reg, tag, n_jobs)['labels']
            u, lab = np.unique(lab, return_inverse=True)                         # drop empty components
            lab = np.argsort(np.argsort([x[lab == c].mean() for c in range(len(u))]))[lab]     # number by ascending mean snCCGP
        labels[reg] = lab
        if lab.max() == 0:
            summ.append(dict(species=tag, reg=reg, shuffle='none', k_bic=chosen[reg], k=1, n=len(Z)))
            continue
        K = int(lab.max()) + 1
        rng = np.random.default_rng(_seed(tag, SALT['composition'], ri))
        where = {**composition(lab, sess, 'session', rng), **composition(lab, anim, 'animal', rng)}
        for kind, salt in (('across neurons', 'perm'), ('within session', 'perm_within')):
            s, T, m0 = cluster_index(lab, x, q, cls, sess, np.random.default_rng(_seed(tag, SALT[salt], ri)), within_session=kind == 'within session')
            Ssum = np.stack([Z[lab == c].sum(0) for c in range(K)]); nc = np.bincount(lab, minlength=K).astype(float); Gm = Ssum @ Ssum.T / Z.shape[1]
            with np.errstate(invalid='ignore', divide='ignore'):
                s.update(corr_within=float(np.nansum(np.diag(Gm) - nc) / np.sum(nc * (nc - 1))),
                         corr_across=float((Gm.sum() - np.trace(Gm)) / (nc.sum() ** 2 - (nc ** 2).sum())))
            summ.append(dict(species=tag, reg=reg, shuffle=kind, k_bic=chosen[reg], **s, **noise_corrected(s, r_split, ceiling), **where))
            if kind == 'across neurons':
                J = np.bincount(lab * len(sids) + sess, minlength=K * len(sids)).reshape(K, len(sids))    # neurons per cluster x session
                top = J.argmax(1)
                T['n_sessions'], T['max_session'], T['max_session_share'] = (J > 0).sum(1), sids[top], J.max(1) / J.sum(1)
                T['max_session_chance'] = (J.sum(0) / J.sum())[top]             # share of that session among all neurons
                T.insert(0, 'reg', reg); T.insert(0, 'species', tag); tables.append(T); mi_null[reg] = m0.astype(np.float32)
        rng = np.random.default_rng(_seed(tag, SALT['perm_sub'], ri))
        comp[reg] = pd.DataFrame([dict(sid=sid, animal=M.animal[(sess == i)].iloc[0], mi_excess=session_mi(lab[sess == i], q[sess == i], K, rng))
                                  for i, sid in enumerate(sids) if (sess == i).sum() >= P.MIN_GROUP])
        for a in pd.unique(M.animal):                                            # the pooled clusters inside every animal
            m = (M.animal == a).to_numpy()
            if m.sum() >= P.MIN_GROUP and len(np.unique(lab[m])) > 1:
                s = cluster_index(lab[m], x[m], q[m], cls[m], sess[m], rng, within_session=True)[0]
                pa.append(dict(test_id='P3b', species=tag, animal=a, feature_set='primary', n=int(m.sum()), stat=s['mi'], reference=s['mi_null'],
                               effect=s['mi_excess'], p=s['p_mi'], note=f'reg_covar {reg:g}; within-cluster SD / total SD {s["sd_ratio"]:.3f}; shuffle within session'))
    for ai, a in enumerate(pd.unique(M.animal)):                                 # BIC-selected k of every animal on its own
        m = (M.animal == a).to_numpy()
        if m.sum() >= MIN_ANIMAL_GMM:
            b = bic_sweep(Z[m], tag, n_jobs, SALT['animal_sweep'], code=ai + 1, cv=False)
            pa += [dict(test_id='P3a', species=tag, animal=a, feature_set='primary', n=int(m.sum()), stat=int(b[(b.reg == reg) & b.selected].k.iloc[0]),
                        reference=1, note=f'reg_covar {reg:g}; BIC-selected k') for reg in REGS]

    # display: clusters of the primary regularisation, or of the other one when BIC selects a single component there
    disp_reg = next((reg for reg in REGS if labels[reg].max() > 0), None)
    lab = labels[disp_reg] if disp_reg is not None else np.zeros(len(Z), int)
    emb = TSNE(2, perplexity=float(min(30, (len(Z) - 1) / 3)), init='pca', learning_rate='auto', random_state=_int_seed(tag, SALT['tsne'])).fit_transform(Z)
    rng = np.random.default_rng(_seed(tag, SALT['display']))
    pick = rng.choice(len(Z), N_DISPLAY, replace=False) if len(Z) > N_DISPLAY else np.arange(len(Z))
    pick = pick[np.lexsort((x[pick], lab[pick]))]                                # by cluster, then by snCCGP
    display = dict(Z=Z[pick].astype(np.float32), corr=(Z[pick] @ Z[pick].T / Z.shape[1]).astype(np.float16), cluster=lab[pick] + 1,
                   snCCGP=x[pick].astype(np.float32), names=np.array(feature_names(tag, 'primary')), reg=np.nan if disp_reg is None else disp_reg,
                   ticks=np.array([EPOCH_SHORT[e] for ti in (0, 1) for _ in (0, 1) for e in EPOCHS[tag][ti]]), tick_note=np.array(EPOCH_NOTE[tag]))
    idx = np.flatnonzero(use)
    for reg in REGS:
        col = np.full(len(N), -1); col[idx] = labels[reg] + 1
        N[f'cluster_reg{reg:g}'] = col
    for j, name in enumerate(('tsne1', 'tsne2')):
        col = np.full(len(N), np.nan); col[idx] = emb[:, j]; N[name] = col
    col = np.full(len(N), -1); col[idx] = q + 1; N['quartile'] = col
    return dict(bic=bic, chosen=chosen, chosen14=chosen14, cv_k=cv_k, cluster_summary=pd.DataFrame(summ),
                clusters=pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(), mi_null=mi_null, mi_sessions=comp, per_animal_clusters=pa,
                display=display, display_reg=disp_reg)


# ═══ exploratory: how firmly do the numbers of P3 stand ══════════════════════════════════════════════════════════════
def _sd_shares(lab, x, r):
    """Within-cluster SD of the index over its total SD, raw and on the scale of the reliable variance (reliability r)."""
    _, lab = np.unique(lab, return_inverse=True)
    nc = np.bincount(lab).astype(float); s1 = np.bincount(lab, x); s2 = np.bincount(lab, x * x)
    sdr = float(np.sqrt(max(float((s2 - s1 ** 2 / nc).sum()) / len(x), 0.0) / x.var()))
    q = noise_corrected(dict(sd_ratio=sdr, mi_excess=np.nan), r, np.nan)
    return dict(n_clusters=len(nc), sd_ratio=sdr, share_reliable=q['share_reliable'], sd_ratio_reliable=q['sd_ratio_reliable'])


def _stability_job(Z, x, r, kind, k, reg, n_init_, seed, ref=None):
    o = _gmm_job(Z, k, reg, n_init_, seed, full=True)
    return dict(kind=kind, k=k, reg=reg, n_init=n_init_, bic=o['bic'], **_sd_shares(o['labels'], x, r),
                ari_run=np.nan if ref is None else float(adjusted_rand_score(ref, o['labels'])))


def stability(tag, sids, R, n_jobs=P.N_JOBS, overwrite=False):
    """Exploratory, added in the verification of the full run; no primary quantity is changed by it. The P3 verdict
    reads the within-cluster SD of the index from ONE mixture fit at the BIC-selected k, and a mixture with many
    components has many local optima. Two questions, at the primary regularisation:
      'refit'   the mixture at the selected k refitted N_REFIT times, each the best of REFIT_INIT other starting points:
                how far does the deciding number move?
      'beyond'  k beyond the pre-specified range (K_BEYOND, initialisations as in the sweep): when BIC selects the
                largest k of the range, does it turn within reach, and what do more clusters hold of the index?
    Returns a table (kind, k, reg, n_init, bic, n, n_clusters, sd_ratio, share_reliable, sd_ratio_reliable, ari_run =
    adjusted Rand index of a refit with the clusters of the run: 1 = the same partition, 0 = chance); checkpoint
    scratch/am1/<species>/_stability.joblib, reused while the session list and the selected k are the same."""
    f = P.scratch('am1', tag, '_stability.joblib')
    k = R['chosen'][REG_MAIN]
    key = dict(version=VERSION, sids=list(sids), k=k, n_init=n_init(), smoke=P.smoke(), layout=2)
    if os.path.exists(f) and not overwrite:
        old = load(f)
        if old.get('key') == key:
            return old['table']
    G = gather(tag, sids)
    use = G['N'].in_primary.to_numpy()
    Z, _ = zrows(G['F']['primary'][use])
    x = G['N'].snCCGP.to_numpy(float)[use]
    r = float(pearsonr(x, G['N'].snCCGP_dec.to_numpy(float)[use])[0])
    ref = R['N'][f'cluster_reg{REG_MAIN:g}'].to_numpy()[use]                     # the clusters of the run (same neuron order)
    jobs = [('refit', k, REFIT_INIT, _int_seed(tag, SALT['refit'], i), ref) for i in range((4 if P.smoke() else N_REFIT) * (k > 1))]
    jobs += [('beyond', kb, n_init()[0], _int_seed(tag, SALT['beyond'], kb), None) for kb in K_BEYOND if kb <= len(Z) * (1 - 1 / N_FOLDS) / 2]
    out = Parallel(n_jobs=n_jobs, backend='loky')(delayed(_stability_job)(Z, x, r, kind, kk, REG_MAIN, ni, seed, rf) for kind, kk, ni, seed, rf in jobs)
    T = pd.DataFrame(out); T.insert(0, 'species', tag); T['n'] = len(Z)
    dump(dict(key=key, table=T), f)
    return T


# ═══ the pooled stage of one species ═════════════════════════════════════════════════════════════════════════════════
def stored(tag):
    """The pooled result of one species as an earlier invocation left it (None when absent or from another code version)."""
    f = P.scratch('am1', tag, '_pooled.joblib')
    R = load(f) if os.path.exists(f) else None
    return R if R is not None and R.get('version') == VERSION else None


def pooled(tag, sids, n_jobs=P.N_JOBS, overwrite=False):
    """All pooled tests of one species (checkpoint scratch/am1/<species>/_pooled.joblib, reused when the session list
    is the same and no session checkpoint is newer). Returns the result dict, or None when no session has a checkpoint."""
    f = P.scratch('am1', tag, '_pooled.joblib')
    parts = [p for p in (P.scratch('am1', tag, sid + '.npz') for sid in sids) if os.path.exists(p)]
    R = None if overwrite else stored(tag)
    if R is not None and R['sids'] == list(sids) and R['n_init'] == n_init() and all(os.path.getmtime(p) <= os.path.getmtime(f) for p in parts):
        return R
    G = gather(tag, sids)
    if not len(G['N']) or G['N'].in_primary.sum() < P.MIN_GROUP:
        return None
    R = dict(version=VERSION, tag=tag, sids=list(sids), n_init=n_init(), n_jobs=n_jobs, seconds={}, skipped=G['skipped'])
    for name, fn in (('index', index_tests), ('epairs', epairs_tests), ('clusters', cluster_tests)):
        t0 = time.time()
        R.update(fn(G, tag, n_jobs))
        R['seconds'][name] = time.time() - t0
    R['N'], R['S'] = G['N'], G['S']
    dump(R, f)
    return R


# ═══ tables ══════════════════════════════════════════════════════════════════════════════════════════════════════════
def _row(test_id, primary, tag, fs, test, **k):
    r = dict(test_id=test_id, primary=primary, species=tag, feature_set=fs, test=test, n=np.nan, n_sessions=np.nan, n_animals=np.nan, mean_a=np.nan,
             mean_b=np.nan, effect=np.nan, p=np.nan, p_kind='', p_ranksum=np.nan, null_lo=np.nan, null_hi=np.nan, calib_effect=np.nan, sess_n=np.nan,
             sess_effect=np.nan, sess_ci_lo=np.nan, sess_ci_hi=np.nan, p_wilcoxon=np.nan, frac_sessions=np.nan, per_animal='', note='')
    r.update(k)
    return r


def _animals(D, fmt):
    return '; '.join(fmt(r) for r in D.itertuples())


SET_NAME = {'primary': 'primary features', 'primary14': 'primary features without early target motion', 'dir8': '2 tasks x 8 directions'}
NULL_NAME = {'Gaussian': 'Gaussian null of the source', 'copula': 'calibrated (copula) null'}
AMONG = {'all': 'all neurons', 'other sessions': 'neurons of other sessions', 'same session': 'neurons of the same session'}


def tests_rows(R):
    """Rows of tests.csv for one species. mean_a = observed, mean_b = its reference (null), effect = mean_a - mean_b,
    p = the test named in p_kind, all on the POOLED neurons. The sess_* columns, p_wilcoxon and frac_sessions describe a
    different quantity, the session-level companion: the same statistic computed inside every session with >= 12
    neurons (mean over sessions, hierarchical-bootstrap CI, Wilcoxon signed-rank p against 0, fraction of sessions).
    P1 and P3a are a single pooled statistic without a CI."""
    tag, N, S, I, s = R['tag'], R['N'], R['S'], R['index'], R['index_summary']
    base = dict(n_sessions=N.sid.nunique(), n_animals=N.animal.nunique())
    rows = []
    # T1
    A = I[I.scope == 'animal']; Ss = I[I.scope == 'session']
    below, peaks, g1 = _power_below(R), _peaks_selected(R), R['gmm1d']
    cliff = f'at a separation of {below[0]:.3f}, the last point of the power curve below that limit, the power is {below[1]:.3f}'
    rows.append(_row('P1', True, tag, 'snCCGP', 'Hartigan dip test on label-half snCCGP (unimodal vs multimodal)', n=s['n'], mean_a=s['dip'], p=s['p_dip'],
                     p_kind='dip test', sess_n=len(Ss), frac_sessions=float((Ss.p_dip < .05).mean()) if len(Ss) else np.nan,
                     per_animal=_animals(A, lambda r: f'{r.id}: dip p={r.p_dip:.3f}, power={r.power_compatible:.2f} / {r.power:.2f} (n={r.n})'),
                     note=f'power to detect two groups = {s["power_compatible"]:.3f} at the largest separation the variance of the index allows '
                          f'({s["separation_compatible"]:.3f} = {s["separation_compatible_sd"]:.1f} noise SD) and {s["power"]:.3f} at the TI and TD medians '
                          f'({s["separation"]:.3f} = {s["separation_sd"]:.1f} noise SD); {cliff}; {N_SIM} simulations; per animal: power at the two '
                          'separations, each with the n, noise SD, medians and mixing weight of that animal; frac_sessions = sessions with dip p < 0.05', **base))
    implied = float(np.sqrt(s['weight_upper'] * (1 - s['weight_upper']) * s['separation'] ** 2 + s['noise_sd'] ** 2))
    rows.append(_row('E1.power', False, tag, 'snCCGP', 'power of the dip test against two latent groups at the TI and TD medians (the prompt\'s alternative)',
                     n=s['n'], mean_a=s['power'], mean_b=POWER_OK, effect=s['power'] - POWER_OK,
                     note=f'false-positive rate at zero separation {s["false_positive_rate"]:.3f}; 80% power from a separation of {s["separation_power80"]:.3f}; '
                          f'this alternative implies a total SD of {implied:.3f} against the observed {s["total_sd"]:.3f}; upper bound (groups without spread)', **base))
    rows.append(_row('E1.power_compatible', False, tag, 'snCCGP', 'power of the dip test against two latent groups at the largest separation the variance allows',
                     n=s['n'], mean_a=s['power_compatible'], mean_b=POWER_OK, effect=s['power_compatible'] - POWER_OK,
                     note=f'separation {s["separation_compatible"]:.3f} = sqrt((total SD^2 - noise SD^2) / (w (1 - w))), w = {s["weight_upper"]:.3f}; '
                          f'{cliff}; upper bound (groups without spread: with any spread inside the groups they sit closer than this limit)', **base))
    rows.append(_row('E1.gmm1d', False, tag, 'snCCGP', '1-D Gaussian mixture on snCCGP: BIC-selected k (1..4)', n=s['n'], mean_a=s['k_bic_1d'], mean_b=1,
                     effect=s['dbic_1_minus_2'],
                     note=f'effect = BIC(k=1) - BIC(k=2); positive favours two components; BIC(1) - BIC(selected k) = {g1.bic[g1.k == 1].iloc[0] - g1.bic.min():.1f} '
                          f'in total; the density of the selected mixture has {peaks} peak{"s" if peaks != 1 else ""}: components that overlap fit the shape of one '
                          f'hump (skewness of the index {skew(N.snCCGP):+.2f}, excess kurtosis {kurtosis(N.snCCGP):+.2f}), they are not separate groups', **base))
    tail = lambda a, b: float((N.cls_dec[N.cls == a] == b).mean())
    lop = np.minimum(N.d1.abs(), N.d2.abs()) / np.maximum(N.d1.abs(), N.d2.abs())
    opp = ((N.cls == 'TI') & (N.cls_dec == 'TD')) | ((N.cls == 'TD') & (N.cls_dec == 'TI'))
    rows.append(_row('E1.tails', False, tag, 'snCCGP', 'label-half TI (mean_a) and TD (mean_b) neurons that are in the same tail on the decode half (fraction)',
                     n=int(N.cls.isin(['TI', 'TD']).sum()), mean_a=tail('TI', 'TI'), mean_b=tail('TD', 'TD'), effect=float(opp.sum() / N.cls.isin(['TI', 'TD']).sum()),
                     note=f'effect = fraction of the tail neurons that are in the OPPOSITE tail on the decode half ({int(opp.sum())} neurons: TI -> TD {tail("TI", "TD"):.3f}, '
                          f'TD -> TI {tail("TD", "TI"):.3f}); chance for a tail is 0.25; in the opposite-tail neurons the weaker task has a median of '
                          f'{np.nanmedian(lop[opp]):.2f} of the tuning (label-half |d\'|) of the stronger task ({np.nanmedian(lop):.2f} in all neurons): a neuron tuned in one '
                          'task only gets an index far from 0.5 whose side is set by noise in the other task', **base))
    rows.append(_row('E1.reliability', False, tag, 'snCCGP', 'split-half reliability: r(label-half, decode-half snCCGP)', n=s['n'], mean_a=s['r_split'],
                     mean_b=s['noise_sd'], note=f'mean_b = measurement-noise SD; total SD {s["total_sd"]:.3f}; companion = r inside each session',
                     **{**_companion(Ss.r_split, Ss.animal), 'per_animal': _animals(A, lambda r: f'{r.id}: r={r.r_split:.3f} (n={r.n})')}, **base))
    # T2
    E = R['epairs']
    name = {**SET_NAME, 'control': 'pre-cue control' if tag == 'mouse' else 'pre-target control'}
    for r in E[E.scope == 'species'].itertuples():
        main = r.feature_set in ('primary', 'control')
        tid = {'k3': 'P2', 'copula': 'P2.calibrated'}.get(r.variant) if r.feature_set == 'primary' else None
        An = E[(E.scope == 'animal') & (E.feature_set == r.feature_set) & (E.variant == r.variant)]
        comp = dict(per_animal=_animals(An, lambda a: f'{a.id}: {a.effect:+.2f} deg, p={a.p_cal:.3f} (n={a.n})'))
        note = f'data median at percentile {r.pctile:.1f} of {r.n_null} null medians; effect = {100 * r.effect / r.angle_null:+.1f}% of the null median; ' \
               'angles in deg; negative effect = closer than the null'
        if np.isfinite(r.calib_effect):
            note += f'; a population without structure (one Gaussian with the mean and covariance of the data) gives {r.calib_effect:+.2f} deg ' \
                    f'(SD {r.calib_sd:.2f}) under this null and falls below it in {100 * r.calib_below:.0f}% of {N_CAL} populations'
        if main and r.variant == 'k3':
            note += '; session-level companion: see the calibrated null (against this null an unstructured session is below 0 as well)'
        if main and r.variant in ('copula', 'rl'):
            comp = {**_companion(S[f'ep_{r.feature_set}_effect_{r.variant}'], S.animal, sign=-1), **comp}
            note += '; companion = the same test inside every session, against the null fitted to that session; frac_sessions = sessions with data below it'
        if r.variant == 'copula' and np.isfinite(r.same_share):
            note += f'; {100 * r.same_share:.1f}% of the 3 nearest neighbours are from the same session (chance {100 * r.same_chance:.1f}%)'
        rows.append(_row(tid or f'E2.{r.feature_set}.{r.variant}', tid is not None, tag, r.feature_set,
                         f'ePAIRS, {name[r.feature_set]}: median angle to the {r.k} nearest neighbours among {AMONG[r.neighbours]}, data vs {NULL_NAME[r.null]} ({r.space})',
                         n=r.n, mean_a=r.angle_data, mean_b=r.angle_null, effect=r.effect, p=r.p_cal,
                         p_kind='percentile of the data median among the null medians, two-sided', p_ranksum=r.p_ranksum, null_lo=r.null_lo, null_hi=r.null_hi,
                         calib_effect=r.calib_effect, note=note, **comp, **base))
    # T3 / T4
    B, C = R['bic'], R['cluster_summary']
    for reg in REGS:
        b = B[(B.reg == reg) & (B.feature_set == 'primary')].set_index('k'); k = R['chosen'][reg]; main = reg == REG_MAIN
        c0 = C[(C.reg == reg) & (C['shuffle'] == 'across neurons')]
        where = '' if not len(c0) else f'; cluster id vs session: {100 * c0.mi_fraction_session.iloc[0]:.1f}% of the session entropy (p = {c0.p_mi_session.iloc[0]:.4f})' \
            + ('' if np.isnan(c0.mi_fraction_animal.iloc[0]) else f', vs animal: {100 * c0.mi_fraction_animal.iloc[0]:.1f}% (p = {c0.p_mi_animal.iloc[0]:.4f})')
        pa = pd.DataFrame([p for p in R['per_animal_clusters'] if p['test_id'] == 'P3a' and f'{reg:g};' in p['note']])
        rows.append(_row('P3a' if main else 'E3.bic.reg1e-3', main, tag, 'primary', f'mixture model: BIC-selected number of clusters (reg_covar {reg:g}, k = 1..{max(K_RANGE)})',
                         n=int(b.n.iloc[0]), mean_a=k, mean_b=1, effect=float(b.bic[1] - b.bic[k]) / float(b.n.iloc[0]),
                         per_animal=_animals(pa, lambda a: f'{a.animal}: k={a.stat} (n={a.n})') if len(pa) else '',
                         note=f'effect = (BIC(1) - BIC(k)) per neuron; cross-validated log-likelihood is highest at k = {R["cv_k"][reg]}; BIC within '
                              f'{BIC_FLAT} per neuron of its minimum for k = {_flat(b)}'
                              + ('; the selected k is the largest k tried: BIC is still falling there, so the sweep finds no preferred number of clusters'
                                 if k == max(b.index) else '') + where, **base))
        if reg in R['chosen14']:
            b14 = B[(B.reg == reg) & (B.feature_set == 'primary14')].set_index('k'); k14 = R['chosen14'][reg]
            rows.append(_row(f'E3.bic.primary14.reg{reg:g}', False, tag, 'primary14', f'mixture model on 14 features (without early target motion): BIC-selected '
                             f'number of clusters (reg_covar {reg:g})', n=int(b14.n.iloc[0]), mean_a=k14, mean_b=k,
                             effect=float(b14.bic[1] - b14.bic[k14]) / float(b14.n.iloc[0]), note='mean_b = k selected on the 16 features; effect = (BIC(1) - BIC(k)) per neuron', **base))
        for kind in ('across neurons', 'within session'):
            c = C[(C.reg == reg) & (C['shuffle'] == kind)]
            tid = 'P3b' if (main and kind == 'across neurons') else f'E4.mi.reg{reg:g}.{kind.replace(" ", "_")}'
            if not len(c):
                if kind == 'across neurons':
                    rows.append(_row(tid, tid == 'P3b', tag, 'primary', f'cluster id vs snCCGP quartile: mutual information vs shuffle (reg_covar {reg:g})',
                                     n=int(b.n.iloc[0]), note='not applicable: BIC selects one component', **base))
                continue
            c = c.iloc[0]
            comp = {}
            if kind == 'across neurons':
                ms = R['mi_sessions'][reg]
                comp = _companion(ms.mi_excess, ms.animal) if len(ms) else {}
                pa = pd.DataFrame([p for p in R['per_animal_clusters'] if p['test_id'] == 'P3b' and f'{reg:g};' in p['note']])
                comp['per_animal'] = _animals(pa, lambda a: f'{a.animal}: {a.effect:+.3f} bits, p={a.p:.4f} (n={a.n})') if len(pa) else ''
            rows.append(_row(tid, tid == 'P3b', tag, 'primary', f'cluster id vs snCCGP quartile: mutual information vs index shuffled {kind} (reg_covar {reg:g})',
                             n=int(c.n), mean_a=c.mi, mean_b=c.mi_null, effect=c.mi_excess, p=c.p_mi, p_kind=f'{N_PERM} permutations, one-sided', null_hi=c.mi_null_p95,
                             note=f'bits; {100 * c.mi_fraction:.1f}% of the quartile entropy, {100 * c.mi_fraction_ceiling:.0f}% of what exact latent quartile groups '
                                  f'would give at split-half r = {c.r_split:.2f} ({c.mi_ceiling:.3f} bits); within-cluster SD / total SD of snCCGP = {c.sd_ratio:.3f} '
                                  f'(shuffle {c.sd_ratio_null:.3f}); clusters hold {100 * c.share_reliable:.0f}% of the reliable index variance (SD ratio on that scale '
                                  f'{c.sd_ratio_reliable:.3f}); {int(c.k)} clusters; mean profile correlation within / across clusters {c.corr_within:.2f} / {c.corr_across:.2f}',
                             **comp, **base))
        T = R['clusters']
        T = T[T.reg == reg] if len(T) else T
        for tail in ('TI', 'TD'):
            if len(T):
                j = T[f'frac_{tail}'].idxmax()
                rows.append(_row(f'E4.enrich.reg{reg:g}.{tail}', False, tag, 'primary', f'largest {tail} fraction in a cluster (reg_covar {reg:g})', n=int(T.n[j]),
                                 mean_a=T[f'frac_{tail}'][j], mean_b=T[f'frac_{tail}'][j] / T[f'enrich_{tail}'][j], effect=T[f'enrich_{tail}'][j], p=T[f'p_{tail}'][j],
                                 p_kind=f'{N_PERM} permutations, two-sided', null_lo=T[f'enrich_{tail}_lo'][j], null_hi=T[f'enrich_{tail}_hi'][j],
                                 note=f'cluster {int(T.cluster[j])}; effect = fraction / chance fraction; smallest fraction {T[f"frac_{tail}"].min():.3f}; '
                                      f'{int((T[f"p_{tail}"] < .05).sum())} of {len(T)} clusters differ from chance', **base))
    return rows + stability_rows(R, base)


def _power_below(R):
    """(separation, power) of the last point of the power curve below the largest separation the variance allows."""
    c = R['power_curve']; c = c[c.separation < R['index_summary']['separation_compatible']]
    return (float(c.separation.iloc[-1]), float(c.power.iloc[-1])) if len(c) else (np.nan, np.nan)


def _peaks_selected(R):
    """Number of peaks of the density of the BIC-selected 1-D mixture on the index."""
    g = R['gmm1d']
    return mixture_peaks(g.loc[g.bic.idxmin()])


def _flat(b):
    """'a..b': the numbers of clusters whose BIC is within BIC_FLAT per neuron of the minimum (b: sweep indexed by k)."""
    ks = b.index[(b.bic - b.bic.min()) / b.n <= BIC_FLAT]
    return f'{int(ks.min())}..{int(ks.max())}' if ks.min() != ks.max() else f'{int(ks.min())} only'


def _refits(R):
    """Refits of the mixture at the selected k (rows of the stability table), or None when there are none."""
    St = R.get('stability')
    f = St[St.kind == 'refit'] if St is not None and len(St) else None
    return f if f is not None and len(f) else None


def stability_rows(R, base):
    """Exploratory rows of tests.csv from stability(): the refits at the selected k and the k beyond the range."""
    St = R.get('stability')
    if St is None or not len(St):
        return []
    tag, k, C, rows = R['tag'], R['chosen'][REG_MAIN], R['cluster_summary'], []
    c = C[(C.reg == REG_MAIN) & (C['shuffle'] == 'across neurons')] if 'sd_ratio_reliable' in C else C.iloc[:0]
    f = _refits(R)
    if f is not None and len(c):
        v, run = f.sd_ratio_reliable, float(c.sd_ratio_reliable.iloc[0])
        rows.append(_row('E4.refit', False, tag, 'primary', f'within-cluster SD / total SD of the reliable index variance when the mixture at the selected k = {k} is '
                         f'refitted from other starting points ({len(f)} refits, each the best of {int(f.n_init.iloc[0])} starts)', n=int(f.n.iloc[0]), mean_a=float(v.mean()),
                         mean_b=run, effect=float(v.mean()) - run, null_lo=float(v.min()), null_hi=float(v.max()),
                         note=f'mean_a = mean over the refits, mean_b = the fit of the run, null_lo / null_hi = smallest / largest refit (SD across refits '
                              f'{v.std(ddof=1):.4f}); {int((v >= SD_ACROSS).sum())} of {len(f)} refits at or above {SD_ACROSS}, the value from which the clusters are read '
                              f'as cutting across the index; clusters hold {100 * f.share_reliable.min():.0f}..{100 * f.share_reliable.max():.0f}% of the reliable index '
                              f'variance (mean {100 * f.share_reliable.mean():.0f}%); agreement of a refit with the clusters of the run (adjusted Rand index, 1 = the same '
                              f'partition, 0 = chance): mean {f.ari_run.mean():.2f}, range {f.ari_run.min():.2f}..{f.ari_run.max():.2f}', **base))
    b = St[St.kind == 'beyond'].set_index('k')
    if len(b):
        B = R['bic']; s = B[(B.reg == REG_MAIN) & (B.feature_set == 'primary')].set_index('k').bic
        both = pd.concat([s, b.bic]); kmin, n = int(both.idxmin()), int(b.n.iloc[0])
        rows.append(_row('E3.bic.beyond', False, tag, 'primary', f'mixture model beyond the pre-specified range (k = {", ".join(str(i) for i in b.index)}; reg_covar '
                         f'{REG_MAIN:g}): k with the lowest BIC over k = 1..{int(both.index.max())}', n=n, mean_a=kmin, mean_b=k, effect=float(s[k] - both[kmin]) / n,
                         note='mean_b = k selected in the pre-specified range; effect = (BIC(that k) - lowest BIC) per neuron; BIC - BIC(selected k) per neuron: '
                              + ', '.join(f'k = {i}: {(v - s[k]) / n:+.3f}' for i, v in b.bic.items()) + '; share of the reliable index variance between clusters: '
                              + ', '.join(f'k = {i}: {100 * v:.0f}%' for i, v in b.share_reliable.items()), **base))
    return rows


def per_animal_rows(R):
    tag, I, E = R['tag'], R['index'], R['epairs']
    rows = [dict(test_id='P1', species=tag, animal=r.id, feature_set='snCCGP', n=r.n, stat=r.dip, reference=np.nan, effect=np.nan, p=r.p_dip,
                 note=f'dip test; power {r.power_compatible:.3f} at the largest separation the variance allows ({r.separation_compatible:.3f}) and {r.power:.3f} at '
                      f'the TI - TD medians ({r.separation:.3f}), with the noise SD ({r.noise_sd:.3f}), medians and mixing weight ({r.weight_upper:.2f}) of this '
                      f'animal; split-half r {r.r_split:.3f}') for r in I[I.scope == 'animal'].itertuples()]
    tid = lambda r: {'k3': 'P2', 'copula': 'P2.calibrated'}.get(r.variant, '') if r.feature_set == 'primary' else ''
    rows += [dict(test_id=tid(r) or f'E2.{r.feature_set}.{r.variant}', species=tag, animal=r.id, feature_set=r.feature_set, n=r.n, stat=r.angle_data,
                  reference=r.angle_null, effect=r.effect, p=r.p_cal,
                  note=f'ePAIRS k = 3, {NULL_NAME[r.null]}, neighbours among {AMONG[r.neighbours]}, {r.space}; percentile {r.pctile:.1f}'
                       + (' (descriptive: an unstructured population falls below this null)' if r.variant == 'k3' else ''))
             for r in E[E.scope == 'animal'].itertuples()]
    return rows + R['per_animal_clusters']


# ═══ verdicts ════════════════════════════════════════════════════════════════════════════════════════════════════════
PREDICTION = {'P1': 'snCCGP is unimodal: the dip test does not reject (p >= 0.05) although it has power >= 0.8 against two latent groups',
              'P2': 'the population is organised beyond a matched unimodal population: nearest-neighbour angles of the primary response vectors are smaller '
                    'than the null (ePAIRS; non-uniformity, not discreteness), and the pre-cue / pre-target control shows no choice structure',
              'P3': 'no discrete groups along the index: BIC selects k = 1, or the clusters cut across snCCGP'}
RULE = {'P1': 'against: dip p < 0.05. supports: p >= 0.05 and power >= 0.8 against two groups at the largest separation that the variance of the index allows. '
              'not testable otherwise (the continuum reading then rests on the BIC and cluster-index results)',
        'P2': 'against: primary vectors not below the calibrated (copula) null. supports: below it; and not a pooling effect, i.e. also below it with neighbours '
              'from other sessions or inside sessions (session effect < 0, Wilcoxon p < 0.05, each session against its own null); and the right - left contrasts '
              'of the control are below it in neither of those two tests. partly: otherwise',
        'P3': f'supports: BIC k = 1, or mutual information at shuffle level, or within-cluster SD of the reliable index variance >= {SD_ACROSS} of its total. '
              f'against: <= {SD_ALIGNED}. partly: in between'}
RULE_V1 = {'P1': 'as RULE, with the power at the TI and TD medians (the prompt\'s alternative)',
           'P2': 'Gaussian null of the source only. against: primary vectors not below it. supports: below it and the control is not. partly: both below it',
           'P3': 'as RULE, with the raw within-cluster SD / total SD (not corrected for the reliability of the index)'}


def _verdict_species(R):
    """Verdict of each primary test for one species -> {test: (verdict, verdict by the v1 rule, observed)} and the pattern."""
    s, E, C, S = R['index_summary'], R['epairs'], R['cluster_summary'], R['S']
    out = {}
    p1 = lambda power: 'against' if s['p_dip'] < .05 else ('supports' if power >= POWER_OK else 'not testable')
    below, peaks = _power_below(R), _peaks_selected(R)
    out['P1'] = (p1(s['power_compatible']), p1(s['power']),
                 f'dip p = {s["p_dip"]:.3f} with power {s["power_compatible"]:.2f} at the largest separation the variance allows ({s["separation_compatible"]:.3f}, '
                 f'n = {s["n"]}); power {below[1]:.2f} at a separation of {below[0]:.3f}, the last point of the power curve below that limit; power {s["power"]:.2f} '
                 f'at the TI - TD medians ({s["separation"]:.3f}); 1-D mixture BIC selects k = {s["k_bic_1d"]}, a density with {peaks} peak{"s" if peaks != 1 else ""}')

    e = E[(E.scope == 'species') & (E.feature_set == 'primary')].set_index('variant')
    e0 = E[(E.scope == 'species') & (E.feature_set == 'control')].set_index('variant')
    below = lambda D, v: bool(D.effect[v] < 0 and D.p_cal[v] < .05) if v in D.index else None
    num = lambda D, v: f'{D.effect[v]:+.1f} deg ({_pf(D.p_cal[v], 2 / (1 + D.n_null[v]))})' if v in D.index else 'not defined (one session)'

    def inside(fs, v):
        """The test inside every session, each against its own calibrated null: (below 0 across sessions, text, sessions)."""
        r = ST.summarize(S[f'ep_{fs}_effect_{v}'], S.animal, mu=0.0)
        return bool(r['effect'] < 0 and r['p'] < .05), f'{r["effect"]:+.1f} deg inside sessions (n = {r["n"]}, Wilcoxon {_pf(r["p"])})', r['n']
    g, g0 = below(e, 'k3'), below(e0, 'k3')
    org, far, (ins, ins_txt, n_ins) = below(e, 'copula'), below(e, 'copula_other'), inside('primary', 'copula')
    ch_far, (ch_ins, ch_txt, _) = below(e0, 'rl_other'), inside('control', 'rl')
    robust, choice = bool(far or ins), bool(ch_far or ch_ins)
    v = 'against' if not org else ('supports' if robust and not choice else 'partly')
    v1 = 'against' if not g else ('partly' if g0 else 'supports')
    out['P2'] = (v, v1, f'primary vs calibrated null: {num(e, "copula")}, with neighbours from other sessions {num(e, "copula_other")}, {ins_txt}; '
                        f'vs Gaussian null of the source {num(e, "k3")}, where a population without structure gives {e.calib_effect["k3"]:+.1f} deg; control, right - left '
                        f'contrasts: with neighbours from other sessions {num(e0, "rl_other")}, {ch_txt}; control vs Gaussian null {num(e0, "k3")}')
    org_txt = 'not organised beyond a unimodal population with the same marginals and covariance (calibrated null)'
    if org:
        alone = ', but not among neurons of different sessions' + (', and not established inside sessions' if n_ins >= 5 else
                                                                 f' (the test inside sessions needs 5 sessions, {n_ins} here)') \
            + ': the pooled departure cannot be told apart from what simultaneously recorded neurons share'
        org_txt = 'organised beyond the calibrated null (ePAIRS: closer neighbours; non-uniform is not the same as discrete)' \
            + (', also among neurons of different sessions' if far else (', inside sessions but not among neurons of different sessions' if ins else alone)) \
            + ('; the right - left contrasts of the control depart from the null as well, so the departure is not specific to task-related activity' if choice else '')
    if g and not org:
        org_txt += f'; the departure from the Gaussian null of the source ({e.effect["k3"]:+.1f} deg) is what a population without structure gives ' \
                   f'({e.calib_effect["k3"]:+.1f} deg)'

    k = R['chosen'][REG_MAIN]
    c = C[(C.reg == REG_MAIN) & (C['shuffle'] == 'across neurons')]
    if k == 1 or not len(c):
        out['P3'] = ('supports', 'supports', f'BIC selects k = 1 at reg_covar {REG_MAIN:g} (k = {R["chosen"][REGS[1]]} at {REGS[1]:g}): no cluster structure')
        pattern_c = 'BIC selects a single component (no clusters)'
    else:
        c = c.iloc[0]
        p3 = lambda ratio: 'supports' if (c.p_mi >= .05 or ratio >= SD_ACROSS) else ('against' if ratio <= SD_ALIGNED else 'partly')
        v = p3(c.sd_ratio_reliable)
        edge = ' (the largest k tried: BIC is still falling there and the sweep finds no preferred number of clusters)' if k == max(K_RANGE) else ''
        f = _refits(R)
        refit = '' if f is None else f'; refitted from other starting points this ratio is {f.sd_ratio_reliable.min():.3f}..{f.sd_ratio_reliable.max():.3f} (mean ' \
                                     f'{f.sd_ratio_reliable.mean():.3f}; {int((f.sd_ratio_reliable >= SD_ACROSS).sum())} of {len(f)} refits at or above {SD_ACROSS})'
        out['P3'] = (v, p3(c.sd_ratio), f'BIC selects k = {k}{edge}, within-cluster SD / total SD of the reliable variance of snCCGP {c.sd_ratio_reliable:.3f} '
                                        f'({c.sd_ratio:.3f} raw, split-half r = {c.r_split:.2f}, clusters hold {100 * c.share_reliable:.0f}% of the reliable variance)'
                                        f'{refit}; MI = {c.mi:.3f} bits (shuffle {c.mi_null:.3f}, p = {c.p_mi:.4f}, {100 * c.mi_fraction_ceiling:.0f}% of exact latent '
                                        f'quartile groups); cluster id vs session: {100 * c.mi_fraction_session:.1f}% of the session entropy')
        weak = f' (association above shuffle: {100 * c.share_reliable:.0f}% of the reliable index variance)' if c.p_mi < .05 else ''
        pattern_c = {'supports': 'the clusters cut across the index' + weak, 'against': 'the clusters line up with TI / TD, which bears on the continuum wording',
                     'partly': 'the clusters are partly aligned with the index' + weak}[v]
    out['pattern'] = f'{org_txt}; {pattern_c}; ' + \
        ('snCCGP is multimodal by the dip test' if s['p_dip'] < .05 else
         ('snCCGP is unimodal with adequate dip-test power' if s['power_compatible'] >= POWER_OK else
          'the dip test has too little power against two groups that fit the observed variance: the continuum reading rests on the BIC and cluster-index results'))
    return out


def verdict_rows(RR):
    V = {tag: _verdict_species(R) for tag, R in RR.items() if R is not None}
    rows = []
    for pid in ('P1', 'P2', 'P3'):
        vs = {tag: V[tag][pid] for tag in V}

        def overall(j):
            vals = [v[j] for v in vs.values() if v[j] != 'not testable']
            return 'not testable' if not vals else (vals[0] if len(set(vals)) == 1 else 'partly')
        get = lambda tag, j: vs[tag][j] if tag in vs else 'not run'
        rows.append(dict(id=pid, prediction=PREDICTION[pid], observed_mouse=get('mouse', 2), observed_fef=get('fef', 2), verdict_mouse=get('mouse', 0),
                         verdict_fef=get('fef', 0), verdict=overall(0), deciding_number='; '.join(f'{P.SPECIES_LABEL[t]}: {v[2].split(";")[0]}' for t, v in vs.items()),
                         verdict_v1_mouse=get('mouse', 1), verdict_v1_fef=get('fef', 1), verdict_v1=overall(1), rule=RULE[pid], rule_v1=RULE_V1[pid]))
    return rows, {tag: V[tag]['pattern'] for tag in V}


def write_tables(RR):
    """Everything the notebook and the figures read, from the pooled results {species: R}. Returns (tests, verdicts)."""
    RR = {t: R for t, R in RR.items() if R is not None}
    cat = lambda key: pd.concat([R[key] for R in RR.values()], ignore_index=True) if RR else pd.DataFrame()
    for key in ('index', 'power_curve', 'epairs', 'bic', 'clusters', 'cluster_summary'):
        cat(key).to_csv(P.results('am1', f'{key}.csv'), index=False)
    g1 = cat('gmm1d')
    if len(g1):
        g1['peaks'] = [mixture_peaks(r) for _, r in g1.iterrows()]              # peaks of the fitted density (components are not peaks)
    g1.to_csv(P.results('am1', 'gmm1d.csv'), index=False)
    st = [R['stability'] for R in RR.values() if R.get('stability') is not None]
    (pd.concat(st, ignore_index=True) if st else pd.DataFrame()).to_csv(P.results('am1', 'cluster_stability.csv'), index=False)
    cat('S').to_csv(P.results('am1', 'sessions.csv'), index=False)
    pd.DataFrame([r for R in RR.values() for r in R['skipped']], columns=['species', 'sid', 'animal', 'feature_set', 'level', 'n_neurons', 'reason']).to_csv(
        P.results('am1', 'skipped.csv'), index=False)
    pd.DataFrame([r for R in RR.values() for r in per_animal_rows(R)]).to_csv(P.results('am1', 'per_animal.csv'), index=False)
    for tag, R in RR.items():
        R['N'].to_csv(P.results('am1', f'neurons_{tag}.csv'), index=False)
        np.savez_compressed(P.results('am1', f'display_{tag}.npz'), **R['display'])
        flat = {'bins': ANGLE_BINS}
        for fs, d in R['epairs_dist'].items():
            for v, a in d.items():
                flat.update({f'{fs}__{v}__data': a['data'], f'{fs}__{v}__null_medians': a['null_medians'], f'{fs}__{v}__null_hist': a['null_hist']})
        np.savez_compressed(P.results('am1', f'epairs_dist_{tag}.npz'), **flat)
        np.savez_compressed(P.results('am1', f'mi_null_{tag}.npz'), **{f'reg{reg:g}': v for reg, v in R['mi_null'].items()})
    tests = pd.DataFrame([r for R in RR.values() for r in tests_rows(R)])
    vrows, pattern = verdict_rows(RR)
    verdicts = pd.DataFrame(vrows)
    tests.to_csv(P.results('am1', 'tests.csv'), index=False); verdicts.to_csv(P.results('am1', 'verdicts.csv'), index=False)
    pursuit = lambda S: {a: {k: [float(d[k].min()), float(d[k].median()), float(d[k].max())] for k in ('pur_latency_ms', 'pur_overlap_ms', 'pur_pre_before_motion_ms')}
                         for a, d in S.groupby('animal')}
    summ = {tag: dict(index=dict(R['index_summary'], peaks_bic_1d=_peaks_selected(R)), n_neurons=int(len(R['N'])), n_sessions=int(R['N'].sid.nunique()), n_animals=int(R['N'].animal.nunique()),
                      n_in={fs: int(R['N'][f'in_{fs}'].sum()) for fs in SETS[tag]}, bic_k={f'{reg:g}': k for reg, k in R['chosen'].items()},
                      bic_k_14_features={f'{reg:g}': k for reg, k in R['chosen14'].items()}, cv_k={f'{reg:g}': k for reg, k in R['cv_k'].items()},
                      display_reg=R['display_reg'], n_init=list(R['n_init']), pattern=pattern[tag], seconds=R['seconds'], n_jobs=R['n_jobs'],
                      pursuit_epochs_min_median_max=pursuit(R['S']) if tag == 'fef' else {}) for tag, R in RR.items()}
    with open(P.results('am1', 'summary.json'), 'w') as fh:
        json.dump(summ, fh, indent=1)
    return tests, verdicts
