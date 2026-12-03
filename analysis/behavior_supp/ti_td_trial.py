"""
Trial-level link between TI / TD choice-neuron readouts and behaviour (scratch; notebook
analysis/notebooks/scratch_TI_TD_trial_behaviour.ipynb). ALL FIGURE CODE LIVES IN THE NOTEBOOK.

Per session, five size-matched neuron sets from the session's choice (mouse) / direction (FEF) group:
  TI, TD        drawn from the TI / TD class
  random        drawn from the whole group
  matchTI/TD    tuning-matched random: for every drawn class neuron, the nearest unused group neuron outside
                the class on tuning strength (mean over the two tasks of |choice d'|)
n = min(n_TI, n_TD) neurons per set (at least MIN_N).

Two ways to label the neurons (`mode`):
  'crossfit' (PRIMARY, as Fig. 4)  the paper's 10 interleaved trial splits x both directions: TI / TD labels and
                tuning strength from the label half (analysis/ti_td_profile labels, ~/scratch/reuse_separation/labels),
                readout trained and tested on the other half only. N_DRAWS_CF draws per split x direction.
  'crossfit_correct' (mouse)  as 'crossfit', but snCCGP (and tuning strength) recomputed on the CORRECT trials of the
                label half only (pooled top / bottom quartile cuts per split x half, as the paper). On correct trials
                choice = cue, so these labels cannot know which neurons follow the choice on errors: an error-trial
                difference between TI and TD under these labels is not built in by how snCCGP is defined.
  'all'         the all-trial labels of analysis/ti_td_profile/results/item1_neurons_*.csv, readout on all trials.
                CAUTION: snCCGP decodes CHOICE on all trials, errors included, so these labels have already seen
                every error trial; error-trial metrics are inflated for TI by selection. Kept as a comparison only.

Readout (per draw, per task / context separately): the paper's coding-direction rule (z-score on training
trials, w = mean(right) - mean(left), threshold at the midpoint), 5-fold cross-validated. Mouse: trained on
CORRECT trials only (where choice = cue); each error trial gets the mean output of the five fold models, so it
never enters training. FEF: all trials are correct. The output is put in SD units (pooled within-class SD of the
training projections) and signed toward the side the animal actually chose:

    s > 0   the readout points to the chosen side (bigger = more confident)
    s < 0   the readout points to the other side

Neural data: the paper's decode-window matrices (mouse fig3f window = most of the trial, cue and turn included;
FEF -50..+50 ms around movement onset) from the local session store ~/scratch/reuse_separation/sessions (no
network drive needed). Behaviour: the per-trial caches of analysis/behavior_supp (extract_mouse.py / extract_monkey.py).

Readout window (`window`, mouse only). Labels, tuning strength and neuron draws always come from the fig3f window
(the paper's index); only the matrix the readout is trained and tested on changes:
  'fig3f'  the decode window above (trial frames 0-60 + the 2 s before the turn + the first second of the ITI).
  'stim'   trial frames 15-60 (1-4 s after trial start, trial-start-locked; the snCCGP 'stim' window). Ends before the
           turn on most trials, but fast mice reach the end of the stem inside it.
  'stem'   the 'stim' frames on which the mouse is still in the first part of the stem (maze position < STEM_Y, the
           stem ends at ~510); trials with no such frame are left out. Ends well before the turn on every trial.
  'late'   every frame up to ITI start (trial frames 15-60 and the 3 s before ITI start) on which the mouse is in the
           late stem, STEM_Y <= maze position < LATE_Y. The turn (sideways movement in x) starts at ~500, so this is
           the last stretch before the turn.
  'turn'   the turn itself (comparison, NOT pre-turn): frames of the 3 s before ITI start on which maze position
           >= LATE_Y, i.e. from the end of the stem into the arm, up to ITI start.
  'pre'    trial start -> stimulus onset (Xpre of the session store, raw dF/F; before the cue).
'stim', 'stem', 'late' and 'turn' use the decode window's normalisation (previous trial's last second subtracted, x100, Gaussian
sigma 0.8 frames), rebuilt from neural_activity_windows_dff.npz on the network drive once (build_mouse_windows) and
checked against the stored fig3f matrix. Each window also gets the mouse's lateral ball velocity over the same frames,
so error trials can be split by whether the mouse was already running toward the arm it chose (mouse_metrics).
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
import metrics as M                                                    # noqa: E402

STORE = os.path.expanduser('~/scratch/reuse_separation/sessions')
HALF_LABELS = os.path.expanduser('~/scratch/reuse_separation/labels/{}_interleaved_s{}.parquet')
CACHE = os.path.join(HERE, 'cache', 'ti_td_trial')
LABELS = os.path.join(ROOT, 'analysis', 'ti_td_profile', 'results', 'item1_neurons_{}.csv')
FEF_EPOCHS = '/Volumes/Akhil Data/Akhil/FEF_Data/model_results_v2/epochs'

SETS = ('TI', 'matchTI', 'random', 'matchTD', 'TD')
TASK_NAME = {'mouse': {1: 'Visual', 2: 'Audio'}, 'fef': {1: 'Saccade', 2: 'Pursuit'}}
MIN_N = 5                 # neurons per set
N_DRAWS = 20              # 'all' mode
SPLIT_SEEDS = range(10)   # the paper's interleaved splits
N_DRAWS_CF = 5            # 'crossfit' mode: per split x direction -> 100 readouts per set
N_FOLDS = 5
SEED = 20261015
COMMIT_Y = (250, 500)     # maze positions for lateral commitment strength (late stem)
MIN_CELL = 8              # trials per cell for a within-cell rank correlation
MIN_ERR = 5               # error trials per context (per readout) for the error-trial metrics
WINDOWS = ('fig3f', 'stim', 'stem', 'late', 'turn', 'pre')
STEM_Y = 300              # 'stem' window: maze positions below this (stem ends at ~510)
LATE_Y = 480              # 'late' window: STEM_Y <= maze position < LATE_Y (the turn starts at ~500)
MOUSE_DATA = '/Volumes/Akhil Data/Akhil/ProcessedData'
LAT = 3                   # kinematic channel: lateral ball velocity (x_velocity)


# ============================================================== data
def sessions(tag):
    T = pd.read_csv(LABELS.format(tag), usecols=['sid'])
    return list(dict.fromkeys(T.sid))


def build_mouse_windows(sid, overwrite=False):
    """'stim' / 'stem' / 'late' / 'turn' readout matrices (all candidate neurons, store row order) and the lateral ball velocity over the
    same frames, cached as cache/ti_td_trial/windows/mouse/<sid>.npz. Reads the network drive once per session."""
    from scipy.ndimage import gaussian_filter1d
    f = os.path.join(CACHE, 'windows', 'mouse', f'{sid}.npz')
    if os.path.exists(f) and not overwrite:
        return f
    z = np.load(os.path.join(STORE, 'mouse', f'{sid}.npz'), allow_pickle=False)
    rows, cand = z['trial_row'], z['cand']
    mouse, date = sid.split('_', 1)
    w = np.load(os.path.join(MOUSE_DATA, mouse, date, 'neural_activity_windows_dff.npz'))
    dff = np.concatenate([w[k][:, :, cand] for k in ('baseline', 'stimulus', 'choice', 'iti')], 1).astype(np.float32)
    # DataLoader.normalize_activity_previous_trial, as the decode window (gate0_epoch_cache.pkl)
    na = np.empty_like(dff)
    na[0] = (dff[0] - dff[0, :15].mean(0)) * 100
    na[1:] = (dff[1:] - dff[:-1, -15:].mean(1)[:, None]) * 100
    del dff
    na = gaussian_filter1d(na, sigma=.8, axis=1)[rows]
    fig3f = np.concatenate([na[:, 0:60], na[:, 75:120]], 1).mean(1)
    check = float(np.abs(fig3f - z['X']).max() / np.abs(z['X']).max())
    assert check < 1e-4, f'{sid}: rebuilt fig3f differs from the store (relative max {check:.2g})'
    kz = np.load(os.path.join(M.CACHE, 'mouse', sid, 'movement_windows.npz'))
    kin = np.concatenate([kz[k] for k in ('baseline', 'stimulus', 'choice', 'iti')], 2)[rows]       # (trials, 5, 179)
    ypos, lat = kin[:, 0, 15:60], kin[:, LAT]
    stem = np.isfinite(ypos) & (ypos < STEM_Y)                                                    # (trials, 45)
    with np.errstate(invalid='ignore'):
        Xstem = np.where(stem[:, :, None], na[:, 15:60], 0).sum(1) / np.maximum(stem.sum(1), 1)[:, None]
        run_stem = np.where(stem, np.nan_to_num(lat[:, 15:60]), 0).sum(1) / np.maximum(stem.sum(1), 1)
        run_stim = np.nanmean(lat[:, 15:60], 1)
    # late stem: trial-start-locked frames 15-60 and turn-locked frames 60-105 (they overlap in time on trials shorter
    # than 7 s; a frame seen twice counts twice, harmless for a mean over a position range)
    yl = kin[:, 0, 15:105]
    late = np.isfinite(yl) & (yl >= STEM_Y) & (yl < LATE_Y)
    with np.errstate(invalid='ignore'):
        Xlate = np.where(late[:, :, None], na[:, 15:105], 0).sum(1) / np.maximum(late.sum(1), 1)[:, None]
        run_late = np.where(late, np.nan_to_num(lat[:, 15:105]), 0).sum(1) / np.maximum(late.sum(1), 1)
    yt = kin[:, 0, 60:105]
    turn = np.isfinite(yt) & (yt >= LATE_Y)
    with np.errstate(invalid='ignore'):
        Xturn = np.where(turn[:, :, None], na[:, 60:105], 0).sum(1) / np.maximum(turn.sum(1), 1)[:, None]
        run_turn = np.where(turn, np.nan_to_num(lat[:, 60:105]), 0).sum(1) / np.maximum(turn.sum(1), 1)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    np.savez(f, Xturn=Xturn.astype(np.float32), turn_ok=turn.any(1), turn_frames=turn.sum(1),
             run_turn=np.where(turn.any(1), run_turn, np.nan), Xstim=na[:, 15:60].mean(1).astype(np.float32), Xstem=Xstem.astype(np.float32),
             stim_ok=np.ones(len(rows), bool), stem_ok=stem.any(1), stem_frames=stem.sum(1),
             run_stim=run_stim, run_stem=np.where(stem.any(1), run_stem, np.nan), y_end_stim=ypos[:, -1], check=check,
             Xlate=Xlate.astype(np.float32), late_ok=late.any(1), late_frames=late.sum(1),
             run_late=np.where(late.any(1), run_late, np.nan))
    return f


def load_session(tag, sid, window='fig3f'):
    """Group-only matrix and labels of one session: X (trials, group neurons; fig3f, used for labels), y (1 = right /
    right hemifield), ctx (1, 2), cls (all-trial TI / Int / TD per group neuron), plus the trial ids that link to the
    behaviour caches. Xr / win_ok / run = the readout window's matrix, the trials it exists on, and (mouse, windows
    other than fig3f) the mean lateral ball velocity over its frames."""
    z = np.load(os.path.join(STORE, tag, f'{sid}.npz'), allow_pickle=False)
    g = z['group']
    cols = z['cand'][g]
    L = pd.read_csv(LABELS.format(tag), usecols=['sid', 'col', 'ti_td'])
    lab = L[L.sid == sid].set_index('col').ti_td
    assert set(lab.index) == set(cols), f'{sid}: label table and session group differ'
    e = dict(tag=tag, sid=sid, animal=str(z['animal']), X=z['X'][:, g].astype(float), y=z['y'].astype(int),
             ctx=z['ctx'].astype(int), cls=lab.reindex(cols).to_numpy().astype(str), col=cols, window=window)
    if tag == 'mouse':
        e['correct'] = z['oc'] == 1
        e['trial_row'] = z['trial_row']
    else:
        e['correct'] = np.ones(len(e['y']), bool)
        e['epoch_row'] = z['rows']
        e['dir8'] = z['dir8']
    e['Xr'], e['win_ok'], e['run'] = e['X'], np.ones(len(e['y']), bool), np.full(len(e['y']), np.nan)
    if window == 'pre':
        assert tag == 'mouse', 'readout windows other than fig3f are mouse only'
        e['Xr'], e['win_ok'], e['run'] = z['Xpre'][:, g].astype(float), z['pre_ok'], z['kin_pre'][:, LAT].astype(float)
    elif window != 'fig3f':
        assert tag == 'mouse' and window in WINDOWS, f'unknown window {window!r} for {tag}'
        W = np.load(build_mouse_windows(sid))
        e['Xr'], e['win_ok'], e['run'] = W[f'X{window}'][:, g].astype(float), W[f'{window}_ok'], W[f'run_{window}']
        e['y_end_stim'] = W['y_end_stim']
    return e


def make_halves(y, ctx, seed):
    """setup_population.make_halves(mode='interleaved'): random halves balanced within every (task x choice) cell."""
    A = np.zeros(len(y), bool)
    rng = np.random.default_rng(seed)
    for c in (1, 2):
        for k in (0, 1):
            idx = np.flatnonzero((ctx == c) & (y == k)); rng.shuffle(idx); A[idx[: len(idx) // 2]] = True
    return A, ~A


def tuning_strength(e, m=None):
    """Mean over the two tasks of |choice d'| (pooled within-condition SD), trials m (default all) — the label tables' rule."""
    m = np.ones(len(e['y']), bool) if m is None else m
    d = []
    for c in (1, 2):
        a, b = e['X'][m & (e['ctx'] == c) & (e['y'] == 1)], e['X'][m & (e['ctx'] == c) & (e['y'] == 0)]
        v = ((len(a) - 1) * a.var(0, ddof=1) + (len(b) - 1) * b.var(0, ddof=1)) / max(len(a) + len(b) - 2, 1)
        with np.errstate(divide='ignore', invalid='ignore'):
            d.append(np.where(v > 0, np.abs(a.mean(0) - b.mean(0)) / np.sqrt(v), 0.0))
    return .5 * (d[0] + d[1])


def correct_label_table(tag='mouse', overwrite=False):
    """snCCGP / class / strength of every group neuron from the CORRECT trials of each half of each split (cached)."""
    f = os.path.join(CACHE, f'{tag}_correct_labels.parquet')
    if os.path.exists(f) and not overwrite:
        return pd.read_parquet(f)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    import analysis.sn_ccgp as sn
    parts = []
    for sid in sessions(tag):
        e = load_session(tag, sid)
        for seed in SPLIT_SEEDS:
            A, B = make_halves(e['y'], e['ctx'], seed)
            for h, m in (('A', A), ('B', B)):
                m = m & e['correct']
                r = sn._summarise(sn._decode_matrix(e['X'][m], e['y'][m], e['ctx'][m], method='fast'))
                parts.append(pd.DataFrame(dict(seed=seed, sid=sid, col=np.arange(len(e['cls'])), half=h, snCCGP=r['snCCGP'],
                                               sn_within=r['sn_within'], strength=tuning_strength(e, m))))
    L = pd.concat(parts, ignore_index=True)
    L = L[np.isfinite(L.snCCGP)].copy()
    q = L.groupby(['seed', 'half']).snCCGP.quantile([.25, .75]).unstack()
    lo = L.set_index(['seed', 'half']).index.map(q[.25]); hi = L.set_index(['seed', 'half']).index.map(q[.75])
    L['cls'] = np.where(L.snCCGP.values >= hi, 'TI', np.where(L.snCCGP.values <= lo, 'TD', 'Int'))
    L.to_parquet(f)
    return L


def half_labels(tag, sid, seed, n_group, source='paper'):
    """{half: (cls, strength)} of one split, indexed by group position. source 'paper' = the label tables of the paper's
    index (all trials of the half); 'correct' = correct_label_table."""
    if source == 'paper':
        L = pd.read_parquet(HALF_LABELS.format(tag, seed))
    else:
        L = correct_label_table(tag)
        L = L[L.seed == seed]
    L = L[L.sid == sid]
    out = {}
    for h, g in L.groupby('half'):
        cls = np.full(n_group, 'none', dtype='<U4'); st = np.full(n_group, np.nan)
        cls[g.col.to_numpy()] = g.cls.to_numpy(); st[g.col.to_numpy()] = g.strength.to_numpy()
        out[h] = (cls, st)
    return out


# ============================================================== neuron sets
def _nn_match(sel, pool, st, rng):
    """One pool neuron per selected neuron, nearest on strength, without replacement, selected neurons in random order."""
    pool = list(pool)
    out = []
    for i in rng.permutation(sel):
        j = int(np.argmin([abs(st[p] - st[i]) for p in pool]))
        out.append(pool.pop(j))
    return np.array(out)


def draw_sets(cls, st, n_draws, rng):
    """{set: (n_draws, n) group positions}; {} if fewer than MIN_N TI or TD neurons."""
    ti, td = np.flatnonzero(cls == 'TI'), np.flatnonzero(cls == 'TD')
    n = min(len(ti), len(td))
    if n < MIN_N:
        return {}
    valid = np.flatnonzero(np.isfinite(st))
    st_f = np.where(np.isfinite(st), st, np.nanmedian(st))               # a class neuron without a strength matches the median
    S = {'TI': np.stack([rng.choice(ti, n, replace=False) for _ in range(n_draws)]),
         'TD': np.stack([rng.choice(td, n, replace=False) for _ in range(n_draws)]),
         'random': np.stack([rng.choice(len(cls), n, replace=False) for _ in range(n_draws)])}
    for c, full in (('TI', ti), ('TD', td)):
        pool = np.setdiff1d(valid, full)
        if len(pool) >= n:
            S[f'match{c}'] = np.stack([_nn_match(s, pool, st_f, rng) for s in S[c]])
    return S


# ============================================================== readout
def _cd_fit(Xtr, ytr):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    Z = (Xtr - mu) / sd
    m1, m0 = Z[ytr == 1].mean(0), Z[ytr == 0].mean(0)
    w = m1 - m0
    mid = .5 * (m1 + m0) @ w
    p = Z @ w - mid
    s = np.sqrt(.5 * (p[ytr == 1].var(ddof=1) + p[ytr == 0].var(ddof=1)))
    return mu, sd, w, mid, (s if s > 0 else 1.0)


def _cd_apply(model, X):
    mu, sd, w, mid, s = model
    return (((X - mu) / sd) @ w - mid) / s


def readout(X, y, train_ok, rng, n_folds=N_FOLDS):
    """Cross-validated coding-direction output (SD units, + = right) for every row. Rows with train_ok are split
    into folds stratified by y; the other rows get the mean of the fold models."""
    out = np.full(len(y), np.nan)
    tr = np.flatnonzero(train_ok)
    fold = np.empty(len(tr), int)
    for k in (0, 1):
        idx = np.flatnonzero(y[tr] == k)
        fold[rng.permutation(idx)] = np.arange(len(idx)) % n_folds
    rest = np.flatnonzero(~train_ok)
    acc_rest = np.zeros(len(rest))
    for f in range(n_folds):
        te = tr[fold == f]
        model = _cd_fit(X[tr[fold != f]], y[tr[fold != f]])
        out[te] = _cd_apply(model, X[te])
        if len(rest):
            acc_rest += _cd_apply(model, X[rest]) / n_folds
    out[rest] = acc_rest
    return out


def _readouts(e, S, mask, rng):
    """{set: (draws, trials)} choice-signed readout of the window matrix Xr on the trials in mask that exist in the
    window (NaN elsewhere), trained within each task."""
    sign = np.where(e['y'] == 1, 1.0, -1.0)
    R = {}
    for name in SETS:
        if name not in S:
            continue
        A = np.full((len(S[name]), len(e['y'])), np.nan)
        for d, cols in enumerate(S[name]):
            for c in (1, 2):
                m = np.flatnonzero(mask & e['win_ok'] & (e['ctx'] == c))
                A[d, m] = readout(e['Xr'][m][:, cols], e['y'][m], e['correct'][m], rng) * sign[m]
        R[name] = A
    return R


def session_readouts(e, mode='crossfit'):
    """{set: (readouts, trials) s, NaN where the trial was not in the readout's decode half}, 'n' (readouts,) set size,
    'strength' {set: mean label-half tuning strength of the drawn neurons}. {} if no split has enough TI and TD."""
    rng = np.random.default_rng([SEED, sum(map(ord, e['sid']))])
    units = []
    if mode == 'all':
        units.append((e['cls'], tuning_strength(e), np.ones(len(e['y']), bool), N_DRAWS))
    else:
        for seed in SPLIT_SEEDS:
            A, B = make_halves(e['y'], e['ctx'], seed)
            H = half_labels(e['tag'], e['sid'], seed, len(e['cls']), 'correct' if mode == 'crossfit_correct' else 'paper')
            units += [(*H['A'], B, N_DRAWS_CF), (*H['B'], A, N_DRAWS_CF)]
    parts, ns, st = [], [], {k: [] for k in SETS}
    for cls, strength, mask, nd in units:
        S = draw_sets(cls, strength, nd, rng)
        if not S or not all(k in S for k in SETS):
            continue
        parts.append(_readouts(e, S, mask, rng))
        ns += [S['TI'].shape[1]] * nd
        for k in SETS:
            st[k].append(np.nanmean(strength[S[k]]))
    if not parts:
        return {}
    R = {k: np.concatenate([p[k] for p in parts]).astype(np.float32) for k in SETS}
    R['n'] = np.array(ns)
    R['strength'] = {k: float(np.mean(v)) for k, v in st.items()}
    return R


def _key(mode, window):
    return mode if window == 'fig3f' else f'{mode}_{window}'


def cached_readouts(tag, sid, mode='crossfit', overwrite=False, window='fig3f'):
    """session_readouts, cached as cache/ti_td_trial/<mode>[_<window>]/<tag>/<sid>.npz."""
    f = os.path.join(CACHE, _key(mode, window), tag, f'{sid}.npz')
    if os.path.exists(f) and not overwrite:
        z = np.load(f, allow_pickle=True)
        if 'n' not in z.files:
            return {}
        return {k: z[k] for k in SETS} | dict(n=z['n'], strength=z['strength'].item())
    R = session_readouts(load_session(tag, sid, window), mode)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    if R:
        np.savez(f, **{k: R[k] for k in SETS}, n=R['n'], strength=np.array(R['strength'], dtype=object))
    else:
        np.savez(f, empty=True)
    return R


# ============================================================== behaviour per trial
def mouse_behaviour(e):
    """Per neural trial: outcome, lateral commitment strength (mean lateral velocity toward the chosen arm over
    maze positions COMMIT_Y), commitment position (first maze position, from 100 on, from which lateral velocity
    points toward the chosen arm in every bin to the end of the stem; NaN if it never settles) and run_win (mean
    lateral velocity toward the chosen arm over the readout window's frames; NaN for fig3f)."""
    d = os.path.join(M.CACHE, 'mouse', e['sid'])
    kin = dict(np.load(os.path.join(d, 'movement_windows.npz')))
    v = M.kinematic_by_position(kin)[e['trial_row']]                      # (trials, 20 bins) lateral velocity
    sg = v * np.where(e['y'] == 1, 1.0, -1.0)[:, None]
    yb = M.Y_BINS[:-1]
    late = (yb >= COMMIT_Y[0]) & (yb < COMMIT_Y[1])
    with np.errstate(invalid='ignore'):
        n_late = np.isfinite(sg[:, late]).sum(1)
        strength = np.where(n_late > 0, np.nansum(sg[:, late], 1) / np.maximum(n_late, 1), np.nan)
    pos = np.full(len(sg), np.nan)
    first = np.flatnonzero(yb >= 100)[0]
    for i, r in enumerate(sg):
        ok = r[first:] > 0
        if np.isfinite(r[-1]) and ok[-1]:
            k = len(ok) - 1
            while k > 0 and ok[k - 1]:
                k -= 1
            pos[i] = yb[first + k]
    return pd.DataFrame(dict(sid=e['sid'], animal=e['animal'], ctx=pd.Series(e['ctx']).map(TASK_NAME['mouse']).values,
                             choice=e['y'], correct=e['correct'], commit_strength=strength, commit_pos=pos,
                             run_win=e['run'] * np.where(e['y'] == 1, 1.0, -1.0)))


def fef_trial_ids(sid):
    """Epoch-file trial ids of the session: (block, trial within block) = the behaviour table's (block, trial), and the
    target angle for a check. Read once from the network drive, then cached locally."""
    f = os.path.join(CACHE, 'fef_trial_ids', f'{sid}.npz')
    if not os.path.exists(f):
        import glob
        name = sid if sid.startswith('Ya_') else f'kendra_scrappy_{sid}'
        p = sorted(glob.glob(os.path.join(FEF_EPOCHS, f'{name}_*.npz')))[0]
        z = np.load(p, allow_pickle=True)
        os.makedirs(os.path.dirname(f), exist_ok=True)
        np.savez(f, block=z['trial_block'].astype(str), trial=z['trial_trial'].astype(int), angle=z['trial_angle'].astype(float))
    z = np.load(f)
    return z['block'], z['trial'], z['angle']


def fef_behaviour(e):
    """Per neural trial: latency, |direction error| (load_monkey conventions: pursuit with open-loop speed < 2 deg/s
    has no direction), direction (8) and step type (pursuit jump -1 / +1; saccade 0)."""
    block, trial, angle = fef_trial_ids(e['sid'])
    r = e['epoch_row']
    B = pd.read_csv(os.path.join(M.CACHE, 'monkey', f"{e['sid']}.csv")).set_index(['block', 'trial'])
    b = B.loc[list(zip(block[r], trial[r]))]
    assert (b.result == 'CORRECT').all(), f"{e['sid']}: neural trial matched a non-correct behaviour row"
    assert np.allclose(b.angle.values, angle[r], equal_nan=True), f"{e['sid']}: angle mismatch"
    out = pd.DataFrame(dict(sid=e['sid'], animal=e['animal'], ctx=pd.Series(e['ctx']).map(TASK_NAME['fef']).values,
                            choice=e['y'], dir8=e['dir8'], jump=b.jump.fillna(0).values,
                            latency=b.latency_ms.values, abs_dir_err=b.dir_err.abs().values))
    slow = (out.ctx == 'Pursuit').values & ~(b.open_loop_speed.values >= M.MIN_OPEN_LOOP_SPEED)
    out.loc[slow, 'abs_dir_err'] = np.nan
    return out


# ============================================================== metrics
def auc(a, b):
    """P(a > b) (Mann-Whitney), NaN if either side has < MIN_ERR values."""
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < MIN_ERR or len(b) < MIN_ERR:
        return np.nan
    return stats.mannwhitneyu(a, b).statistic / (len(a) * len(b))


def cell_spearman(s, x, cells):
    """Spearman r of s and x within each cell (cells with >= MIN_CELL finite pairs), Fisher-z averaged weighted
    by n - 3. Removes everything that differs between cells (side, direction, step type)."""
    zs, ws = [], []
    for c in np.unique(cells):
        m = (cells == c) & np.isfinite(s) & np.isfinite(x)
        if m.sum() >= MIN_CELL and np.ptp(x[m]) > 0 and np.ptp(s[m]) > 0:
            r = stats.spearmanr(s[m], x[m])[0]
            zs.append(np.arctanh(np.clip(r, -.999, .999)))
            ws.append(m.sum() - 3)
    return float(np.tanh(np.average(zs, weights=ws))) if zs else np.nan


def mouse_metrics(R, Bh):
    """One row per set x readout x context (the readout's decode-half trials only).
      acc                    choice accuracy on held-out correct trials
      err_follow_choice      fraction of error trials on which the readout points to the side the mouse chose
                             (0.5 = no preference; < 0.5 = it points to the cued side)
      auc_correct_vs_error   P(s on a correct trial > s on an error trial): does a weak readout flag an error?
      r_commit_strength      within-choice Spearman r, correct trials: s vs lateral running toward the chosen arm
      r_commit_pos           within-choice Spearman r, correct trials: s vs commitment position (negative = earlier)
    Windows other than fig3f (movement control, from the lateral ball velocity over the window's own frames):
      run_err_follow_choice  fraction of error trials on which the mouse already runs toward the arm it chose
      n_err_still, n_still_follow   error trials on which it does NOT (lateral velocity toward the chosen arm <= 0),
                             and how many of them the readout points to the chosen side on; run_species turns them into
                             err_follow_choice_still (pooled over readouts, as these are only a few trials per readout)"""
    rows = []
    ctx_all, ok_all, ch_all = Bh.ctx.to_numpy(), Bh.correct.to_numpy(), Bh.choice.to_numpy()
    cs, cp, rw = Bh.commit_strength.to_numpy(), Bh.commit_pos.to_numpy(), Bh.run_win.to_numpy()
    for name in SETS:
        for d, s in enumerate(R[name]):
            fin = np.isfinite(s)
            for ctx in ('Visual', 'Audio'):
                m = fin & (ctx_all == ctx)
                ok, err = m & ok_all, m & ~ok_all
                r = dict(set=name, draw=d, ctx=ctx, n=int(R['n'][d]), n_err=int(err.sum()), n_corr=int(ok.sum()),
                         acc=float((s[ok] > 0).mean()))
                if err.sum() >= MIN_ERR:
                    r['err_follow_choice'] = float((s[err] > 0).mean())
                    r['auc_correct_vs_error'] = auc(s[ok], s[err])
                if np.isfinite(rw[err]).sum() >= MIN_ERR:
                    still = err & np.isfinite(rw) & (rw <= 0)
                    r['run_err_follow_choice'] = float((rw[err & np.isfinite(rw)] > 0).mean())
                    r['n_err_still'] = int(still.sum())
                    r['n_still_follow'] = int((s[still] > 0).sum())
                r['r_commit_strength'] = cell_spearman(s[ok], cs[ok], ch_all[ok])
                r['r_commit_pos'] = cell_spearman(s[ok], cp[ok], ch_all[ok])
                rows.append(r)
    return pd.DataFrame(rows)


def fef_metrics(R, Bh):
    """One row per set x readout x task: acc, and within (direction x step type) Spearman r of s with latency and with
    |direction error| (all trials are correct)."""
    rows = []
    cells = (Bh.dir8.astype(str) + '_' + Bh.jump.astype(str)).to_numpy()
    ctx_all, lat, de = Bh.ctx.to_numpy(), Bh.latency.to_numpy(), Bh.abs_dir_err.to_numpy()
    for name in SETS:
        for d, s in enumerate(R[name]):
            fin = np.isfinite(s)
            for ctx in ('Saccade', 'Pursuit'):
                m = fin & (ctx_all == ctx)
                rows.append(dict(set=name, draw=d, ctx=ctx, n=int(R['n'][d]), acc=float((s[m] > 0).mean()),
                                 r_latency=cell_spearman(s[m], lat[m], cells[m]),
                                 r_dir_err=cell_spearman(s[m], de[m], cells[m])))
    return pd.DataFrame(rows)


def run_species(tag, mode='crossfit', overwrite=False, verbose=True, window='fig3f'):
    """Readout-averaged metrics of every session, one row per session x set x context; cached as parquet."""
    f = os.path.join(CACHE, f'{tag}_{_key(mode, window)}_metrics.parquet')
    if os.path.exists(f) and not overwrite:
        return pd.read_parquet(f)
    parts = []
    for sid in sessions(tag):
        R = cached_readouts(tag, sid, mode, overwrite=overwrite, window=window)
        if not R:
            if verbose:
                print(f'{tag} {sid}: fewer than {MIN_N} TI or TD neurons, skipped', flush=True)
            continue
        e = load_session(tag, sid, window)
        Bh = mouse_behaviour(e) if tag == 'mouse' else fef_behaviour(e)
        Mt = mouse_metrics(R, Bh) if tag == 'mouse' else fef_metrics(R, Bh)
        Mt = Mt.drop(columns='draw').groupby(['set', 'ctx'], as_index=False).mean(numeric_only=True)
        if 'n_err_still' in Mt:
            # pooled over readouts; a trial is in the decode half of half the readouts, so unique trials ~ 2 x mean
            ok = 2 * Mt.n_err_still >= MIN_ERR
            Mt['err_follow_choice_still'] = np.where(ok, Mt.n_still_follow / Mt.n_err_still.where(ok), np.nan)
        Mt.insert(0, 'sid', sid); Mt.insert(1, 'animal', e['animal'])
        Mt['strength'] = Mt.set.map(R['strength'])
        Mt['n_readouts'] = len(R['n'])
        parts.append(Mt)
        if verbose:
            print(f'{tag} {sid}: n = {np.mean(R["n"]):.0f} per set, {len(R["n"])} readouts, {len(e["y"])} trials', flush=True)
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(f)
    return out


def trial_mean_readout(R):
    """{set: (trials,)} each trial's s averaged over the readouts in which it was held out (for example plots only:
    averaging over draws pools more neurons for sets drawn from a larger pool, so metrics are never computed on it)."""
    with np.errstate(invalid='ignore'):
        return {k: np.nanmean(R[k], 0) for k in SETS}
