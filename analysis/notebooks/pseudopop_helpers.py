"""
pseudopop_helpers.py
====================
Pseudopopulation logistic-regression decoding for the AVC imaging dataset.

Adapted from Osako et al. 2026 (Nat Neurosci, s41593-026-02410-0), "Classification
analysis" methods: neurons pooled across sessions as a pseudopopulation, pseudotrials
resampled per neuron from balanced sub-conditions, L2 logistic regression on z-scored
activity, 100 resamples, time-resolved / cross-temporal / cross-condition decoding,
and subspace angles between classifier weight vectors.

Design (mirrors fig6b_helpers.py):
  - All heavy computation lives here and is disk-cached to ``pseudopop_cache/`` so the
    notebook re-runs in minutes.  Delete a cache file (or pass ``refresh=True``) to
    force recomputation.
  - The source pickle (``AVC_data_normalized.pkl``) is ~26 GB.  It is read EXACTLY ONCE
    by :func:`build_cache`, which writes a compact per-session cache
    (epoch-concatenated, per-neuron z-scored, 3-frame binned, float32; ~4 GB total).
    Everything downstream memory-maps those files, so the OS page cache is shared
    across joblib workers.

Trial/epoch conventions follow Figure_2_analysis_plots.ipynb (CodingDirectionAnalyzer):
  epochs [(0, 60), (75, 105), (105, 150)] concatenated -> 135 frames, ~15 fps,
  turn onset at concatenated frame 90.
"""

import os
import sys
import glob
import pickle
import warnings

import numpy as np
import pandas as pd

from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

# ---------------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------------

_HERE = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = ('/Users/akhilbandi/Library/Mobile Documents/com~apple~CloudDocs/Documents/'
             'Portfolio/code_projects/Context Paper Code/data/AVC_data_normalized.pkl')
DATA_TYPE = 'normalized_activity'

CACHE_DIR = os.path.join(_HERE, 'pseudopop_cache')
os.makedirs(CACHE_DIR, exist_ok=True)

FIG_DIR = os.path.abspath(os.path.join(
    _HERE, '..', '..', 'figures', 'figure_8'))

# Epoch concatenation used throughout Figure 2 (stim / pre-choice / outcome-ITI).
EPOCHS = [(0, 60), (75, 105), (105, 150)]
N_FRAMES = sum(b - a for a, b in EPOCHS)          # 135
BIN_SIZE = 3                                       # ~200 ms at 15 fps
N_BINS = N_FRAMES // BIN_SIZE                      # 45
FPS = 15.0
TURN_ONSET_FRAME = 90                              # concatenated frame of turn onset
EPOCH_BOUNDS_FRAMES = (60, 90)                     # concatenated frames where epochs join

# Fixed analysis windows, in *concatenated* frame coordinates.
#   choice/outcome mirror the CD analysis exactly (choice frame_range=(60, 75),
#   outcome frame_range=(105, 150) -> clipped to 135).  stim is the late stimulus
#   epoch as specified in the plan (30-60).
WINDOWS = {
    'stim':    (30, 60),
    'choice':  (60, 75),
    'outcome': (105, 135),
}

CONTEXT_NAMES = {0: 'Congruent', 1: 'Visual', 2: 'Audio'}
CHOICE_NAMES = {0: 'Left', 1: 'Right'}

# Single-neuron class thresholds, copied from Figure_2_analysis_plots.ipynb
# (classify_neurons_strict_geometric, called with these values in the notebook).
SI_GEOM = dict(diagonal_tolerance=0.1, axis_threshold=0.1,
               axis_tolerance=0.05, opposing_threshold=0.25,
               both_strong=0.3)

DEFAULT_C = 1.0
DEFAULT_N_NEURONS = 1000
DEFAULT_N_REPEATS = 100
DEFAULT_N_SPLITS = 10


# ---------------------------------------------------------------------------
# Generic disk cache (same contract as fig6b_helpers.cache)
# ---------------------------------------------------------------------------

def cache(name, fn, *args, refresh=False, **kwargs):
    """Disk-cache fn() result under pseudopop_cache/<name>.pkl."""
    path = os.path.join(CACHE_DIR, f'{name}.pkl')
    if os.path.exists(path) and not refresh:
        with open(path, 'rb') as f:
            return pickle.load(f)
    out = fn(*args, **kwargs)
    with open(path, 'wb') as f:
        pickle.dump(out, f)
    return out


def cache_path(name):
    return os.path.join(CACHE_DIR, f'{name}.pkl')


def clear_cache(pattern='*'):
    """Delete cached results matching a glob pattern (does not touch session_*.npy)."""
    removed = []
    for p in glob.glob(os.path.join(CACHE_DIR, f'{pattern}.pkl')):
        if os.path.basename(p) == 'manifest.pkl':
            continue
        os.remove(p)
        removed.append(os.path.basename(p))
    return removed


# ---------------------------------------------------------------------------
# One-time compact cache build (reads the 26 GB pickle exactly once)
# ---------------------------------------------------------------------------

def _session_act_path(i):
    return os.path.join(CACHE_DIR, f'session_{i:02d}_act.npy')


def _manifest_path():
    return os.path.join(CACHE_DIR, 'manifest.pkl')


def build_cache(data_path=DATA_PATH, data_type=DATA_TYPE, bin_size=BIN_SIZE,
                epochs=EPOCHS, refresh=False, log=print):
    """Read the source pickle once and write the compact per-session cache.

    Per session we store ``(n_trials, n_bins, n_neurons)`` float32:
      1. epochs concatenated along time  -> 135 frames
      2. per-neuron z-score over ALL trials x frames of that session (label-free, so
         no leakage; mirrors CodingDirectionAnalyzer(normalize=True))
      3. non-overlapping ``bin_size``-frame averages -> 45 bins

    The manifest holds every session's task_df plus the global neuron index used to
    address the pseudopopulation.
    """
    if os.path.exists(_manifest_path()) and not refresh:
        log(f'[build_cache] manifest exists, nothing to do ({_manifest_path()})')
        return load_manifest()

    log(f'[build_cache] loading {data_path} ...')
    with open(data_path, 'rb') as f:
        data_list = pickle.load(f)
    log(f'[build_cache] loaded {len(data_list)} sessions; keys={list(data_list[0].keys())}')

    sessions = []
    n_bins = sum(b - a for a, b in epochs) // bin_size
    for i in range(len(data_list)):
        sess = data_list[i]
        act = sess[data_type]
        task_df = sess['task_df'].reset_index(drop=True).copy()

        act = np.concatenate([act[:, a:b, :] for a, b in epochs], axis=1)
        n_trials, n_frames, n_neurons = act.shape
        act = act.astype(np.float64, copy=False)

        n_nan = int(np.isnan(act).sum())
        flat = act.reshape(-1, n_neurons)
        mu = np.nanmean(flat, axis=0)
        sd = np.nanstd(flat, axis=0)
        sd[~np.isfinite(sd) | (sd == 0)] = 1.0
        mu[~np.isfinite(mu)] = 0.0
        act = (act - mu) / sd
        act = np.nan_to_num(act, nan=0.0, posinf=0.0, neginf=0.0)

        act = act.reshape(n_trials, n_bins, bin_size, n_neurons).mean(axis=2)
        act = np.ascontiguousarray(act, dtype=np.float32)
        np.save(_session_act_path(i), act)

        sessions.append(dict(
            session_idx=i,
            session_id=sess.get('session_id'),
            mouse_id=sess.get('mouse_id'),
            date=sess.get('date'),
            n_trials=int(n_trials),
            n_neurons=int(n_neurons),
            n_nan_raw=n_nan,
            task_df=task_df,
        ))
        log(f'[build_cache] session {i:2d}  {sess.get("mouse_id")} {sess.get("date")}  '
            f'trials={n_trials:4d} neurons={n_neurons:5d} nan={n_nan}')
        data_list[i] = None          # free as we go

    del data_list

    n_per_session = np.array([s['n_neurons'] for s in sessions])
    offsets = np.concatenate([[0], np.cumsum(n_per_session)])
    neuron_session = np.concatenate(
        [np.full(n, i, dtype=np.int32) for i, n in enumerate(n_per_session)])
    neuron_local = np.concatenate(
        [np.arange(n, dtype=np.int32) for n in n_per_session])

    manifest = dict(
        data_path=data_path, data_type=data_type, epochs=epochs,
        bin_size=bin_size, n_bins=n_bins, n_frames=sum(b - a for a, b in epochs),
        sessions=sessions,
        neuron_offsets=offsets.astype(np.int64),
        neuron_session=neuron_session,
        neuron_local=neuron_local,
        n_neurons_total=int(offsets[-1]),
    )
    with open(_manifest_path(), 'wb') as f:
        pickle.dump(manifest, f)
    log(f'[build_cache] done: {len(sessions)} sessions, '
        f'{manifest["n_neurons_total"]} neurons, {n_bins} bins')
    return manifest


_MANIFEST = None
_ACT = {}


def load_manifest(refresh=False):
    global _MANIFEST
    if _MANIFEST is None or refresh:
        with open(_manifest_path(), 'rb') as f:
            _MANIFEST = pickle.load(f)
    return _MANIFEST


def n_sessions():
    return len(load_manifest()['sessions'])


def task_df(i):
    return load_manifest()['sessions'][i]['task_df']


def load_activity(i):
    """Memory-mapped ``(n_trials, n_bins, n_neurons)`` float32 array for session i."""
    if i not in _ACT:
        _ACT[i] = np.load(_session_act_path(i), mmap_mode='r')
    return _ACT[i]


def warm_page_cache(sessions=None, log=None):
    """Touch every cached session file so later fancy-indexing hits the page cache."""
    m = load_manifest()
    idx = range(len(m['sessions'])) if sessions is None else sessions
    total = 0.0
    for i in idx:
        a = load_activity(i)
        total += float(np.asarray(a[::7]).sum())      # cheap full-ish read
        if log:
            log(f'  warmed session {i}')
    return total


def session_table():
    """One row per session: ids, sizes and per-context behavioural performance."""
    rows = []
    for s in load_manifest()['sessions']:
        df = s['task_df']
        row = dict(session_idx=s['session_idx'], session_id=s['session_id'],
                   mouse_id=s['mouse_id'], date=s['date'],
                   n_trials=s['n_trials'], n_neurons=s['n_neurons'])
        for ctx, name in CONTEXT_NAMES.items():
            sub = df[df['context'] == ctx]
            row[f'n_{name.lower()}'] = len(sub)
            row[f'perf_{name.lower()}'] = (float(np.mean(sub['outcome'] == 1))
                                           if len(sub) else np.nan)
        row['perf_overall'] = float(np.mean(df['outcome'] == 1)) if len(df) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4.1 Trial-count audit
# ---------------------------------------------------------------------------

def audit_counts(refresh=False):
    """Trials per session x context x choice x outcome x (Visual_Stim, Audio_Stim)."""
    def _build():
        rows = []
        for s in load_manifest()['sessions']:
            df = s['task_df']
            g = (df.groupby(['context', 'choice', 'outcome', 'Visual_Stim', 'Audio_Stim'],
                            dropna=False).size().reset_index(name='n'))
            g.insert(0, 'session_idx', s['session_idx'])
            g.insert(1, 'mouse_id', s['mouse_id'])
            g.insert(2, 'date', s['date'])
            rows.append(g)
        return pd.concat(rows, ignore_index=True)
    return cache('audit_counts', _build, refresh=refresh)


def stimulus_structure(refresh=False):
    """Per context: are both stimuli defined (conflict) and are they congruent?

    Returns a table of counts of every (context, Visual_Stim, Audio_Stim) combination,
    with NaN counted explicitly, plus the empirical stimulus->correct-side mapping
    read off correct trials.
    """
    def _build():
        parts = []
        for s in load_manifest()['sessions']:
            df = s['task_df']
            g = (df.assign(vis=df['Visual_Stim'].astype('object').where(df['Visual_Stim'].notna(), 'NaN'),
                           aud=df['Audio_Stim'].astype('object').where(df['Audio_Stim'].notna(), 'NaN'))
                 .groupby(['context', 'vis', 'aud'], dropna=False).size().reset_index(name='n'))
            g.insert(0, 'session_idx', s['session_idx'])
            parts.append(g)
        counts = pd.concat(parts, ignore_index=True)
        pooled = counts.groupby(['context', 'vis', 'aud'])['n'].sum().reset_index()

        # stimulus -> chosen side on correct trials (defines the rule mapping)
        maps = []
        for s in load_manifest()['sessions']:
            df = s['task_df']
            cor = df[df['outcome'] == 1]
            for ctx in sorted(df['context'].dropna().unique()):
                sub = cor[cor['context'] == ctx]
                for col in ('Visual_Stim', 'Audio_Stim'):
                    for val, grp in sub.groupby(col, dropna=True):
                        maps.append(dict(session_idx=s['session_idx'], context=ctx,
                                         stim_col=col, stim_val=val, n=len(grp),
                                         frac_right=float(np.mean(grp['choice'] == 1))))
        return dict(counts=counts, pooled=pooled, stim_map=pd.DataFrame(maps))
    return cache('stimulus_structure', _build, refresh=refresh)


def cell_counts(spec, base_filter=None, sessions=None):
    """Trials available per session for every cell of a condition spec (see below)."""
    m = load_manifest()
    idx = range(len(m['sessions'])) if sessions is None else sessions
    rows = []
    for i in idx:
        df = m['sessions'][i]['task_df']
        row = dict(session_idx=i, n_neurons=m['sessions'][i]['n_neurons'])
        for cls, cells in spec.items():
            for j, cellf in enumerate(cells):
                row[f'{cls}|{_cell_label(cellf)}'] = int(_cell_mask(df, cellf, base_filter).sum())
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4.2 Pseudopopulation builder
# ---------------------------------------------------------------------------
#
# Condition spec format
# ---------------------
#   spec = {
#      'Left':  [{'context': 1, 'choice': 0}, {'context': 2, 'choice': 0}],
#      'Right': [{'context': 1, 'choice': 1}, {'context': 2, 'choice': 1}],
#   }
# Each class maps to a list of *sub-condition cells*; pseudotrials are drawn in equal
# numbers from every cell of a class (the paper's L-L / H-H balancing).  A cell is a
# dict of task_df column -> value (or list of values).  ``base_filter`` is merged into
# every cell (e.g. {'outcome': 1} for correct trials only).

def _cell_label(cellf):
    return ','.join(f'{k}={v}' for k, v in sorted(cellf.items()))


def _cell_mask(df, cellf, base_filter=None):
    filt = dict(base_filter or {})
    filt.update(cellf)
    mask = np.ones(len(df), dtype=bool)
    for k, v in filt.items():
        col = df[k].values
        if isinstance(v, (list, tuple, set, np.ndarray)):
            mask &= np.isin(col, list(v))
        else:
            mask &= (col == v)
    return mask


def frames_to_bins(window, bin_size=None):
    """(start_frame, end_frame) in concatenated frames -> (start_bin, end_bin)."""
    bin_size = bin_size or load_manifest()['bin_size']
    a, b = window
    return int(np.floor(a / bin_size)), int(np.ceil(b / bin_size))


def bin_centers_frames(bin_size=None, n_bins=None):
    m = load_manifest()
    bin_size = bin_size or m['bin_size']
    n_bins = n_bins or m['n_bins']
    return (np.arange(n_bins) + 0.5) * bin_size


def eligible_sessions(spec, n_per_cell, base_filter=None, sessions=None,
                      min_perf=None, perf_contexts=(1, 2), holdout=False,
                      n_test_per_cell=None):
    """Sessions with enough trials in EVERY cell (and optional behavioural criterion).

    With ``holdout=True`` each neuron's trial pool for a cell is split in half, so the
    requirement becomes n_per_cell <= floor(P/2) and n_test_per_cell <= P - floor(P/2).
    """
    m = load_manifest()
    idx = list(range(len(m['sessions']))) if sessions is None else list(sessions)
    n_test = n_per_cell if n_test_per_cell is None else n_test_per_cell
    out = []
    for i in idx:
        s = m['sessions'][i]
        df = s['task_df']
        if min_perf is not None:
            perfs = []
            for ctx in perf_contexts:
                sub = df[df['context'] == ctx]
                perfs.append(np.mean(sub['outcome'] == 1) if len(sub) else np.nan)
            if not np.all(np.array(perfs) >= min_perf):
                continue
        ok = True
        for cells in spec.values():
            for cellf in cells:
                p = int(_cell_mask(df, cellf, base_filter).sum())
                if holdout:
                    half = p // 2
                    if half < n_per_cell or (p - half) < n_test:
                        ok = False
                else:
                    if p < n_per_cell:
                        ok = False
                if not ok:
                    break
            if not ok:
                break
        if ok:
            out.append(i)
    return out


def neurons_of(sessions):
    """Global neuron ids belonging to the given session indices."""
    m = load_manifest()
    sess = np.asarray(sorted(sessions))
    return np.where(np.isin(m['neuron_session'], sess))[0]


def sample_neurons(n, sessions, rng):
    """Draw ``n`` global neuron ids uniformly from the given sessions (all if n>=N)."""
    pool = neurons_of(sessions)
    if n is None or n >= len(pool):
        return pool
    return np.sort(rng.choice(pool, size=n, replace=False))


def _draw_indices(pool, n_draw, n_neurons, rng, start=0, stop=None):
    """Per-neuron independent draw of ``n_draw`` distinct positions from ``pool``.

    Returns int array (n_draw, n_neurons) of trial indices.  Positions are drawn from
    ``pool[perm[start:stop]]`` where ``perm`` is an independent permutation per neuron,
    which is what makes the train/test halves disjoint in holdout mode.
    """
    p = len(pool)
    stop = p if stop is None else stop
    avail = stop - start
    perm = np.argsort(rng.random((p, n_neurons)), axis=0)[start:stop]      # (avail, n_neur)
    if n_draw <= avail:
        sel = perm[:n_draw]
    else:                                                                  # with replacement
        take = rng.integers(0, avail, size=(n_draw, n_neurons))
        sel = np.take_along_axis(perm, take, axis=0)
    return pool[sel]


def build_pseudotrials(spec, n_per_cell, neurons, rng, base_filter=None,
                       window=None, holdout=False, n_test_per_cell=None,
                       sessions=None):
    """Build a pseudopopulation design matrix.

    Parameters
    ----------
    spec : dict class -> list of cell filters (see module docstring above)
    n_per_cell : pseudotrials drawn per cell (per class) for the training set
    neurons : global neuron ids to use
    rng : numpy Generator
    window : (start_frame, end_frame) in concatenated frames.  If given, X is
        ``(n_pseudotrials, n_neurons)`` averaged over that window; otherwise
        ``(n_pseudotrials, n_bins, n_neurons)``.
    holdout : if True also return a disjoint test set (per-neuron disjoint real trials)

    Returns
    -------
    dict with X, y (int class index), classes, cell (cell id per pseudotrial),
    neurons, and — when holdout — Xte, yte, cell_te.
    """
    m = load_manifest()
    neurons = np.asarray(neurons)
    n_test = n_per_cell if n_test_per_cell is None else n_test_per_cell
    classes = list(spec.keys())

    sess_of = m['neuron_session'][neurons]
    loc_of = m['neuron_local'][neurons]
    used_sessions = np.unique(sess_of)
    if sessions is not None:
        used_sessions = np.array([s for s in used_sessions if s in set(sessions)])
        keep = np.isin(sess_of, used_sessions)
        neurons, sess_of, loc_of = neurons[keep], sess_of[keep], loc_of[keep]

    n_bins = m['n_bins']
    bslice = slice(*frames_to_bins(window)) if window is not None else slice(None)
    n_out_bins = len(range(*bslice.indices(n_bins))) if window is not None else n_bins

    # pseudotrial layout: class -> cells -> n_per_cell rows
    layout = []          # (class_idx, cell_idx, n_rows)
    for ci, cls in enumerate(classes):
        for cj in range(len(spec[cls])):
            layout.append((ci, cj))
    n_rows = len(layout) * n_per_cell
    n_rows_te = len(layout) * n_test

    X = np.zeros((n_rows, n_out_bins, len(neurons)), dtype=np.float32)
    y = np.zeros(n_rows, dtype=np.int64)
    cell_id = np.zeros(n_rows, dtype=np.int64)
    if holdout:
        Xte = np.zeros((n_rows_te, n_out_bins, len(neurons)), dtype=np.float32)
        yte = np.zeros(n_rows_te, dtype=np.int64)
        cell_te = np.zeros(n_rows_te, dtype=np.int64)

    for k, (ci, cj) in enumerate(layout):
        y[k * n_per_cell:(k + 1) * n_per_cell] = ci
        cell_id[k * n_per_cell:(k + 1) * n_per_cell] = k
        if holdout:
            yte[k * n_test:(k + 1) * n_test] = ci
            cell_te[k * n_test:(k + 1) * n_test] = k

    n_short = 0
    for s in used_sessions:
        col = np.where(sess_of == s)[0]
        loc = loc_of[col]
        act = load_activity(int(s))
        df = m['sessions'][int(s)]['task_df']
        bidx = np.arange(n_bins)[bslice]

        for k, (ci, cj) in enumerate(layout):
            cellf = spec[classes[ci]][cj]
            pool = np.where(_cell_mask(df, cellf, base_filter))[0]
            if len(pool) == 0:
                raise ValueError(f'session {s}: no trials for cell {_cell_label(cellf)}')
            if holdout:
                half = len(pool) // 2
                if half < n_per_cell or (len(pool) - half) < n_test:
                    n_short += 1
                tr_idx = _draw_indices(pool, n_per_cell, len(col), rng, 0, half)
                te_idx = _draw_indices(pool, n_test, len(col), rng, half, len(pool))
            else:
                if len(pool) < n_per_cell:
                    n_short += 1
                tr_idx = _draw_indices(pool, n_per_cell, len(col), rng)
                te_idx = None

            blk = act[tr_idx[:, None, :], bidx[None, :, None], loc[None, None, :]]
            X[k * n_per_cell:(k + 1) * n_per_cell][:, :, col] = blk
            if holdout:
                blk = act[te_idx[:, None, :], bidx[None, :, None], loc[None, None, :]]
                Xte[k * n_test:(k + 1) * n_test][:, :, col] = blk

    if n_short:
        warnings.warn(f'{n_short} session x cell combinations had fewer trials than '
                      f'requested; drawn with replacement.')

    if window is not None:
        X = X.mean(axis=1)
        if holdout:
            Xte = Xte.mean(axis=1)

    out = dict(X=X, y=y, classes=classes, cell=cell_id, neurons=neurons,
               sessions=used_sessions, layout=layout)
    if holdout:
        out.update(Xte=Xte, yte=yte, cell_te=cell_te)
    return out


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

def make_clf(C=DEFAULT_C, max_iter=2000):
    return Pipeline([
        ('sc', StandardScaler()),
        ('lr', LogisticRegression(penalty='l2', C=C, solver='lbfgs',
                                  max_iter=max_iter)),
    ])


def _weights(clf):
    """Classifier weight vector in the original (unscaled) neuron space."""
    lr = clf.named_steps['lr']
    sc = clf.named_steps['sc']
    return (lr.coef_.ravel() / sc.scale_).astype(np.float64)


def decode_fixed(X, y, C=DEFAULT_C, n_splits=DEFAULT_N_SPLITS, seed=0,
                 shuffle_labels=False, rng=None, return_weights=True):
    """Stratified k-fold CV accuracy on a (pseudotrials x neurons) matrix."""
    y = np.asarray(y)
    if shuffle_labels:
        rng = rng or np.random.default_rng(seed)
        y = rng.permutation(y)
    n_splits = int(min(n_splits, np.min(np.bincount(y))))
    cv = StratifiedKFold(n_splits=max(n_splits, 2), shuffle=True, random_state=seed)
    accs = []
    for tr, te in cv.split(X, y):
        clf = make_clf(C).fit(X[tr], y[tr])
        accs.append(float(np.mean(clf.predict(X[te]) == y[te])))
    out = dict(acc=float(np.mean(accs)), fold_acc=np.array(accs))
    if return_weights:
        clf = make_clf(C).fit(X, y)
        out['w'] = _weights(clf)
    return out


def decode_holdout(Xtr, ytr, Xte, yte, C=DEFAULT_C, shuffle_labels=False, rng=None,
                   return_weights=True):
    """Fit on train pseudotrials, score on disjoint test pseudotrials."""
    ytr = np.asarray(ytr)
    if shuffle_labels:
        rng = rng or np.random.default_rng(0)
        ytr = rng.permutation(ytr)
    clf = make_clf(C).fit(Xtr, ytr)
    out = dict(acc=float(np.mean(clf.predict(Xte) == np.asarray(yte))))
    if return_weights:
        out['w'] = _weights(clf)
    return out


def decode_timecourse(X3d, y, C=DEFAULT_C, mode='cv', n_splits=DEFAULT_N_SPLITS,
                      seed=0, X3d_te=None, y_te=None, shuffle_labels=False, rng=None):
    """Accuracy at every time bin.  mode='cv' | 'holdout'."""
    n_bins = X3d.shape[1]
    acc = np.full(n_bins, np.nan)
    for t in range(n_bins):
        if mode == 'cv':
            acc[t] = decode_fixed(X3d[:, t, :], y, C=C, n_splits=n_splits, seed=seed,
                                  shuffle_labels=shuffle_labels, rng=rng,
                                  return_weights=False)['acc']
        else:
            acc[t] = decode_holdout(X3d[:, t, :], y, X3d_te[:, t, :], y_te, C=C,
                                    shuffle_labels=shuffle_labels, rng=rng,
                                    return_weights=False)['acc']
    return acc


def decode_cross_temporal(Xtr, ytr, Xte, yte, C=DEFAULT_C, shuffle_labels=False, rng=None):
    """Train at bin t, test at bin t' -> (n_bins, n_bins) accuracy matrix."""
    ytr = np.asarray(ytr)
    if shuffle_labels:
        rng = rng or np.random.default_rng(0)
        ytr = rng.permutation(ytr)
    n_bins = Xtr.shape[1]
    M = np.zeros((n_bins, n_bins))
    for t in range(n_bins):
        clf = make_clf(C).fit(Xtr[:, t, :], ytr)
        for tp in range(n_bins):
            M[t, tp] = np.mean(clf.predict(Xte[:, tp, :]) == np.asarray(yte))
    return M


def classifier_angle(w1, w2):
    """Angle (degrees) between two classifier weight vectors."""
    w1, w2 = np.asarray(w1, float), np.asarray(w2, float)
    denom = np.linalg.norm(w1) * np.linalg.norm(w2)
    if denom == 0:
        return np.nan
    c = float(np.clip(np.dot(w1, w2) / denom, -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def cosine_similarity(w1, w2):
    w1, w2 = np.asarray(w1, float), np.asarray(w2, float)
    denom = np.linalg.norm(w1) * np.linalg.norm(w2)
    return float(np.dot(w1, w2) / denom) if denom else np.nan


# ---------------------------------------------------------------------------
# Repeat drivers (one "resample" = sample neurons -> sample pseudotrials -> fit)
# ---------------------------------------------------------------------------

def _rngs(n_repeats, seed):
    ss = np.random.SeedSequence(seed)
    return [np.random.default_rng(s) for s in ss.spawn(n_repeats)]


def _run(fn, n_repeats, n_jobs, seed, **kw):
    rngs = _rngs(n_repeats, seed)
    if n_jobs in (1, None):
        return [fn(r, **kw) for r in rngs]
    return Parallel(n_jobs=n_jobs, prefer='processes')(
        delayed(fn)(r, **kw) for r in rngs)


def _prep(rng, spec, n_neurons, n_per_cell, base_filter, min_perf, sessions,
          holdout, n_test_per_cell, window):
    elig = eligible_sessions(spec, n_per_cell, base_filter=base_filter,
                             sessions=sessions, min_perf=min_perf, holdout=holdout,
                             n_test_per_cell=n_test_per_cell)
    if not elig:
        raise ValueError('no eligible sessions for this spec / n_per_cell')
    neurons = sample_neurons(n_neurons, elig, rng)
    d = build_pseudotrials(spec, n_per_cell, neurons, rng, base_filter=base_filter,
                           window=window, holdout=holdout,
                           n_test_per_cell=n_test_per_cell)
    d['eligible'] = elig
    return d


def repeat_fixed(rng, spec, window, n_neurons=DEFAULT_N_NEURONS, n_per_cell=20,
                 base_filter=None, min_perf=None, sessions=None, C=DEFAULT_C,
                 mode='cv', n_splits=DEFAULT_N_SPLITS, shuffle_labels=False,
                 return_weights=True):
    holdout = (mode == 'holdout')
    d = _prep(rng, spec, n_neurons, n_per_cell, base_filter, min_perf, sessions,
              holdout, None, window)
    if holdout:
        r = decode_holdout(d['X'], d['y'], d['Xte'], d['yte'], C=C,
                           shuffle_labels=shuffle_labels, rng=rng,
                           return_weights=return_weights)
    else:
        r = decode_fixed(d['X'], d['y'], C=C, n_splits=n_splits,
                         seed=int(rng.integers(1e9)), shuffle_labels=shuffle_labels,
                         rng=rng, return_weights=return_weights)
    r['neurons'] = d['neurons']
    r['n_sessions'] = len(d['eligible'])
    return r


def repeat_timecourse(rng, spec, n_neurons=DEFAULT_N_NEURONS, n_per_cell=20,
                      base_filter=None, min_perf=None, sessions=None, C=DEFAULT_C,
                      mode='cv', n_splits=DEFAULT_N_SPLITS, shuffle_labels=False):
    holdout = (mode == 'holdout')
    d = _prep(rng, spec, n_neurons, n_per_cell, base_filter, min_perf, sessions,
              holdout, None, None)
    if holdout:
        return decode_timecourse(d['X'], d['y'], C=C, mode='holdout',
                                 X3d_te=d['Xte'], y_te=d['yte'],
                                 shuffle_labels=shuffle_labels, rng=rng)
    return decode_timecourse(d['X'], d['y'], C=C, mode='cv', n_splits=n_splits,
                             seed=int(rng.integers(1e9)),
                             shuffle_labels=shuffle_labels, rng=rng)


def repeat_cross_temporal(rng, spec, n_neurons=DEFAULT_N_NEURONS, n_per_cell=20,
                          base_filter=None, min_perf=None, sessions=None,
                          C=DEFAULT_C, shuffle_labels=False):
    d = _prep(rng, spec, n_neurons, n_per_cell, base_filter, min_perf, sessions,
              True, None, None)
    return decode_cross_temporal(d['X'], d['y'], d['Xte'], d['yte'], C=C,
                                 shuffle_labels=shuffle_labels, rng=rng)


def repeat_cross_condition(rng, train_spec, test_spec, window,
                           n_neurons=DEFAULT_N_NEURONS, n_per_cell=20,
                           base_filter=None, min_perf=None, sessions=None,
                           C=DEFAULT_C, shuffle_labels=False, label_map=None,
                           mode='cv', n_splits=DEFAULT_N_SPLITS):
    """Train on one condition's pseudotrials, test on another's.

    Both specs are built from the SAME neurons and the same eligible sessions, so a
    session must satisfy the trial-count criterion for every cell of both specs.

    ``mode='cv'`` (default) mirrors the session-wise CD analysis: within-condition
    accuracy is k-fold CV on the train-condition pseudotrials, cross-condition accuracy
    fits all train pseudotrials and scores the test-condition pseudotrials.
    ``mode='holdout'`` instead reserves per-neuron disjoint real trials for the
    within-condition estimate (stricter, but needs twice the trials per cell).

    ``label_map`` optionally maps test-spec class names onto train-spec class names
    (default: match by position).
    """
    holdout = (mode == 'holdout')
    combined = {f'{k}@train': v for k, v in train_spec.items()}
    combined.update({f'{k}@test': v for k, v in test_spec.items()})
    elig = eligible_sessions(combined, n_per_cell, base_filter=base_filter,
                             sessions=sessions, min_perf=min_perf, holdout=holdout)
    if not elig:
        raise ValueError('no eligible sessions for the combined train/test spec')
    neurons = sample_neurons(n_neurons, elig, rng)

    dtr = build_pseudotrials(train_spec, n_per_cell, neurons, rng,
                             base_filter=base_filter, window=window, holdout=holdout)
    dte = build_pseudotrials(test_spec, n_per_cell, neurons, rng,
                             base_filter=base_filter, window=window)

    ytr = rng.permutation(dtr['y']) if shuffle_labels else dtr['y']
    if label_map is None:
        y_test = dte['y']                      # positional match
    else:
        lut = {dte['classes'].index(k): dtr['classes'].index(v)
               for k, v in label_map.items()}
        y_test = np.array([lut[v] for v in dte['y']])

    clf = make_clf(C).fit(dtr['X'], ytr)
    acc_cross = float(np.mean(clf.predict(dte['X']) == y_test))
    if holdout:
        acc_within = float(np.mean(clf.predict(dtr['Xte']) == dtr['yte']))
    else:
        acc_within = decode_fixed(dtr['X'], ytr, C=C, n_splits=n_splits,
                                  seed=int(rng.integers(1e9)),
                                  return_weights=False)['acc']
    acc_test_within = decode_fixed(dte['X'], y_test, C=C, n_splits=n_splits,
                                   seed=int(rng.integers(1e9)),
                                   return_weights=False)['acc']
    clf_te = make_clf(C).fit(dte['X'], y_test)
    w_tr, w_te = _weights(clf), _weights(clf_te)
    return dict(acc_within=acc_within, acc_cross=acc_cross,
                acc_test_within=acc_test_within,
                w_train=w_tr, w_test=w_te,
                angle=classifier_angle(w_tr, w_te),
                cos=cosine_similarity(w_tr, w_te),
                n_sessions=len(elig), neurons=neurons)


def run_repeats(fn, n_repeats=DEFAULT_N_REPEATS, n_jobs=-1, seed=0, **kw):
    """Run ``fn(rng, **kw)`` n_repeats times; returns the list of results."""
    return _run(fn, n_repeats, n_jobs, seed, **kw)


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def bootstrap_p(values, chance=0.5, tail='greater'):
    """P from the resampling distribution (paper's bootstrap test)."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return np.nan
    if tail == 'greater':
        k = np.sum(v <= chance)
    elif tail == 'less':
        k = np.sum(v >= chance)
    else:
        k = 2 * min(np.sum(v <= chance), np.sum(v >= chance))
    return float((k + 1) / (n + 1))


def perm_p(values, null_values, tail='greater'):
    """P of observed mean against a null distribution of resamples."""
    v, nv = np.asarray(values, float), np.asarray(null_values, float)
    m = np.nanmean(v)
    if tail == 'greater':
        k = np.sum(nv >= m)
    elif tail == 'less':
        k = np.sum(nv <= m)
    else:
        k = 2 * min(np.sum(nv >= m), np.sum(nv <= m))
    return float((k + 1) / (len(nv) + 1))


def ci(values, q=(2.5, 97.5), axis=0):
    return np.nanpercentile(np.asarray(values, float), q, axis=axis)


def summarize(values, chance=0.5):
    v = np.asarray(values, float)
    lo, hi = ci(v)
    return dict(mean=float(np.nanmean(v)), sd=float(np.nanstd(v)),
                lo=float(lo), hi=float(hi), n=int(np.sum(np.isfinite(v))),
                p=bootstrap_p(v, chance))


# ---------------------------------------------------------------------------
# 4.6 Single-neuron selectivity classes (Fig 2 CI / CE / CD)
# ---------------------------------------------------------------------------

def selectivity_indices(window=None, base_filter=None, refresh=False,
                        contexts=(1, 2), variable='choice'):
    """SI = 2*(AUC - 0.5) per neuron, per context, on a fixed window.

    Same definition as avc_analysis.identify_selective_cells (ROC of the
    time-averaged activity against the task variable), computed here directly from
    the compact cache so the 21 GB selectivity_data.pkl is not needed.
    """
    window = window or WINDOWS['choice']
    base_filter = base_filter if base_filter is not None else {'outcome': 1}
    key = (f'selectivity_{variable}_{window[0]}_{window[1]}_'
           f'{"".join(str(c) for c in contexts)}')

    def _build():
        m = load_manifest()
        bslice = slice(*frames_to_bins(window))
        out = {c: np.full(m['n_neurons_total'], np.nan) for c in contexts}
        n_tr = {c: np.zeros(m['n_neurons_total'], dtype=int) for c in contexts}
        for i, s in enumerate(m['sessions']):
            df = s['task_df']
            act = load_activity(i)
            g0, g1 = m['neuron_offsets'][i], m['neuron_offsets'][i + 1]
            for c in contexts:
                mask = _cell_mask(df, {'context': c}, base_filter)
                lab = df[variable].values[mask]
                if mask.sum() < 4 or len(np.unique(lab[~pd.isna(lab)])) < 2:
                    continue
                A = np.asarray(act[mask][:, bslice, :]).mean(axis=1)   # trials x neurons
                keep = ~pd.isna(lab)
                A, lab = A[keep], lab[keep].astype(float)
                si = np.full(A.shape[1], np.nan)
                for j in range(A.shape[1]):
                    x = A[:, j]
                    if np.all(x == x[0]):
                        si[j] = 0.0
                    else:
                        si[j] = 2 * (roc_auc_score(lab, x) - 0.5)
                out[c][g0:g1] = si
                n_tr[c][g0:g1] = len(lab)
        return dict(si={CONTEXT_NAMES[c]: out[c] for c in contexts},
                    n_trials={CONTEXT_NAMES[c]: n_tr[c] for c in contexts},
                    window=window, variable=variable, base_filter=base_filter)
    return cache(key, _build, refresh=refresh)


def classify_neurons(si_visual, si_audio, **kw):
    """Geometric CI / CE / CD classification (Figure_2_analysis_plots.ipynb)."""
    p = dict(SI_GEOM); p.update(kw)
    v, a = np.asarray(si_visual, float), np.asarray(si_audio, float)
    dist = np.abs(v - a) / np.sqrt(2)
    both_strong = (np.abs(v) > p['both_strong']) & (np.abs(a) > p['both_strong'])
    invariant = (dist < p['diagonal_tolerance']) & both_strong
    vis_only = (np.abs(v) > p['axis_threshold']) & (np.abs(a) < p['axis_tolerance'])
    aud_only = (np.abs(v) < p['axis_tolerance']) & (np.abs(a) > p['axis_threshold'])
    exclusive = vis_only | aud_only
    dependent = ((np.abs(v) > p['opposing_threshold']) &
                 (np.abs(a) > p['opposing_threshold']) & (np.sign(v) != np.sign(a)))
    return {'Context-Invariant': invariant, 'Context-Exclusive': exclusive,
            'Visual-Only': vis_only, 'Audio-Only': aud_only,
            'Context-Dependent': dependent}


def weight_mass_by_class(w, neurons, classification):
    """Fraction of total |w| carried by each single-neuron class (and per-neuron mean)."""
    w = np.abs(np.asarray(w, float))
    tot = w.sum()
    out = {}
    for name, mask in classification.items():
        sel = mask[neurons]
        out[name] = dict(frac_mass=float(w[sel].sum() / tot) if tot else np.nan,
                         frac_neurons=float(sel.mean()),
                         mean_abs_w=float(w[sel].mean()) if sel.any() else np.nan,
                         n=int(sel.sum()))
    return out


# ---------------------------------------------------------------------------
# 4.7 Controls
# ---------------------------------------------------------------------------

def repeat_error_generalization(rng, contexts=(1, 2), window=None,
                                n_neurons=DEFAULT_N_NEURONS, n_per_cell=10,
                                n_per_cell_err=6, min_perf=None, sessions=None,
                                C=DEFAULT_C, shuffle_labels=False):
    """Train a choice decoder on correct trials, test on ERROR trials.

    On correct unisensory trials choice and the relevant stimulus are deterministically
    coupled; on error trials they dissociate.  Accuracy is reported both against the
    animal's actual choice and against the stimulus-implied (correct) side; they sum
    to 1 by construction, so >0.5 for choice means the population codes the choice.
    """
    window = window or WINDOWS['choice']
    train_spec = {'Left':  [{'context': c, 'choice': 0} for c in contexts],
                  'Right': [{'context': c, 'choice': 1} for c in contexts]}
    test_spec = dict(train_spec)
    elig_tr = eligible_sessions(train_spec, n_per_cell, base_filter={'outcome': 1},
                                sessions=sessions, min_perf=min_perf)
    elig_te = eligible_sessions(test_spec, n_per_cell_err, base_filter={'outcome': 0},
                                sessions=sessions, min_perf=min_perf)
    elig = sorted(set(elig_tr) & set(elig_te))
    if not elig:
        raise ValueError('no sessions have enough correct AND error trials')
    neurons = sample_neurons(n_neurons, elig, rng)

    dtr = build_pseudotrials(train_spec, n_per_cell, neurons, rng,
                             base_filter={'outcome': 1}, window=window)
    dte = build_pseudotrials(test_spec, n_per_cell_err, neurons, rng,
                             base_filter={'outcome': 0}, window=window)
    ytr = rng.permutation(dtr['y']) if shuffle_labels else dtr['y']
    clf = make_clf(C).fit(dtr['X'], ytr)
    pred = clf.predict(dte['X'])
    acc_choice = float(np.mean(pred == dte['y']))
    acc_within = decode_fixed(dtr['X'], ytr, C=C, seed=int(rng.integers(1e9)),
                              return_weights=False)['acc']
    return dict(acc_within=acc_within,
                acc_error_choice=acc_choice,
                acc_error_stimulus=1.0 - acc_choice,
                n_sessions=len(elig))


def neuron_dropping_curve(spec, window, n_list=(50, 100, 250, 500, 1000, 2000, 5000),
                          n_repeats=20, n_per_cell=20, base_filter=None, min_perf=None,
                          C=DEFAULT_C, mode='cv', n_jobs=-1, seed=0):
    rows = []
    for n in n_list:
        res = run_repeats(repeat_fixed, n_repeats=n_repeats, n_jobs=n_jobs, seed=seed,
                          spec=spec, window=window, n_neurons=n, n_per_cell=n_per_cell,
                          base_filter=base_filter, min_perf=min_perf, C=C, mode=mode,
                          return_weights=False)
        accs = [r['acc'] for r in res]
        rows.append(dict(n_neurons=n, **summarize(accs)))
    return pd.DataFrame(rows)


def leave_one_session_out(spec, window, n_neurons=DEFAULT_N_NEURONS, n_repeats=20,
                          n_per_cell=20, base_filter=None, min_perf=None, C=DEFAULT_C,
                          mode='cv', n_jobs=-1, seed=0, by='session'):
    """Rebuild the pseudopopulation excluding each session (or mouse) in turn."""
    elig = eligible_sessions(spec, n_per_cell, base_filter=base_filter,
                             min_perf=min_perf, holdout=(mode == 'holdout'))
    m = load_manifest()
    if by == 'mouse':
        groups = {}
        for i in elig:
            groups.setdefault(m['sessions'][i]['mouse_id'], []).append(i)
    else:
        groups = {i: [i] for i in elig}
    rows = []
    for name, drop in groups.items():
        keep = [i for i in elig if i not in drop]
        res = run_repeats(repeat_fixed, n_repeats=n_repeats, n_jobs=n_jobs, seed=seed,
                          spec=spec, window=window, n_neurons=n_neurons,
                          n_per_cell=n_per_cell, base_filter=base_filter,
                          sessions=keep, min_perf=min_perf, C=C, mode=mode,
                          return_weights=False)
        rows.append(dict(dropped=name, n_kept=len(keep),
                         **summarize([r['acc'] for r in res])))
    return pd.DataFrame(rows)


def regularization_sweep(spec, window, C_list=(0.01, 0.1, 1.0, 10.0),
                         n_neurons=DEFAULT_N_NEURONS, n_repeats=20, n_per_cell=20,
                         base_filter=None, min_perf=None, mode='cv', n_jobs=-1, seed=0):
    rows = []
    for C in C_list:
        res = run_repeats(repeat_fixed, n_repeats=n_repeats, n_jobs=n_jobs, seed=seed,
                          spec=spec, window=window, n_neurons=n_neurons,
                          n_per_cell=n_per_cell, base_filter=base_filter,
                          min_perf=min_perf, C=C, mode=mode, return_weights=False)
        rows.append(dict(C=C, **summarize([r['acc'] for r in res])))
    return pd.DataFrame(rows)


def ablate_class(spec, window, classification, class_name, n_neurons=DEFAULT_N_NEURONS,
                 n_repeats=20, n_per_cell=20, base_filter=None, min_perf=None,
                 C=DEFAULT_C, mode='cv', n_jobs=-1, seed=0):
    """Decode after removing every neuron of a given single-neuron class."""
    mask = classification[class_name]
    keep_global = np.where(~mask)[0]

    def _fn(rng, **kw):
        elig = eligible_sessions(spec, n_per_cell, base_filter=base_filter,
                                 min_perf=min_perf, holdout=(mode == 'holdout'))
        pool = np.intersect1d(neurons_of(elig), keep_global)
        n = min(n_neurons, len(pool))
        neurons = np.sort(rng.choice(pool, size=n, replace=False))
        d = build_pseudotrials(spec, n_per_cell, neurons, rng, base_filter=base_filter,
                               window=window, holdout=(mode == 'holdout'))
        if mode == 'holdout':
            return decode_holdout(d['X'], d['y'], d['Xte'], d['yte'], C=C,
                                  return_weights=False)['acc']
        return decode_fixed(d['X'], d['y'], C=C, seed=int(rng.integers(1e9)),
                            return_weights=False)['acc']

    return np.array(_run(_fn, n_repeats, n_jobs, seed))


# ---------------------------------------------------------------------------
# 4.8 Plotting (house style: Arial 7 pt, no top/right spines, dpi 800)
# ---------------------------------------------------------------------------

def apply_style():
    import matplotlib as mpl
    from matplotlib import rcParams
    rcParams['font.family'] = 'Arial'
    rcParams['font.size'] = 7
    rcParams['axes.labelsize'] = 7
    rcParams['xtick.labelsize'] = 7
    rcParams['ytick.labelsize'] = 7
    rcParams['axes.spines.right'] = False
    rcParams['axes.spines.top'] = False
    rcParams['figure.dpi'] = 800
    rcParams['svg.fonttype'] = 'none'
    mpl.rcParams['pdf.fonttype'] = 42
    return rcParams


def save_fig(fig, name, fig_dir=FIG_DIR, dpi=800):
    os.makedirs(fig_dir, exist_ok=True)
    path = os.path.join(fig_dir, name if name.endswith('.svg') else f'{name}.svg')
    fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f'Saved {path}')
    return path


def epoch_axis(ax, bin_size=None, n_bins=None, labels=True):
    """X ticks matching the CD-analysis convention, in bin coordinates."""
    m = load_manifest()
    bin_size = bin_size or m['bin_size']
    n_bins = n_bins or m['n_bins']
    tick_frames = [0, 15, 30, 45, 60, 75, 90, 105, 120]
    tick_labels = ['Trial\nstart', '+1', '+2', '//', '-2', '-1',
                   'Turn\nonset', '+1', '+2']
    ax.set_xticks([f / bin_size for f in tick_frames])
    ax.set_xticklabels(tick_labels if labels else [], fontsize=5)
    for f in EPOCH_BOUNDS_FRAMES:
        ax.axvline(f / bin_size, color='gray', linestyle='--', alpha=0.5, linewidth=0.8)
    ax.set_xlim(0, n_bins)
    return ax


def plot_timecourse(ax, accs, color='k', label=None, chance=0.5, shuffled=None,
                    smooth=0):
    """accs: (n_repeats, n_bins).  Mean +/- 95% CI band, optional shuffled band."""
    from scipy.ndimage import gaussian_filter1d
    accs = np.asarray(accs, float)
    m = np.nanmean(accs, axis=0)
    lo, hi = ci(accs)
    if smooth:
        m, lo, hi = (gaussian_filter1d(a, smooth) for a in (m, lo, hi))
    x = np.arange(accs.shape[1])
    ax.plot(x, m, color=color, linewidth=1, label=label)
    ax.fill_between(x, lo, hi, color=color, alpha=0.25, linewidth=0)
    if shuffled is not None:
        s = np.asarray(shuffled, float)
        slo, shi = ci(s)
        ax.fill_between(x, slo, shi, color='0.6', alpha=0.4, linewidth=0,
                        label='shuffled')
    ax.axhline(chance, color='k', linestyle='--', linewidth=0.7, alpha=0.7)
    ax.set_ylabel('Decoding accuracy')
    epoch_axis(ax)
    return ax


def plot_cross_temporal(ax, M, vmin=0.4, vmax=1.0, cmap='viridis', cbar=True):
    m = load_manifest()
    im = ax.imshow(np.asarray(M), origin='lower', cmap=cmap, vmin=vmin, vmax=vmax,
                   extent=[0, m['n_bins'], 0, m['n_bins']], aspect='equal')
    for f in EPOCH_BOUNDS_FRAMES:
        ax.axvline(f / m['bin_size'], color='w', linestyle='--', linewidth=0.5, alpha=0.7)
        ax.axhline(f / m['bin_size'], color='w', linestyle='--', linewidth=0.5, alpha=0.7)
    ax.set_xlabel('Test time')
    ax.set_ylabel('Train time')
    if cbar:
        import matplotlib.pyplot as plt
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label('Accuracy', fontsize=6)
        cb.ax.tick_params(labelsize=5)
    return im


def plot_bars(ax, groups, values, chance=0.5, color='gray', points=None,
              ylabel='Decoding accuracy', ylim=(0, 1.05)):
    """values: list of arrays (one per group) -> bar of mean, error = 95% CI."""
    means = [np.nanmean(v) for v in values]
    los = [np.nanpercentile(v, 2.5) for v in values]
    his = [np.nanpercentile(v, 97.5) for v in values]
    err = np.vstack([np.array(means) - np.array(los), np.array(his) - np.array(means)])
    x = np.arange(len(groups))
    ax.bar(x, means, yerr=err, color=color, edgecolor='black', linewidth=0.5,
           capsize=2, alpha=0.85)
    if points is not None:
        for i, v in enumerate(points):
            ax.scatter(np.full(len(v), i) + np.random.normal(0, 0.05, len(v)), v,
                       s=2, color='k', alpha=0.4, linewidths=0)
    ax.axhline(chance, linestyle='--', color='k', linewidth=0.8, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=6)
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    return ax


# ---------------------------------------------------------------------------
# Convenience: standard condition specs
# ---------------------------------------------------------------------------

def choice_spec(contexts=(1, 2)):
    return {'Left':  [{'context': c, 'choice': 0} for c in contexts],
            'Right': [{'context': c, 'choice': 1} for c in contexts]}


def stim_spec(context, column, values):
    return {f'{column}={values[0]}': [{'context': context, column: values[0]}],
            f'{column}={values[1]}': [{'context': context, column: values[1]}]}


def outcome_spec(contexts=(1, 2), balance_choice=True):
    """Correct vs error.

    balance_choice=True  : one cell per (context, choice) -> fully balanced but needs
                           error trials of both choices in both contexts.
    balance_choice='pooled': one cell per choice, contexts pooled inside the cell
                           (many more usable sessions, still choice-balanced).
    balance_choice=False : one cell per context.
    """
    if balance_choice == 'pooled':
        return {'Incorrect': [{'context': list(contexts), 'choice': ch, 'outcome': 0}
                              for ch in (0, 1)],
                'Correct':   [{'context': list(contexts), 'choice': ch, 'outcome': 1}
                              for ch in (0, 1)]}
    if balance_choice:
        return {'Incorrect': [{'context': c, 'choice': ch, 'outcome': 0}
                              for c in contexts for ch in (0, 1)],
                'Correct':   [{'context': c, 'choice': ch, 'outcome': 1}
                              for c in contexts for ch in (0, 1)]}
    return {'Incorrect': [{'context': c, 'outcome': 0} for c in contexts],
            'Correct':   [{'context': c, 'outcome': 1} for c in contexts]}



# ---------------------------------------------------------------------------
# Session-wise coding direction (comparison target for the pseudopopulation)
# ---------------------------------------------------------------------------

def _cd_vector(A, y):
    """Coding direction exactly as CodingDirectionAnalyzer._compute_coding_direction."""
    a0, a1 = A[y == 0], A[y == 1]
    denom = np.sqrt(a0.var(axis=0) + a1.var(axis=0))
    denom[denom == 0] = 1.0
    cd = (a1.mean(axis=0) - a0.mean(axis=0)) / denom
    cd = np.nan_to_num(cd)
    n = np.abs(cd).sum()
    return cd / (n if n else 1.0)


def _cd_fit_score(A_tr, y_tr, A_te, y_te):
    cd = _cd_vector(A_tr, y_tr)
    ptr, pte = A_tr @ cd, A_te @ cd
    m0, m1 = ptr[y_tr == 0].mean(), ptr[y_tr == 1].mean()
    thr, sign = (m0 + m1) / 2, (1 if m1 >= m0 else -1)
    pred = np.where(sign * pte > sign * thr, 1, 0)
    return float(np.mean(pred == y_te))


def session_cd(variable='choice', window=None, contexts=(1, 2), base_filter=None,
               n_splits=5, seed=42, refresh=False):
    """Per-session coding-direction decoding (within-context CV + cross-context).

    Reimplements Figure_2_analysis_plots.ipynb's CodingDirectionAnalyzer (CV version)
    on the compact cache, so the session-wise numbers are directly comparable with the
    pseudopopulation classifier on identical trials, epochs and windows.
    """
    window = window or WINDOWS['choice' if variable == 'choice' else 'outcome']
    base_filter = {} if base_filter is None else base_filter
    key = (f'session_cd_{variable}_{window[0]}_{window[1]}'
           f'_{"cor" if base_filter.get("outcome") == 1 else "all"}')

    def _build():
        m = load_manifest()
        bslice = slice(*frames_to_bins(window))
        rows = []
        for i, s in enumerate(m['sessions']):
            df = s['task_df']
            act = load_activity(i)
            data = {}
            ok = True
            for c in contexts:
                mask = _cell_mask(df, {'context': c}, base_filter)
                lab = df[variable].values[mask]
                keep = ~pd.isna(lab)
                lab = lab[keep].astype(int)
                if len(np.unique(lab)) < 2 or len(lab) < n_splits * 2:
                    ok = False
                    break
                A = np.asarray(act[mask][:, bslice, :]).mean(axis=1)[keep]
                data[c] = (A, lab)
            if not ok:
                continue
            row = dict(session_idx=i, mouse_id=s['mouse_id'], date=s['date'],
                       n_neurons=s['n_neurons'])
            for ctr in contexts:
                A_tr, y_tr = data[ctr]
                for cte in contexts:
                    A_te, y_te = data[cte]
                    if ctr == cte:
                        cv = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                             random_state=seed)
                        accs = [_cd_fit_score(A_tr[tr], y_tr[tr], A_tr[te], y_tr[te])
                                for tr, te in cv.split(A_tr, y_tr)]
                        row[f'acc_{ctr}_{cte}'] = float(np.mean(accs))
                    else:
                        row[f'acc_{ctr}_{cte}'] = _cd_fit_score(A_tr, y_tr, A_te, y_te)
            rows.append(row)
        return pd.DataFrame(rows)
    return cache(key, _build, refresh=refresh)


# ---------------------------------------------------------------------------
# Angle between two condition-specific classifiers, resolved in time
# ---------------------------------------------------------------------------

def repeat_angle_timecourse(rng, spec_a, spec_b, n_neurons=DEFAULT_N_NEURONS,
                            n_per_cell=20, base_filter=None, min_perf=None,
                            sessions=None, C=DEFAULT_C, shuffle_labels=False):
    """Fit a classifier per condition at every time bin; return angles and transfer.

    Returns dict with per-bin arrays: angle (deg), cos, acc_a (held-out within A),
    acc_b, acc_ab (train A -> test B) and acc_ba.
    """
    combined = {f'{k}@a': v for k, v in spec_a.items()}
    combined.update({f'{k}@b': v for k, v in spec_b.items()})
    elig = eligible_sessions(combined, n_per_cell, base_filter=base_filter,
                             sessions=sessions, min_perf=min_perf, holdout=True)
    if not elig:
        raise ValueError('no eligible sessions for the combined spec')
    neurons = sample_neurons(n_neurons, elig, rng)
    da = build_pseudotrials(spec_a, n_per_cell, neurons, rng, base_filter=base_filter,
                            holdout=True)
    db = build_pseudotrials(spec_b, n_per_cell, neurons, rng, base_filter=base_filter,
                            holdout=True)
    ya = rng.permutation(da['y']) if shuffle_labels else da['y']
    yb = rng.permutation(db['y']) if shuffle_labels else db['y']

    n_bins = da['X'].shape[1]
    out = {k: np.full(n_bins, np.nan) for k in
           ('angle', 'cos', 'acc_a', 'acc_b', 'acc_ab', 'acc_ba')}
    for t in range(n_bins):
        ca = make_clf(C).fit(da['X'][:, t, :], ya)
        cb = make_clf(C).fit(db['X'][:, t, :], yb)
        wa, wb = _weights(ca), _weights(cb)
        out['angle'][t] = classifier_angle(wa, wb)
        out['cos'][t] = cosine_similarity(wa, wb)
        out['acc_a'][t] = np.mean(ca.predict(da['Xte'][:, t, :]) == da['yte'])
        out['acc_b'][t] = np.mean(cb.predict(db['Xte'][:, t, :]) == db['yte'])
        out['acc_ab'][t] = np.mean(ca.predict(db['Xte'][:, t, :]) == db['yte'])
        out['acc_ba'][t] = np.mean(cb.predict(da['Xte'][:, t, :]) == da['yte'])
    return out



__all__ = [n for n in dir() if not n.startswith('_')]
