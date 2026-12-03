"""
prestim_analysis.py
===================
Helpers for the pre-stimulus context-ramping analysis (AVC task).

Loads the stimulus-onset-locked caches written by
:mod:`prestim.build_stim_locked_cache`, joins the per-neuron GLM labels used in
Figure 3, and computes per-neuron and population pre-stimulus measures.

No plotting side effects at import.

Scope
-----
Every analysis here filters to **unisensory** trials (``context in (1, 2)``).
Congruent trials (``context == 0``) are cached but never analysed.

Never baseline a trial on the previous trial's frames
(``DataLoader.normalize_activity_previous_trial``) — that is exactly the signal
being measured.  Use session-wide normalisation (:func:`normalize_session`) or
the stored ``z_dff``.
"""

from __future__ import annotations

import os
import pickle
import sys

import numpy as np
import pandas as pd

_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
_GLM_DIR = os.path.dirname(_MODULE_DIR)
if _GLM_DIR not in sys.path:
    sys.path.insert(0, _GLM_DIR)

from core.session_pipeline import BASE_DATA_PATH  # noqa: E402
from prestim.build_stim_locked_cache import (  # noqa: E402
    AVAILABLE_SIGNALS, FRAME_RATE, MOVEMENT_CHANNELS, TRIALS_FNAME,
    WINDOWS_FNAME)

# ── Constants shared with Figure 3 ───────────────────────────────────────────

#: Raw lesion groups merged into functional categories.  Must stay byte-for-byte
#: identical to ``Figure_3_analysis_plots.ipynb`` cell 0 / cell 3.
MERGE_GROUPS = {
    'Kinematics': ['position_only', 'velocity'],
    'Audio':      ['audio_context', 'audio_stim'],
    'Visual':     ['visual_context', 'visual_stim'],
    'Choice':     ['choice_spatial', 'turn_onset'],
    'Outcome':    ['outcome'],
}
MERGE_ORDER = ['Kinematics', 'Audio', 'Visual', 'Choice', 'Outcome']
RESP_THRESHOLD = 0.1

#: Paper thresholds on |CPI|.
CI_THRESHOLD = 0.1   # context-invariant  : |CPI| <  0.1
CD_THRESHOLD = 0.8   # context-dependent  : |CPI| >= 0.8

VISUAL, AUDIO = 1, 2
UNISENSORY = (VISUAL, AUDIO)

#: Materialised neuron table (quick path / cross-check).
NEURON_CSV = os.path.join(_GLM_DIR, 'analysis', 'split_coupling_neurons.csv')
CICD_CSV = os.path.join(_GLM_DIR, 'analysis', 'notebooks',
                        'cicd_candidate_scores.csv')

RESULTS_SUMMARY_CSV = os.path.join(_MODULE_DIR, 'results_summary.csv')


# ═════════════════════════════════════════════════════════════════════════════
# 4.1  Loading
# ═════════════════════════════════════════════════════════════════════════════

def cache_paths(mouse_ID, date, root=None):
    """Return ``(npz_path, csv_path)`` for a session's stimulus-locked cache."""
    root = root or BASE_DATA_PATH
    d = os.path.join(root, mouse_ID, date)
    return os.path.join(d, WINDOWS_FNAME), os.path.join(d, TRIALS_FNAME)


def has_cache(mouse_ID, date, root=None):
    """True if both cache files exist for a session."""
    npz, csv = cache_paths(mouse_ID, date, root)
    return os.path.exists(npz) and os.path.exists(csv)


def load_session_cache(mouse_ID, date, root=None, signal=None, mmap=None):
    """
    Load one session's stimulus-locked cache.

    Only the neural signal(s) actually asked for are read into memory.  The
    ``.npz`` archives are ~380 MB per session (two signals), so passing
    ``signal='dff'`` roughly halves the footprint.  Note ``np.load``'s
    ``mmap_mode`` does **not** apply to ``.npz`` archives — they are zip
    containers and are always decompressed into RAM — so selective loading is
    the only way to keep the footprint down.

    Parameters
    ----------
    mouse_ID, date : str
        Session identifiers.
    root : str, optional
        Cache root.  Defaults to ``BASE_DATA_PATH``.
    signal : {'dff', 'deconv', 'z_dff'}, optional
        Load only this neural signal and expose it as ``arrays['neural']``
        (it is also present under its own name).  If omitted, every cached
        neural signal is loaded.
    mmap : ignored
        Accepted for backwards compatibility only; see note above.

    Returns
    -------
    arrays : dict
        The requested neural signal(s), ``'movement'``, ``'t'``, ``'valid'``,
        plus scalar metadata (``frame_rate``, ``pre``, ``post``, ``n_neurons``,
        ``movement_channels``).
    trials_df : pandas.DataFrame
        One row per trial, same order as the array rows, with ``mouse_ID``,
        ``date`` and ``session_id`` columns added.

    Raises
    ------
    FileNotFoundError
        If the cache has not been built for this session.
    """
    npz_path, csv_path = cache_paths(mouse_ID, date, root)
    if not (os.path.exists(npz_path) and os.path.exists(csv_path)):
        raise FileNotFoundError(
            f'no stimulus-locked cache for {mouse_ID}/{date}. Build it with:\n'
            f'  python -m prestim.build_stim_locked_cache --task avc '
            f'--mouse-id {mouse_ID} --date {date}')

    z = np.load(npz_path, allow_pickle=False)
    skip = set()
    if signal is not None:
        if signal not in z.files:
            raise KeyError(f'{signal!r} not in cache {npz_path} '
                           f'(has {sorted(z.files)})')
        skip = {s for s in AVAILABLE_SIGNALS if s != signal and s in z.files}
    arrays = {k: z[k] for k in z.files if k not in skip}
    for k in ('pre', 'post', 'n_neurons'):
        if k in arrays:
            arrays[k] = int(arrays[k])
    for k in ('frame_rate', 'inferred_frame_rate'):
        if k in arrays:
            arrays[k] = float(arrays[k])
    for k in ('movement_channels', 'signals'):
        if k in arrays:
            arrays[k] = [str(s) for s in np.atleast_1d(arrays[k])]
    for k in ('mouse_ID', 'date'):
        if k in arrays:
            arrays[k] = str(arrays[k])
    arrays['t'] = np.asarray(arrays['t'], dtype=float)
    arrays['valid'] = np.asarray(arrays['valid'], dtype=bool)

    if signal is not None:
        arrays['neural'] = arrays[signal]

    trials_df = pd.read_csv(csv_path)
    trials_df['mouse_ID'] = mouse_ID
    trials_df['date'] = date
    trials_df['session_id'] = f'{mouse_ID}_{date}'

    if len(trials_df) != arrays['valid'].shape[0]:
        raise ValueError(
            f'{mouse_ID}/{date}: trial table has {len(trials_df)} rows but '
            f'arrays have {arrays["valid"].shape[0]} — cache is inconsistent')

    return arrays, trials_df


def load_all(session_registry, signal='dff', root=None, mmap=True,
             neuron_df=None, verbose=True):
    """
    Load every session in a registry that has a cache.

    Parameters
    ----------
    session_registry : dict
        ``{mouse_ID: [date, ...]}``.
    signal : str, default 'dff'
        Neural signal to expose as ``session['neural']``.
    root : str, optional
        Cache root.  Defaults to ``BASE_DATA_PATH``.
    mmap : ignored
        Accepted for backwards compatibility; see :func:`load_session_cache`.
    neuron_df : pandas.DataFrame, optional
        Per-neuron label table (see :func:`build_neuron_df` /
        :func:`load_neuron_labels`).  If given, labels are attached to each
        session via :func:`attach_neuron_labels`.
    verbose : bool, default True
        Print a per-session line.

    Returns
    -------
    list of dict
        One dict per session with keys ``mouse_ID``, ``date``, ``session_id``,
        ``arrays``, ``trials``, ``neural``, ``t``, ``valid``, ``n_neurons`` and
        (if ``neuron_df`` was given) ``labels``.
    missing : list of tuple
        ``(mouse_ID, date)`` pairs with no cache.
    """
    sessions, missing = [], []
    for mouse_ID, dates in session_registry.items():
        for date in dates:
            if not has_cache(mouse_ID, date, root):
                missing.append((mouse_ID, date))
                continue
            arrays, trials = load_session_cache(mouse_ID, date, root=root,
                                                signal=signal, mmap=mmap)
            s = dict(mouse_ID=mouse_ID, date=date,
                     session_id=f'{mouse_ID}_{date}',
                     arrays=arrays, trials=trials, signal=signal,
                     neural=arrays['neural'], t=arrays['t'],
                     valid=arrays['valid'],
                     n_neurons=arrays['neural'].shape[2])
            if neuron_df is not None:
                attach_neuron_labels(s, neuron_df)
            sessions.append(s)
            if verbose:
                n_uni = trials.query('valid and context in @UNISENSORY').shape[0]
                print(f'  {mouse_ID}/{date}  n_neurons={s["n_neurons"]:5d}  '
                      f'n_valid_uni={n_uni:4d}')
    if verbose:
        print(f'Loaded {len(sessions)} sessions ({len(missing)} missing cache)')
    return sessions, missing


def attach_neuron_labels(session, neuron_df):
    """
    Attach the per-neuron label rows for one session, ordered by ``neuron_idx``.

    ``neuron_idx`` indexes the **column** of ``neural['dff']``, i.e. the third
    axis of the cache arrays, so the returned table is aligned row-for-column
    with the cache.

    Parameters
    ----------
    session : dict
        A session dict from :func:`load_all` (mutated in place).
    neuron_df : pandas.DataFrame
        Table with ``mouse_ID``, ``date``, ``neuron_idx`` columns.

    Returns
    -------
    pandas.DataFrame
        The session's label rows, sorted by ``neuron_idx``.

    Raises
    ------
    AssertionError
        If the number of labelled neurons does not match the cache, or the
        ``neuron_idx`` values are not exactly ``0 .. n_neurons-1``.
    """
    sub = neuron_df[(neuron_df['mouse_ID'] == session['mouse_ID']) &
                    (neuron_df['date'] == session['date'])]
    sub = sub.sort_values('neuron_idx').reset_index(drop=True)
    n_cache = session['n_neurons']
    assert len(sub) == n_cache, (
        f'{session["session_id"]}: {len(sub)} labelled neurons but cache has '
        f'{n_cache}')
    assert int(sub['neuron_idx'].max()) + 1 == n_cache, (
        f'{session["session_id"]}: max(neuron_idx)+1 = '
        f'{int(sub["neuron_idx"].max()) + 1} != n_neurons {n_cache}')
    assert np.array_equal(sub['neuron_idx'].to_numpy(), np.arange(n_cache)), (
        f'{session["session_id"]}: neuron_idx is not 0..n-1')
    session['labels'] = sub
    return sub


def normalize_session(activity, valid=None, mode='zscore'):
    """
    Normalise a session's cached activity per neuron using session-wide stats.

    Never baseline on a per-trial pre-stimulus window — see module docstring.

    Parameters
    ----------
    activity : ndarray, shape (n_trials, n_frames, n_neurons)
    valid : ndarray of bool, shape (n_trials,), optional
        Restrict the statistics to valid trials.
    mode : {'zscore', 'center', 'none'}
        ``'zscore'`` subtracts the session mean and divides by the session SD;
        ``'center'`` subtracts the mean only.

    Returns
    -------
    ndarray, float32
        Same shape as ``activity``.
    n : int
        Number of frames contributing to the statistics, per neuron.
    """
    if mode == 'none':
        return np.asarray(activity, dtype=np.float32), int(np.isfinite(
            np.asarray(activity[:, :, 0])).sum())
    a = np.asarray(activity, dtype=np.float32)
    src = a[valid] if valid is not None else a
    flat = src.reshape(-1, src.shape[2])
    mu = np.nanmean(flat, axis=0)
    n = int(np.isfinite(flat[:, 0]).sum())
    out = a - mu
    if mode == 'zscore':
        sd = np.nanstd(flat, axis=0)
        sd = np.where(sd > 0, sd, np.nan)
        out = out / sd
    return out.astype(np.float32), n


# ═════════════════════════════════════════════════════════════════════════════
# 4.2  Neuron labels — reuse the Figure 3 pipeline, do not refit
# ═════════════════════════════════════════════════════════════════════════════

def load_sessions(sessions_dict, model_dir='GLM_uni_results', prefix='glm_uni',
                  base_path=None, verbose=True):
    """
    Load full + lesion GLM results for a given model.

    Lifted verbatim from ``Figure_3_analysis_plots.ipynb`` cell 3 so that class
    labels here are the ones used in Figure 3.

    Parameters
    ----------
    sessions_dict : dict
        ``{mouse_ID: [date, ...]}``.
    model_dir : str, default 'GLM_uni_results'
        Sub-directory under the session folder.
    prefix : str, default 'glm_uni'
        File-name prefix (``{prefix}_full.pkl``, ``{prefix}_lesion_all.pkl``).
    base_path : str, optional
        Defaults to ``BASE_DATA_PATH``.
    verbose : bool, default True

    Returns
    -------
    list of dict
        ``{mouse_ID, date, full_res, lesion_res}`` per session found on disk.
    """
    base_path = base_path or BASE_DATA_PATH
    sessions = []
    for mouse_ID, dates in sessions_dict.items():
        for date in dates:
            res_dir = os.path.join(base_path, mouse_ID, date, model_dir)
            full_path = os.path.join(res_dir, f'{prefix}_full.pkl')
            lesion_path = os.path.join(res_dir, f'{prefix}_lesion_all.pkl')
            if not os.path.exists(full_path):
                continue
            with open(full_path, 'rb') as f:
                full_res = pickle.load(f)
            lesion_res = None
            if os.path.exists(lesion_path):
                with open(lesion_path, 'rb') as f:
                    lesion_res = pickle.load(f)
            n = full_res['test_frac_dev'].shape[0]
            sessions.append(dict(mouse_ID=mouse_ID, date=date,
                                 full_res=full_res, lesion_res=lesion_res))
            if verbose:
                tag = '+ lesion' if lesion_res else '  no lesion'
                print(f'  {mouse_ID}/{date}  n={n:5d}  {tag}')
    if verbose:
        print(f'Loaded {len(sessions)} sessions')
    return sessions


def build_neuron_df(sessions, resp_threshold=RESP_THRESHOLD, mixed_margin=0.9,
                    verbose=True):
    """
    Build the per-neuron DataFrame with FDE, per-context FDE and lesion deltas.

    Lifted verbatim from ``Figure_3_analysis_plots.ipynb`` cell 3 (same
    ``MERGE_GROUPS``, same ``RESP_THRESHOLD``, same merged-category dominant
    group logic) so that class labels are byte-for-byte those of Figure 3.

    Note the real result keys differ from the README: the full model stores
    ``test_frac_dev`` (not ``fde``) and ``test_frac_dev_per_ctx`` (a dict keyed
    by context); the lesion result stores ``groups`` and ``delta_frac_dev``.

    Parameters
    ----------
    sessions : list of dict
        Output of :func:`load_sessions`.
    resp_threshold : float, default 0.1
        Full-model FDE above which a neuron counts as task-responsive.
    mixed_margin : float, default 0.9
        Runner-up / dominant ratio above which a neuron is called ``Mixed``.
    verbose : bool, default True

    Returns
    -------
    pandas.DataFrame
        Indexed by ``neuron_uid`` (``{mouse_ID}_{date}_n{neuron_idx}``).
    """
    rows = []
    for s in sessions:
        mouse_ID, date = s['mouse_ID'], s['date']
        full_res, lesion_res = s['full_res'], s['lesion_res']
        n = len(full_res['test_frac_dev'])
        base = {
            'mouse_ID':        [mouse_ID] * n,
            'date':            [date] * n,
            'neuron_idx':      np.arange(n),
            'test_frac_dev':   full_res['test_frac_dev'],
            'cv_frac_dev':     full_res.get('cv_frac_dev', np.full(n, np.nan)),
            'test_r2':         full_res.get('test_trial_avg_r2', np.full(n, np.nan)),
            'frac_dev_cg':     full_res['test_frac_dev_per_ctx'].get(0, np.zeros(n)),
            'frac_dev_visual': full_res['test_frac_dev_per_ctx'].get(1, np.zeros(n)),
            'frac_dev_audio':  full_res['test_frac_dev_per_ctx'].get(2, np.zeros(n)),
        }
        df_s = pd.DataFrame(base)
        if lesion_res is not None:
            for grp in lesion_res['groups']:
                df_s[f'delta_fd_{grp}'] = lesion_res['delta_frac_dev'].get(
                    grp, np.full(n, np.nan))
                df_s[f'delta_r2_{grp}'] = lesion_res['delta_r2'].get(
                    grp, np.full(n, np.nan))
        rows.append(df_s)

    df = pd.concat(rows, ignore_index=True)
    df['neuron_uid'] = (df['mouse_ID'] + '_' + df['date'] + '_n'
                        + df['neuron_idx'].astype(str))
    df = df.set_index('neuron_uid')
    df['is_responsive'] = df['test_frac_dev'] > resp_threshold

    # ── Dominant group classification at MERGED category level ────────────────
    # Summing sub-groups first prevents false "mixed" labels when a neuron's
    # top two raw groups both belong to the same merged category
    # (e.g. position_only + velocity are both Kinematics).
    delta_cols = [c for c in df.columns if c.startswith('delta_fd_')]
    if delta_cols:
        dc_raw = df[delta_cols].clip(lower=0)

        dc_merged = pd.DataFrame(index=df.index)
        for merged_name, src_groups in MERGE_GROUPS.items():
            src_cols = [f'delta_fd_{g}' for g in src_groups
                        if f'delta_fd_{g}' in dc_raw.columns]
            dc_merged[merged_name] = (dc_raw[src_cols].sum(axis=1)
                                      if src_cols else 0.0)

        df['dominant_group'] = dc_merged.idxmax(axis=1)
        df['dominant_delta'] = dc_merged.max(axis=1)

        _dm = dc_merged.to_numpy().copy()
        _dm[np.arange(len(_dm)), dc_merged.values.argmax(axis=1)] = 0.0
        df['runner_up_group'] = pd.Series(
            dc_merged.columns[_dm.argmax(axis=1)], index=df.index)
        df['runner_up_delta'] = _dm.max(axis=1)

        with np.errstate(divide='ignore', invalid='ignore'):
            df['mixedness'] = np.where(
                df['dominant_delta'] > 0,
                df['runner_up_delta'] / df['dominant_delta'], 0.0)

        df['is_mixed'] = df['mixedness'] >= mixed_margin
        df['neuron_class'] = np.where(
            ~df['is_responsive'] | (df['dominant_delta'] <= 0), 'unclassified',
            np.where(df['is_mixed'], 'Mixed', df['dominant_group']))

    df['cg_advantage'] = (
        df['frac_dev_cg'] - df[['frac_dev_visual', 'frac_dev_audio']].max(axis=1))
    df['vis_aud_ci'] = (
        (df['frac_dev_visual'] - df['frac_dev_audio']) /
        (df['frac_dev_visual'] + df['frac_dev_audio'] + 1e-8))

    if verbose:
        n_resp = df['is_responsive'].sum()
        print(f'{len(df):,} neurons total | {n_resp:,} responsive '
              f'({n_resp / len(df) * 100:.1f}%)')
    return df


def add_derived_labels(df, ci_threshold=CI_THRESHOLD, cd_threshold=CD_THRESHOLD):
    """
    Add ``abs_cpi``, ``is_CI``, ``is_CD`` and ``preferred_context``.

    ``preferred_context`` is the primary definition used throughout:
    1 (Visual) if ``vis_aud_ci > 0`` else 2 (Audio).

    Parameters
    ----------
    df : pandas.DataFrame
        Must contain ``vis_aud_ci`` and ``is_responsive``.
    ci_threshold, cd_threshold : float
        |CPI| cutoffs for context-invariant / context-dependent.

    Returns
    -------
    pandas.DataFrame
        The same frame, mutated in place and returned for chaining.
    """
    df['abs_cpi'] = df['vis_aud_ci'].abs()
    df['is_CI'] = df['is_responsive'] & (df['abs_cpi'] < ci_threshold)
    df['is_CD'] = df['is_responsive'] & (df['abs_cpi'] >= cd_threshold)
    df['preferred_context'] = np.where(df['vis_aud_ci'] > 0, VISUAL, AUDIO)
    df['nonpreferred_context'] = np.where(df['vis_aud_ci'] > 0, AUDIO, VISUAL)
    return df


def load_neuron_labels(path=NEURON_CSV, ci_threshold=CI_THRESHOLD,
                       cd_threshold=CD_THRESHOLD):
    """
    Quick path: load the materialised per-neuron table.

    Parameters
    ----------
    path : str
        Path to ``split_coupling_neurons.csv``.
    ci_threshold, cd_threshold : float
        Passed to :func:`add_derived_labels`.

    Returns
    -------
    pandas.DataFrame
        With ``neuron_uid`` as a column and derived labels added.
    """
    cols = ['neuron_uid', 'mouse_ID', 'date', 'neuron_idx', 'merged_class',
            'is_responsive', 'vis_aud_ci', 'abs_cpi', 'fde_base']
    df = pd.read_csv(path, usecols=cols)
    return add_derived_labels(df, ci_threshold, cd_threshold)


def check_label_sanity(df, class_col='merged_class', verbose=True):
    """
    Assert the CPI/class join is not scrambled.

    Among ``Visual``-class neurons ~82% should have ``vis_aud_ci > 0``; among
    ``Audio``-class neurons ~92% should have ``vis_aud_ci < 0``.  Wildly
    different numbers mean the join is wrong.

    Parameters
    ----------
    df : pandas.DataFrame
        Neuron table with ``vis_aud_ci`` and a class column.
    class_col : str, default 'merged_class'
    verbose : bool, default True

    Returns
    -------
    dict
        ``{'visual_frac_pos', 'audio_frac_neg', 'n_visual', 'n_audio'}``.

    Raises
    ------
    AssertionError
        If either fraction falls below 0.6.
    """
    vis = df[df[class_col].str.lower() == 'visual']
    aud = df[df[class_col].str.lower() == 'audio']
    out = {
        'n_visual': len(vis), 'n_audio': len(aud),
        'visual_frac_pos': float((vis['vis_aud_ci'] > 0).mean()),
        'audio_frac_neg': float((aud['vis_aud_ci'] < 0).mean()),
    }
    if verbose:
        print(f'  Visual-class neurons: n={out["n_visual"]:,}  '
              f'frac CPI>0 = {out["visual_frac_pos"]:.3f}  (expect ~0.82)')
        print(f'  Audio-class  neurons: n={out["n_audio"]:,}  '
              f'frac CPI<0 = {out["audio_frac_neg"]:.3f}  (expect ~0.92)')
    assert out['visual_frac_pos'] > 0.6, (
        f'Visual-class neurons: only {out["visual_frac_pos"]:.2f} have CPI>0 — '
        'the label join is wrong')
    assert out['audio_frac_neg'] > 0.6, (
        f'Audio-class neurons: only {out["audio_frac_neg"]:.2f} have CPI<0 — '
        'the label join is wrong')
    return out


# ═════════════════════════════════════════════════════════════════════════════
# Cache QC (notebook section 1)
# ═════════════════════════════════════════════════════════════════════════════

def window_index(t, lo, hi):
    """
    Boolean mask for the half-open time window ``[lo, hi)`` of ``t``.

    Parameters
    ----------
    t : ndarray
        Time vector in seconds relative to stimulus onset.
    lo, hi : float
        Window edges in seconds.

    Returns
    -------
    ndarray of bool
    """
    return (t >= lo) & (t < hi)


def qc_session(mouse_ID, date, root=None, signal='dff'):
    """
    Quality-control statistics for one session's stimulus-locked cache.

    Checks that (a) the time base is exactly centred on stimulus onset,
    (b) enough trials survive the contiguity requirement, (c) ``y_position``
    crosses the 50 threshold that *defines* ``sound_onset`` exactly at ``t = 0``
    — a decisive alignment test — and (d) mean activity rises after ``t = 0``.

    Parameters
    ----------
    mouse_ID, date : str
    root : str, optional
    signal : str, default 'dff'

    Returns
    -------
    dict
        QC scalars plus the arrays needed for the QC figure.
    """
    arrays, trials = load_session_cache(mouse_ID, date, root=root,
                                        signal=signal, mmap=False)
    t = arrays['t']
    pre = arrays['pre']
    valid = arrays['valid'].copy()
    act = arrays['neural']
    mv = arrays['movement']
    chans = arrays.get('movement_channels', MOVEMENT_CHANNELS)
    ch = {c: i for i, c in enumerate(chans)}

    uni = trials['context'].isin(UNISENSORY).to_numpy()
    use = valid & uni

    # Population mean over neurons then over trials.
    pop = np.nanmean(act[use], axis=2)                 # (n_use, n_frames)
    pop_mean = np.nanmean(pop, axis=0)
    pop_sem = np.nanstd(pop, axis=0) / np.sqrt(max(pop.shape[0], 1))

    pre_m = np.nanmean(pop_mean[window_index(t, -1.0, 0.0)])
    post_m = np.nanmean(pop_mean[window_index(t, 0.0, 1.0)])

    y = mv[use][:, :, ch['y_position']]
    y_mean = np.nanmean(y, axis=0)

    # sound_onset := first frame with y_position > 50, so frame `pre` must be
    # the first frame above 50 on essentially every trial.
    frac_above_at0 = float(np.nanmean(y[:, pre] > 50))
    frac_below_before = float(np.nanmean(y[:, pre - 1] <= 50))

    per_ctx = {}
    for c in UNISENSORY:
        m = valid & (trials['context'].to_numpy() == c)
        if m.sum():
            p = np.nanmean(act[m], axis=2)
            per_ctx[c] = dict(n=int(m.sum()), mean=np.nanmean(p, axis=0),
                              sem=np.nanstd(p, axis=0) / np.sqrt(m.sum()))

    return {
        'mouse_ID': mouse_ID, 'date': date, 'session_id': f'{mouse_ID}_{date}',
        'signal': signal,
        'n_trials': len(trials), 'n_valid': int(valid.sum()),
        'frac_valid': float(valid.mean()),
        'n_valid_uni': int(use.sum()), 'n_neurons': act.shape[2],
        't': t, 'pre': pre, 't_at_pre': float(t[pre]),
        'frame_rate': arrays.get('frame_rate'),
        'inferred_frame_rate': arrays.get('inferred_frame_rate'),
        'pop_mean': pop_mean, 'pop_sem': pop_sem,
        'pre_mean_1s': float(pre_m), 'post_mean_1s': float(post_m),
        'post_minus_pre': float(post_m - pre_m),
        'y_mean': y_mean,
        'frac_y_above50_at_t0': frac_above_at0,
        'frac_y_below50_before_t0': frac_below_before,
        'sound_onset': trials['sound_onset'].to_numpy(),
        'n_prev_frames_used': trials.loc[valid, 'n_prev_frames_used'].to_numpy(),
        'per_ctx': per_ctx,
        'trials': trials,
    }


# ═════════════════════════════════════════════════════════════════════════════
# 7  Statistics
# ═════════════════════════════════════════════════════════════════════════════

def paired_permutation_test(a, b=None, n_perm=10000, seed=0, alternative='two-sided'):
    """
    Two-sided paired permutation test on the mean of ``a - b``.

    Signs of the paired differences are flipped at random; the null is that the
    difference distribution is symmetric about zero.  This is the paper's and
    Bassi's convention for across-session comparisons.

    Parameters
    ----------
    a : array-like
        First condition, or the paired differences if ``b`` is None.
    b : array-like, optional
        Second condition, same length as ``a``.
    n_perm : int, default 10000
    seed : int, default 0
    alternative : {'two-sided', 'greater', 'less'}

    Returns
    -------
    dict
        ``{'stat', 'p', 'n', 'ci_low', 'ci_high', 'null_mean', 'null_sd'}``
        where ``stat`` is the observed mean difference and the CI is the
        bootstrap 95% CI of that mean.
    """
    d = np.asarray(a, dtype=float)
    if b is not None:
        d = d - np.asarray(b, dtype=float)
    d = d[np.isfinite(d)]
    n = d.size
    if n < 2:
        return dict(stat=np.nan, p=np.nan, n=n, ci_low=np.nan, ci_high=np.nan,
                    null_mean=np.nan, null_sd=np.nan)

    rng = np.random.default_rng(seed)
    obs = float(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    null = (signs * d).mean(axis=1)

    if alternative == 'two-sided':
        p = (np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1)
    elif alternative == 'greater':
        p = (np.sum(null >= obs) + 1) / (n_perm + 1)
    else:
        p = (np.sum(null <= obs) + 1) / (n_perm + 1)

    boot = rng.choice(d, size=(n_perm, n), replace=True).mean(axis=1)
    return dict(stat=obs, p=float(p), n=n,
                ci_low=float(np.percentile(boot, 2.5)),
                ci_high=float(np.percentile(boot, 97.5)),
                null_mean=float(null.mean()), null_sd=float(null.std()))


def unpaired_permutation_test(a, b, n_perm=10000, seed=0):
    """
    Two-sided unpaired permutation test on the difference of means.

    Parameters
    ----------
    a, b : array-like
    n_perm : int, default 10000
    seed : int, default 0

    Returns
    -------
    dict
        ``{'stat', 'p', 'n_a', 'n_b', 'ci_low', 'ci_high'}``.
    """
    a = np.asarray(a, dtype=float); a = a[np.isfinite(a)]
    b = np.asarray(b, dtype=float); b = b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return dict(stat=np.nan, p=np.nan, n_a=a.size, n_b=b.size,
                    ci_low=np.nan, ci_high=np.nan)
    rng = np.random.default_rng(seed)
    obs = float(a.mean() - b.mean())
    pooled = np.concatenate([a, b])
    na = a.size
    null = np.empty(n_perm)
    for i in range(n_perm):
        perm = rng.permutation(pooled)
        null[i] = perm[:na].mean() - perm[na:].mean()
    p = (np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1)
    boot = np.array([rng.choice(a, na, replace=True).mean()
                     - rng.choice(b, b.size, replace=True).mean()
                     for _ in range(min(n_perm, 2000))])
    return dict(stat=obs, p=float(p), n_a=na, n_b=b.size,
                ci_low=float(np.percentile(boot, 2.5)),
                ci_high=float(np.percentile(boot, 97.5)))


def p_to_stars(p):
    """Return ``'****'/'***'/'**'/'*'`` or ``'p = {p:.3f}'`` (Figure 3 convention)."""
    if not np.isfinite(p):
        return 'n/a'
    if p < 0.0001:
        return '****'
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return f'p = {p:.3f}'


def bonferroni(pvals):
    """Bonferroni-corrected p-values, clipped at 1."""
    p = np.asarray(pvals, dtype=float)
    return np.clip(p * np.sum(np.isfinite(p)), 0, 1)


# ═════════════════════════════════════════════════════════════════════════════
# 4.3  Per-neuron pre-stimulus measures
# ═════════════════════════════════════════════════════════════════════════════

#: Analysis windows in seconds, relative to stimulus onset.
WIN_PRE_1S = (-1.0, 0.0)
WIN_PRE_300MS = (-0.3, 0.0)     # Bassi's pre window
WIN_PRE_500MS = (-0.5, 0.0)     # calcium-decay-robust slope window
WIN_POST_1S = (0.0, 1.0)
WIN_RAMP_EARLY = (-1.0, -0.67)
WIN_RAMP_LATE = (-0.33, 0.0)


def _win_mean(trace, t, win):
    """nanmean of ``trace`` (..., n_frames, ...) over a time window on axis 0."""
    m = window_index(t, *win)
    return np.nanmean(trace[m], axis=0)


def _ols_slope(trace, t, win):
    """
    OLS slope of ``trace`` against time over ``win``, in units per second.

    Parameters
    ----------
    trace : ndarray, shape (n_frames, n_neurons)
    t : ndarray, shape (n_frames,)
    win : tuple of float

    Returns
    -------
    ndarray, shape (n_neurons,)
    """
    m = window_index(t, *win)
    tt = t[m]
    yy = trace[m]
    tc = tt - tt.mean()
    denom = np.sum(tc ** 2)
    if denom <= 0 or tt.size < 2:
        return np.full(yy.shape[1], np.nan)
    return (tc[:, None] * (yy - np.nanmean(yy, axis=0))).sum(axis=0) / denom


def trial_mask(session, contexts=UNISENSORY, require_valid=True, extra=None):
    """
    Boolean trial mask for a session.

    Parameters
    ----------
    session : dict
    contexts : sequence of int, default (1, 2)
        Contexts to keep.  Congruent (0) is never analysed.
    require_valid : bool, default True
    extra : ndarray of bool, optional
        Additional mask ANDed in.

    Returns
    -------
    ndarray of bool, shape (n_trials,)
    """
    tr = session['trials']
    m = tr['context'].isin(contexts).to_numpy()
    if require_valid:
        m &= session['valid']
    if extra is not None:
        m &= np.asarray(extra, dtype=bool)
    return m


def per_neuron_measures(session, contexts=UNISENSORY, extra_mask=None,
                        smi_correct_only=True, n_boot=1000, seed=0,
                        compute_smi=True):
    """
    Per-neuron × per-context pre-stimulus measures (spec §4.3).

    All measures are computed on the trial-averaged trace, which for means and
    for the OLS slope is identical to averaging the per-trial values.

    Parameters
    ----------
    session : dict
        Session dict from :func:`load_all`.
    contexts : sequence of int, default (1, 2)
    extra_mask : ndarray of bool, optional
        Extra trial mask (e.g. a balanced subsample).
    smi_correct_only : bool, default True
        Restrict the sound-modulation index to correct trials, as in Bassi.
    n_boot : int, default 1000
        Shuffles for the SMI significance test.
    seed : int, default 0
    compute_smi : bool, default True
        Set False to skip the (slower) SMI bootstrap.

    Returns
    -------
    pandas.DataFrame
        One row per neuron × context, with ``n_trials`` per row.
    """
    t = session['t']
    act = session['neural']
    tr = session['trials']
    rng = np.random.default_rng(seed)

    rows = []
    for c in contexts:
        m = trial_mask(session, [c], extra=extra_mask)
        n_tr = int(m.sum())
        if n_tr == 0:
            continue
        mean_trace = np.nanmean(act[m], axis=0)            # (n_frames, n_neur)

        d = {
            'mouse_ID': session['mouse_ID'], 'date': session['date'],
            'session_id': session['session_id'],
            'neuron_idx': np.arange(act.shape[2]),
            'context': c, 'n_trials': n_tr,
            'pre_mean_1s':     _win_mean(mean_trace, t, WIN_PRE_1S),
            'pre_mean_300ms':  _win_mean(mean_trace, t, WIN_PRE_300MS),
            'post_mean_1s':    _win_mean(mean_trace, t, WIN_POST_1S),
            'pre_slope':       _ols_slope(mean_trace, t, WIN_PRE_1S),
            'pre_slope_500ms': _ols_slope(mean_trace, t, WIN_PRE_500MS),
            'pre_ramp_diff':  (_win_mean(mean_trace, t, WIN_RAMP_LATE)
                               - _win_mean(mean_trace, t, WIN_RAMP_EARLY)),
        }

        if compute_smi:
            m_smi = m.copy()
            if smi_correct_only:
                m_smi &= (tr['outcome'].to_numpy() == 1)
            d.update(_smi_with_null(act, t, m_smi, n_boot, rng))
            d['n_trials_smi'] = int(m_smi.sum())

        rows.append(pd.DataFrame(d))

    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def _smi_with_null(act, t, mask, n_boot, rng):
    """
    Bassi's sound modulation index and its shuffle null.

    ``SMI = (R_post - R_pre) / (R_post + R_pre)`` with ``R_pre`` over [-0.3, 0)
    and ``R_post`` over (0, +1].  Significance: shuffle the pre/post labels
    ``n_boot`` times; a neuron is modulated if the true SMI falls outside the
    2.5-97.5 percentile of the null **and** ``|SMI| > 0.1``.

    Returns
    -------
    dict of ndarray
        ``SMI``, ``SMI_lo``, ``SMI_hi``, ``SMI_sig``.
    """
    n_neur = act.shape[2]
    nan = np.full(n_neur, np.nan)
    if mask.sum() < 3:
        return dict(SMI=nan, SMI_lo=nan, SMI_hi=nan,
                    SMI_sig=np.zeros(n_neur, dtype=bool))

    pre_m = window_index(t, *WIN_PRE_300MS)
    post_m = window_index(t, 0.0, 1.0 + 1e-9) & (t > 0)   # (0, +1]
    sub = act[mask]
    pre_tr = np.nanmean(sub[:, pre_m, :], axis=1).astype(np.float64)
    post_tr = np.nanmean(sub[:, post_m, :], axis=1).astype(np.float64)

    tot_pre, tot_post = pre_tr.sum(0), post_tr.sum(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        smi = (tot_post - tot_pre) / (tot_post + tot_pre)

    # Swap pre/post labels on a random subset of trials, n_boot times.
    n_tr = pre_tr.shape[0]
    swap = (rng.random((n_boot, n_tr)) < 0.5).astype(np.float64)
    s_pre, s_post = swap @ pre_tr, swap @ post_tr
    shuf_pre = tot_pre - s_pre + s_post
    shuf_post = tot_post - s_post + s_pre
    with np.errstate(divide='ignore', invalid='ignore'):
        null = (shuf_post - shuf_pre) / (shuf_post + shuf_pre)

    lo = np.nanpercentile(null, 2.5, axis=0)
    hi = np.nanpercentile(null, 97.5, axis=0)
    sig = ((smi < lo) | (smi > hi)) & (np.abs(smi) > 0.1)
    return dict(SMI=smi, SMI_lo=lo, SMI_hi=hi, SMI_sig=np.nan_to_num(sig).astype(bool))


def compute_cei(measures, labels, value='pre_mean_300ms'):
    """
    Context Engagement Index — the direct analog of Bassi's Eq. 3 (spec §4.3).

    ``CEI = (R_pref,pre - R_nonpref,pre) / (R_pref,pre + R_nonpref,pre)``

    dF/F can be negative, so the ratio is undefined when the denominator is
    non-positive; those neurons get ``CEI = NaN``.  The plain difference
    ``pref - nonpref`` is always returned as ``pref_minus_nonpref`` and is the
    primary effect size.

    Parameters
    ----------
    measures : pandas.DataFrame
        Output of :func:`per_neuron_measures` (neuron × context rows).
    labels : pandas.DataFrame
        Neuron table carrying ``preferred_context`` (see
        :func:`add_derived_labels`).
    value : str, default 'pre_mean_300ms'
        Which measure to build the index from.

    Returns
    -------
    pandas.DataFrame
        One row per neuron, with ``pref``, ``nonpref``, ``pref_minus_nonpref``,
        ``CEI``, ``n_trials_pref``, ``n_trials_nonpref``, plus label columns.
    """
    keys = ['mouse_ID', 'date', 'neuron_idx']
    lab_cols = [c for c in ['merged_class', 'neuron_class', 'dominant_group',
                            'is_responsive', 'vis_aud_ci', 'abs_cpi', 'is_CI',
                            'is_CD', 'preferred_context', 'fde_base']
                if c in labels.columns]
    lab = labels[keys + lab_cols].copy()

    m = measures.merge(lab, on=keys, how='inner', validate='many_to_one')
    m['is_pref'] = m['context'] == m['preferred_context']

    wide = m.pivot_table(index=keys + lab_cols, columns='is_pref',
                         values=[value, 'n_trials'], observed=True)
    wide.columns = [f'{a}_{"pref" if b else "nonpref"}' for a, b in wide.columns]
    wide = wide.reset_index()

    # A neuron only has both sides when its session has trials in both contexts.
    for side in ('pref', 'nonpref'):
        for base in (value, 'n_trials'):
            if f'{base}_{side}' not in wide.columns:
                wide[f'{base}_{side}'] = np.nan

    pref = wide[f'{value}_pref']
    nonpref = wide[f'{value}_nonpref']
    wide['pref'] = pref
    wide['nonpref'] = nonpref
    wide['pref_minus_nonpref'] = pref - nonpref
    denom = pref + nonpref
    with np.errstate(divide='ignore', invalid='ignore'):
        wide['CEI'] = np.where(denom > 0, (pref - nonpref) / denom, np.nan)
    wide['n_trials_pref'] = wide.get('n_trials_pref')
    wide['n_trials_nonpref'] = wide.get('n_trials_nonpref')
    wide['measure'] = value
    return wide


# ═════════════════════════════════════════════════════════════════════════════
# 4.4  Trial balancing
# ═════════════════════════════════════════════════════════════════════════════

#: Default nuisance variables equalised across contexts.
#: ``frames_to_stim`` is the number of frames from trial start to stimulus
#: onset.  Stimulus onset is a *position* landmark (maze y = 50) shared by both
#: contexts, so this is a running-speed variable — and it differs between
#: contexts, which shifts the trial-onset transient within the pre-stimulus
#: window.  It must be balanced or covaried, not ignored.
BALANCE_ON = ('outcome', 'prev_outcome', 'choice')
BALANCE_ON_FULL = ('outcome', 'prev_outcome', 'choice', 'frames_to_stim_bin')


def add_covariates(trials_df, n_speed_bins=3):
    """
    Add derived nuisance covariates used by the balancing and the mixed models.

    Adds
    ----
    frames_to_stim : int
        ``sound_onset`` — frames from trial start to stimulus onset (maze
        position 50).  A running-speed proxy, and a context-correlated one.
    t_from_trial_start : float
        ``frames_to_stim / FRAME_RATE``, seconds.
    frames_to_stim_bin : int
        Within-session tertile (or ``n_speed_bins``-tile) of ``frames_to_stim``.

    Parameters
    ----------
    trials_df : pandas.DataFrame
    n_speed_bins : int, default 3

    Returns
    -------
    pandas.DataFrame
        Copy with the extra columns.
    """
    df = trials_df.copy()
    df['frames_to_stim'] = df['sound_onset']
    df['t_from_trial_start'] = df['sound_onset'] / FRAME_RATE
    try:
        df['frames_to_stim_bin'] = pd.qcut(
            df['frames_to_stim'], n_speed_bins, labels=False, duplicates='drop')
    except (ValueError, IndexError):
        df['frames_to_stim_bin'] = 0
    df['frames_to_stim_bin'] = df['frames_to_stim_bin'].fillna(-1).astype(int)
    return df


def balance_trials(trials_df, on=BALANCE_ON, group='context',
                   groups=UNISENSORY, n_repeats=50, seed=0, mask=None):
    """
    Subsample trials to equalise counts across contexts within nuisance strata.

    Within each stratum defined by ``on``, the number of trials taken from each
    context is the stratum's smallest per-context count, sampled without
    replacement.  Repeating ``n_repeats`` times and averaging the downstream
    statistic is the same approach the paper's decoding analyses use.

    Parameters
    ----------
    trials_df : pandas.DataFrame
        Must contain ``group`` and every column in ``on``.
    on : sequence of str, default ('outcome', 'prev_outcome', 'choice')
        Nuisance variables to match on.  Rows with NaN in any of them are
        dropped (``prev_outcome`` is NaN on non-contiguous trials).
    group : str, default 'context'
    groups : sequence, default (1, 2)
    n_repeats : int, default 50
    seed : int, default 0
    mask : ndarray of bool, optional
        Restrict to these rows first (positional, over ``trials_df``).

    Returns
    -------
    list of ndarray
        ``n_repeats`` arrays of positional indices into ``trials_df``.
    info : dict
        ``{'n_per_repeat', 'n_strata', 'n_dropped_nan', 'n_available'}``.
    """
    df = trials_df.reset_index(drop=True)
    pos = np.arange(len(df))
    keep = df[group].isin(groups).to_numpy()
    if mask is not None:
        keep &= np.asarray(mask, dtype=bool)
    on = [c for c in on if c in df.columns]
    n_before = int(keep.sum())
    if on:
        keep &= df[on].notna().all(axis=1).to_numpy()
    n_dropped = n_before - int(keep.sum())

    sub = df[keep]
    sub_pos = pos[keep]
    rng = np.random.default_rng(seed)

    strata = (sub.groupby(list(on), observed=True).indices if on
              else {(): np.arange(len(sub))})

    repeats = []
    for _ in range(n_repeats):
        picks = []
        for _, idx in strata.items():
            g = sub[group].to_numpy()[idx]
            per = [idx[g == gg] for gg in groups]
            k = min(len(p) for p in per)
            if k == 0:
                continue
            for p in per:
                picks.append(rng.choice(p, size=k, replace=False))
        repeats.append(np.sort(sub_pos[np.concatenate(picks)])
                       if picks else np.array([], dtype=int))

    info = {'n_per_repeat': int(np.mean([len(r) for r in repeats])) if repeats else 0,
            'n_strata': len(strata), 'n_dropped_nan': n_dropped,
            'n_available': int(keep.sum())}
    return repeats, info


# ═════════════════════════════════════════════════════════════════════════════
# 4.5  Population / context-axis analysis
# ═════════════════════════════════════════════════════════════════════════════

def _window_population(session, win, mask, standardize=True):
    """
    Trial × neuron matrix of window-averaged activity.

    Per-neuron normalisation uses **session-wide** statistics (spec §2.3) — never
    a per-trial pre-stimulus baseline.

    Parameters
    ----------
    session : dict
    win : tuple of float
    mask : ndarray of bool
    standardize : bool, default True
        z-score each neuron by its session-wide mean/SD over all valid frames.

    Returns
    -------
    ndarray, shape (mask.sum(), n_neurons)
    """
    t = session['t']
    act = session['neural']
    wm = window_index(t, *win)
    X = np.nanmean(act[mask][:, wm, :], axis=1).astype(np.float64)
    if standardize:
        ref = act[session['valid']]
        mu = np.nanmean(ref.reshape(-1, ref.shape[2]), axis=0)
        sd = np.nanstd(ref.reshape(-1, ref.shape[2]), axis=0)
        sd = np.where(sd > 0, sd, np.nan)
        X = (X - mu) / sd
    return X


def _unit(v):
    """Normalise a vector to unit length (returns zeros if the norm is 0)."""
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _cv_folds(labels, n_folds, rng):
    """Stratified fold assignment (array of fold index per sample)."""
    fold = np.empty(len(labels), dtype=int)
    for lab in np.unique(labels):
        idx = np.where(labels == lab)[0]
        idx = rng.permutation(idx)
        fold[idx] = np.arange(len(idx)) % n_folds
    return fold


def context_axis_cv(session, win=WIN_PRE_300MS, n_folds=4, seed=0,
                    neuron_mask=None, extra_mask=None, standardize=True):
    """
    Cross-validated context axis (spec §4.5.1, Bassi §0.11).

    ``w`` is the unit-normalised difference between the mean pre-stimulus
    population vector on visual and on audio trials.  It is fitted on 3 folds
    and applied to the held-out fold; held-out projections are concatenated so
    that every trial's projection comes from an axis it did not contribute to.

    Parameters
    ----------
    session : dict
    win : tuple of float, default (-0.3, 0.0)
    n_folds : int, default 4
    seed : int, default 0
    neuron_mask : ndarray of bool, optional
        Restrict the axis to a neuron subset.
    extra_mask : ndarray of bool, optional
        Restrict to a trial subset.
    standardize : bool, default True

    Returns
    -------
    dict
        ``proj`` (held-out projection per used trial), ``trial_index``
        (positional indices into ``session['trials']``), ``context``, ``w``
        (fold-averaged unit axis over the selected neurons), ``w_full``
        (expanded to all neurons, zeros elsewhere), ``n_trials``, ``n_neurons``,
        ``auc`` (context separation of the held-out projections).
    """
    m = trial_mask(session, UNISENSORY, extra=extra_mask)
    tr = session['trials']
    ctx = tr['context'].to_numpy()[m]
    idx = np.where(m)[0]
    if len(np.unique(ctx)) < 2:
        return None

    X = _window_population(session, win, m, standardize=standardize)
    if neuron_mask is not None:
        X = X[:, np.asarray(neuron_mask, dtype=bool)]
    X = np.nan_to_num(X, nan=0.0)

    rng = np.random.default_rng(seed)
    fold = _cv_folds(ctx, n_folds, rng)
    proj = np.full(len(ctx), np.nan)
    ws = []
    for f in range(n_folds):
        tr_i, te_i = fold != f, fold == f
        if te_i.sum() == 0:
            continue
        a = X[tr_i & (ctx == VISUAL)].mean(axis=0)
        b = X[tr_i & (ctx == AUDIO)].mean(axis=0)
        w = _unit(a - b)
        ws.append(w)
        proj[te_i] = X[te_i] @ w

    w_mean = _unit(np.mean(ws, axis=0)) if ws else None
    w_full = np.zeros(session['n_neurons'])
    if neuron_mask is not None:
        w_full[np.asarray(neuron_mask, dtype=bool)] = w_mean
    else:
        w_full = w_mean

    return dict(proj=proj, trial_index=idx, context=ctx, w=w_mean,
                w_full=w_full, n_trials=len(ctx), n_neurons=X.shape[1],
                auc=_auc(proj, ctx == VISUAL))


def stimulus_axes_cv(session, pre_win=WIN_PRE_300MS, post_win=WIN_POST_1S,
                     n_folds=4, seed=0, extra_mask=None, standardize=True):
    """
    Cross-validated per-context stimulus axes (spec §4.5.2).

    The visual-stimulus axis is the mean post-stimulus population vector on
    visual trials minus the mean pre-stimulus vector on visual trials; the
    audio axis is defined analogously.  Same 4-fold scheme as
    :func:`context_axis_cv`.

    Returns
    -------
    dict
        ``proj[c]`` — held-out post-stimulus projection of every used trial onto
        context ``c``'s stimulus axis; ``w[c]`` — fold-averaged axis;
        ``trial_index``; ``context``; ``n_trials``.
    """
    m = trial_mask(session, UNISENSORY, extra=extra_mask)
    ctx = session['trials']['context'].to_numpy()[m]
    idx = np.where(m)[0]
    if len(np.unique(ctx)) < 2:
        return None

    Xpre = np.nan_to_num(_window_population(session, pre_win, m, standardize))
    Xpost = np.nan_to_num(_window_population(session, post_win, m, standardize))

    rng = np.random.default_rng(seed)
    fold = _cv_folds(ctx, n_folds, rng)

    proj = {c: np.full(len(ctx), np.nan) for c in UNISENSORY}
    ws = {c: [] for c in UNISENSORY}
    for f in range(n_folds):
        tr_i, te_i = fold != f, fold == f
        if te_i.sum() == 0:
            continue
        for c in UNISENSORY:
            sel = tr_i & (ctx == c)
            if sel.sum() < 2:
                continue
            w = _unit(Xpost[sel].mean(axis=0) - Xpre[sel].mean(axis=0))
            ws[c].append(w)
            proj[c][te_i] = Xpost[te_i] @ w

    w_mean = {c: (_unit(np.mean(ws[c], axis=0)) if ws[c] else None)
              for c in UNISENSORY}
    return dict(proj=proj, w=w_mean, trial_index=idx, context=ctx,
                n_trials=len(ctx))


def _auc(scores, labels):
    """Area under the ROC curve; NaN-safe, returns NaN if a class is empty."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    if y.sum() == 0 or (~y).sum() == 0:
        return np.nan
    order = np.argsort(s)
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    n1, n0 = y.sum(), (~y).sum()
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def test_a_gain(session, ctx_axis=None, stim_axes=None, seed=0, **kw):
    """
    Test A — does the pre-stimulus context state predict the sensory response?

    Correlates each trial's held-out pre-stimulus **context** projection with
    its held-out post-stimulus projection onto the *matching* stimulus axis
    (the axis of the context that trial was in) and onto the *non-matching*
    axis.  Selective filtering predicts positive for matching and negative for
    non-matching (Bassi Fig 3f-g).

    The context projection is signed so that positive = "toward this trial's own
    context", making matching / non-matching comparable across contexts.

    Returns
    -------
    pandas.DataFrame
        One row per trial: ``session_id``, ``trial_index``, ``context``,
        ``ctx_proj``, ``match_proj``, ``nonmatch_proj``.
    """
    ctx_axis = ctx_axis or context_axis_cv(session, seed=seed, **kw)
    stim_axes = stim_axes or stimulus_axes_cv(session, seed=seed, **kw)
    if ctx_axis is None or stim_axes is None:
        return pd.DataFrame()
    if not np.array_equal(ctx_axis['trial_index'], stim_axes['trial_index']):
        raise ValueError('context and stimulus axes used different trials')

    ctx = ctx_axis['context']
    sign = np.where(ctx == VISUAL, 1.0, -1.0)   # w points visual-minus-audio
    match = np.where(ctx == VISUAL, stim_axes['proj'][VISUAL],
                     stim_axes['proj'][AUDIO])
    nonmatch = np.where(ctx == VISUAL, stim_axes['proj'][AUDIO],
                        stim_axes['proj'][VISUAL])
    return pd.DataFrame({
        'session_id': session['session_id'],
        'mouse_ID': session['mouse_ID'],
        'trial_index': ctx_axis['trial_index'],
        'context': ctx,
        'ctx_proj': ctx_axis['proj'] * sign,
        'match_proj': match,
        'nonmatch_proj': nonmatch,
    })


def test_b_behaviour(session, ctx_axis=None, n_bins=5, seed=0, **kw):
    """
    Test B — does the pre-stimulus context state predict accuracy *within block*?

    The between-block version of this comparison is confounded with context; the
    within-block version is the claim (Bassi Fig 3h analog).  The projection is
    therefore z-scored **within each block** before binning.

    Returns
    -------
    pandas.DataFrame
        One row per trial: ``ctx_proj_z`` (within-block z-score), ``bin``,
        ``outcome``, ``block_id``, ``trial_in_block``, ``context``.
    """
    ctx_axis = ctx_axis or context_axis_cv(session, seed=seed, **kw)
    if ctx_axis is None:
        return pd.DataFrame()
    tr = session['trials'].iloc[ctx_axis['trial_index']].reset_index(drop=True)
    ctx = ctx_axis['context']
    sign = np.where(ctx == VISUAL, 1.0, -1.0)

    df = pd.DataFrame({
        'session_id': session['session_id'], 'mouse_ID': session['mouse_ID'],
        'trial_index': ctx_axis['trial_index'], 'context': ctx,
        'block_id': tr['block_id'].to_numpy(),
        'trial_in_block': tr['trial_in_block'].to_numpy(),
        'outcome': tr['outcome'].to_numpy(),
        'ctx_proj': ctx_axis['proj'] * sign,
    })
    df['ctx_proj_z'] = df.groupby('block_id')['ctx_proj'].transform(
        lambda s: (s - s.mean()) / s.std() if s.std() > 0 else s * 0.0)
    ok = df['ctx_proj_z'].notna()
    df['bin'] = np.nan
    if ok.sum() >= n_bins:
        df.loc[ok, 'bin'] = pd.qcut(df.loc[ok, 'ctx_proj_z'], n_bins,
                                    labels=False, duplicates='drop')
    return df


def test_c_weights(session, ctx_axis=None, seed=0, **kw):
    """
    Test C — which neurons carry the context axis?

    Returns the per-neuron ``|weight|`` in ``w`` joined to the neuron labels, so
    it can be compared by ``merged_class`` and by CI/CD.  Predictions: sensory >
    non-sensory, CD > CI (Bassi Fig 3e analog).

    Returns
    -------
    pandas.DataFrame
        One row per neuron: ``abs_weight``, ``weight``, plus label columns.
    """
    ctx_axis = ctx_axis or context_axis_cv(session, seed=seed, **kw)
    if ctx_axis is None or ctx_axis['w_full'] is None:
        return pd.DataFrame()
    w = np.asarray(ctx_axis['w_full'])
    out = pd.DataFrame({
        'session_id': session['session_id'], 'mouse_ID': session['mouse_ID'],
        'date': session['date'], 'neuron_idx': np.arange(len(w)),
        'weight': w, 'abs_weight': np.abs(w),
    })
    if 'labels' in session:
        lab = session['labels']
        cols = [c for c in ['merged_class', 'is_responsive', 'vis_aud_ci',
                            'abs_cpi', 'is_CI', 'is_CD', 'preferred_context']
                if c in lab.columns]
        out = out.merge(lab[['neuron_idx'] + cols], on='neuron_idx', how='left')
    return out


def decode_context_prestim(session, neuron_mask=None, win=WIN_PRE_300MS,
                           n_repeats=50, n_match=None, seed=0, n_folds=5,
                           extra_mask=None, shuffle=False,
                           block_shuffle=False, standardize=True):
    """
    Test D — decode block context from **pre-stimulus population activity alone**.

    Cross-validated linear SVM, with random n-matched neuron subsampling so that
    populations of different sizes are comparable.

    Parameters
    ----------
    session : dict
    neuron_mask : ndarray of bool, optional
        Population to decode from (default: all neurons).
    win : tuple of float, default (-0.3, 0.0)
    n_repeats : int, default 50
        Random neuron subsamples.
    n_match : int, optional
        Neurons per subsample.  Default: all neurons in ``neuron_mask``.
    seed : int, default 0
    n_folds : int, default 5
    extra_mask : ndarray of bool, optional
    shuffle : bool, default False
        Shuffled-label null.
    block_shuffle : bool, default False
        Block-label-shuffle-within-session-time null: block *identities* are
        permuted while the temporal block structure is kept, so the null retains
        the autocorrelation that a plain label shuffle destroys (spec §6.3).
    standardize : bool, default True

    Returns
    -------
    dict
        ``acc`` (mean over repeats), ``acc_sem``, ``accs``, ``n_neurons``,
        ``n_trials``, ``n_repeats``.
    """
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC

    def _empty(n_trials, n_neurons=0):
        return dict(acc=np.nan, acc_sem=np.nan, accs=np.array([]),
                    n_neurons=n_neurons, n_trials=int(n_trials), n_repeats=0)

    def _n_splits(labels_):
        """Folds are limited by the SMALLEST class, not the largest."""
        _, counts = np.unique(labels_, return_counts=True)
        return int(min(n_folds, counts.min())) if counts.size >= 2 else 0

    m = trial_mask(session, UNISENSORY, extra=extra_mask)
    tr = session['trials']
    y = tr['context'].to_numpy()[m]
    if _n_splits(y) < 2:
        return _empty(m.sum())

    rng = np.random.default_rng(seed)
    y_true = y.copy()
    blocks = tr['block_id'].to_numpy()[m]
    block_ctx = {int(b): int(tr.loc[tr['block_id'] == b, 'context'].iloc[0])
                 for b in np.unique(blocks)}

    X = np.nan_to_num(_window_population(session, win, m, standardize))
    pool = (np.where(np.asarray(neuron_mask, dtype=bool))[0]
            if neuron_mask is not None else np.arange(X.shape[1]))
    if len(pool) == 0:
        return _empty(len(y))
    k = min(n_match or len(pool), len(pool))

    accs = []
    for r in range(n_repeats):
        # Nulls are redrawn on every repeat.  With only ~4 unisensory blocks a
        # single fixed block permutation is degenerate (it can even reproduce
        # the true labels), so the null must be resampled per repeat.
        if block_shuffle:
            uniq = np.array(sorted(block_ctx))
            lut = dict(zip(uniq, rng.permutation([block_ctx[b] for b in uniq])))
            y = np.array([lut[b] for b in blocks])
        elif shuffle:
            y = rng.permutation(y_true)

        ns = _n_splits(y)
        if ns < 2:
            continue

        sel = rng.choice(pool, size=k, replace=False)
        Xr = X[:, sel]
        skf = StratifiedKFold(n_splits=ns, shuffle=True, random_state=seed + r)
        fold_acc = []
        for tr_i, te_i in skf.split(Xr, y):
            clf = make_pipeline(StandardScaler(),
                                LinearSVC(C=1.0, dual='auto', max_iter=5000))
            clf.fit(Xr[tr_i], y[tr_i])
            fold_acc.append(float((clf.predict(Xr[te_i]) == y[te_i]).mean()))
        accs.append(np.mean(fold_acc))

    accs = np.array(accs)
    if accs.size == 0:
        return _empty(len(y_true), n_neurons=k)
    # n_repeats is what actually ran — a block-shuffle draw that collapses to one
    # class is skipped, so this can be below the requested count.
    return dict(acc=float(accs.mean()), acc_sem=float(accs.std() / np.sqrt(len(accs))),
                accs=accs, n_neurons=k, n_trials=len(y_true), n_repeats=len(accs))


# ═════════════════════════════════════════════════════════════════════════════
# 4.6  Emergence after a block switch
# ═════════════════════════════════════════════════════════════════════════════

#: ``trial_in_block`` bin edges (right-open), spec §4.6.
BLOCK_BINS = [(0, 5), (5, 10), (10, 20), (20, 40), (40, 10 ** 6)]
BLOCK_BIN_LABELS = ['0-4', '5-9', '10-19', '20-39', '40+']


def block_position_bin(trial_in_block):
    """Map ``trial_in_block`` to a :data:`BLOCK_BINS` index."""
    x = np.asarray(trial_in_block)
    out = np.full(x.shape, -1, dtype=int)
    for i, (lo, hi) in enumerate(BLOCK_BINS):
        out[(x >= lo) & (x < hi)] = i
    return out


def emergence_after_switch(session, labels=None, n_repeats=20, seed=0,
                           decode=True):
    """
    Split trials by position in block and recompute the effect in each bin (§4.6).

    Reports (a) the per-neuron preferred-minus-non-preferred pre-stimulus
    difference and (b) pre-stimulus context decoding accuracy, per bin.

    A signal that **grows** over the first ~10-20 trials of a block reflects
    context *inference*; one that is flat and present from trial 0 is more
    likely a slow state variable.  This function does not assume either.

    Returns
    -------
    pandas.DataFrame
        One row per bin: ``bin``, ``bin_label``, ``n_trials``, ``pref_minus_nonpref``,
        ``decode_acc``, ``decode_sem``.
    """
    tr = session['trials']
    bins = block_position_bin(tr['trial_in_block'].to_numpy())
    labels = labels if labels is not None else session.get('labels')

    rows = []
    for i, lab in enumerate(BLOCK_BIN_LABELS):
        m = trial_mask(session, UNISENSORY, extra=(bins == i))
        n = int(m.sum())
        # Both contexts must be represented, or the bin cannot support either a
        # preferred-minus-non-preferred difference or a context decoder.
        per_ctx = [int((m & (tr['context'].to_numpy() == c)).sum())
                   for c in UNISENSORY]
        row = {'session_id': session['session_id'],
               'mouse_ID': session['mouse_ID'], 'bin': i, 'bin_label': lab,
               'n_trials': n, 'n_visual': per_ctx[0], 'n_audio': per_ctx[1],
               'pref_minus_nonpref': np.nan,
               'decode_acc': np.nan, 'decode_sem': np.nan}
        if n >= 10 and min(per_ctx) >= 5:
            if labels is not None:
                meas = per_neuron_measures(session, extra_mask=(bins == i),
                                           compute_smi=False, seed=seed)
                if len(meas):
                    cei = compute_cei(meas, labels)
                    row['pref_minus_nonpref'] = float(
                        np.nanmean(cei['pref_minus_nonpref']))
            if decode:
                d = decode_context_prestim(session, extra_mask=(bins == i),
                                           n_repeats=n_repeats, seed=seed)
                row['decode_acc'] = d['acc']
                row['decode_sem'] = d['acc_sem']
        rows.append(row)
    return pd.DataFrame(rows)


# ═════════════════════════════════════════════════════════════════════════════
# 6  Controls
# ═════════════════════════════════════════════════════════════════════════════

def kinematics_by_context(session, extra_mask=None):
    """
    Control §6.1 — frame-by-frame kinematics, split by context.

    Movement channels carry ~4% missing samples (dropped position samples), so
    everything is aggregated with ``nanmean``.

    Parameters
    ----------
    session : dict
    extra_mask : ndarray of bool, optional

    Returns
    -------
    traces : dict
        ``traces[channel][context] = {'mean', 'sem', 'n'}``.
    frame_stats : pandas.DataFrame
        Per channel × frame: ``t``, ``diff`` (visual − audio), ``p`` (rank-sum),
        ``p_bonf`` (Bonferroni over frames within a channel).
    """
    from scipy import stats as _st

    mv = session['arrays']['movement']
    chans = session['arrays'].get('movement_channels', MOVEMENT_CHANNELS)
    t = session['t']
    traces, rows = {}, []
    for ci, ch in enumerate(chans):
        traces[ch] = {}
        per_ctx = {}
        for c in UNISENSORY:
            m = trial_mask(session, [c], extra=extra_mask)
            x = mv[m][:, :, ci]
            per_ctx[c] = x
            with np.errstate(invalid='ignore'):
                traces[ch][c] = {
                    'mean': np.nanmean(x, axis=0),
                    'sem': np.nanstd(x, axis=0) / np.sqrt(np.maximum(
                        np.sum(np.isfinite(x), axis=0), 1)),
                    'n': int(m.sum())}
        for fi in range(len(t)):
            a = per_ctx[VISUAL][:, fi]; a = a[np.isfinite(a)]
            b = per_ctx[AUDIO][:, fi]; b = b[np.isfinite(b)]
            p = (_st.ranksums(a, b).pvalue if len(a) > 2 and len(b) > 2
                 else np.nan)
            rows.append({'session_id': session['session_id'], 'channel': ch,
                         'frame': fi, 't': t[fi],
                         'diff': (np.mean(a) - np.mean(b)
                                  if len(a) and len(b) else np.nan),
                         'p': p, 'n_visual': len(a), 'n_audio': len(b)})
    fs = pd.DataFrame(rows)
    fs['p_bonf'] = fs.groupby('channel')['p'].transform(
        lambda s: np.clip(s * s.notna().sum(), 0, 1))
    return traces, fs


def prestim_speed(session, win=WIN_PRE_1S):
    """
    Mean pre-stimulus running speed per trial, for quantile matching (§6.1a).

    Speed is ``hypot(y_velocity, x_velocity)`` averaged over ``win``.

    Returns
    -------
    ndarray, shape (n_trials,)
    """
    mv = session['arrays']['movement']
    chans = session['arrays'].get('movement_channels', MOVEMENT_CHANNELS)
    ch = {c: i for i, c in enumerate(chans)}
    wm = window_index(session['t'], *win)
    v = np.hypot(mv[:, :, ch['y_velocity']], mv[:, :, ch['x_velocity']])
    with np.errstate(invalid='ignore'):
        return np.nanmean(v[:, wm], axis=1)


def quantile_match_on_speed(session, n_bins=5, seed=0, extra_mask=None):
    """
    Control §6.1a — subsample trials so the pre-stimulus speed distribution
    matches across contexts.

    Returns
    -------
    ndarray of bool
        Trial mask of the matched subsample.
    info : dict
        ``{'n_kept', 'n_available', 'n_bins'}``.
    """
    m = trial_mask(session, UNISENSORY, extra=extra_mask)
    spd = prestim_speed(session)
    ctx = session['trials']['context'].to_numpy()
    ok = m & np.isfinite(spd)
    rng = np.random.default_rng(seed)

    keep = np.zeros(len(ctx), dtype=bool)
    idx = np.where(ok)[0]
    if len(idx) < n_bins * 2:
        return keep, {'n_kept': 0, 'n_available': len(idx), 'n_bins': n_bins}
    q = pd.qcut(spd[idx], n_bins, labels=False, duplicates='drop')
    for b in np.unique(q):
        sel = idx[q == b]
        per = [sel[ctx[sel] == c] for c in UNISENSORY]
        k = min(len(p) for p in per)
        for p in per:
            keep[rng.choice(p, size=k, replace=False)] = True
    return keep, {'n_kept': int(keep.sum()), 'n_available': len(idx),
                  'n_bins': n_bins}


def partial_regression_context(session, labels=None, win=WIN_PRE_300MS,
                               extra_mask=None):
    """
    Control §6.1b — per-neuron partial regression of pre-stimulus activity on
    ``[speed, y_position, view_angle, context]``; report the context coefficient.

    Returns
    -------
    pandas.DataFrame
        One row per neuron: ``beta_context``, ``t_context``, ``n_trials``,
        plus label columns when available.
    """
    m = trial_mask(session, UNISENSORY, extra=extra_mask)
    n_tr = int(m.sum())
    if n_tr < 20:
        return pd.DataFrame()

    mv = session['arrays']['movement']
    chans = session['arrays'].get('movement_channels', MOVEMENT_CHANNELS)
    ch = {c: i for i, c in enumerate(chans)}
    wm = window_index(session['t'], *win)
    with np.errstate(invalid='ignore'):
        spd = np.nanmean(np.hypot(mv[m][:, wm, ch['y_velocity']],
                                  mv[m][:, wm, ch['x_velocity']]), axis=1)
        ypos = np.nanmean(mv[m][:, wm, ch['y_position']], axis=1)
        view = np.nanmean(mv[m][:, wm, ch['view_angle']], axis=1)
    ctx = session['trials']['context'].to_numpy()[m]
    ctx_code = np.where(ctx == VISUAL, 1.0, -1.0)

    D = np.column_stack([np.ones(n_tr), spd, ypos, view, ctx_code])
    good = np.isfinite(D).all(axis=1)
    D = D[good]
    if D.shape[0] < 15:
        return pd.DataFrame()
    Y = np.nanmean(session['neural'][m][:, wm, :], axis=1)[good]

    beta, *_ = np.linalg.lstsq(D, Y, rcond=None)
    resid = Y - D @ beta
    dof = D.shape[0] - D.shape[1]
    sigma2 = (resid ** 2).sum(axis=0) / max(dof, 1)
    xtx_inv = np.linalg.pinv(D.T @ D)
    se = np.sqrt(np.outer(np.diag(xtx_inv), sigma2))
    with np.errstate(divide='ignore', invalid='ignore'):
        tvals = beta / se

    out = pd.DataFrame({
        'session_id': session['session_id'], 'mouse_ID': session['mouse_ID'],
        'date': session['date'], 'neuron_idx': np.arange(Y.shape[1]),
        'beta_context': beta[4], 't_context': tvals[4],
        'beta_speed': beta[1], 'n_trials': int(D.shape[0]),
    })
    lab = labels if labels is not None else session.get('labels')
    if lab is not None:
        cols = [c for c in ['merged_class', 'is_responsive', 'is_CI', 'is_CD',
                            'preferred_context', 'vis_aud_ci']
                if c in lab.columns]
        out = out.merge(lab[['neuron_idx'] + cols], on='neuron_idx', how='left')
    return out


def cv_signed_selectivity(session, mask_a, mask_b, win=WIN_PRE_300MS,
                          n_splits=20, seed=0):
    """
    Sign-unbiased selectivity between two trial groups.

    Each neuron's preferred group is determined on one random half of the trials
    and the signed difference is measured on the held-out half, then averaged
    over splits and over both directions.  Under the null of no difference the
    expectation is exactly 0, so the same statistic can be applied to the real
    context contrast and to the pseudo-context (time) contrast and compared
    directly — which is what §6.3 requires.

    (The headline analysis instead signs by the GLM-derived
    ``preferred_context``; that sign is external to the data being tested, so it
    is unbiased too, but it cannot be transferred to a time contrast.)

    Parameters
    ----------
    session : dict
    mask_a, mask_b : ndarray of bool
        The two trial groups.
    win : tuple of float, default (-0.3, 0.0)
    n_splits : int, default 20
    seed : int, default 0

    Returns
    -------
    dict
        ``{'per_neuron': ndarray, 'mean': float, 'n_neurons': int,
        'n_a': int, 'n_b': int, 'n_splits': int}``.
    """
    a_idx = np.where(mask_a)[0]
    b_idx = np.where(mask_b)[0]
    if len(a_idx) < 8 or len(b_idx) < 8:
        return dict(per_neuron=np.array([]), mean=np.nan, n_neurons=0,
                    n_a=len(a_idx), n_b=len(b_idx), n_splits=0)

    wm = window_index(session['t'], *win)
    act = session['neural']
    A = np.nanmean(act[a_idx][:, wm, :], axis=1).astype(np.float64)
    B = np.nanmean(act[b_idx][:, wm, :], axis=1).astype(np.float64)

    rng = np.random.default_rng(seed)
    acc = []
    for _ in range(n_splits):
        pa_ = rng.permutation(len(a_idx))
        pb_ = rng.permutation(len(b_idx))
        ha, hb = len(a_idx) // 2, len(b_idx) // 2
        for fit, test in ((0, 1), (1, 0)):
            fa = pa_[:ha] if fit == 0 else pa_[ha:]
            fb = pb_[:hb] if fit == 0 else pb_[hb:]
            ta = pa_[ha:] if test == 1 else pa_[:ha]
            tb = pb_[hb:] if test == 1 else pb_[:hb]
            sign = np.sign(np.nanmean(A[fa], 0) - np.nanmean(B[fb], 0))
            acc.append(sign * (np.nanmean(A[ta], 0) - np.nanmean(B[tb], 0)))

    per_neuron = np.nanmean(acc, axis=0)
    return dict(per_neuron=per_neuron, mean=float(np.nanmean(per_neuron)),
                n_neurons=per_neuron.size, n_a=len(a_idx), n_b=len(b_idx),
                n_splits=n_splits)


def pseudo_context_null(session, win=WIN_PRE_300MS, n_splits=20, seed=0):
    """
    Control §6.3c — the pseudo-context null.

    Each unisensory block is split into early and late halves and the identical
    selectivity pipeline is run contrasting the halves *within* the same context.
    This gives the effect size attributable to time separation alone, which the
    real effect must be reported against — not only against zero.

    Returns
    -------
    dict
        ``real`` — visual vs audio; ``pseudo`` — early vs late within block;
        each the output of :func:`cv_signed_selectivity`.
    """
    tr = session['trials']
    valid_uni = trial_mask(session, UNISENSORY)

    real = cv_signed_selectivity(
        session, valid_uni & (tr['context'].to_numpy() == VISUAL),
        valid_uni & (tr['context'].to_numpy() == AUDIO),
        win=win, n_splits=n_splits, seed=seed)

    early = np.zeros(len(tr), dtype=bool)
    late = np.zeros(len(tr), dtype=bool)
    for b, g in tr[valid_uni].groupby('block_id'):
        pos = g.index.to_numpy()
        if len(pos) < 8:
            continue
        half = len(pos) // 2
        early[pos[:half]] = True
        late[pos[-half:]] = True

    pseudo = cv_signed_selectivity(session, late, early, win=win,
                                   n_splits=n_splits, seed=seed)
    return {'real': real, 'pseudo': pseudo,
            'session_id': session['session_id'],
            'mouse_ID': session['mouse_ID']}


def block_sign_consistency(session, labels=None, win=WIN_PRE_300MS,
                           min_trials=10):
    """
    Control §6.3b — is the sign of the effect the same in every block of a context?

    Each unisensory block is contrasted against the **temporally adjacent**
    unisensory block(s) of the other context, so a monotone session drift is
    differenced out locally.

    Contrasting instead against the session-pooled other context does not work:
    blocks of one context straddle blocks of the other in time, so under a
    monotone drift the earlier block falls below the pooled mean and the later
    one above it, flipping the sign between the two blocks of a context almost
    deterministically.  That is the very artefact this control exists to
    exclude, so the pooled version reports drift as "inconsistency" regardless
    of whether a context effect is present.

    Parameters
    ----------
    session : dict
    labels : pandas.DataFrame, optional
    win : tuple of float, default (-0.3, 0.0)
    min_trials : int, default 10
        Minimum trials for a block to be used.

    Returns
    -------
    pandas.DataFrame
        One row per block: ``block_id``, ``context``, ``n_trials``,
        ``n_neighbour_trials``, ``pref_minus_nonpref`` (mean over neurons,
        positive = toward the neuron's preferred context).
    """
    labels = labels if labels is not None else session.get('labels')
    if labels is None:
        return pd.DataFrame()
    tr = session['trials']
    wm = window_index(session['t'], *win)
    pref = labels.sort_values('neuron_idx')['preferred_context'].to_numpy()
    keep = trial_mask(session, UNISENSORY)

    # Ordered sequence of usable unisensory blocks.
    blocks = []
    for b, g in tr[keep].groupby('block_id'):
        idx = g.index.to_numpy()
        if len(idx) >= min_trials:
            blocks.append((int(b), int(g['context'].iloc[0]), idx))
    blocks.sort(key=lambda x: x[0])

    def _win_mean_of(idx):
        m = np.zeros(len(tr), dtype=bool)
        m[idx] = True
        return np.nanmean(np.nanmean(session['neural'][m][:, wm, :], axis=1),
                          axis=0)

    rows = []
    for i, (b, c, idx) in enumerate(blocks):
        nb = [blocks[j][2] for j in (i - 1, i + 1)
              if 0 <= j < len(blocks) and blocks[j][1] != c]
        if not nb:
            continue
        nb_idx = np.concatenate(nb)
        d = _win_mean_of(idx) - _win_mean_of(nb_idx)
        signed = np.where(pref == c, d, -d)      # positive = toward preferred
        rows.append({'session_id': session['session_id'],
                     'mouse_ID': session['mouse_ID'], 'block_id': b,
                     'context': c, 'n_trials': int(len(idx)),
                     'n_neighbour_trials': int(len(nb_idx)),
                     'pref_minus_nonpref': float(np.nanmean(signed))})
    return pd.DataFrame(rows)


# ═════════════════════════════════════════════════════════════════════════════
# Aggregation across sessions  (the primary statistic, spec §7)
# ═════════════════════════════════════════════════════════════════════════════

MEASURES = ['pre_mean_1s', 'pre_mean_300ms', 'pre_slope', 'pre_slope_500ms',
            'pre_ramp_diff', 'post_mean_1s']


def session_measures(sessions, labels, measures=MEASURES, balanced=True,
                     balance_on=BALANCE_ON, n_repeats=50, seed=0,
                     extra_mask_fn=None, compute_smi=False, verbose=True):
    """
    Per-neuron measures for every session, optionally on balanced subsamples.

    With ``balanced=True`` the measures are recomputed on ``n_repeats``
    context-balanced subsamples and averaged, as the spec requires for every
    headline comparison.

    Parameters
    ----------
    sessions : list of dict
    labels : pandas.DataFrame
        Neuron table with ``preferred_context``.
    measures : sequence of str
    balanced : bool, default True
    balance_on : sequence of str
    n_repeats : int, default 50
    seed : int, default 0
    extra_mask_fn : callable, optional
        ``f(session) -> bool mask``, ANDed into the trial selection (used by the
        controls, e.g. speed matching or a ``prev_outcome`` split).
    compute_smi : bool, default False
    verbose : bool, default True

    Returns
    -------
    neuron_df : pandas.DataFrame
        One row per neuron with ``pref``/``nonpref``/``pref_minus_nonpref``/
        ``CEI`` for each measure, plus labels.
    info : dict
        Counts: ``n_sessions``, ``n_neurons``, ``n_trials_per_repeat``.
    """
    out, n_bal = [], []
    for s in sessions:
        extra = extra_mask_fn(s) if extra_mask_fn is not None else None
        if balanced:
            tr = add_covariates(s['trials'])
            reps, binfo = balance_trials(tr, on=balance_on, n_repeats=n_repeats,
                                         seed=seed, mask=(s['valid'] & (
                                             extra if extra is not None
                                             else True)))
            n_bal.append(binfo['n_per_repeat'])
            per_rep = []
            for r in reps:
                m = np.zeros(len(tr), dtype=bool)
                m[r] = True
                meas = per_neuron_measures(s, extra_mask=m,
                                           compute_smi=compute_smi, seed=seed)
                if len(meas):
                    per_rep.append(meas.set_index(['neuron_idx', 'context']))
            if not per_rep:
                continue
            num = [c for c in per_rep[0].columns
                   if per_rep[0][c].dtype.kind in 'fiub']
            meas = (pd.concat(per_rep)[num].groupby(level=[0, 1]).mean()
                    .reset_index())
            meas['mouse_ID'] = s['mouse_ID']
            meas['date'] = s['date']
            meas['session_id'] = s['session_id']
        else:
            meas = per_neuron_measures(s, extra_mask=extra,
                                       compute_smi=compute_smi, seed=seed)
            n_bal.append(int(trial_mask(s, UNISENSORY, extra=extra).sum()))
        if not len(meas):
            continue

        merged = None
        for mname in measures:
            if mname not in meas.columns:
                continue
            w = compute_cei(meas, labels, value=mname)
            keep = ['pref', 'nonpref', 'pref_minus_nonpref', 'CEI']
            w = w.rename(columns={k: f'{mname}__{k}' for k in keep})
            cols = ['mouse_ID', 'date', 'neuron_idx'] + \
                   [f'{mname}__{k}' for k in keep]
            extra_cols = [c for c in w.columns
                          if c in ('merged_class', 'is_responsive', 'is_CI',
                                   'is_CD', 'vis_aud_ci', 'abs_cpi',
                                   'preferred_context')]
            w = w[cols + (extra_cols if merged is None else [])]
            merged = w if merged is None else merged.merge(
                w, on=['mouse_ID', 'date', 'neuron_idx'], how='outer')
        if merged is not None:
            merged['session_id'] = s['session_id']
            out.append(merged)
        if verbose:
            print(f'  {s["session_id"]}: done')

    neuron_df = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    info = {'n_sessions': len(out), 'n_neurons': len(neuron_df),
            'n_trials_per_repeat': float(np.mean(n_bal)) if n_bal else np.nan,
            'balanced': balanced}
    return neuron_df, info


def session_effect(neuron_df, measure='pre_mean_300ms', stat='pref_minus_nonpref',
                   by=None, responsive_only=True):
    """
    Average the per-neuron effect within session — the unit of the primary test.

    Parameters
    ----------
    neuron_df : pandas.DataFrame
        Output of :func:`session_measures`.
    measure : str, default 'pre_mean_300ms'
    stat : {'pref_minus_nonpref', 'CEI'}, default 'pref_minus_nonpref'
    by : str, optional
        Extra grouping column, e.g. ``'merged_class'`` or ``'ci_cd'``.
    responsive_only : bool, default True

    Returns
    -------
    pandas.DataFrame
        ``session_id``, ``mouse_ID``, [``by``], ``value``, ``n_neurons``.
    """
    col = f'{measure}__{stat}'
    df = neuron_df
    if responsive_only and 'is_responsive' in df.columns:
        df = df[df['is_responsive'].fillna(False)]
    keys = ['session_id', 'mouse_ID'] + ([by] if by else [])
    g = df.groupby(keys, observed=True)[col]
    return (g.agg(value='mean', n_neurons='size').reset_index()
            .rename(columns={'value': 'value'}))


def primary_test(session_effects, n_perm=10000, seed=0, by=None,
                 bonferroni_correct=True):
    """
    The primary statistic (spec §7): two-sided paired permutation test across
    sessions on the per-session mean preferred-minus-non-preferred difference.

    Parameters
    ----------
    session_effects : pandas.DataFrame
        Output of :func:`session_effect`.
    n_perm : int, default 10000
    seed : int, default 0
    by : str, optional
        Run one test per level of this column and Bonferroni-correct across them.
    bonferroni_correct : bool, default True

    Returns
    -------
    pandas.DataFrame
        One row per test: ``group``, ``mean``, ``sem``, ``ci_low``, ``ci_high``,
        ``p``, ``p_bonf``, ``n_sessions``, ``n_neurons``.
    """
    rows = []
    groups = ([(g, d) for g, d in session_effects.groupby(by, observed=True)]
              if by else [('all', session_effects)])
    for g, d in groups:
        v = d['value'].to_numpy(dtype=float)
        res = paired_permutation_test(v, n_perm=n_perm, seed=seed)
        rows.append({'group': g, 'mean': res['stat'],
                     'sem': float(np.nanstd(v) / np.sqrt(max(res['n'], 1))),
                     'ci_low': res['ci_low'], 'ci_high': res['ci_high'],
                     'p': res['p'], 'n_sessions': res['n'],
                     'n_neurons': int(d['n_neurons'].sum())})
    out = pd.DataFrame(rows)
    out['p_bonf'] = bonferroni(out['p']) if bonferroni_correct else out['p']
    out['stars'] = out['p_bonf'].map(p_to_stars)
    return out


def trial_level_mixed_model(sessions, labels, win=WIN_PRE_300MS,
                            neuron_filter=None, max_neurons_per_session=200,
                            seed=0, verbose=True):
    """
    Secondary statistic (spec §7): trial-level linear mixed model

    ``activity ~ context * class + prev_outcome + speed + frames_to_stim
    + trial_in_block + session_trial_index + (1 | session)``

    Neuron-averaged within class per trial keeps the design tractable; a random
    intercept for session absorbs session-level offsets.  ``frames_to_stim`` is
    included because stimulus onset is a *position* landmark, so the time from
    trial start to onset differs between contexts (see :func:`add_covariates`).

    Parameters
    ----------
    sessions : list of dict
    labels : pandas.DataFrame
    win : tuple of float
    neuron_filter : callable, optional
        ``f(labels_df) -> bool mask`` selecting neurons (default: responsive).
    max_neurons_per_session : int, default 200
        Cap per class per session, for runtime.
    seed : int, default 0
    verbose : bool, default True

    Returns
    -------
    result : statsmodels MixedLMResults or None
    table : pandas.DataFrame
        The trial × class design actually fitted.
    """
    import statsmodels.formula.api as smf

    rng = np.random.default_rng(seed)
    rows = []
    for s in sessions:
        lab = s.get('labels')
        if lab is None:
            continue
        m = trial_mask(s, UNISENSORY)
        if m.sum() < 20:
            continue
        tr = add_covariates(s['trials'])[m]
        wm = window_index(s['t'], *win)
        act = np.nanmean(s['neural'][m][:, wm, :], axis=1)   # (n_tr, n_neur)
        spd = prestim_speed(s)[m]

        sel = (neuron_filter(lab) if neuron_filter is not None
               else lab['is_responsive'].fillna(False).to_numpy())
        for cls in MERGE_ORDER:
            idx = np.where(sel & (lab['merged_class'] == cls).to_numpy())[0]
            if len(idx) < 5:
                continue
            if len(idx) > max_neurons_per_session:
                idx = rng.choice(idx, max_neurons_per_session, replace=False)
            # Preferred-context-signed activity, z-scored within session/class.
            pref = lab['preferred_context'].to_numpy()[idx]
            a = act[:, idx]
            a = (a - np.nanmean(a, axis=0)) / (np.nanstd(a, axis=0) + 1e-12)
            ctx = tr['context'].to_numpy()
            signed = np.where(pref[None, :] == ctx[:, None], a, -a)
            rows.append(pd.DataFrame({
                'activity': np.nanmean(signed, axis=1),
                'context': ctx, 'cls': cls,
                'prev_outcome': tr['prev_outcome'].to_numpy(),
                'speed': spd, 'frames_to_stim': tr['frames_to_stim'].to_numpy(),
                'trial_in_block': tr['trial_in_block'].to_numpy(),
                'session_trial_index': tr['session_trial_index'].to_numpy(),
                'session_id': s['session_id'], 'mouse_ID': s['mouse_ID'],
            }))
    if not rows:
        return None, pd.DataFrame()

    table = pd.concat(rows, ignore_index=True).dropna(
        subset=['activity', 'prev_outcome', 'speed'])
    table['ctx'] = np.where(table['context'] == VISUAL, 'visual', 'audio')
    formula = ('activity ~ C(ctx) * C(cls) + prev_outcome + speed '
               '+ frames_to_stim + trial_in_block + session_trial_index')
    try:
        res = smf.mixedlm(formula, table, groups=table['session_id']).fit()
    except Exception as exc:  # singular fits happen with sparse classes
        if verbose:
            print(f'  mixed model failed: {type(exc).__name__}: {exc}')
        return None, table
    if verbose:
        print(f'  mixed model fitted on {len(table):,} rows, '
              f'{table["session_id"].nunique()} sessions')
    return res, table


def write_results_summary(rows, path=RESULTS_SUMMARY_CSV):
    """
    Write the one-row-per-test summary table (spec §5.1 step 12).

    Parameters
    ----------
    rows : list of dict
        Each with at least ``test``, ``effect``, ``ci_low``, ``ci_high``, ``n``,
        ``p``, ``control``.
    path : str

    Returns
    -------
    pandas.DataFrame
    """
    df = pd.DataFrame(rows)
    cols = [c for c in ['test', 'measure', 'group', 'signal', 'effect', 'sem',
                        'ci_low', 'ci_high', 'n_sessions', 'n_neurons',
                        'n_trials', 'p', 'p_bonf', 'control', 'pseudo_null',
                        'notes'] if c in df.columns]
    df = df[cols + [c for c in df.columns if c not in cols]]
    df.to_csv(path, index=False)
    print(f'wrote {path}  ({len(df)} rows)')
    return df


# ═════════════════════════════════════════════════════════════════════════════
# Trace builders for the figures
# ═════════════════════════════════════════════════════════════════════════════

PLOT_CLASSES = MERGE_ORDER + ['mixed']


def class_pref_traces(sessions, labels=None, classes=PLOT_CLASSES,
                      responsive_only=True, extra_mask_fn=None):
    """
    Mean preferred- and non-preferred-context traces per functional class.

    For each session and class, every neuron contributes its own preferred-
    context trial average and its non-preferred-context trial average; the two
    are then averaged over the class's neurons.  The returned arrays are one row
    per session, so SEM is taken **across sessions** (spec §5.1 step 3), not
    across neurons.

    Parameters
    ----------
    sessions : list of dict
    labels : pandas.DataFrame, optional
        Falls back to each session's attached ``labels``.
    classes : sequence of str
    responsive_only : bool, default True
    extra_mask_fn : callable, optional
        ``f(session) -> bool mask`` ANDed into the trial selection.

    Returns
    -------
    dict
        ``out[cls] = {'pref': (n_sessions, n_frames), 'nonpref': ...,
        'n_neurons': (n_sessions,), 'sessions': [session_id, ...]}``.
    t : ndarray
    """
    out = {c: {'pref': [], 'nonpref': [], 'n_neurons': [], 'sessions': []}
           for c in classes}
    t = None
    for s in sessions:
        t = s['t']
        lab = labels if labels is not None else s.get('labels')
        if lab is not None and 'mouse_ID' in lab.columns and labels is not None:
            lab = lab[(lab['mouse_ID'] == s['mouse_ID'])
                      & (lab['date'] == s['date'])].sort_values('neuron_idx')
        if lab is None or len(lab) != s['n_neurons']:
            continue
        extra = extra_mask_fn(s) if extra_mask_fn is not None else None

        per_ctx = {}
        for c in UNISENSORY:
            m = trial_mask(s, [c], extra=extra)
            per_ctx[c] = (np.nanmean(s['neural'][m], axis=0) if m.sum()
                          else None)
        if any(v is None for v in per_ctx.values()):
            continue

        pref_ctx = lab['preferred_context'].to_numpy()
        pref = np.where(pref_ctx[None, :] == VISUAL,
                        per_ctx[VISUAL], per_ctx[AUDIO])
        nonpref = np.where(pref_ctx[None, :] == VISUAL,
                           per_ctx[AUDIO], per_ctx[VISUAL])

        cls_col = ('merged_class' if 'merged_class' in lab.columns
                   else 'neuron_class')
        keep = (lab['is_responsive'].fillna(False).to_numpy()
                if responsive_only and 'is_responsive' in lab.columns
                else np.ones(len(lab), dtype=bool))
        for c in classes:
            sel = keep & (lab[cls_col].str.lower() == c.lower()).to_numpy()
            if sel.sum() < 3:
                continue
            out[c]['pref'].append(np.nanmean(pref[:, sel], axis=1))
            out[c]['nonpref'].append(np.nanmean(nonpref[:, sel], axis=1))
            out[c]['n_neurons'].append(int(sel.sum()))
            out[c]['sessions'].append(s['session_id'])

    for c in classes:
        for k in ('pref', 'nonpref'):
            out[c][k] = (np.array(out[c][k]) if out[c][k]
                         else np.zeros((0, len(t) if t is not None else 0)))
        out[c]['n_neurons'] = np.array(out[c]['n_neurons'])
    return out, t


def context_projection_timecourse(session, w=None, seed=0, standardize=True,
                                  extra_mask=None, **kw):
    """
    Project the whole time course onto the context axis, per context.

    The axis is the cross-validated one from :func:`context_axis_cv` (fitted on
    the [-0.3, 0) s window); here it is applied to every frame so the
    projection's time course can be plotted (Figure D, left).

    Returns
    -------
    dict
        ``{context: {'mean': (n_frames,), 'sem': (n_frames,), 'n': int}}``
        plus ``'w'``.
    """
    ax = context_axis_cv(session, seed=seed, standardize=standardize,
                         extra_mask=extra_mask, **kw) if w is None else None
    w = w if w is not None else (ax['w_full'] if ax else None)
    if w is None:
        return None

    act = session['neural']
    ref = act[session['valid']]
    flat = ref.reshape(-1, ref.shape[2])
    mu = np.nanmean(flat, axis=0)
    sd = np.nanstd(flat, axis=0)
    sd = np.where(sd > 0, sd, np.nan)

    out = {'w': w}
    for c in UNISENSORY:
        m = trial_mask(session, [c], extra=extra_mask)
        if m.sum() == 0:
            continue
        Z = (act[m] - mu) / sd if standardize else act[m]
        p = np.nan_to_num(Z) @ w                      # (n_trials, n_frames)
        out[c] = {'mean': np.nanmean(p, axis=0),
                  'sem': np.nanstd(p, axis=0) / np.sqrt(m.sum()),
                  'n': int(m.sum())}
    return out


# ═════════════════════════════════════════════════════════════════════════════
# 4.2  Secondary, response-based labels (computed fresh)
# ═════════════════════════════════════════════════════════════════════════════

def response_based_preference(sessions, n_boot=1000, seed=0, verbose=True):
    """
    Bassi's response-based preferred context, as a check on the GLM labelling.

    Per neuron and context, the sound modulation index

    ``SMI_c = (R_post - R_pre) / (R_post + R_pre)``

    is computed on **correct unisensory trials** of that context, with
    ``R_pre`` over [-0.3, 0) s and ``R_post`` over (0, +1] s.  Significance is
    Bassi's bootstrap: shuffle the pre/post labels ``n_boot`` times and call a
    neuron modulated if the true SMI falls outside the 2.5-97.5 percentile of
    the null **and** ``|SMI| > 0.1``.  Then
    ``preferred_context_resp = argmax_c |SMI_c|``.

    Parameters
    ----------
    sessions : list of dict
    n_boot : int, default 1000
    seed : int, default 0
    verbose : bool, default True

    Returns
    -------
    pandas.DataFrame
        One row per neuron: ``SMI_visual``, ``SMI_audio``, ``SMI_sig_visual``,
        ``SMI_sig_audio``, ``preferred_context_resp``, ``any_modulated``.
    """
    out = []
    for s in sessions:
        meas = per_neuron_measures(s, compute_smi=True, n_boot=n_boot, seed=seed)
        if not len(meas):
            continue
        w = meas.pivot_table(index=['mouse_ID', 'date', 'neuron_idx'],
                             columns='context', values=['SMI', 'SMI_sig'])
        w.columns = [f'{a}_{"visual" if b == VISUAL else "audio"}'
                     for a, b in w.columns]
        w = w.reset_index()
        av = w.get('SMI_visual', pd.Series(np.nan, index=w.index)).abs()
        aa = w.get('SMI_audio', pd.Series(np.nan, index=w.index)).abs()
        w['preferred_context_resp'] = np.where(av >= aa, VISUAL, AUDIO)
        w['any_modulated'] = (w.get('SMI_sig_visual', False).astype(bool)
                              | w.get('SMI_sig_audio', False).astype(bool))
        out.append(w)
        if verbose:
            print(f"  {s['session_id']}: {int(w['any_modulated'].sum())}/"
                  f"{len(w)} sound-modulated")
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def preference_agreement(labels, resp_labels, modulated_only=True):
    """
    Agreement between the GLM-based and response-based preferred context.

    Parameters
    ----------
    labels : pandas.DataFrame
        Carries ``preferred_context`` (from the GLM CPI).
    resp_labels : pandas.DataFrame
        Output of :func:`response_based_preference`.
    modulated_only : bool, default True
        Restrict to neurons the bootstrap called sound-modulated.

    Returns
    -------
    dict
        ``{'agreement', 'n', 'agreement_responsive', 'n_responsive'}``.
    """
    keys = ['mouse_ID', 'date', 'neuron_idx']
    m = labels[keys + ['preferred_context', 'is_responsive']].merge(
        resp_labels[keys + ['preferred_context_resp', 'any_modulated']],
        on=keys, how='inner')
    if modulated_only:
        m = m[m['any_modulated']]
    agree = (m['preferred_context'] == m['preferred_context_resp'])
    mr = m[m['is_responsive'].fillna(False)]
    agree_r = (mr['preferred_context'] == mr['preferred_context_resp'])
    return {'agreement': float(agree.mean()) if len(agree) else np.nan,
            'n': int(len(m)),
            'agreement_responsive': float(agree_r.mean()) if len(agree_r) else np.nan,
            'n_responsive': int(len(mr))}


def class_context_traces(sessions, labels=None, classes=PLOT_CLASSES,
                         responsive_only=True, extra_mask_fn=None):
    """
    Mean visual-context and audio-context traces per functional class.

    Unlike :func:`class_pref_traces`, which folds the two contexts into
    preferred / non-preferred using each neuron's CPI, this keeps the contexts
    as they are: one trace for visual trials and one for audio trials, averaged
    over the neurons of a class.  Returned arrays are one row per session, so
    s.e.m. is taken **across sessions**.

    Parameters
    ----------
    sessions : list of dict
    labels : pandas.DataFrame, optional
        Falls back to each session's attached ``labels``.
    classes : sequence of str
    responsive_only : bool, default True
    extra_mask_fn : callable, optional
        ``f(session) -> bool mask`` ANDed into the trial selection.

    Returns
    -------
    dict
        ``out[cls][context] = (n_sessions, n_frames)`` for ``context`` in
        (1, 2), plus ``out[cls]['n_neurons']`` and ``out[cls]['sessions']``.
    t : ndarray
    """
    out = {c: {VISUAL: [], AUDIO: [], 'n_neurons': [], 'sessions': []}
           for c in classes}
    t = None
    for s in sessions:
        t = s['t']
        lab = labels if labels is not None else s.get('labels')
        if lab is not None and labels is not None and 'mouse_ID' in lab.columns:
            lab = lab[(lab['mouse_ID'] == s['mouse_ID'])
                      & (lab['date'] == s['date'])].sort_values('neuron_idx')
        if lab is None or len(lab) != s['n_neurons']:
            continue
        extra = extra_mask_fn(s) if extra_mask_fn is not None else None

        per_ctx = {}
        for ctx in UNISENSORY:
            m = trial_mask(s, [ctx], extra=extra)
            per_ctx[ctx] = np.nanmean(s['neural'][m], axis=0) if m.sum() else None
        if any(v is None for v in per_ctx.values()):
            continue

        cls_col = ('merged_class' if 'merged_class' in lab.columns
                   else 'neuron_class')
        keep = (lab['is_responsive'].fillna(False).to_numpy()
                if responsive_only and 'is_responsive' in lab.columns
                else np.ones(len(lab), dtype=bool))
        for c in classes:
            sel = keep & (lab[cls_col].str.lower() == c.lower()).to_numpy()
            if sel.sum() < 3:
                continue
            for ctx in UNISENSORY:
                out[c][ctx].append(np.nanmean(per_ctx[ctx][:, sel], axis=1))
            out[c]['n_neurons'].append(int(sel.sum()))
            out[c]['sessions'].append(s['session_id'])

    for c in classes:
        for ctx in UNISENSORY:
            out[c][ctx] = (np.array(out[c][ctx]) if out[c][ctx]
                           else np.zeros((0, len(t) if t is not None else 0)))
        out[c]['n_neurons'] = np.array(out[c]['n_neurons'])
    return out, t


def block_sign_agreement(block_signs, value='pref_minus_nonpref'):
    """
    Summarise :func:`block_sign_consistency` — do all blocks of a context agree?

    Kept as a function rather than an inline ``groupby(...).apply(lambda ...)``
    because the obvious one-liner is a precedence trap: Python parses
    ``a.all() or b.all() if len(s) > 1 else np.nan`` as
    ``a.all() or (b.all() if len(s) > 1 else np.nan)``, so single-block groups
    leak into the result instead of being dropped.

    Parameters
    ----------
    block_signs : pandas.DataFrame
        Concatenated output of :func:`block_sign_consistency`.
    value : str, default 'pref_minus_nonpref'

    Returns
    -------
    dict
        ``agreement`` — fraction of session x context pairs (with >= 2 blocks)
        whose blocks all share a sign; ``n_pairs``; ``frac_blocks_positive``;
        ``n_blocks``.  Chance agreement is 0.5.
    """
    if not len(block_signs):
        return {'agreement': np.nan, 'n_pairs': 0,
                'frac_blocks_positive': np.nan, 'n_blocks': 0}
    flags = []
    for _, g in block_signs.groupby(['session_id', 'context'], observed=True):
        v = g[value].dropna().to_numpy()
        if len(v) < 2:
            continue
        flags.append(bool((v > 0).all() or (v < 0).all()))
    return {'agreement': float(np.mean(flags)) if flags else np.nan,
            'n_pairs': len(flags),
            'frac_blocks_positive': float((block_signs[value] > 0).mean()),
            'n_blocks': int(len(block_signs))}
