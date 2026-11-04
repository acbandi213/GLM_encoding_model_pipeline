"""Rebuild the paper's per-trial arrays from one NWB file of this dandiset.

Needs only pynwb, numpy, pandas and scipy, so it can ship with the data.

    from paper_windows import load_session
    s = load_session('sub-IS-2-1L_ses-20250310_behavior+ophys.nwb')
    s['task_df']              # the paper trial table (task_df_pruned.csv)
    s['dff_windows']          # dict baseline / stimulus / choice / iti, each (trials, frames, neurons)
    s['normalized_activity']  # what the figures used: windows concatenated, previous-trial baseline, smoothed

Windows, in frames from the trial's first frame (15.1 Hz), as in Neural Data Alignment/post_processing.ipynb:
    baseline  0 .. 15
    stimulus  15 .. 60          (fixed, not aligned to the cue)
    choice    iti_start - 45 .. iti_start
    iti       the trial's last 74 frames, without the final frame
Short segments are edge-padded. Deconvolved values below 0.05 are set to 0 before cutting.
"""
import numpy as np
import pandas as pd
from pynwb import NWBHDF5IO
from scipy.ndimage import gaussian_filter1d

SIZES = dict(baseline=15, stimulus=45, choice=45, iti=74)
VIS = {1: 0., 2: 90., 3: 0., 4: 90., 5: np.nan, 6: np.nan}
AUD = {1: 0., 2: 1., 3: np.nan, 4: np.nan, 5: 0., 6: 1.}
CTX = {1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 2}


def _pad(x, n):
    if len(x) < n:
        x = np.pad(x, ((0, n - len(x)),) + ((0, 0),) * (x.ndim - 1), mode='edge')
    return x


def cut_windows(trial, iti_start):
    """trial: (frames, ...) for one trial; iti_start: frame of ITI start within the trial."""
    L = len(trial)
    b = _pad(trial[0:min(15, L)], 15)
    s = _pad(trial[15:min(60, L)], 45)
    c = trial[max(0, min(iti_start - 45, L - 1)):min(iti_start, L)]
    c = _pad(c, 45)[-45:]
    i = trial[max(0, L - 74 - 1):-1]
    i = _pad(i, 74)[-74:]
    return b, s, c, i


def paper_trial_table(trials):
    """task_df_pruned.csv from the NWB trials table (with cue_entry_frame / iti_start_frame added by
    load_session: frames from the trial start)."""
    t = trials.copy()
    L = (t.stop_frame - t.start_frame).astype(int)
    t['trial length'] = L
    t['sound onset'] = t['cue_entry_frame'].astype(int)
    t['iti start'] = t['iti_start_frame'].astype(int)
    # trials the pipeline kept before pruning (100 <= frames <= 500); prev_choice is taken over these
    kept = t[(L >= 100) & (L <= 500)].copy()
    kept['prev_choice'] = kept['left_turn'].shift(1).fillna(0)
    df = pd.DataFrame(dict(
        Trial=kept.vr_trial.astype(int), trial_type=kept.condition.astype(int),
        choice=1 - kept.left_turn.astype(int), outcome=kept.correct.astype(int),
        Visual_Stim=kept.condition.map(VIS), Audio_Stim=kept.condition.map(AUD), context=kept.condition.map(CTX),
        **{'sound onset': kept['sound onset'], 'iti start': kept['iti start'], 'trial length': kept['trial length']},
        prev_choice=1 - kept.prev_choice,
    ))
    df = df[(df['trial length'] > 120) & (df['trial length'] < 500)]
    df = df[df['trial length'] - df['iti start'] >= 50]
    df['choice_bin'] = df.choice.map({0: -1, 1: 1})
    df['prev_choice_bin'] = df.prev_choice.map({0: -1, 1: 1})
    df['outcome_bin'] = df.outcome.map({0: -1, 1: 1})
    df['stim_binary'] = np.where(df.Visual_Stim == 90, 1, -1).astype(int)
    return df.reset_index(drop=True)


def trial_windows(trace, trials, task_df, threshold=None):
    """trace: (frames, ...) on the imaging clock. Returns dict of (trials, window frames, ...)."""
    by_id = trials.set_index('vr_trial')
    out = {k: [] for k in SIZES}
    for _, r in task_df.iterrows():
        tr = by_id.loc[r.Trial]
        x = np.array(trace[int(tr.start_frame):int(tr.stop_frame)])
        if threshold is not None:
            x[x < threshold] = 0
        for k, w in zip(SIZES, cut_windows(x, int(r['iti start']))):
            out[k].append(w)
    return {k: np.array(v) for k, v in out.items()}


def normalize_previous_trial(all_activity):
    """Paper normalisation (analysis/notebooks/data_loading.py): % change from the previous trial's
    last 15 frames (first trial: its own first 15), then Gaussian smoothing (sigma 0.8 frames) in time."""
    out = np.zeros_like(all_activity)
    out[0] = (all_activity[0] - all_activity[0, 0:15].mean(axis=0)[None]) * 100
    out[1:] = (all_activity[1:] - all_activity[:-1, -15:].mean(axis=1)[:, None]) * 100
    for n in range(all_activity.shape[2]):
        out[..., n] = gaussian_filter1d(out[..., n], sigma=0.8, axis=1)
    return out


def load_session(path, deconv=True):
    with NWBHDF5IO(path, 'r') as io:
        nwb = io.read()
        trials = nwb.trials.to_dataframe()
        ts = nwb.processing['ophys']['DfOverF']['DfOverF'].timestamps[:]
        frame = lambda t: np.searchsorted(ts, t)
        for c in ['cue_entry', 'iti_start']:
            trials[f'{c}_frame'] = frame(trials[f'{c}_time'].to_numpy()) - trials.start_frame
        task_df = paper_trial_table(trials)
        dff = nwb.processing['ophys']['DfOverF']['DfOverF'].data[:]
        beh = nwb.processing['behavior']
        pos = beh['Position']['position'].data[:]
        vel = beh['BehavioralTimeSeries']['velocity'].data[:]
        movement = np.column_stack([pos[:, 1], pos[:, 0], vel[:, 1], vel[:, 0],
                                    beh['CompassDirection']['view_angle'].data[:]])   # y, x, vy, vx, view angle
        out = dict(trials=trials, task_df=task_df, timestamps=ts,
                   dff_windows=trial_windows(dff, trials, task_df),
                   movement_windows={k: v.transpose(0, 2, 1) for k, v in
                                     trial_windows(movement, trials, task_df).items()})
        if deconv:
            out['deconv_windows'] = trial_windows(nwb.processing['ophys']['Deconvolved']['Deconvolved'].data[:],
                                                  trials, task_df, threshold=0.05)
    out['normalized_activity'] = normalize_previous_trial(
        np.concatenate([out['dff_windows'][k] for k in SIZES], axis=1))
    return out
