"""THE definition of every analysis window in the paper, and the loaders of the aligned data store that `00_data_build.ipynb` writes.

Mouse: one normalised trial = 179 frames at 15.6 Hz, four epochs concatenated (core/prepare_glm_data.py):
    0-14     trial frames 0-14 (trial start)
    15-59    trial frames 15-59 (trial-start-locked; cue onset at median frame 10)
    60-104   the 45 frames before ITI start. ITI start = arrival at the end of the arm = "turn onset" in the paper
    105-178  the LAST 74 frames of the trial (ITI start sits at 75 - D in this block, D = trial length - ITI start; D = 75 on ~half the trials)
Normalisation: dF/F minus the previous trial's last 15 frames, x100, Gaussian sigma 0.8 frames (DataLoader.normalize_activity_previous_trial).
The mouse enters the turn (maze y >= 500) a median 1.15 s before turn onset.

Macaque: spike counts in [-50, +50) ms around saccade / pursuit onset (fef/config.py EPOCH_SACCADE / EPOCH_PURSUIT). Unchanged.

PAPER_WINDOW is the window of the mouse index AND of every mouse readout (Figs 3-4, ED 4-7). Until v4 (2026-10-22) the mouse index and the
Fig. 3-4 readouts used 'fig3f' (kept as LEGACY_WINDOW so old caches and numbers reproduce); Fig. 2 always used the -2 to -1 s window.
"""
import os, pickle
import numpy as np

FS = 15.6
PAPER_WINDOW = 'pre_2_1'
LEGACY_WINDOW = 'fig3f'
ENTRY_Y = 500           # maze y at which the mouse enters the turn
LAT = 3                 # movement channel: lateral ball velocity (x_velocity)

# fixed-frame windows: name -> (description, list of (start, stop) on the 179-frame array)
MOUSE_WINDOWS = {
    'pre_2_1': ('−2 to −1 s before turn onset (the decision window; Fig. 2 and, from v5, everything)', [(75, 90)]),
    'fig3f':   ('legacy v1-v4 window: trial frames 0-59 + −1.92..0 s + the first 15 frames of the last-74 block', [(0, 60), (75, 120)]),
    'cue':     ('+0.96 to +3.85 s after trial start (cue and early stem)', [(15, 60)]),
    'pre_3_0': ('the 3 s before turn onset', [(60, 105)]),
    'pre_1_0': ('−1 to 0 s before turn onset (the turn itself)', [(90, 105)]),
}
# per-trial windows (need the trial's ITI length D or turn entry): name -> description
MOUSE_TRIAL_WINDOWS = {
    'pre_entry': 'the 0.96 s before turn entry (maze y >= 500), trial by trial, clipped to the 45-frame pre-arrival epoch',
    'post_1':    '0 to +0.96 s after turn onset, truly ITI-start-locked',
}
GRID_ORDER = ['cue', 'fig3f', 'pre_3_0', 'pre_2_1', 'pre_entry', 'pre_1_0', 'post_1']

def describe(name):
    return MOUSE_WINDOWS[name][0] if name in MOUSE_WINDOWS else MOUSE_TRIAL_WINDOWS[name]

def window_mean(na, name, D=None, entry=None):
    """(trials, 179, units) -> (trials, units). D (ITI length) and entry (turn entry, frames relative to ITI start, <= 0) per trial
    are needed for the per-trial windows only."""
    if name in MOUSE_WINDOWS:
        return np.concatenate([na[:, a:b] for a, b in MOUSE_WINDOWS[name][1]], 1).mean(1)
    out = np.empty((na.shape[0], na.shape[2]), np.float32)
    for i in range(na.shape[0]):
        if name == 'post_1':
            a = 105 + max(0, 75 - int(D[i])); out[i] = na[i, a:a + 15].mean(0)
        elif name == 'pre_entry':
            b = 105 + int(entry[i]); a = max(60, b - 15); out[i] = na[i, a:max(b, a + 1)].mean(0)
        else:
            raise KeyError(name)
    return out

def normalise(dff):
    """DataLoader.normalize_activity_previous_trial, vectorised (float32)."""
    from scipy.ndimage import gaussian_filter1d
    na = np.empty_like(dff); na[0] = (dff[0] - dff[0, :15].mean(0)) * 100; na[1:] = (dff[1:] - dff[:-1, -15:].mean(1)[:, None]) * 100
    return gaussian_filter1d(na, sigma=.8, axis=1)

# ── the store ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────
BASE_DATA_PATH = '/Volumes/Akhil Data/Akhil/ProcessedData'
STORE = os.path.join(BASE_DATA_PATH, '_paper_data_store')

def store_path(kind, window):
    """kind: 'uni' (the 39 unisensory sessions, gate0_epoch_cache layout) | 'uni_running' | 'pairs' (uni -> conflict pairs, pairs_epochs layout)."""
    return os.path.join(STORE, f'mouse_{kind}_{window}.pkl')

def load_uni(window):
    """{'mouse/date': {'epochs': {window: X}, 'trials', 'neurons'}} -- drop-in for gate0_epoch_cache.pkl (sn.prepare_session(entry, window))."""
    if window == LEGACY_WINDOW:
        with open(os.path.join(BASE_DATA_PATH, 'gate0_epoch_cache.pkl'), 'rb') as f: return pickle.load(f)
    with open(store_path('uni', window), 'rb') as f: return pickle.load(f)

def load_pairs(window):
    """uni -> conflict session pairs (setup_switch PAIRS layout) with X averaged over `window`."""
    if window == LEGACY_WINDOW:
        with open(os.path.join(BASE_DATA_PATH, '_ti_td_snccgp_conflict_cache', 'pairs_epochs.pkl'), 'rb') as f: return pickle.load(f)
    with open(store_path('pairs', window), 'rb') as f: return pickle.load(f)

def tag(window):
    """Suffix for cache files that depend on the mouse window: '' for the legacy window (old files keep their names)."""
    return '' if window == LEGACY_WINDOW else f'_{window}'
