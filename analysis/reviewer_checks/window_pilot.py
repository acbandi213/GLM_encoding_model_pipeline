"""Mouse window pilot (reviewer checks, before Stage 1): how much do the index, the TI / TD labels and the subset readouts depend on
which frames are averaged? ALL FIGURE CODE LIVES IN THE NOTEBOOK (window_pilot.ipynb).

Window matrices are rebuilt from neural_activity_windows_dff.npz with the paper's normalisation (previous trial's last 15 frames
subtracted, x100, Gaussian sigma 0.8 frames; DataLoader.normalize_activity_previous_trial) and checked against the stored fig3f
matrix. Index, classes and readouts are the sandbox functions themselves (neuron_index, classify, _three_job, cd_decode), called
directly so that nothing is written into analysis/sandbox/cache. Per-session window matrices are cached in
analysis/reviewer_checks/cache/windows/.

Array frames (179 per trial): 0-14 trial start | 15-59 trial-start-locked | 60-104 the 45 frames before ITI start (turn onset in the
paper's convention) | 105-178 the LAST 74 frames of the trial (ITI start sits at 75 - D in that block, D = trial length - ITI start).
"""
import os, sys, pickle
import numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter1d

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
import analysis.sn_ccgp as sn
from analysis.sandbox import sandbox as sb

BASE = '/Volumes/Akhil Data/Akhil/ProcessedData'
CACHE = os.path.join(ROOT, 'analysis', 'reviewer_checks', 'cache', 'windows')
LABELS = os.path.join(ROOT, 'analysis', 'sandbox', 'cache', '21d052f8', 'labels.csv')
FULL = os.path.join(ROOT, 'analysis', 'sandbox', 'cache', '447cc4c5')
MOUSE = 'Mouse PPC — choice'
FS = 15.6
ENTRY_Y = 500             # maze y at which the mouse enters the turn (stem ends at ~510)
LAT = 3                   # movement channel: lateral ball velocity (x_velocity), as analysis/behavior_supp/ti_td_trial.py

# name -> (description, function of (na, D, entry) -> (trials, neurons)); na = normalised (trials, 179, neurons)
def _mean(na, *sl): return np.concatenate([na[:, s] for s in sl], 1).mean(1)
def _post_aligned(na, D, n=15):
    """First n frames after ITI start, taken where they really are in the last-74 block (start index 75 - D, clipped at 0)."""
    out = np.empty((na.shape[0], na.shape[2]), np.float32)
    for i, d in enumerate(D):
        a = 105 + max(0, 75 - int(d)); out[i] = na[i, a:a + n].mean(0)
    return out
def _pre_entry(na, entry, n=15):
    """The n frames before turn entry (maze y >= ENTRY_Y), inside the 45-frame pre-ITI epoch; clipped at its start."""
    out = np.empty((na.shape[0], na.shape[2]), np.float32)
    for i, e in enumerate(entry):
        b = 105 + int(e); a = max(60, b - n); out[i] = na[i, a:max(b, a + 1)].mean(0)
    return out

WINDOWS = {
    'fig3f':        ('paper index + Figs 4-5 readouts: trial frames 0-59, -1.92..0 s and the first 15 frames of the last-74 block', lambda na, D, en: _mean(na, slice(0, 60), slice(75, 120))),
    'fig3f_fixed':  ('fig3f with the post piece truly ITI-start-locked (0..+0.96 s)', lambda na, D, en: (60 * _mean(na, slice(0, 60)) + 30 * _mean(na, slice(75, 105)) + 15 * _post_aligned(na, D)) / 105),
    'no_post':      ('fig3f without the post-turn piece: trial frames 0-59 + -1.92..0 s', lambda na, D, en: _mean(na, slice(0, 60), slice(75, 105))),
    'cue':          ('trial-start-locked +0.96..+3.85 s (cue and early stem)', lambda na, D, en: _mean(na, slice(15, 60))),
    'pre_3_0':      ('the 3 s before turn onset (-2.88..0 s)', lambda na, D, en: _mean(na, slice(60, 105))),
    'pre_2_1':      ('Fig. 2 decision window, -1.92..-0.96 s before turn onset', lambda na, D, en: _mean(na, slice(75, 90))),
    'pre_1_0':      ('-0.96..0 s before turn onset (the turn itself)', lambda na, D, en: _mean(na, slice(90, 105))),
    'pre_entry':    ('the 0.96 s before turn entry (maze y >= 500), trial by trial', lambda na, D, en: _pre_entry(na, en)),
    'post_1':       ('0..+0.96 s after turn onset (ITI-start-locked)', lambda na, D, en: _post_aligned(na, D)),
}

def session_windows(sid, group, overwrite=False):
    """{window: (trials, len(group)) float32} for one session, plus y, ctx, D, entry. Cached."""
    f = os.path.join(CACHE, f'{sid}.pkl')
    if os.path.exists(f) and not overwrite:
        with open(f, 'rb') as fh: return pickle.load(fh)
    os.makedirs(CACHE, exist_ok=True)
    with open(os.path.join(BASE, 'gate0_epoch_cache.pkl'), 'rb') as fh: G0 = pickle.load(fh)
    k = sid.replace('_', '/', 1); mouse, date = k.split('/'); e0 = G0[k]
    rows = e0['trials'].trial_row.to_numpy(); t, Xref = sn.prepare_session(e0, 'fig3f'); del G0
    w = np.load(os.path.join(BASE, mouse, date, 'neural_activity_windows_dff.npz'))
    dff = np.concatenate([w[q][:, :, group] for q in ('baseline', 'stimulus', 'choice', 'iti')], 1).astype(np.float32)
    na = np.empty_like(dff); na[0] = (dff[0] - dff[0, :15].mean(0)) * 100; na[1:] = (dff[1:] - dff[:-1, -15:].mean(1)[:, None]) * 100
    na = gaussian_filter1d(na, sigma=.8, axis=1)[rows]; del dff
    td = pd.read_csv(os.path.join(BASE, mouse, date, 'task_df_pruned.csv')).reset_index(drop=True).iloc[rows]
    D = (td['trial length'] - td['iti start']).to_numpy()
    mv = np.load(os.path.join(BASE, mouse, date, 'movement_windows.npz')); yc = mv['choice'][rows, 0]
    vx = np.nan_to_num(np.concatenate([mv[q][:, LAT] for q in ('baseline', 'stimulus', 'choice', 'iti')], 1)[rows])[:, :, None]   # lateral ball velocity, same frames
    entry = np.array([np.argmax(r >= ENTRY_Y) - 45 if (r >= ENTRY_Y).any() else np.nan for r in yc], float)
    n_no_entry = int(np.isnan(entry).sum()); entry = np.where(np.isnan(entry), np.nanmedian(entry), entry)
    out = dict(sid=sid, group=np.asarray(group, int), y=(t['ch'].to_numpy() > 0).astype(int), ctx=t['context'].to_numpy().astype(int),
               D=D, entry=entry, n_no_entry=n_no_entry, X={k_: np.asarray(fn(na, D, entry), np.float32) for k_, (_, fn) in WINDOWS.items()},
               V={k_: np.asarray(fn(vx, D, entry), np.float32) for k_, (_, fn) in WINDOWS.items()})
    err = float(np.abs(out['X']['fig3f'] - Xref[:, group]).max() / np.abs(Xref[:, group]).max())
    assert err < 1e-5, f'{sid}: rebuilt fig3f differs from the stored matrix ({err:.2g})'
    with open(f, 'wb') as fh: pickle.dump(out, fh, protocol=4)
    return out

def entry_for(W, window):
    """A sandbox-style session entry whose X has the group neurons in their original column positions."""
    n = int(W['group'].max()) + 1; X = np.zeros((len(W['y']), n), np.float32); X[:, W['group']] = W['X'][window]
    return dict(X=X, y=W['y'], ctx=W['ctx'], group=W['group'], stim=None, animal=W['sid'].split('_')[0])

def label_rows(Ws, window, S, seeds):
    """The sandbox label table (index per neuron on all trials and on both halves of each split), cut over the pilot sessions."""
    parts = []
    for six, W in enumerate(Ws):
        e = entry_for(W, window)
        for seed in [-1] + list(seeds):
            parts += sb._index_job(MOUSE, W['sid'], seed, e, six, S)
    Lw = pd.concat(parts, ignore_index=True); Lw = Lw[np.isfinite(Lw.snCCGP)]
    return sb.classify(Lw, S).assign(window=window)

def three_point(Ws, label_tab, readout_window, S, seeds, six_of):
    """sandbox._three_job with labels from `label_tab` and readouts on `readout_window`; session means as sandbox.three_point."""
    rows = []
    for W in Ws:
        e = entry_for(W, readout_window); Ls = label_tab[label_tab.sid == W['sid']]
        for seed in seeds:
            rows += sb._three_job(MOUSE, W['sid'], seed, e, six_of[W['sid']], Ls[Ls.seed == seed], S)
    T = pd.DataFrame(rows)
    return T.groupby(['sid', 'pop'], as_index=False)[['within_cd', 'across_cd', 'cos_cd']].mean()

def population(Ws, window, S, source='X'):
    """All choice neurons (source 'X') or lateral running speed alone (source 'V'), all trials: sandbox cd_decode on per-task
    z-scored activity (the s2 readout)."""
    rows = []
    for W in Ws:
        X = sb.zctx(W[source][window], W['ctx']); r = sb.cd_decode(X, W['y'], W['ctx'], S)
        if r: rows.append(dict(sid=W['sid'], window=window, within=r['within_cd'], across=r['across_cd'], cos=r['cos_cd']))
    return pd.DataFrame(rows)
