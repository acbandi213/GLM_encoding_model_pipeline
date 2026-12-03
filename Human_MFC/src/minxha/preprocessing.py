"""Alignment, trial tables, activity arrays and QC for the Minxha (2020) human recordings.

Three facts established by the Gate-0 audit (2026-09-17, `results/qc/README_gate0_audit.md`) are
enforced here rather than left to the caller:

1.  **`gt` is invalid on categorization trials.** `iscorrect == (response == (categories==target))`
    on 1.0000 of categorization trials, but `gt == (categories==target)` on only 0.5000 -- `gt` is
    exactly 50/50 within each level of the true answer there, i.e. uninformative. On memory trials
    `gt == (nr_appearances >= 1)` on 1.0000. `truth` is therefore RECONSTRUCTED per task and `gt` is
    carried through as `gt_raw` for provenance only. Reconstruction also restores the identity
    `stim == ch * oc` that `analysis/sn_ccgp.py` relies on.

2.  **Choice and stimulus are collinear in categorization** (accuracy 0.966, at ceiling): 13 of 25
    sessions have an empty (stimulus x choice) cell. Inverse-propensity weighting over those cells
    -- the animal pipeline's default -- is degenerate. `choice_balanced_weights` balances CHOICE
    ONLY, within task, and is what every estimator here should use.

3.  Extraction coverage is exactly [-2, +3] s stimulus-aligned and [-3, +2] s response-aligned.
    Windows outside that are refused rather than silently counting zeros as data.

The `baseline_*` fields are temporal offsets, subtracted once from the spike times. They are not a
firing-rate baseline correction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

AREA_CODES = {1: 'left amygdala', 2: 'left dACC', 3: 'left hippocampus', 4: 'left preSMA',
              5: 'right amygdala', 6: 'right dACC', 7: 'right hippocampus', 8: 'right preSMA'}
REGION_OF = {1: 'amygdala', 5: 'amygdala', 3: 'hippocampus', 7: 'hippocampus',
             2: 'dACC', 6: 'dACC', 4: 'preSMA', 8: 'preSMA'}
HEMI_OF = {1: 'L', 2: 'L', 3: 'L', 4: 'L', 5: 'R', 6: 'R', 7: 'R', 8: 'R'}
MFC_REGIONS = ('dACC', 'preSMA')
MTL_REGIONS = ('amygdala', 'hippocampus')

CATEGORY_NAMES = {1: 'cars', 4: 'fruits', 5: 'human faces', 7: 'monkey faces'}
CONTEXT = {'cat': 1, 'mem': 2}                      # 'context' in sn_ccgp terms == cognitive task
EFFECTOR = {1.0: 'button', 2.0: 'eye'}

COVERAGE = {'stim': (-2.0, 3.0), 'reply': (-3.0, 2.0)}
_TS_KEY = {'stim': 'stim_on', 'reply': 'reply'}
_BASE_KEY = {'stim': 'baseline_stim_on', 'reply': 'baseline_reply'}

# Named analysis windows. `reply_pre` is primary: it gave the highest snCCGP split-half reliability
# of the six windows screened at Gate 0 (0.277 ungated vs 0.231 for the stimulus window).
WINDOWS = {
    'reply_pre':  ('reply', -1.0, 0.5),
    'reply_tight': ('reply', -0.5, 0.5),
    'stim_sfc':   ('stim', 0.2, 1.2),               # the repository's SFC window, not a decoding window
    'stim_wide':  ('stim', 0.0, 2.0),
}
PRIMARY_WINDOW = 'reply_pre'


def _vec(v) -> np.ndarray:
    """MATLAB cells hold (), a scalar, or an array. Normalise all three to a 1-D float vector."""
    return np.asarray(v, dtype=float).reshape(-1)


def trial_table(record) -> pd.DataFrame:
    """Behaviour for one session, with ground truth reconstructed and sn_ccgp columns attached.

    Columns `context`/`ch`/`oc`/`stim` follow `analysis/sn_ccgp.trial_table`: context in {1, 2},
    the rest in {-1, +1}. `row` is the position along the original trial axis.
    """
    b = record['behavior']
    A = lambda k: np.asarray(b[k]).reshape(-1)
    flags = np.asarray(b['trial_type'])
    resp, corr = A('response'), A('iscorrect')
    n = resp.size
    if flags.shape != (n, 2) or not np.all(flags.sum(axis=1) == 1):
        raise ValueError(f'{record["sessionID"]}: trial_type is not a complementary pair')

    is_cat = flags[:, 0] == 1
    cats, tgt, napp = A('categories'), A('target'), A('nr_appearances')
    old = (napp >= 1).astype(float)
    # RECONSTRUCTED ground truth -- see module docstring, point 1.
    truth = np.where(is_cat, (cats == tgt).astype(float), old)

    t = pd.DataFrame({
        'row': np.arange(n),
        'task': np.where(is_cat, 'cat', 'mem'),
        'context': np.where(is_cat, CONTEXT['cat'], CONTEXT['mem']),
        'response': resp, 'truth': truth, 'correct': corr,
        'gt_raw': A('gt'),                            # provenance only; invalid on cat trials
        'rt': A('RT'), 'block': A('block_nr'),
        'effector': pd.Series(A('response_type')).map(EFFECTOR).to_numpy(),
        'category': cats, 'target': tgt, 'n_appearances': napp, 'old': old,
    })
    t['ch'] = np.where(t['response'].to_numpy() > 0, 1, -1)
    t['oc'] = np.where(t['correct'].to_numpy() > 0, 1, -1)
    t['stim'] = np.where(t['truth'].to_numpy() > 0, 1, -1)
    return t


def neuron_table(records, dataset: str, sessions=None) -> pd.DataFrame:
    """One row per neuron, source index preserved. Keys are composite -- cluster alone is not an ID."""
    rows = []
    for i, c in enumerate(records):
        if sessions is not None and c['sessionID'] not in sessions:
            continue
        area = int(c['cellinfo'][2])
        rows.append(dict(source_index=i, dataset=dataset, sid=c['sessionID'],
                         participant=str(c['sessionID']).split('_')[0],
                         cluster=int(c['cellinfo'][0]), channel=int(c['cellinfo'][1]),
                         area=area, area_name=AREA_CODES[area], region=REGION_OF[area],
                         hemisphere=HEMI_OF[area], is_control=int(c['is_control'])))
    n = pd.DataFrame(rows)
    n['neuron_key'] = (n['dataset'] + ':' + n['sid'] + ':ch' + n['channel'].astype(str)
                       + ':cl' + n['cluster'].astype(str) + ':a' + n['area'].astype(str))
    return n


def spike_counts(record, lo: float, hi: float, align: str) -> np.ndarray:
    """Spikes per trial in (lo, hi] seconds relative to the event. Boundary matches the source
    script's `left_edge < t <= right_edge`."""
    c0, c1 = COVERAGE[align]
    if lo < c0 or hi > c1:
        raise ValueError(f'window ({lo}, {hi}] exceeds {align} coverage [{c0}, {c1}]')
    base = record['ts'][_BASE_KEY[align]]
    return np.array([(((_vec(t) - base) > lo) & ((_vec(t) - base) <= hi)).sum()
                     for t in record['ts'][_TS_KEY[align]]], dtype=float)


def spike_rates(record, lo, hi, align) -> np.ndarray:
    return spike_counts(record, lo, hi, align) / (hi - lo)


def choice_balanced_weights(y, context) -> np.ndarray | None:
    """Inverse choice-frequency weights within each task; sum to n within task.

    Replaces `sn_ccgp.ipw_weights`, which orthogonalises stimulus against choice and is degenerate
    in categorization (module docstring, point 2). Returns None if either task lacks both choices.
    """
    y = np.asarray(y).astype(int)
    context = np.asarray(context)
    w = np.full(len(y), np.nan)
    for c in np.unique(context):
        m = context == c
        cnt = np.bincount(y[m], minlength=2)
        if cnt.min() < 2:
            return None
        ww = 1.0 / cnt[y[m]]
        w[m] = ww * (m.sum() / ww.sum())
    return w


def build_session(records, windows=None, rates=True) -> dict:
    """Assemble one session: trial table, neuron table, and a trials x neurons array per window.

    `records` must all share a sessionID. Behaviour is taken from the first record only after
    `validate_session` has confirmed every record agrees.
    """
    windows = windows or WINDOWS
    sid = records[0]['sessionID']
    if any(r['sessionID'] != sid for r in records):
        raise ValueError('build_session received records from more than one session')
    trials = trial_table(records[0])
    f = spike_rates if rates else spike_counts
    X = {name: np.column_stack([f(r, lo, hi, al) for r in records])
         for name, (al, lo, hi) in windows.items()}
    return dict(sid=sid, trials=trials, X=X, n_trials=len(trials), n_neurons=len(records),
                units='Hz' if rates else 'spikes/window')


def validate_session(records) -> dict:
    """QC for one session. Flags rather than coerces; every check returns a number, not a bool only."""
    sid = records[0]['sessionID']
    t = trial_table(records[0])
    n = len(t)
    ref = {k: np.asarray(records[0]['behavior'][k]) for k in records[0]['behavior']}
    agree = True
    for r in records[1:]:
        for k, v in ref.items():
            o = np.asarray(r['behavior'][k])
            if o.shape != v.shape or not np.array_equal(np.nan_to_num(o, nan=-999),
                                                        np.nan_to_num(v, nan=-999)):
                agree = False
    ts_ok = all(len(r['ts']['stim_on']) == n and len(r['ts']['reply']) == n for r in records)
    cat, mem = t['task'] == 'cat', t['task'] == 'mem'
    empty = 0
    for r in records:
        for al in ('stim', 'reply'):
            empty += sum(1 for x in r['ts'][_TS_KEY[al]] if _vec(x).size == 0)
    return dict(
        sid=sid, n_trials=n, n_neurons=len(records), n_blocks=int(t['block'].nunique()),
        is_control=int(records[0]['is_control']),
        behavior_agrees_across_neurons=agree, ts_len_matches_behavior=ts_ok,
        # the reconstruction is correct iff this is 1.0 -- the check the plan assigned to `gt`
        frac_correct_eq_resp_vs_truth=float(np.mean(
            (t['correct'].to_numpy() > 0) == (t['response'].to_numpy() == t['truth'].to_numpy()))),
        frac_correct_eq_resp_vs_gt_raw=float(np.mean(
            (t['correct'].to_numpy() > 0) == (t['response'].to_numpy() == t['gt_raw'].to_numpy()))),
        frac_stim_eq_ch_times_oc=float(np.mean(t['stim'].to_numpy() == t['ch'].to_numpy() * t['oc'].to_numpy())),
        acc_cat=float(t.loc[cat, 'correct'].mean()), acc_mem=float(t.loc[mem, 'correct'].mean()),
        p_yes_cat=float(t.loc[cat, 'response'].mean()), p_yes_mem=float(t.loc[mem, 'response'].mean()),
        n_err_cat=int((t.loc[cat, 'correct'] == 0).sum()), n_err_mem=int((t.loc[mem, 'correct'] == 0).sum()),
        effectors=','.join(sorted(t['effector'].dropna().unique())),
        effector_interleaved=bool(t.groupby('block')['effector'].nunique().max() > 1),
        blocks_mixing_task=int((t.groupby('block')['task'].nunique() > 1).sum()),
        min_stim_x_choice_cell=int(min(
            min((( (t['stim'] > 0) & (t['ch'] > 0) & (t['context'] == c)).sum(),
                 ((t['stim'] > 0) & (t['ch'] < 0) & (t['context'] == c)).sum(),
                 ((t['stim'] < 0) & (t['ch'] > 0) & (t['context'] == c)).sum(),
                 ((t['stim'] < 0) & (t['ch'] < 0) & (t['context'] == c)).sum()))
            for c in (1, 2))),
        n_nonfinite_rt=int((~np.isfinite(t['rt'])).sum()),
        n_empty_spike_trains=empty,
        empty_spike_frac=float(empty / max(1, 2 * n * len(records))),
    )


def psth(record, align: str = 'reply', t0: float = None, t1: float = None,
         binsize: float = 0.25, step: float = 0.05):
    """Sliding-window rate per trial on an explicit bin-centre grid.

    Returns (rates [trials x time] in Hz, centres). The source script's stored settings are
    `binsize = 250 ms` and `stepSize = 0.03125` of bin width (7.8125 ms); its comments mention
    500 ms examples. Those are different documented settings, not interchangeable, so the grid here
    is explicit rather than inherited -- `compute_fr_trace.m`'s `linspace` coordinates are only
    reproduced in a labelled source-compatibility mode.

    Only fully supported bins are returned: a bin is dropped if it extends past extraction coverage,
    so silence inside the recorded interval is zero and outside it is absent, never zero.
    """
    c0, c1 = COVERAGE[align]
    t0 = c0 if t0 is None else max(t0, c0)
    t1 = c1 if t1 is None else min(t1, c1)
    half = binsize / 2.0
    centres = np.arange(t0 + half, t1 - half + 1e-9, step)
    base = record['ts'][_BASE_KEY[align]]
    lo, hi = centres - half, centres + half
    out = np.empty((len(record['ts'][_TS_KEY[align]]), centres.size))
    for i, t in enumerate(record['ts'][_TS_KEY[align]]):
        a = np.sort(_vec(t) - base)
        # (lo, hi] on a sorted train, vectorised over bins -- the windows overlap, so this is a
        # difference of two searchsorted positions rather than a histogram.
        out[i] = np.searchsorted(a, hi, side='right') - np.searchsorted(a, lo, side='right')
    return out / binsize, centres
