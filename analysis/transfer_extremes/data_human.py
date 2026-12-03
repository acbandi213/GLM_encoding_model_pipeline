"""Human MFC / MTL single units (Minxha et al. 2020) from the Human_MFC sub-project's derived files.

Read-only wrapper over `Human_MFC/src/minxha` (built 2026-09-17, NB1): 1,088 non-control neurons, 27 sessions,
13 participants; window `reply_pre` = reply-aligned (-1.0, 0.5] s, firing rate in Hz.

Per session the analysis dict carries
  X      trials x neurons (reply_pre)
  y      choice, 1 = "yes" (response > 0)
  ctx    task, 1 = categorisation, 2 = memory          (the "context" of the animal analyses)
  eff    effector, 1 = button, 2 = eye                 (the built-in positive control: ctx := eff)
  stim   ground truth (1 = yes is correct), for reference only
  neurons  the session's rows of neurons.parquet (region, participant, neuron_key), in column order
`sessions` / `role_manifests` are NB2 / NB3's own objects, for the pseudopopulation decoders.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
HUMAN = os.path.join(ROOT, 'Human_MFC')
DERIVED = os.path.join(HUMAN, 'data', 'derived')
for _p in (ROOT, os.path.join(HUMAN, 'src')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from minxha import preprocessing as pp            # noqa: E402,F401

WINDOW = 'reply_pre'
EFF_CODE = {'button': 1, 'eye': 2}
AREAS = ('dACC', 'preSMA', 'amygdala', 'hippocampus')
MFC = pp.MFC_REGIONS                              # ('dACC', 'preSMA')


def load_human():
    """(S, sessions, role_manifests, neurons): S = {sid: analysis dict}; the rest exactly as NB2 / NB3 build them."""
    act = np.load(os.path.join(DERIVED, 'activity.npz'))
    trials = pd.read_parquet(os.path.join(DERIVED, 'trials.parquet'))
    neurons = pd.read_parquet(os.path.join(DERIVED, 'neurons.parquet'))
    roles_df = pd.read_parquet(os.path.join(DERIVED, 'roles_block.parquet')).reset_index(names='trial')
    cfg = json.load(open(os.path.join(DERIVED, 'config.json')))

    sessions, S = {}, {}
    for sid, tr in trials.groupby('sid', sort=False):
        tr = tr.reset_index(drop=True)
        X = {w: act[f'{sid}__{w}'] for w in cfg['windows']}
        sessions[sid] = dict(sid=sid, trials=tr, X=X, n_trials=len(tr), n_neurons=X[WINDOW].shape[1])
        nl = neurons[neurons.sid == sid].reset_index(drop=True)
        assert len(nl) == X[WINDOW].shape[1], f'{sid}: neuron table and activity columns differ'
        S[sid] = dict(sid=sid, animal=nl.participant.iloc[0], X=np.asarray(X[WINDOW], float),
                      y=(tr['response'].to_numpy() > 0).astype(int), ctx=tr['context'].to_numpy().astype(int),
                      eff=tr['effector'].map(EFF_CODE).to_numpy().astype(int),
                      stim=(tr['truth'].to_numpy() > 0).astype(int), neurons=nl)
    role_manifests = {int(rep): {sid: g.sort_values('trial').set_index('trial')['role'] for sid, g in d.groupby('sid')}
                      for rep, d in roles_df.groupby('repeat')}
    return S, sessions, role_manifests, neurons


def reply_psth(neuron_keys, t0=-1.5, t1=1.0, binsize=0.25, step=0.025):
    """{neuron_key: (rates trials x time in Hz, bin centres in s)} reply-aligned, with NB1's PSTH settings."""
    from minxha import io as mio
    neurons = pd.read_parquet(os.path.join(DERIVED, 'neurons.parquet')).set_index('neuron_key')
    raw = os.path.join(HUMAN, 'data', 'raw')
    recs, out = {}, {}
    for k in neuron_keys:
        r = neurons.loc[k]
        if r.dataset not in recs:
            recs[r.dataset] = mio.load_records(raw, r.dataset)
        out[k] = pp.psth(recs[r.dataset][int(r.source_index)], 'reply', t0, t1, binsize=binsize, step=step)
    return out
