"""Time-resolved inputs shared by AM2-AM4: one task's windowed activity around one event, on one trial half, normalised.

    task_data(c, task, align, ...)   dict(X (trials, n, B), y, t (B,), ix (pipeline-trial index), cov)
    ALIGN_PAIRS                      (task-1 alignment, task-2 alignment) pairs analysed in each species

Normalisation (label-free, computed on the trials returned):
    'ztask'   every neuron z-scored over the trials of THIS task, separately at every bin = the pipeline's convention
              (zctx) applied per time bin. A readout trained in the other task therefore meets data centred on their own
              task mean (also Tafazoli's per-task mean subtraction at each time point).
    'none'    raw windows; use fixed_scale() to put two tasks on one scale per neuron (one mean and SD over both tasks and
              all bins) when a readout must be applied truly unchanged ('zfixed').

Mouse alignments are shared by the two tasks ('turn' = paths.MOUSE_ANCHOR, 'cue', 'entry'); FEF alignments belong to one
task each, so a (train bin, test bin) pair of an across-task map can come from two different events.
"""
from __future__ import annotations

import numpy as np

from analysis.adapted_methods.lib import paths as P
from analysis.adapted_methods.lib import cache as CA, readout as RO

ALIGN_PAIRS = {'mouse': (('turn', 'turn'), ('cue', 'cue')),
               'fef': (('sac_targ', 'pur_targ'), ('sac_move', 'pur_move'), ('sac_targ', 'pur_move'))}
EVENT_LABEL = {'turn': 'turn onset', 'iti': 'turn onset', 'entry': 'turn entry', 'cue': 'cue onset', 'sac_targ': 'target onset',
               'sac_go': 'go cue', 'sac_move': 'saccade onset', 'pur_targ': 'target-motion onset', 'pur_move': 'pursuit onset'}


def task_data(c, task, align, half='decode', signal=None, win=None, step=None, norm='ztask', with_cov=False, keep=None):
    """Windowed activity of one task around one event. half: 'decode' / 'label' / None (all pipeline trials);
    keep: optional boolean mask over the pipeline trials of the session (e.g. correct trials)."""
    X, t, ix, cov = CA.aligned(c, align, signal=signal, win=win, step=step, with_cov=with_cov)
    m = c['ctx'][ix] == task
    if half is not None:
        m &= c[half][ix]
    if keep is not None:
        m &= np.asarray(keep, bool)[ix]
    X = X[m].astype(np.float64)
    if norm == 'ztask':
        X = RO._z(X)
    elif norm != 'none':
        raise ValueError(norm)
    return dict(X=X, y=c['y'][ix][m].astype(int), t=t, ix=ix[m], cov=None if cov is None else cov[m], task=task, align=align)


def fixed_scale(*parts):
    """One mean and SD per neuron over all trials and bins of the given raw arrays (trials, n, B); returns the arrays
    on that common scale (the 'zfixed' convention: nothing task- or time-specific is removed)."""
    flat = np.concatenate([p.transpose(0, 2, 1).reshape(-1, p.shape[1]) for p in parts], 0)
    mu = flat.mean(0); sd = flat.std(0); sd = np.where(sd == 0, 1.0, sd)
    return [(p - mu[None, :, None]) / sd[None, :, None] for p in parts]


def floor_ok(y, min_per=P.MIN_PER):
    """The paper's trial floor for one task: both sides present with at least min_per trials."""
    return len(y) > 0 and len(np.unique(y)) == 2 and np.bincount(y, minlength=2).min() >= min_per


def window_index(t, lo, hi):
    """Bins whose centre lies in [lo, hi) seconds."""
    return np.flatnonzero((t >= lo) & (t < hi))


def bin_at(t, t0):
    return int(np.argmin(np.abs(np.asarray(t) - t0)))
