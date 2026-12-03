"""Role assignment (S / T / E) and pseudopopulation construction.

Gate 0 established that the unit of analysis cannot be the session: the median session yields 3
choice-coding neurons, so `%TI` per session -- the x-axis of the animal Figure 4c-h dial -- is not
estimable. The composition claim is therefore carried by a **pseudopopulation** built across
sessions, and varied by the within-population composition sweep. This module builds it.

Three roles, disjoint by block (plan §5.5):
    S  neuron selection and snCCGP
    T  population decoder training
    E  independent evaluation
No trial used for selection may train or evaluate the selected population decoder in the same repeat.

Blocks are the split unit because task is blocked. Effector is *interleaved within* block
(160/201 blocks carry both), so a block split preserves effector balance automatically -- but
`target` is constant within a categorization block, so a block-held-out "within-categorization"
score is already a cross-target-category generalization test. `stratified_roles` provides the
trial-level alternative for the labelled compatibility analysis.

Pseudopopulation caveat: pairing trials across sessions destroys noise correlations and inflates
population decoding relative to a simultaneously recorded population. Every result built on it
carries that caveat.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

ROLES = ('S', 'T', 'E')
DEFAULT_BLOCKS_PER_ROLE = {'S': 2, 'T': 1, 'E': 1}      # per task; 4 blocks per task per session


def drop_training_block(trials: pd.DataFrame, sid: str = '') -> tuple[pd.DataFrame, list]:
    """Remove the documented extra training block from an over-length session.

    The README notes one session with a ninth block. Gate 0 identified it as P42CS_2 block 1
    (it duplicates the target of block 2 and precedes the standard cat/mem alternation). The rule
    here is general -- drop leading blocks until 4 categorization and 4 memory blocks remain -- and
    raises if that does not resolve, rather than filtering blindly.
    """
    dropped = []
    t = trials
    while True:
        per = t.groupby('block')['task'].first()
        n_cat, n_mem = (per == 'cat').sum(), (per == 'mem').sum()
        if n_cat == 4 and n_mem == 4:
            return t, dropped
        if len(per) <= 8 or len(dropped) >= 2:
            raise ValueError(f'{sid}: cannot reduce to 4 cat + 4 mem blocks '
                             f'(have {n_cat} cat, {n_mem} mem over {len(per)} blocks)')
        first = per.index[0]
        dropped.append(float(first))
        t = t[t['block'] != first]


def role_assignments(blocks_per_role=None) -> list:
    """Every distinct way to allocate 4 blocks of one task into S/T/E, as index tuples.

    With the default 2/1/1 there are 12. Repeats rotate through these so that no target category is
    permanently confined to one role.
    """
    b = blocks_per_role or DEFAULT_BLOCKS_PER_ROLE
    out = []
    for s in itertools.combinations(range(4), b['S']):
        rest = [i for i in range(4) if i not in s]
        for t in itertools.combinations(rest, b['T']):
            e = tuple(i for i in rest if i not in t)
            out.append((s, t, e))
    return out


def block_roles(trials: pd.DataFrame, repeat: int = 0, blocks_per_role=None,
                sid: str = '') -> pd.Series:
    """Assign each trial a role by block, independently within each task.

    Returns a Series aligned to `trials.index`; trials in a dropped training block get NaN.
    """
    t, _ = drop_training_block(trials, sid)
    plans = role_assignments(blocks_per_role)
    role = pd.Series(index=trials.index, dtype=object)
    for k, task in enumerate(('cat', 'mem')):
        blocks = sorted(t.loc[t['task'] == task, 'block'].unique())
        # offset by task so cat and mem do not rotate in lockstep across repeats
        s_i, t_i, e_i = plans[(repeat + k * 5) % len(plans)]
        for name, idxs in (('S', s_i), ('T', t_i), ('E', e_i)):
            chosen = [blocks[i] for i in idxs]
            role.loc[trials['block'].isin(chosen) & (trials['task'] == task)] = name
    return role


def stratified_roles(trials: pd.DataFrame, repeat: int = 0, fracs=(0.5, 0.25, 0.25),
                     seed: int = 0) -> pd.Series:
    """Trial-level stratified alternative to `block_roles`, for the labelled compatibility analysis.

    Stratified by (task x choice x effector). Leaks target-category context that the block split
    holds out, so it is never the primary split.
    """
    rng = np.random.default_rng(seed + 977 * repeat)
    role = pd.Series(index=trials.index, dtype=object)
    key = (trials['task'].astype(str) + '|' + trials['response'].astype(str)
           + '|' + trials['effector'].astype(str))
    for _, idx in trials.groupby(key.values).groups.items():
        idx = rng.permutation(np.asarray(idx))
        n = len(idx)
        n_s = int(round(fracs[0] * n))
        n_t = int(round(fracs[1] * n))
        role.loc[idx[:n_s]] = 'S'
        role.loc[idx[n_s:n_s + n_t]] = 'T'
        role.loc[idx[n_s + n_t:]] = 'E'
    return role


def cell_ids(trials: pd.DataFrame, cell_keys) -> pd.Series:
    """Condition-cell label per trial, e.g. ('task', 'response') -> 'cat|1.0'."""
    return trials[list(cell_keys)].astype(str).agg('|'.join, axis=1)


def _eligible(sessions, roles, role, sid, trial_mask=None) -> np.ndarray:
    """Boolean mask of trials in `sid` usable for `role`, after any optional filter."""
    m = (roles[sid] == role).to_numpy()
    if trial_mask is not None and sid in trial_mask:
        m = m & np.asarray(trial_mask[sid], bool)
    return m


def pseudopopulation_plan(sessions, roles, role, cell_keys=('task', 'response'),
                          min_per_cell=4, trial_mask=None) -> dict:
    """How many synthetic trials each condition cell can support, and which sessions qualify.

    Call this before building: it reports the cost of a cell definition rather than silently
    dropping sessions, which is how the animal IPW weighting failed here at Gate 0.
    """
    counts, per_session = {}, {}
    for sid, s in sessions.items():
        t = s['trials']
        m = _eligible(sessions, roles, role, sid, trial_mask)
        cid = cell_ids(t, cell_keys)[m]
        c = cid.value_counts().to_dict()
        per_session[sid] = c
        for k, v in c.items():
            counts.setdefault(k, []).append(v)
    all_cells = sorted(counts)
    ok = {sid: all(c.get(k, 0) >= min_per_cell for k in all_cells)
          for sid, c in per_session.items()}
    kept = [sid for sid, v in ok.items() if v]
    n_per_cell = {k: int(min(per_session[sid].get(k, 0) for sid in kept)) for k in all_cells} if kept else {}
    return dict(role=role, cell_keys=tuple(cell_keys), cells=all_cells,
                sessions_kept=kept, sessions_dropped=[sid for sid, v in ok.items() if not v],
                n_per_cell=n_per_cell,
                n_synthetic_trials=int(sum(n_per_cell.values())) if n_per_cell else 0,
                per_session_counts=per_session)


def feasibility_sweep(sessions, roles, neurons, cell_keys=('task', 'response'),
                      thresholds=range(2, 21), role='E', trial_mask=None) -> pd.DataFrame:
    """Neurons-vs-trials tradeoff as the per-cell floor rises.

    `n_per_cell` is the minimum over kept sessions, so one thin session caps the whole
    pseudopopulation. Raising the floor drops thin sessions (losing neurons) and raises the floor
    on synthetic trials. The choice of operating point is a design decision and belongs in the
    notebook, not in a default.
    """
    rows = []
    for k in thresholds:
        p = pseudopopulation_plan(sessions, roles, role, cell_keys, min_per_cell=k,
                                  trial_mask=trial_mask)
        kept = p['sessions_kept']
        n_neu = int(neurons[neurons['sid'].isin(kept)].shape[0])
        rows.append(dict(min_per_cell=k, n_sessions=len(kept), n_neurons=n_neu,
                         n_synthetic_trials=p['n_synthetic_trials'],
                         smallest_cell=min(p['n_per_cell'].values()) if p['n_per_cell'] else 0))
    return pd.DataFrame(rows)


def build_pseudopopulation(sessions, roles, role, neurons, cell_keys=('task', 'response'),
                           window='reply_pre', min_per_cell=4, seed=0, plan=None,
                           n_per_cell=None, replace=False, trial_mask=None,
                           return_picks=False):
    """Stack sessions into one trials x neurons matrix, matched on condition cell.

    Returns (X, meta, neuron_rows). `meta` carries the cell labels for every synthetic trial;
    `neuron_rows` is the subset of `neurons` in column order.

    By default sampling is without replacement and `n_per_cell` is the minimum over kept sessions,
    so no trial appears twice in one repeat. Passing `n_per_cell` with `replace=True` draws a fixed
    number per cell with replacement: acceptable for the **training** role, where no inference is
    made on the trials themselves, and never for **E** -- duplicated evaluation trials inflate
    apparent precision (plan §6.2).
    """
    if replace and role == 'E':
        raise ValueError('refusing to resample evaluation trials with replacement (plan §6.2)')
    plan = plan or pseudopopulation_plan(sessions, roles, role, cell_keys, min_per_cell,
                                         trial_mask=trial_mask)
    kept = plan['sessions_kept']
    if not kept:
        raise ValueError(f'no session supports role {role} with cells {cell_keys}')
    # a scalar request applies the same count to every cell; None falls back to the per-cell minimum
    n_per_cell = (plan['n_per_cell'] if n_per_cell is None
                  else {k: int(n_per_cell) for k in plan['cells']})
    rng = np.random.default_rng(seed)
    cells = [k for k in plan['cells'] if n_per_cell.get(k, 0) > 0]

    cols, all_picks = [], {}
    for sid in kept:
        s = sessions[sid]
        t = s['trials']
        m = _eligible(sessions, roles, role, sid, trial_mask)
        cid = cell_ids(t, cell_keys)
        picks = []
        for k in cells:
            pool = np.flatnonzero(m & (cid == k).to_numpy())
            if len(pool) < n_per_cell[k] and not replace:
                raise ValueError(f'{sid}/{k}: {len(pool)} trials < requested {n_per_cell[k]}')
            picks.append(rng.choice(pool, n_per_cell[k], replace=replace))
        rows = np.concatenate(picks)
        all_picks[sid] = rows
        cols.append(s['X'][window][rows])
    X = np.hstack(cols)
    meta = pd.DataFrame({'cell': np.concatenate([[k] * n_per_cell[k] for k in cells])})
    for i, name in enumerate(cell_keys):
        meta[name] = meta['cell'].str.split('|').str[i]
    nrows = neurons[neurons['sid'].isin(kept)].copy()
    nrows = nrows.set_index('sid').loc[kept].reset_index()   # column order == stacking order
    if len(nrows) != X.shape[1]:
        raise ValueError(f'neuron table ({len(nrows)}) does not match matrix columns ({X.shape[1]})')
    if return_picks:
        return X, meta, nrows, dict(sessions=kept, rows=all_picks)
    return X, meta, nrows


def apply_picks(sessions, picks, source) -> np.ndarray:
    """Rebuild a pseudopopulation matrix from stored picks against a different activity source.

    `source` is a window name or a dict {sid: array}, where the array's first axis is trials. Any
    trailing axes (e.g. time) are preserved, so a time-resolved analysis uses EXACTLY the trials
    the scalar analysis used -- the two are then comparable trial for trial, not merely in
    distribution.
    """
    cols = []
    for sid in picks['sessions']:
        arr = sessions[sid]['X'][source] if isinstance(source, str) else source[sid]
        cols.append(np.asarray(arr)[picks['rows'][sid]])
    return np.concatenate(cols, axis=1)


def aligned_train_eval(sessions, roles, neurons, cell_keys=('task', 'response'),
                       window='reply_pre', min_per_cell=6, seed=0, trial_mask=None,
                       train=('S', 'T'), eval_role='E'):
    """TRAIN and evaluation pseudopopulations spanning EXACTLY the same neurons.

    The two roles can keep different session sets -- a session too thin in E is dropped there but
    not in TRAIN -- which would silently misalign the columns of the two matrices. Reconciling in
    one place is what keeps the scalar, time-resolved, effector and composition analyses on the same
    neurons, and what lets NB2 and NB3 be read against each other.

    `train` collapses the given roles into one training pool. NB2 and NB3 both use S+T where no
    neuron selection happens and T alone where it does, so that selection (on S) can never touch the
    trials that train or evaluate the selected population.
    """
    tr_roles = {sid: r.map(lambda v: 'TRAIN' if v in train else v) for sid, r in roles.items()}
    try:
        Xtr, mtr, nr, ptr = build_pseudopopulation(
            sessions, tr_roles, 'TRAIN', neurons, cell_keys, window=window,
            min_per_cell=min_per_cell, seed=seed, trial_mask=trial_mask, return_picks=True)
        Xev, mev, nr2, pev = build_pseudopopulation(
            sessions, roles, eval_role, neurons, cell_keys, window=window,
            min_per_cell=min_per_cell, seed=seed + 100, trial_mask=trial_mask, return_picks=True)
    except ValueError:
        return None
    common = [s for s in ptr['sessions'] if s in set(pev['sessions'])]
    if not common:
        return None
    keep_tr = nr.sid.isin(common).to_numpy()
    keep_ev = nr2.sid.isin(common).to_numpy()
    nr, nr2 = nr[keep_tr].reset_index(drop=True), nr2[keep_ev].reset_index(drop=True)
    if not nr.neuron_key.equals(nr2.neuron_key):
        raise RuntimeError('neuron order diverged between the training and evaluation pools')
    return dict(Xtr=Xtr[:, keep_tr], mtr=mtr, Xev=Xev[:, keep_ev], mev=mev, nr=nr,
                ptr=dict(sessions=common, rows=ptr['rows']),
                pev=dict(sessions=common, rows=pev['rows']), sessions_used=common)
