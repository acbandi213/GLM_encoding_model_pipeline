"""Item 2 engine — task identity from small groups of choice / direction neurons, and from single neurons.

For each of the paper's 10 interleaved trial splits and both directions (TI / TD labels and tuning strength from one
half, decoding on the other half only):

  neuron sets of size n = 5 and n = 10, N draws each (positions in the choice / direction group)
    TI, TD        drawn from the label-half TI / TD neurons
    random        drawn from the whole group
    matchTI/TD    one group neuron outside the class per drawn class neuron, nearest neighbour without replacement on
                  label-half tuning strength (mean over the two tasks of |d'|) — analysis/nulls_labelfree/a0_tuning.nn_match
    calTI / calmatchTI, calTD / calmatchTD   caliper version (secondary): class neurons that have a partner within 0.1 d'
                  and those partners; n pairs drawn from the caliper pairs

  decoding, per set and window: the pipeline's linear decoder (coding-direction rule, analysis/reuse_separation/lib/decoders.py)
  on a balanced condition tensor — the same number of trials in each (task x choice) cell, redrawn for every neuron draw —
  5-fold cross-validated, task 1 vs task 2 with both choices on each side, features z-scored over all decode-half trials
  (a per-task z-score would remove the task main effect). Choice accuracy on the same tensors is kept as a sanity column.

  single neurons: the same rule with one feature (threshold at the midpoint of the two class means, sign from the means),
  every group neuron, N_SN_DRAWS balanced trial draws.

Windows: 'decode' (the paper's decode window), 'prestim' (mouse: trial start -> stimulus onset, raw dF/F; FEF: -100..0 ms
before target onset) and, mouse only, 'prestim_1s' (-1..0 s before stimulus onset; sensitivity).

Checkpoints: ~/scratch/ti_td_profile/item2/<tag>/<sid>_sets.parquet and <sid>_neurons.parquet.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from analysis.ti_td_profile.lib import paths as P
from analysis.nulls_labelfree import reuse
from analysis.nulls_labelfree.a0_tuning import nn_match, nn_pairs
from analysis.reuse_separation.lib import data as RSD, decoders as D, labels as RSL

SIZES = (5, 10)
MIN_MATCHED = 3           # size 0 = session-matched: n = min(n_TI, n_TD) of the label half, at least this many
WINDOWS = {'decode': 'X', 'prestim': 'Xpre', 'prestim_1s': 'Xpre_1s', 'stim': 'Xstim', 'choice': 'Xchoice'}
DEFAULT_WINDOWS = ('decode', 'prestim', 'prestim_1s')
EPOCH_WINDOWS = ('stim', 'choice')     # mouse: stimulus / choice epoch of the trial; FEF: 50..150 ms after target onset / the movement window
SETS = ('TI', 'matchTI', 'random', 'matchTD', 'TD')
CALIPER = 0.1
N_PAIRINGS = 20           # distinct nearest-neighbour pairings of the whole class per split (caliper sets)
N_SN_DRAWS = 20           # balanced trial draws for the single-neuron accuracies
TAG_CODE = {'mouse': 0, 'fef': 1}
COMP_DIRS = (('A', 'B'), ('B', 'A'))

_ONE = {}                 # the single session a worker holds


def _session(tag, sid):
    if _ONE.get('key') != (tag, sid):
        _ONE.clear()
        e = RSD.load(tag, sid, cache=False)
        f = os.path.join(P.STORE, 'epochs', tag, f'{sid}.npz')
        if os.path.exists(f):
            z = np.load(f); e.update({k: z[k] for k in z.files})
        if tag == 'fef':
            e['Xchoice'] = e['X']                                         # FEF choice epoch = the movement window
        _ONE.update(key=(tag, sid), e=e)
    return _ONE['e']


def draw_sets(rng, lab, n_group, n, n_draws):
    """{set name: (n_draws, n) positions in the group}; empty if the label half has fewer than n TI or TD neurons."""
    ti, td, st = lab['ti'], lab['td'], lab['strength']
    if min(len(ti), len(td)) < n:
        return {}
    valid = np.flatnonzero(np.isfinite(st))
    out = {'TI': np.stack([rng.choice(ti, n, replace=False) for _ in range(n_draws)]),
           'TD': np.stack([rng.choice(td, n, replace=False) for _ in range(n_draws)]),
           'random': np.stack([rng.choice(n_group, n, replace=False) for _ in range(n_draws)])}
    for cls, full in (('TI', ti), ('TD', td)):
        pool = np.setdiff1d(valid, full)
        if len(pool) >= n:
            out[f'match{cls}'] = np.stack([nn_match(t, pool, st, rng) for t in out[cls]])
        pairs = []
        for _ in range(N_PAIRINGS):
            tt, mm, dd = nn_pairs(full, pool, st, rng)
            keep = np.flatnonzero(dd <= CALIPER)
            if len(keep) >= n:
                pairs.append((tt[keep], mm[keep]))
        if len(pairs) == N_PAIRINGS:
            a, b = [], []
            for _ in range(n_draws):
                tt, mm = pairs[rng.integers(N_PAIRINGS)]
                s = rng.choice(len(tt), n, replace=False)
                a.append(tt[s]); b.append(mm[s])
            out[f'cal{cls}'], out[f'calmatch{cls}'] = np.stack(a), np.stack(b)
    return out


def single_neuron(Xb, s, n_folds=D.N_FOLDS):
    """The coding-direction rule with one feature, for every neuron at once. Xb (draws, 4, m, G); s = dichotomy signs of
    the four conditions. Returns (draws, G) 5-fold accuracies (NaN where the two training class means coincide)."""
    m = Xb.shape[-2]
    fold = np.arange(m) % n_folds
    accs = []
    for f in range(n_folds):
        te = fold == f
        mu = Xb[:, :, ~te, :].mean(2)                                    # (draws, 4, G) condition means, training trials
        mu1, mu0 = mu[:, s > 0].mean(1), mu[:, s < 0].mean(1)            # (draws, G)
        sgn = np.sign(mu1 - mu0); mid = .5 * (mu1 + mu0)
        p1 = (Xb[:, :, te, :] - mid[:, None, None, :]) * sgn[:, None, None, :] > 0
        acc = .5 * (p1[:, s > 0].mean((1, 2)) + (~p1[:, s < 0]).mean((1, 2)))
        accs.append(np.where(sgn != 0, acc, np.nan))
    with np.errstate(invalid='ignore'):
        return np.nanmean(accs, axis=0)


def unit(tag, sid, sid_index, seed, di, n_draws, windows=DEFAULT_WINDOWS, sizes=SIZES):
    """One split x direction of one session. Returns (set rows, per-neuron frame)."""
    e = _session(tag, sid)
    g = np.asarray(e['group'], int)
    make_halves = reuse.function_namespace()['make_halves']
    A, B = make_halves(e['y'], e['ctx'], seed=seed, mode='interleaved')
    lh, dh = COMP_DIRS[di]
    lab = RSL.session_labels(tag, sid, 'interleaved', seed, len(g))[lh]
    rng = np.random.default_rng([P.SEED, TAG_CODE[tag], sid_index, seed, di])
    nmin = min(len(lab['ti']), len(lab['td']))
    sets = {n: (draw_sets(rng, lab, len(g), n, n_draws) if n > 0 else (draw_sets(rng, lab, len(g), nmin, n_draws) if nmin >= MIN_MATCHED else {}))
            for n in sizes}
    st = lab['strength']
    rows, neur = [], []
    for win in windows:
        key = WINDOWS[win]
        if key not in e:
            continue
        m = (A if dh == 'A' else B) & (e['pre_ok'].astype(bool) if win.startswith('prestim') else np.ones(len(A), bool))
        cond = D.conditions(e['y'][m], e['ctx'][m])
        mmin = int(np.bincount(cond, minlength=4).min())
        if mmin < P.MIN_PER:
            continue
        Z = D.zpool(e[key][m][:, g])                                     # decode-half trials x group neurons
        for n, S in sets.items():
            for name, cols in S.items():
                idx = D.balanced_index(cond, mmin, rng, len(cols))
                a = D.within_dichotomies(D.gather(Z, idx, cols), ('task', 'choice'))
                rows.append(dict(tag=tag, sid=sid, animal=e['animal'], seed=seed, dir=f'{lh}>{dh}', window=win, n=n, set=name,
                                 acc_task=float(np.nanmean(a['task'])), acc_choice=float(np.nanmean(a['choice'])),
                                 m_trials=mmin, strength=float(np.nanmean(st[cols])), n_actual=cols.shape[1]))
        Xb = Z[D.balanced_index(cond, mmin, rng, N_SN_DRAWS)]            # (draws, 4, m, G)
        with np.errstate(invalid='ignore'):
            neur.append(pd.DataFrame(dict(sid=sid, pos=np.arange(len(g)), seed=seed, dir=f'{lh}>{dh}', window=win,
                                          acc_task=np.nanmean(single_neuron(Xb, D.DICH['task']), 0),
                                          acc_choice=np.nanmean(single_neuron(Xb, D.DICH['choice']), 0),
                                          snCCGP_label=lab['snCCGP'], cls_label=lab['cls'], strength=st)))
    return rows, (pd.concat(neur, ignore_index=True) if neur else pd.DataFrame())


def session_job(tag, sid, n_draws=100, n_jobs=P.N_JOBS, overwrite=False, splits=None, windows=DEFAULT_WINDOWS, store='item2', sizes=SIZES):
    """All splits x directions of one session (parallel over them, never over sessions). Returns (sets, neurons, seconds)."""
    fs, fn = P.scratch(store, tag, f'{sid}_sets.parquet'), P.scratch(store, tag, f'{sid}_neurons.parquet')
    if os.path.exists(fs) and os.path.exists(fn) and not overwrite:
        return pd.read_parquet(fs), pd.read_parquet(fn), 0.0
    from joblib import Parallel, delayed
    t0 = time.time()
    ix = RSD.sessions(tag).index(sid)
    jobs = [(seed, di) for _, seed in (P.SPLITS if splits is None else splits) for di in (0, 1)]
    if n_jobs == 1:
        out = [unit(tag, sid, ix, s, d, n_draws, windows, sizes) for s, d in jobs]
    else:
        out = Parallel(n_jobs=n_jobs, backend='loky')(delayed(unit)(tag, sid, ix, s, d, n_draws, windows, sizes) for s, d in jobs)
    S = pd.DataFrame([r for o in out for r in o[0]])
    N = pd.concat([o[1] for o in out], ignore_index=True)
    e = _session(tag, sid)
    if len(N):
        N.insert(1, 'col', np.asarray(e['cand'])[np.asarray(e['group'], int)][N.pos.to_numpy()])   # the paper's column id
        N.insert(0, 'tag', tag); N.insert(2, 'animal', e['animal'])
    dt = time.time() - t0
    S['n_draws'] = n_draws
    S.to_parquet(fs); N.to_parquet(fn)
    return S, N, dt


def check_single_neuron(tag, sid, n=12):
    """single_neuron() against the population rule with one feature (max |difference| over n neurons, split 0, decode window)."""
    e = RSD.load(tag, sid, cache=False); g = np.asarray(e['group'], int)
    A, B = reuse.function_namespace()['make_halves'](e['y'], e['ctx'], seed=0, mode='interleaved')
    cond = D.conditions(e['y'][B], e['ctx'][B]); mmin = int(np.bincount(cond, minlength=4).min())
    Z = D.zpool(e['X'][B][:, g]); rng = np.random.default_rng(0)
    Xb = Z[D.balanced_index(cond, mmin, rng, 5)]
    mine = single_neuron(Xb, D.DICH['task'])
    ref = np.stack([D.within_dichotomies(Xb[..., [j]], ('task',))['task'] for j in range(min(n, len(g)))], 1)
    return float(np.nanmax(np.abs(mine[:, :ref.shape[1]] - ref)))
