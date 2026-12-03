"""10-unit stimulation ensembles drawn from a label table (no simulation, no writes).

Rule (Akhil, 2026-10-29): in each network, for each choice preference, rank the
choice-group units by the cross-task index and draw ``size`` units from the
``top`` most TI-like (or most TD-like) units of that preference. When a network
has fewer than ``size`` tail units of a preference, a few drawn units fall just
outside the 20 % tail; every ensemble records its mean index and the fraction
of its units inside the tail.

Preference = sign of d' in the STIMULATED task (right > 0). Kinds:
  TI-R, TI-L, TD-R, TD-L   ``size`` from the ``top`` most extreme units of one preference
  TI-mixed, TD-mixed       size / 2 from the ``top`` most extreme units of each preference
  Int-R, Int-L             ``size`` from the ``top`` units of one preference closest to
                           the middle of the cut band, (lo + hi) / 2
  random-R, random-L       ``size`` from all choice-group units of one preference
  nonchoice                ``size`` from active units outside the choice group
Influence-matched controls need the network-influence measure (Phase 3) and are
added there.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KINDS = ('TI-R', 'TI-L', 'TI-mixed', 'TD-R', 'TD-L', 'TD-mixed',
         'Int-R', 'Int-L', 'random-R', 'random-L', 'nonchoice')


def _preference(units, stim_task):
    if len(units[['task_a', 'task_b']].drop_duplicates()) != 1:
        raise ValueError('units must hold exactly one task pair')
    a, b = units.task_a.iloc[0], units.task_b.iloc[0]
    if stim_task not in (a, b):
        raise ValueError(f'{stim_task} is not in the pair {a} / {b}')
    own, other = ('d1', 'd2') if stim_task == a else ('d2', 'd1')
    return units[own].to_numpy(), units[other].to_numpy()


def _pool(net, base, side, top):
    """Candidate rows of one network for one kind and preference side."""
    if base == 'nonchoice':
        return net[net.active & ~net.group]
    group = net[net.group]
    mine = group[group.pref == side]
    if base == 'TI':
        return mine.sort_values('snCCGP', ascending=False, kind='stable').head(top)
    if base == 'TD':
        return mine.sort_values('snCCGP', ascending=True, kind='stable').head(top)
    if base == 'Int':
        # The middle of the cut band, not the pair's median: a pair can sit mostly
        # above the TI cut (the T-maze pair under the run-wide cuts does).
        middle = (net.lo.to_numpy() + net.hi.to_numpy()) / 2
        if not np.allclose(middle, middle[0]):
            raise ValueError('One network/pair must have one pair of cuts')
        distance = np.abs(mine.snCCGP.to_numpy() - middle[0])
        return mine.iloc[np.argsort(distance, kind='stable')].head(top)
    if base == 'random':
        return mine
    raise ValueError(f'Unknown ensemble kind: {base}')


def draw_ensembles(units, *, stim_task, kinds=KINDS, size=10, top=15, draws=20, seed=0):
    """One row per (network, kind, draw) with the drawn unit indices.

    ``units``: one pair's label table from ``load_stored_labels`` or
    ``load_matched_labels`` (seed, unit, snCCGP, group, label, lo, hi, task_a,
    task_b, d1, d2, optional active). Units missing from a stored table are inactive
    and never drawn. A kind whose pool is too small gives one row with
    ``draw = -1`` and ``units = None``; ``pool_size`` records what was there.
    """
    units = units.copy()
    units['group'] = units.group.astype(bool) & np.isfinite(units.snCCGP)
    units['active'] = units.active.astype(bool) if 'active' in units else True
    own, other = _preference(units, stim_task)
    units['pref'] = np.where(own > 0, 'R', np.where(own < 0, 'L', ''))
    units['pref_agrees'] = np.sign(own) == np.sign(other)
    rows = []
    for net_seed, net in units.groupby('seed'):
        for ki, kind in enumerate(kinds):
            base, _, side = kind.partition('-')
            rng = np.random.default_rng([int(seed), int(net_seed), ki])
            if side == 'mixed':
                pools = [(_pool(net, base, s, top), size // 2) for s in ('R', 'L')]
            else:
                pools = [(_pool(net, base, side, top), size)]
            pool_size = min(len(p) for p, _ in pools)
            if any(len(p) < need for p, need in pools):
                rows.append(dict(seed=int(net_seed), kind=kind, draw=-1, units=None, pool_size=pool_size))
                continue
            for d in range(draws):
                chosen = pd.concat([p.iloc[rng.choice(len(p), need, replace=False)] for p, need in pools])
                in_tail = (chosen.label == base).mean() if base in ('TI', 'TD') else np.nan
                rows.append(dict(
                    seed=int(net_seed), kind=kind, draw=d, units=tuple(int(u) for u in chosen.unit),
                    pool_size=pool_size, n=len(chosen), mean_index=float(chosen.snCCGP.mean()),
                    frac_in_tail=float(in_tail), frac_pref_R=float((chosen.pref == 'R').mean()),
                    frac_pref_agrees=float(chosen.pref_agrees.mean())))
    return pd.DataFrame(rows)


def ensemble_mask(table, K, N, seeds):
    """K×N 0/1 array of one draw per network; networks without a row stay all zero.

    Report networks without an ensemble as missing, never as a zero effect.
    """
    if table.seed.duplicated().any():
        raise ValueError('Give one ensemble per network per mask')
    mask = np.zeros((K, N))
    position = {int(s): k for k, s in enumerate(seeds)}
    for s, members in zip(table.seed, table.units):
        if members is not None:
            mask[position[int(s)], list(members)] = 1.0
    return mask
