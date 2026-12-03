"""Read-only label references and independent-trial index checks.

The short estimator below is copied from analysis/sn_ccgp.py (_folds,
_centroid_acc, _decode_matrix, _summarise), with input validation added.
Activity/group/window rules and signed d-prime follow multitask_ti_td/q1.py
(primary_window, unit_measures) and ti_td_network_model/ftv.py (dprime2).
Stored-table filtering and pooled tails follow ed_compute.unit_table. No
q1, ed_compute, notebook-derived namespace, or cache writer is imported.

Discovery on 2026-10-29: contrary to PROMPT.md, the raw q1 T-maze unit table
now exists. It is the preferred reference. The paper_link T-maze index uses
measurement noise and a different group rule, so is not an equivalent
fallback. Missing raw tables raise an error and require fresh independent
label trials rather than silently mixing these definitions.
"""
from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold


ROOT = Path(__file__).resolve().parents[2]
GROUP_MIN = 0.55
MIN_TASK_PERF = 0.90
PRE_OK = {
    'Go', 'Dly Go', 'Anti', 'Dly Anti', 'DM 1', 'DM 2', 'Ctx DM 1',
    'Ctx DM 2', 'MultSen DM', 'Dly DM 1', 'Dly DM 2', 'Ctx Dly DM 1',
    'Ctx Dly DM 2', 'MultSen Dly DM', 'Go Mod1', 'Go Mod2', 'Sac',
    'Cat', 'Match', 'Cat-B', 'T-maze Vis', 'T-maze Aud',
}
WINDOWS = {'pre': (-15, 0), 'resp': (5, 20)}


def primary_window(task_a, task_b):
    """Copied from q1.primary_window; steps are relative to go."""
    return 'pre' if task_a in PRE_OK and task_b in PRE_OK else 'resp'


def _labels(index, group, lo, hi):
    return np.where(
        ~np.asarray(group, bool) | ~np.isfinite(index), 'non-choice',
        np.where(index >= hi, 'TI', np.where(index <= lo, 'TD', 'Int')),
    )


def _pair_key(task_a, task_b):
    return tuple(sorted((str(task_a), str(task_b))))


def load_stored_labels(run, *, root=None, pairs=None, min_perf=MIN_TASK_PERF):
    """Return (all active-unit rows, metadata) without writing anything.

    Compute cuts across ALL eligible primary-window pairs before optionally
    selecting ``pairs=[(task_a, task_b), ...]``. Pair selection ignores order;
    returned d1/d2 always follow the returned task_a/task_b columns. The raw
    stored unit table contains only active units: absent units are inactive,
    not missing choices. Columns include original measures plus ``active``,
    ``label``, ``lo``, ``hi``, ``run``, ``perf_a``, and ``perf_b``.

    These whole-session labels are held out from every fresh stimulation
    trial. They are not the two label-half realizations used for the paper's
    within-dataset held-out population-decoding analysis.
    """
    repo = ROOT if root is None else Path(root).resolve()
    if not run or Path(run).name != run:
        raise ValueError('run must be a single run-directory name')
    base = repo / 'multitask_ti_td' / 'results'
    unit_path = base / 'q1' / run / 'units.parquet'
    perf_path = base / 'phase0' / run / 'perf.csv'
    if not unit_path.is_file():
        raise FileNotFoundError(
            f'Raw label table absent: {unit_path}. Compute independent label '
            'trials inside holo_predictions; do not substitute measured labels.'
        )
    units = pd.read_parquet(unit_path)
    required = {'task_a', 'task_b', 'window', 'seed', 'unit', 'snCCGP',
                'within_1', 'within_2', 'd1', 'd2', 'group'}
    if missing := required.difference(units.columns):
        raise ValueError(f'Stored unit table lacks columns: {sorted(missing)}')
    perf = pd.read_csv(perf_path)
    if perf.duplicated(['seed', 'task']).any():
        raise ValueError('Stored performance has duplicate seed/task rows')
    units = units.loc[
        units.window.to_numpy() == np.array([
            primary_window(a, b) for a, b in zip(units.task_a, units.task_b)
        ])
    ].copy()
    for side in ('a', 'b'):
        units = units.merge(
            perf[['seed', 'task', 'perf']].rename(
                columns={'task': f'task_{side}', 'perf': f'perf_{side}'}),
            on=['seed', f'task_{side}'], how='left', validate='many_to_one',
        )
    if units[['perf_a', 'perf_b']].isna().any().any():
        raise ValueError('Stored performance is missing a unit-table seed/task')
    n_before = len(units)
    units = units.loc[
        (units.perf_a >= min_perf) & (units.perf_b >= min_perf)
    ].copy()
    group = units.group.astype(bool) & np.isfinite(units.snCCGP)
    pooled = units.loc[group, 'snCCGP']
    if pooled.empty:
        raise ValueError('No eligible choice units for pooled reference cuts')
    lo, hi = (float(v) for v in pooled.quantile([0.2, 0.8]))
    units['group'] = group
    units['active'] = True
    units['run'] = run
    units['lo'], units['hi'] = lo, hi
    units['label'] = _labels(units.snCCGP.to_numpy(), group, lo, hi)
    metadata = dict(
        run=run, source=str(unit_path), performance_source=str(perf_path),
        label_source='stored whole-session q1 analysis trials; fresh tests independent',
        min_task_perf=float(min_perf), cuts={'lo': lo, 'hi': hi},
        n_pooled_group_rows=int(len(pooled)),
        n_active_rows_before_exclusion=int(n_before),
        n_active_rows_after_exclusion=int(len(units)),
        n_eligible_pair_networks=int(
            units[['seed', 'task_a', 'task_b']].drop_duplicates().shape[0]),
        tmaze_q1_table_discovered=(run == 'tm_relu_partial_g100'),
    )
    if pairs is not None:
        wanted = {_pair_key(a, b) for a, b in pairs}
        units = units.loc[
            [_pair_key(a, b) in wanted for a, b in zip(units.task_a, units.task_b)]
        ].copy()
    metadata['n_returned_rows'] = int(len(units))
    return units.reset_index(drop=True), metadata


def load_matched_labels(run, *, mode='noise', root=None, pairs=None, min_perf=MIN_TASK_PERF):
    """Labels measured in the matched-difficulty setting; returns (rows, metadata).

    Akhil, 2026-10-29: the ~71 % simulations use the input-noise setting with
    labels measured in that setting (the mouse analogue), every accuracy scored
    as the mean of the left and right accuracies. Off-ceiling and ceiling
    rankings differ beyond noise (results/reliability_balanced/). Source:
    ``results/labels/matched_<mode>_balanced_<run>.csv`` from run_labels.py (the
    Phase 1 label trials, 480 per task, seed base 203000; disjoint from every
    stimulation-test trial). Cuts: 20/80 % of the choice-group index pooled over the networks of
    each pair, because only the headline pairs are calibrated off ceiling. The
    stored 0.90 network-task exclusion is applied as in ``load_stored_labels``.
    Rows cover every unit of every kept network, with ``label`` in TI / Int /
    TD / non-choice (non-choice includes inactive units; see ``active``).
    """
    repo = ROOT if root is None else Path(root).resolve()
    if not run or Path(run).name != run:
        raise ValueError('run must be a single run-directory name')
    path = repo / 'holo_predictions' / 'results' / 'labels' / f'matched_{mode}_balanced_{run}.csv'
    perf_path = repo / 'multitask_ti_td' / 'results' / 'phase0' / run / 'perf.csv'
    units = pd.read_csv(path)
    units = units.loc[units.difficulty == 'matched'].copy()
    if units.empty:
        raise ValueError(f'No matched-setting rows in {path}')
    perf = pd.read_csv(perf_path)
    for side in ('a', 'b'):
        units = units.merge(
            perf[['seed', 'task', 'perf']].rename(columns={'task': f'task_{side}', 'perf': f'perf_{side}'}),
            on=['seed', f'task_{side}'], how='left', validate='many_to_one',
        )
    n_before = units[['seed', 'task_a', 'task_b']].drop_duplicates().shape[0]
    units = units.loc[(units.perf_a >= min_perf) & (units.perf_b >= min_perf)].copy()
    if pairs is not None:
        wanted = {_pair_key(a, b) for a, b in pairs}
        units = units.loc[[_pair_key(a, b) in wanted for a, b in zip(units.task_a, units.task_b)]].copy()
    group = units.group.astype(bool) & np.isfinite(units.snCCGP)
    units['group'] = group
    cuts = {}
    for (a, b), g in units.groupby(['task_a', 'task_b']):
        lo, hi = (float(v) for v in g.loc[group.loc[g.index], 'snCCGP'].quantile([0.2, 0.8]))
        units.loc[g.index, 'lo'], units.loc[g.index, 'hi'] = lo, hi
        cuts[f'{a} / {b}'] = {'lo': lo, 'hi': hi}
    units['label'] = _labels(units.snCCGP.to_numpy(), group, units.lo.to_numpy(), units.hi.to_numpy())
    metadata = dict(run=run, source=str(path), performance_source=str(perf_path), difficulty_mode=mode,
                    label_source='matched-setting label trials (Phase 1), choice-balanced index; fresh tests independent',
                    cut_rule='20/80 % pooled over networks within each pair', cuts=cuts,
                    min_task_perf=float(min_perf), n_pair_networks_before_exclusion=int(n_before),
                    n_pair_networks=int(units[['seed', 'task_a', 'task_b']].drop_duplicates().shape[0]))
    return units.reset_index(drop=True), metadata


def _centroid_acc(x_train, y_train, x_test, y_test, balanced=False):
    """Copied unweighted fast path of sn_ccgp._centroid_acc.

    ``balanced`` scores the mean of the left and right accuracies, so a lean
    toward one choice cannot raise or lower the score (holo_predictions addition).
    The midpoint threshold itself does not depend on class counts.
    """
    a, b = x_train[y_train == 0], x_train[y_train == 1]
    if not len(a) or not len(b) or not len(x_test):
        return np.full(x_train.shape[1], np.nan)
    c0, c1 = a.mean(0), b.mean(0)
    threshold = (c0 + c1) / 2.0
    sign = np.sign(c1 - c0)
    sign[sign == 0] = 1.0
    prediction = ((x_test - threshold) * sign) > 0
    hit = prediction == y_test[:, None]
    if balanced:
        if not (y_test == 0).any() or not (y_test == 1).any():
            return np.full(x_train.shape[1], np.nan)
        return 0.5 * (hit[y_test == 0].mean(0) + hit[y_test == 1].mean(0))
    return hit.mean(0)


def _within(x, y, *, n_splits=5, seed=42, balanced=False):
    """Same stratified fold-average accuracy as sn_ccgp._decode_matrix."""
    counts = np.bincount(y, minlength=2)
    n_folds = min(n_splits, int(counts.min()))
    if n_folds < 2:
        return np.full(x.shape[1], np.nan)
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return np.mean([
        _centroid_acc(x[tr], y[tr], x[te], y[te], balanced)
        for tr, te in cv.split(np.zeros((len(y), 1)), y)
    ], axis=0)


def _dprime(x, y):
    """Signed d-prime from ftv.dprime2; undefined SD remains NaN."""
    left, right = x[y == 0], x[y == 1]
    if len(left) < 2 or len(right) < 2:
        return np.full(x.shape[1], np.nan)
    sd = np.sqrt(0.5 * (left.var(0, ddof=1) + right.var(0, ddof=1)))
    sd[sd == 0] = np.nan
    return (right.mean(0) - left.mean(0)) / sd


def compute_pair_indices(rates_a, rates_b, choices_a, choices_b, *,
                         task_a, task_b, seeds, run='', window=None, balanced=False):
    """Index rows from independent trials, using the networks' own choices.

    ``rates_a/rates_b`` are K x trials x units window-mean rates. The two
    tasks may have different trial counts. ``choices_a/choices_b`` are
    K x trials binary own-response labels (0 left, 1 right), including errors.
    No-go trials must already be removed. Returns one row per network/unit,
    including inactive and non-choice units. It does not infer pooled TI/TD
    cuts from one selected pair; comparison uses the stored run-wide cuts.
    ``balanced`` scores every accuracy as the mean of the left and right
    accuracies (needed when a network leans to one side off ceiling).
    """
    xa, xb = np.asarray(rates_a, float), np.asarray(rates_b, float)
    ya, yb = np.asarray(choices_a), np.asarray(choices_b)
    seeds = list(seeds)
    if xa.ndim != 3 or xb.ndim != 3 or xa.shape[0] != xb.shape[0] or xa.shape[2] != xb.shape[2]:
        raise ValueError('Rates must be K x trials x units with matching K and units')
    if len(seeds) != xa.shape[0] or len(set(seeds)) != len(seeds):
        raise ValueError('seeds must identify each network once')
    if ya.shape != xa.shape[:2] or yb.shape != xb.shape[:2]:
        raise ValueError('Choice arrays must match the network/trial rate dimensions')
    if not np.isin(ya, [0, 1]).all() or not np.isin(yb, [0, 1]).all():
        raise ValueError('Own-response choices must be binary 0/1; remove no-go trials')
    if not xa.shape[1] or not xb.shape[1] or not np.isfinite(xa).all() or not np.isfinite(xb).all():
        raise ValueError('Rates must contain finite values and nonempty trial sets')
    ya, yb = ya.astype(int), yb.astype(int)
    window = primary_window(task_a, task_b) if window is None else window
    rows = []
    for k, seed in enumerate(seeds):
        wa, wb = _within(xa[k], ya[k], balanced=balanced), _within(xb[k], yb[k], balanced=balanced)
        if len(np.unique(ya[k])) < 2 or len(np.unique(yb[k])) < 2:
            ab = ba = np.full(xa.shape[2], np.nan)
        else:
            ab = _centroid_acc(xa[k], ya[k], xb[k], yb[k], balanced)
            ba = _centroid_acc(xb[k], yb[k], xa[k], ya[k], balanced)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            index = np.nanmean([ab, ba], axis=0)
            within = np.nanmean([wa, wb], axis=0)
        active = (xa[k].mean(0) > 1e-4) | (xb[k].mean(0) > 1e-4)
        group = active & np.isfinite(index) & (np.fmax(wa, wb) >= GROUP_MIN)
        rows.append(pd.DataFrame(dict(
            run=run, task_a=task_a, task_b=task_b, window=window, seed=int(seed),
            unit=np.arange(xa.shape[2]), snCCGP=index, within=within,
            within_1=wa, within_2=wb, d1=_dprime(xa[k], ya[k]), d2=_dprime(xb[k], yb[k]),
            active=active, group=group, n_a=len(ya[k]), n_b=len(yb[k]),
            n_right_a=int(ya[k].sum()), n_right_b=int(yb[k].sum()),
        )))
    return pd.concat(rows, ignore_index=True)


def _rho(x, y):
    if len(x) < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return np.nan
    return float(spearmanr(x, y)[0])


def _ratio(num, den):
    return float(num / den) if den else np.nan


def compare_to_stored(fresh, stored):
    """Per-network/pair Spearman and group/tail agreement on matched units.

    ``rho`` is across finite units in the STORED choice group, without
    reselecting units by the new index. Also report all-finite and intersection
    correlations. New labels use the stored pooled thresholds and the fresh
    group rule; ``*_retention`` and ``*_jaccard`` therefore test the originally
    selected tails rather than imposing 20% on the selected pair. No P value
    or inference treats units as independent biological replicates.
    """
    required = {'seed', 'unit', 'task_a', 'task_b', 'window', 'snCCGP', 'group'}
    for name, table in [('fresh', fresh), ('stored', stored)]:
        if missing := required.difference(table.columns):
            raise ValueError(f'{name} table lacks columns: {sorted(missing)}')
    if not {'lo', 'hi', 'label'}.issubset(stored.columns):
        raise ValueError('stored must come from load_stored_labels, with cuts and labels')
    fresh, stored = fresh.copy(), stored.copy()
    for table in (fresh, stored):
        table['_pair'] = [_pair_key(a, b) for a, b in zip(table.task_a, table.task_b)]
    keys = ['seed', 'unit', '_pair', 'window']
    # Include run only when both sides provide it; blank fresh run means one
    # explicitly supplied stored run, never an ambiguous cross-run merge.
    if 'run' in stored and stored.run.nunique() > 1:
        if 'run' not in fresh or (fresh.run == '').any():
            raise ValueError('Fresh run identifiers are required for multiple stored runs')
        keys = ['run', *keys]
    elif 'run' in stored and 'run' in fresh:
        named_fresh_runs = set(fresh.loc[fresh.run != '', 'run'])
        if not named_fresh_runs.issubset(set(stored.run)):
            raise ValueError('Fresh and stored run identifiers do not agree')
    if fresh.duplicated(keys).any() or stored.duplicated(keys).any():
        raise ValueError('Index tables must have unique network/pair/window/unit rows')
    joined = stored.merge(fresh, on=keys, how='inner', suffixes=('_stored', '_fresh'),
                          validate='one_to_one')
    rows = []
    grouping = (['run'] if 'run' in keys else []) + ['seed', '_pair', 'window']
    for key, block in joined.groupby(grouping, sort=False):
        first = block.iloc[0]
        reference = stored.loc[
            (stored.seed == first.seed) & (stored.window == first.window)
            & stored['_pair'].map(lambda pair: pair == first['_pair'])
        ]
        if 'run' in keys:
            reference = reference.loc[reference.run == first.run]
        finite = np.isfinite(block.snCCGP_stored) & np.isfinite(block.snCCGP_fresh)
        old_group = block.group_stored.astype(bool)
        new_group = block.group_fresh.astype(bool)
        matched_group = finite & old_group
        intersection = matched_group & new_group
        new_label = _labels(block.snCCGP_fresh.to_numpy(), new_group,
                            block.lo.to_numpy(), block.hi.to_numpy())
        old_label = block.label.to_numpy() if 'label' in block else block.label_stored.to_numpy()
        row = dict(
            run=(first['run'] if 'run' in keys else first.get('run_stored', first.get('run', ''))),
            task_a=first.task_a_stored, task_b=first.task_b_stored,
            window=first.window, seed=int(first.seed), n_matched=int(len(block)),
            n_stored_missing=int(len(reference) - len(block)),
            n_finite=int(finite.sum()), n_stored_group_finite=int(matched_group.sum()),
            n_group_intersection_finite=int(intersection.sum()),
            rho=_rho(block.loc[matched_group, 'snCCGP_stored'], block.loc[matched_group, 'snCCGP_fresh']),
            rho_all_finite=_rho(block.loc[finite, 'snCCGP_stored'], block.loc[finite, 'snCCGP_fresh']),
            rho_group_intersection=_rho(block.loc[intersection, 'snCCGP_stored'], block.loc[intersection, 'snCCGP_fresh']),
            group_jaccard=_ratio((old_group & new_group).sum(), (old_group | new_group).sum()),
            group_retention=_ratio((old_group & new_group).sum(), old_group.sum()),
            label_agreement_stored_group=_ratio(((old_label == new_label) & old_group).sum(), old_group.sum()),
        )
        for label in ('TI', 'TD'):
            before, after = old_label == label, new_label == label
            row[f'n_{label}_stored'] = int(before.sum())
            row[f'n_{label}_fresh_fixed_cut'] = int(after.sum())
            row[f'{label}_retention'] = _ratio((before & after).sum(), before.sum())
            row[f'{label}_jaccard'] = _ratio((before & after).sum(), (before | after).sum())
        rows.append(row)
    return pd.DataFrame(rows)
