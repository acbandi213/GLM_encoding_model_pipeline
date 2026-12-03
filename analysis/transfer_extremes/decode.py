"""Population choice decoding within vs across task, the paper's CD recipe with balanced scoring.

`cd_decode_bal` = `setup_population.cd_decode` (per-task z-score, difference-of-class-means axis, unit norm, midpoint
threshold on the training trials, 5-fold within, train-one-task / test-the-other across, both directions averaged) with
two additions:
  * balanced accuracy (mean of the two choices' accuracies), because M2 12-27 (37 / 10) and the human tasks are unbalanced
  * per-task numbers (within_1 / within_2, across_12 / across_21) and gen_index = (across − 0.5) / (within − 0.5).
`check_against_paper()` requires identical within / across to the paper's function on class-balanced data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from analysis.transfer_extremes.gate import zctx

MIN_PER = 8


def _fit(Xt, yt):
    cd = Xt[yt == 1].mean(0) - Xt[yt == 0].mean(0)
    n = np.linalg.norm(cd)
    if n == 0:
        return None
    cd = cd / n
    p = Xt @ cd
    return cd, .5 * (p[yt == 1].mean() + p[yt == 0].mean())


def _score(m, Xe, ye, balanced=True):
    pr = (Xe @ m[0] > m[1]).astype(int)
    if not balanced:
        return float((pr == ye).mean())
    return .5 * (float((pr[ye == 1] == 1).mean()) + float((pr[ye == 0] == 0).mean()))


def cd_decode_bal(X, y, ctx, balanced=True, min_per=MIN_PER, seed=42, norm=True):
    """dict(within, across, within_1, within_2, across_12, across_21, cos, gen) or None if a class is too rare."""
    X = zctx(X, ctx) if norm else np.asarray(X, float)
    Xs, ys = {}, {}
    for c in (1, 2):
        m = ctx == c
        yy = np.asarray(y)[m]
        if len(np.unique(yy)) < 2 or np.bincount(yy).min() < min_per:
            return None
        Xs[c], ys[c] = X[m], yy
    out = {}
    for c in (1, 2):
        acc = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xs[c], ys[c]):
            mdl = _fit(Xs[c][tr], ys[c][tr])
            if mdl is not None:
                acc.append(_score(mdl, Xs[c][te], ys[c][te], balanced))
        if not acc:
            return None
        out[f'within_{c}'] = float(np.mean(acc))
    m1, m2 = _fit(Xs[1], ys[1]), _fit(Xs[2], ys[2])
    if m1 is None or m2 is None:
        return None
    out['across_12'], out['across_21'] = _score(m1, Xs[2], ys[2], balanced), _score(m2, Xs[1], ys[1], balanced)
    out['within'] = .5 * (out['within_1'] + out['within_2'])
    out['across'] = .5 * (out['across_12'] + out['across_21'])
    out['cos'] = float(m1[0] @ m2[0])
    out['gen'] = (out['across'] - .5) / (out['within'] - .5) if out['within'] > .5 else np.nan
    return out


def check_against_paper(n_trials=200, n_cells=40, seed=0):
    """On a synthetic session with equal choice counts in every fold, unbalanced scoring must equal the paper's
    `cd_decode` exactly (within and across). Returns (paper, ours)."""
    from analysis.nulls_labelfree import reuse
    ns = reuse.function_namespace()
    rng = np.random.default_rng(seed)
    ctx = np.repeat([1, 2], n_trials // 2)
    y = np.tile(np.repeat([0, 1], n_trials // 4), 2)
    X = rng.standard_normal((n_trials, n_cells)) + 0.6 * y[:, None] * rng.standard_normal(n_cells)[None]
    paper = ns['cd_decode'](ns['zctx'](X, ctx), y, ctx)
    ours = cd_decode_bal(X, y, ctx, balanced=False)
    assert abs(paper['within_cd'] - ours['within']) < 1e-12 and abs(paper['across_cd'] - ours['across']) < 1e-12, (paper, ours)
    return paper, ours


# ═══ animals: per session, all cells and fixed-size random draws ═══════════════════════════════════════════════════════
def animal_population(S, dataset, N=100, n_draws=50, seed=0):
    """One row per session: all-cell numbers and the mean over `n_draws` random draws of N cells (sessions with fewer
    than N cells get NaN for the matched columns). Per-context z-scoring is per cell, so it is done once."""
    rows = []
    for i, (sid, e) in enumerate(S.items()):
        X, y, ctx = np.asarray(e['X'], float), np.asarray(e['y'], int), np.asarray(e['ctx'], int)
        Z = zctx(X, ctx)
        r = cd_decode_bal(Z, y, ctx, norm=False)
        if r is None:
            continue
        row = dict(dataset=dataset, sid=sid, animal=e['animal'], cells=X.shape[1], **{k: r[k] for k in
                   ('within', 'across', 'within_1', 'within_2', 'cos')})
        if N and X.shape[1] >= N:
            rng = np.random.default_rng([seed, i])
            D = [cd_decode_bal(Z[:, rng.choice(X.shape[1], N, replace=False)], y, ctx, norm=False) for _ in range(n_draws)]
            D = [d for d in D if d is not None]
            row.update(within_N=np.mean([d['within'] for d in D]), across_N=np.mean([d['across'] for d in D]))
        rows.append(row)
    return pd.DataFrame(rows)


# ═══ human: NB2's pseudopopulation (roles S+T train, E evaluate, 12 rotations), paper decoder and NB2 decoder ═════════
def _auc(s, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan


def _paper_bidirectional(Xtr, ytr, ctr, Xev, yev, cev):
    """Paper CD on a pseudopopulation: each condition z-scored with its own TRAINING trials (label-agnostic, removes a
    condition-wide offset like zctx), difference-of-means axis, midpoint threshold, balanced accuracy + AUC."""
    Z = {}
    for c in (True, False):
        mu, sd = Xtr[ctr == c].mean(0), Xtr[ctr == c].std(0)
        sd[sd == 0] = 1.0
        Z[c] = ((Xtr[ctr == c] - mu) / sd, ytr[ctr == c], (Xev[cev == c] - mu) / sd, yev[cev == c])
    out = {}
    for a, b, tag in ((True, False, 'A'), (False, True, 'B')):
        Ztr, yt, Zev, ye = Z[a]
        m = _fit(Ztr, yt)
        if m is None:
            return None
        out[f'within_{tag}'] = _score(m, Zev, ye)
        out[f'across_{tag}'] = _score(m, Z[b][2], Z[b][3])
        out[f'within_auc_{tag}'] = _auc(Zev @ m[0], ye)
        out[f'across_auc_{tag}'] = _auc(Z[b][2] @ m[0], Z[b][3])
        out[f'w_{tag}'] = m[0]
    res = dict(within=.5 * (out['within_A'] + out['within_B']), across=.5 * (out['across_A'] + out['across_B']),
               within_auc=.5 * (out['within_auc_A'] + out['within_auc_B']),
               across_auc=.5 * (out['across_auc_A'] + out['across_auc_B']), cos=float(out['w_A'] @ out['w_B']))
    return res


def human_population(sessions, role_manifests, neurons, region, factor='task', N=None, n_draws=20, n_perm=0,
                     rotations=12, seed=0):
    """Rows per rotation: paper decoder (all cells or N-cell draws) and, for all cells, NB2's own decoder (reproduction).
    factor: 'task' (cat vs mem; NB2 min_per_cell 6) or 'effector' (button vs eye; NB2 min_per_cell 10).
    n_perm > 0 adds a null for the all-cell paper decoder: training choice labels permuted within condition."""
    from analysis.transfer_extremes import data_human  # noqa: F401  (sys.path)
    from minxha import splits, decoding as mdec, preprocessing as pp
    key, first, mpc = (('task', 'cat', 6) if factor == 'task' else ('effector', 'button', 10))
    rows, nulls = [], []
    for rep in range(rotations):
        B = splits.aligned_train_eval(sessions, role_manifests[rep], neurons, (key, 'response'), window='reply_pre',
                                      min_per_cell=mpc, seed=seed + rep, train=('S', 'T'))
        if B is None:
            continue
        nr = B['nr']
        m = nr.region.isin(pp.MFC_REGIONS).to_numpy() if region == 'MFC' else (nr.region == region).to_numpy()
        Xtr, Xev = np.asarray(B['Xtr'], float)[:, m], np.asarray(B['Xev'], float)[:, m]
        ytr = (B['mtr'].response.astype(float) > 0).astype(int).to_numpy()
        yev = (B['mev'].response.astype(float) > 0).astype(int).to_numpy()
        ctr, cev = (B['mtr'][key] == first).to_numpy(), (B['mev'][key] == first).to_numpy()
        base = dict(region=region, factor=factor, rotation=rep, cells=int(m.sum()))
        nb2 = mdec.bidirectional(Xtr[ctr], ytr[ctr], Xev[cev], yev[cev], Xtr[~ctr], ytr[~ctr], Xev[~cev], yev[~cev],
                                 seed=seed + rep)
        r = _paper_bidirectional(Xtr, ytr, ctr, Xev, yev, cev)
        row = dict(base, **r, nb2_within=nb2['within'], nb2_across=nb2['across'], nb2_across_auc=nb2['across_auc'])
        if N and m.sum() >= N:
            rng = np.random.default_rng([seed, rep, 7])
            D = []
            for _ in range(n_draws):
                cols = rng.choice(int(m.sum()), N, replace=False)
                D.append(_paper_bidirectional(Xtr[:, cols], ytr, ctr, Xev[:, cols], yev, cev))
            row.update(within_N=np.mean([d['within'] for d in D]), across_N=np.mean([d['across'] for d in D]))
        rows.append(row)
        rng = np.random.default_rng([seed, rep, 11])
        for p in range(n_perm):
            yp = ytr.copy()
            for c in (True, False):
                g = np.flatnonzero(ctr == c)
                yp[g] = ytr[rng.permutation(g)]
            q = _paper_bidirectional(Xtr, yp, ctr, Xev, yev, cev)
            nulls.append(dict(base, perm=p, within=q['within'], across=q['across'], across_auc=q['across_auc']))
    return pd.DataFrame(rows), pd.DataFrame(nulls)
