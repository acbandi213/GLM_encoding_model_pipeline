"""Population choice decoding, and transfer across a task or effector boundary.

The decoder is the manuscript's difference-of-means coding direction (plan §6.1). For a source
condition A,

    Z   = (X - mu_A) / sd_A          scaling estimated on the SOURCE TRAINING trials only
    w_A = mean(Z | yes) - mean(Z | no)
    thr = midpoint of the two class-mean projections of the source training trials

and transfer applies `mu_A`, `sd_A`, `w_A`, `thr` and the class polarity to the target condition
**unchanged**. No target-task centring, no label-driven sign flip, no refitting of the threshold.
Gate 0 established that per-task centring moves single-neuron generalization by ±0.0002 here, so
CCGP-proper and axis-only transfer coincide; the strict form is used because it is the one that
carries a real claim.

Scoring is balanced accuracy, `(sensitivity_yes + sensitivity_no) / 2`: choice is imbalanced in
opposite directions in the two tasks (P(yes) = 0.258 categorization, 0.672 memory), so plain
accuracy is not comparable across them. Difference-of-means is itself balanced -- each class mean
is estimated independently -- so class imbalance needs no reweighting in the fit, only in the score.

Below-chance transfer is never folded to `max(a, 1-a)`. A population whose choice axis reverses
across the boundary must be able to score below 0.5, and that is a result, not an artefact to hide.

**Two scores, reported together, because a fixed threshold cannot express reversal.** If the target
projections shift wholly past the inherited threshold -- which happens both when the axis reverses
and when the target carries a pure additive offset -- every trial is predicted the same way and
balanced accuracy returns exactly 0.5. Reversal and absence then look identical. So each transfer
also reports `auc`: the area under the ROC of the target projections against the target labels, with
the polarity fixed by the source axis. AUC is threshold-free, so it is immune to an offset and it
goes **below** 0.5 for a reversed population. Verified on synthetic cases in NB2 §1.

    balanced accuracy   the manuscript's quantity; strict, inherits mu/sd/threshold/polarity
    auc                 threshold-free; isolates whether the source axis ORDERS the target correctly
    cosine              axis geometry, independent of both
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-9


def fit_axis(X, y, unit_norm: bool = True) -> dict:
    """Coding direction, scaling and threshold from one condition's training trials."""
    X = np.asarray(X, float)
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return {}
    mu = X.mean(0)
    sd = X.std(0)
    sd = np.where(sd < EPS, 1.0, sd)              # a silent neuron contributes nothing, not inf
    Z = (X - mu) / sd
    w = Z[y == 1].mean(0) - Z[y == 0].mean(0)
    norm = np.linalg.norm(w)
    if norm < EPS:
        return {}
    if unit_norm:
        w = w / norm
    p = Z @ w
    thr = 0.5 * (p[y == 1].mean() + p[y == 0].mean())
    return dict(mu=mu, sd=sd, w=w, thr=float(thr), n_train=len(y), norm=float(norm),
                train_sd=float(p.std()), train_mean=float(p.mean()))


def project(axis: dict, X) -> np.ndarray:
    """Projection onto the source axis, using the source scaling. Never re-centred on the target."""
    return ((np.asarray(X, float) - axis['mu']) / axis['sd']) @ axis['w']


def predict(axis: dict, X) -> np.ndarray:
    return (project(axis, X) > axis['thr']).astype(int)


def balanced_accuracy(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    sens = []
    for c in (0, 1):
        m = y_true == c
        if not m.any():
            return np.nan
        sens.append(float((y_pred[m] == c).mean()))
    return float(np.mean(sens))


def score_axis(axis: dict, X, y) -> float:
    if not axis:
        return np.nan
    return balanced_accuracy(y, predict(axis, X))


def auc(scores, y_true) -> float:
    """Rank AUC of `scores` against binary `y_true`; 0.5 = chance, <0.5 = reversed ordering.

    Ties are handled by mid-ranks, so a neuron or population that is silent on many trials is not
    credited for them. Threshold-free, hence invariant to any additive or positive-scale change of
    the projections -- the property that separates "reversed" from "shifted" from "absent".
    """
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, float)
    ok = np.isfinite(scores)
    scores, y_true = scores[ok], y_true[ok]
    n1, n0 = int((y_true == 1).sum()), int((y_true == 0).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    order = np.argsort(scores, kind='mergesort')
    ranks = np.empty(len(scores), float)
    srt = scores[order]
    i = 0
    while i < len(srt):                            # mid-ranks for ties
        j = i
        while j + 1 < len(srt) and srt[j + 1] == srt[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y_true == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def score_auc(axis: dict, X, y) -> float:
    if not axis:
        return np.nan
    return auc(project(axis, X), y)


def cosine(w1, w2) -> float:
    """Alignment of two coding directions. Undefined (NaN) for a zero-norm axis, never 0."""
    n1, n2 = np.linalg.norm(w1), np.linalg.norm(w2)
    if n1 < EPS or n2 < EPS:
        return np.nan
    return float(np.dot(w1, w2) / (n1 * n2))


def matched_subsample(y, n_per_class, rng) -> np.ndarray:
    """Row indices with `n_per_class` of each choice, so within and across are scored on equal n."""
    y = np.asarray(y).astype(int)
    out = []
    for c in (0, 1):
        idx = np.flatnonzero(y == c)
        if len(idx) < n_per_class:
            return None
        out.append(rng.choice(idx, n_per_class, replace=False))
    return np.sort(np.concatenate(out))


def transfer(X_train, y_train, evals: dict, match_n: int = None, seed: int = 0,
             unit_norm: bool = True) -> dict:
    """Fit on one condition, score on several. `evals` maps a label to (X, y).

    With `match_n`, every evaluation set is subsampled to the same number of trials per class, so a
    within-condition score is never read against an across-condition score computed on more data.
    """
    axis = fit_axis(X_train, y_train, unit_norm)
    if not axis:
        return {k: np.nan for k in evals} | {'axis': {}}
    rng = np.random.default_rng(seed)
    out = {}
    for label, (Xe, ye) in evals.items():
        if match_n:
            idx = matched_subsample(ye, match_n, rng)
            if idx is None:
                out[label] = out[label + '_auc'] = out[label + '_shift'] = np.nan
                continue
            Xe, ye = np.asarray(Xe)[idx], np.asarray(ye)[idx]
        out[label] = score_axis(axis, Xe, ye)
        pe = project(axis, Xe)
        out[label + '_auc'] = auc(pe, ye)
        # how far the target projections sit from the inherited threshold, in source SD units
        out[label + '_shift'] = float((np.mean(pe) - axis['thr']) / (axis['train_sd'] + EPS))
    out['axis'] = axis
    return out


def bidirectional(XA_tr, yA_tr, XA_te, yA_te, XB_tr, yB_tr, XB_te, yB_te,
                  match_n=None, seed=0) -> dict:
    """Both transfer directions between conditions A and B, plus their equal-weight means.

    Returns within_A / across_A_to_B / within_B / across_B_to_A, the two means, the axis cosine and
    the axis norms. Every score comes from evaluation trials the corresponding decoder never saw.
    """
    a = transfer(XA_tr, yA_tr, {'within': (XA_te, yA_te), 'across': (XB_te, yB_te)},
                 match_n=match_n, seed=seed)
    b = transfer(XB_tr, yB_tr, {'within': (XB_te, yB_te), 'across': (XA_te, yA_te)},
                 match_n=match_n, seed=seed + 1)
    wa, wb = a.get('axis', {}), b.get('axis', {})
    out = dict(within_A=a['within'], across_A_to_B=a['across'],
               within_B=b['within'], across_B_to_A=b['across'],
               within=np.nanmean([a['within'], b['within']]),
               across=np.nanmean([a['across'], b['across']]),
               within_auc=np.nanmean([a['within_auc'], b['within_auc']]),
               across_auc=np.nanmean([a['across_auc'], b['across_auc']]),
               # shift is signed and direction-dependent: A->B and B->A carry opposite signs and
               # would cancel, so the summary is the mean ABSOLUTE displacement of the target
               # distribution from the inherited threshold, in source-projection SD units.
               within_shift=np.nanmean(np.abs([a['within_shift'], b['within_shift']])),
               across_shift=np.nanmean(np.abs([a['across_shift'], b['across_shift']])),
               cosine=cosine(wa['w'], wb['w']) if wa and wb else np.nan,
               n_neurons=int(np.asarray(XA_tr).shape[1]))
    return out


def time_resolved(axis_fixed, X_train_t, y_train, X_test_t, y_test, refit: bool = False):
    """Accuracy across time bins. `X_*_t` are (trials x neurons x time).

    Two analyses that must not be conflated (plan §6.3): `refit=False` projects ONE fixed axis
    across time -- it asks where a decision axis defined in the analysis window is expressed;
    `refit=True` trains a new axis in every bin -- it asks where choice is decodable at all.
    """
    X_test_t = np.asarray(X_test_t, float)
    n_t = X_test_t.shape[2]
    out = np.full(n_t, np.nan)
    for j in range(n_t):
        if refit:
            ax = fit_axis(np.asarray(X_train_t, float)[:, :, j], y_train)
        else:
            ax = axis_fixed
        if ax:
            out[j] = score_axis(ax, X_test_t[:, :, j], y_test)
    return out


def permutation_scores(X_train, y_train, evals: dict, strata, n_perm=200, seed=0,
                       match_n=None) -> pd.DataFrame:
    """Null from permuting the training labels within `strata`.

    Evaluation labels are left intact, so the null asks what a decoder trained on scrambled choices
    would score -- it tests information against chance. It does NOT control the stimulus confound:
    in categorization, accuracy is 0.966, so choice and stimulus are collinear and no permutation
    can separate them (Gate 0). That limitation is reported, not permuted away.
    """
    strata = np.asarray(strata)
    y_train = np.asarray(y_train).astype(int)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_perm):
        yp = y_train.copy()
        for g in groups:
            yp[g] = rng.permutation(y_train[g])
        r = transfer(X_train, yp, evals, match_n=match_n, seed=seed + p)
        rows.append({k: v for k, v in r.items() if k != 'axis'} | {'perm': p})
    return pd.DataFrame(rows)


def p_from_null(obs: float, null: np.ndarray, tail: str = 'greater') -> float:
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    if not len(null) or not np.isfinite(obs):
        return np.nan
    k = (null >= obs).sum() if tail == 'greater' else (null <= obs).sum()
    return float((k + 1) / (len(null) + 1))
