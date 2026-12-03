"""Fig 2g/h: faithful reproduction of CodingDirectionAnalyzer, and a repaired version.

The published estimator (Figure_2_analysis_plots.ipynb cell 23) is NOT an SVM. It is a
d'-like coding direction:

    cd = (mean_1 - mean_0) / sqrt(var_0 + var_1),  L1-normalised

fit on ALL trials of the training context, then scored by thresholding the projection at
the midpoint of the TEST set's own class means, returning max(acc, 1-acc).

Three defects, each reproduced and then repaired separately:
  D1  no cross-validation -- for train_ctx == test_ctx the CD is fit and scored on the
      same trials, so the published "within" is an in-sample number
  D2  the decision threshold is computed from the TEST set's class means
  D3  max(acc_1, acc_2) folds accuracy about 0.5, so nothing can ever fall below chance
      and a sign-REVERSED generalisation is reported as high accuracy

Note the z-scoring in _extract_data_from_session is provably a no-op for this estimator:
a per-neuron affine rescale x -> (x-m)/s scales (mean_1-mean_0) and sqrt(var_0+var_1)
identically, leaving cd unchanged; and the projection is linear, so averaging frames
before vs after projecting is identical. Epoch-averaged cache features therefore
reproduce the published numbers exactly.
"""
import numpy as np
from sklearn.model_selection import StratifiedKFold

CTX = (1, 2)


def coding_direction(X, y):
    """(mean_1 - mean_0)/sqrt(var_0+var_1), L1-normalised. X: (trials, neurons)."""
    a, b = X[y == 0], X[y == 1]
    cd = (b.mean(0) - a.mean(0)) / np.sqrt(a.var(0) + b.var(0) + 1e-12)
    s = np.abs(cd).sum()
    return cd / s if s > 0 else cd


def _acc(proj, y, thr, fold):
    p = (proj > thr).astype(int)
    a = float((p == y).mean())
    return max(a, 1 - a) if fold else a


def published(X, y, Xte, yte):
    """Threshold from the TEST set's class means, then max()-folded (D2 + D3)."""
    cd = coding_direction(X, y)
    pr = Xte @ cd
    thr = (pr[yte == 0].mean() + pr[yte == 1].mean()) / 2
    return _acc(pr, yte, thr, fold=True)


def repaired(X, y, Xte, yte):
    """Threshold from the TRAIN set, signed (no folding)."""
    cd = coding_direction(X, y)
    ptr = X @ cd
    thr = (ptr[y == 0].mean() + ptr[y == 1].mean()) / 2
    sign = 1.0 if ptr[y == 1].mean() > ptr[y == 0].mean() else -1.0
    pr = Xte @ cd
    p = ((pr - thr) * sign > 0).astype(int)
    return float((p == yte).mean())


def run_session(ep, trials, label, variant_rows, n_splits=5, seed=42):
    """Returns {'published': 2x2, 'repaired': 2x2} accuracy matrices."""
    Xc, yc = {}, {}
    for c in CTX:
        m = (trials['context'].to_numpy() == c) & variant_rows
        if m.sum() < 10:
            return None
        y = (trials[label].to_numpy()[m] > 0).astype(int)
        if len(np.unique(y)) < 2 or np.bincount(y).min() < 3:
            return None
        Xc[c], yc[c] = ep[m], y

    out = {}
    for name, fn in (('published', published), ('repaired', repaired)):
        M = {}
        for a in CTX:
            for b in CTX:
                if a != b:
                    M[f'{a}_{b}'] = fn(Xc[a], yc[a], Xc[b], yc[b])
                elif name == 'published':
                    # D1: fit and score the SAME trials
                    M[f'{a}_{b}'] = fn(Xc[a], yc[a], Xc[a], yc[a])
                else:
                    k = min(n_splits, int(np.bincount(yc[a]).min()))
                    if k < 2:
                        M[f'{a}_{b}'] = np.nan
                        continue
                    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
                    M[f'{a}_{b}'] = float(np.mean(
                        [fn(Xc[a][tr], yc[a][tr], Xc[a][te], yc[a][te])
                         for tr, te in cv.split(Xc[a], yc[a])]))
        out[name] = M
    return out
