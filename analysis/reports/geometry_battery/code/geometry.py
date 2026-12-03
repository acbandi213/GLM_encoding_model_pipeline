"""Bernardi-style geometry battery: CCGP, parallelism score, shattering dimensionality.

Conventions follow Figure_3_analysis_plots.ipynb cell 33 (LinearSVC + StandardScaler,
C=1.0, class_weight='balanced') so numbers are comparable to Fig. 3f.

Definitions (Bernardi et al. 2020, Cell 183:954-967):
  balanced dichotomy : a split of the C conditions into two groups of C/2.
                       There are 0.5 * C-choose-C/2 of them (C=4 -> 3, C=8 -> 35).
  CCGP  : train on (C/2 - 1) vs (C/2 - 1) conditions, test on the HELD-OUT 1 vs 1.
          Averaged over all (C/2)^2 held-out pairs. Test conditions never appear
          in training - this is asserted, not assumed.
  PS    : pair each condition on side A with one on side B; coding vector per pair;
          mean pairwise cosine similarity; maximised over the (C/2)! pairings.
  SD    : mean cross-validated decoding accuracy over ALL balanced dichotomies.
"""
import warnings
from itertools import combinations, permutations
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings('ignore')


def _clf(C=1.0):
    return Pipeline([('sc', StandardScaler()),
                     ('svm', LinearSVC(C=C, class_weight='balanced',
                                       max_iter=5000, dual=True))])


def balanced_dichotomies(conds):
    """All balanced splits of `conds` into (A, B), complement-deduplicated."""
    conds = list(conds)
    k = len(conds) // 2
    out, seen = [], set()
    for A in combinations(conds, k):
        B = tuple(c for c in conds if c not in A)
        key = frozenset([A, B])
        if key in seen:
            continue
        seen.add(key)
        out.append((list(A), list(B)))
    return out


def balance_trials(cond, rng, n_per_cond=None):
    """Subsample trial indices so every condition contributes the same count."""
    uc = np.unique(cond)
    counts = {c: int((cond == c).sum()) for c in uc}
    n = min(counts.values()) if n_per_cond is None else int(n_per_cond)
    if n < 1:
        return None
    idx = []
    for c in uc:
        pool = np.flatnonzero(cond == c)
        idx.append(rng.choice(pool, size=n, replace=len(pool) < n))
    return np.concatenate(idx)


def ccgp_dichotomy(X, cond, A, B, C=1.0):
    """Mean held-out-condition generalization accuracy for one dichotomy."""
    accs = []
    for a_out in A:
        for b_out in B:
            tr_A = [c for c in A if c != a_out]
            tr_B = [c for c in B if c != b_out]
            if not tr_A or not tr_B:
                continue
            tr_mask = np.isin(cond, tr_A + tr_B)
            te_mask = np.isin(cond, [a_out, b_out])
            # leakage assertion: no condition may be in both train and test
            assert not (set(np.unique(cond[tr_mask])) & set(np.unique(cond[te_mask]))), \
                'CCGP leakage: a condition appears in both train and test'
            y_tr = np.isin(cond[tr_mask], tr_A).astype(int)
            y_te = np.isin(cond[te_mask], [a_out]).astype(int)
            if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
                continue
            accs.append(_clf(C).fit(X[tr_mask], y_tr).score(X[te_mask], y_te))
    return float(np.mean(accs)) if accs else np.nan


def decode_dichotomy_cv(X, cond, A, B, n_splits=5, seed=42, C=1.0):
    """Cross-validated decoding accuracy for one dichotomy (the SD ingredient).

    Folds are stratified by CONDITION, so every fold contains trials from every
    condition and the split is at the trial level.
    """
    mask = np.isin(cond, A + B)
    Xs, cs = X[mask], cond[mask]
    y = np.isin(cs, A).astype(int)
    if len(np.unique(y)) < 2:
        return np.nan
    k = min(n_splits, int(np.bincount(np.unique(cs, return_inverse=True)[1]).min()))
    if k < 2:
        return np.nan
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    accs = []
    for tr, te in cv.split(Xs, cs):          # stratify on condition, not on y
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        accs.append(_clf(C).fit(Xs[tr], y[tr]).score(Xs[te], y[te]))
    return float(np.mean(accs)) if accs else np.nan


def parallelism_score(X, cond, A, B):
    """Max over pairings of the mean pairwise cosine similarity of coding vectors."""
    mu = {c: X[cond == c].mean(axis=0) for c in A + B}
    best = -np.inf
    for perm in permutations(B):
        vecs = np.array([mu[b] - mu[a] for a, b in zip(A, perm)])
        nrm = np.linalg.norm(vecs, axis=1, keepdims=True)
        nrm[nrm == 0] = 1.0
        v = vecs / nrm
        k = len(v)
        if k < 2:
            continue
        cos = v @ v.T
        iu = np.triu_indices(k, 1)
        best = max(best, float(cos[iu].mean()))
    return best if np.isfinite(best) else np.nan


def run_battery(X, cond, dichotomies=None, named=None, n_splits=5, seed=42, C=1.0,
                ccgp_dichotomies=None):
    """Full battery on one (trials x neurons) matrix with condition labels.

    named : dict {label -> (A, B)} for dichotomies to report individually
            (e.g. 'choice', 'context', 'prev_choice', 'xor').

    SD is the mean CV accuracy over ALL `dichotomies` (that is its definition).
    CCGP and PS are computed on the NAMED task dichotomies plus, optionally, the
    subset `ccgp_dichotomies` used to form a null distribution. Averaging CCGP
    over all 35 dichotomies is both ~3x the cost and the wrong statistic: for an
    abstract geometry the ~32 non-task dichotomies sit at chance and dilute the
    signal to nothing (demonstrated in validate_geometry.py).
    """
    conds = sorted(np.unique(cond).tolist())
    if dichotomies is None:
        dichotomies = balanced_dichotomies(conds)
    out = {'n_conditions': len(conds), 'n_dichotomies': len(dichotomies),
           'n_trials': int(len(cond)), 'n_neurons': int(X.shape[1])}

    sd_v = [decode_dichotomy_cv(X, cond, A, B, n_splits, seed, C) for A, B in dichotomies]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out['sd'] = float(np.nanmean(sd_v))
        out['sd_sd'] = float(np.nanstd(sd_v))

    for label, (A, B) in (named or {}).items():
        out[f'ccgp_{label}'] = ccgp_dichotomy(X, cond, A, B, C)
        out[f'dec_{label}'] = decode_dichotomy_cv(X, cond, A, B, n_splits, seed, C)
        out[f'ps_{label}'] = parallelism_score(X, cond, A, B)

    if ccgp_dichotomies:
        nullv = [ccgp_dichotomy(X, cond, A, B, C) for A, B in ccgp_dichotomies]
        psn = [parallelism_score(X, cond, A, B) for A, B in ccgp_dichotomies]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out['ccgp_nulldich'] = float(np.nanmean(nullv))
            out['ps_nulldich'] = float(np.nanmean(psn))
    return out
