"""Statistics shared by Q1-Q5. Session is the unit; species are never pooled.

  wsr              paired Wilcoxon signed-rank across sessions (or one sample against a constant)
  hier_boot_ci     hierarchical bootstrap of a session-level mean: animals are resampled with replacement, then sessions
                   within each drawn animal. With only two animals (macaque) resampling animals is degenerate, so there
                   sessions are resampled within each monkey (stratified) and the per-monkey rows carry the animal level.
  paired / one_sample   one row of a results table: n, means, effect with CI, p, fraction of sessions, per-animal means
  cluster_latency  cluster-based permutation latency of a time course against its label-shuffle null
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

N_BOOT = 10000


def wsr(a, b=None, mu=0.0):
    a = np.asarray(a, float)
    d = a - mu if b is None else a - np.asarray(b, float)
    d = d[np.isfinite(d)]
    return float(wilcoxon(d).pvalue) if len(d) >= 5 and np.any(d != 0) else np.nan


def hier_boot_ci(values, animals, n_boot=N_BOOT, seed=0, stat=np.mean, ci=95):
    """CI of stat(values) under the hierarchical bootstrap (see module docstring). Returns (lo, hi)."""
    v = np.asarray(values, float); a = np.asarray(animals)
    ok = np.isfinite(v); v, a = v[ok], a[ok]
    if len(v) < 3:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    ids = np.unique(a); groups = [v[a == i] for i in ids]
    resample_animals = len(ids) >= 3
    out = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(ids), len(ids)) if resample_animals else np.arange(len(ids))
        out[b] = stat(np.concatenate([groups[i][rng.integers(0, len(groups[i]), len(groups[i]))] for i in pick]))
    return tuple(np.percentile(out, [(100 - ci) / 2, 100 - (100 - ci) / 2]))


def _animal_str(d, animals):
    s = pd.Series(np.asarray(d, float)).groupby(np.asarray(animals)).agg(['mean', 'size'])
    return '; '.join(f'{k}: {r["mean"]:+.3f} (n={int(r["size"])})' for k, r in s.iterrows())


def paired(W, a, b, label=None, sign=1):
    """W: per-session frame with columns a, b and `animal`. Effect = mean(a - b)."""
    W = W[[a, b, 'animal']].dropna()
    d = (W[a] - W[b]).to_numpy()
    lo, hi = hier_boot_ci(d, W.animal)
    return dict(test=label or f'{a} vs {b}', n=len(W), mean_a=W[a].mean(), mean_b=W[b].mean(), effect=d.mean() if len(d) else np.nan,
                ci_lo=lo, ci_hi=hi, p=wsr(d), frac_sessions=float((sign * d > 0).mean()) if len(d) else np.nan,
                n_animals=W.animal.nunique(), per_animal=_animal_str(d, W.animal) if len(d) else '')


def one_sample(W, a, mu=0.5, label=None):
    W = W[[a, 'animal']].dropna()
    d = (W[a] - mu).to_numpy()
    lo, hi = hier_boot_ci(d, W.animal)
    return dict(test=label or f'{a} vs {mu}', n=len(W), mean_a=W[a].mean(), mean_b=mu, effect=d.mean() if len(d) else np.nan,
                ci_lo=lo, ci_hi=hi, p=wsr(d), frac_sessions=float((d > 0).mean()) if len(d) else np.nan,
                n_animals=W.animal.nunique(), per_animal=_animal_str(d, W.animal) if len(d) else '')


def wide(S, col, sets=None):
    """Per-session wide table of one quantity: index sid, one column per neuron set, plus `animal`."""
    W = S.pivot(index='sid', columns='set', values=col)
    if sets is not None:
        W = W.reindex(columns=[s for s in sets if s in W.columns])
    return W.join(S.drop_duplicates('sid').set_index('sid').animal)


def cluster_latency(obs, null, t, alpha=0.05, q=95):
    """Earliest significant supra-threshold cluster of `obs` (W,) against `null` (S, W), one time segment.

    Cluster-forming threshold: the pointwise q-th percentile of the null. Cluster mass = sum of (curve - null mean) over a
    run of consecutive supra-threshold windows. Each shuffle is scored the same way (against the same threshold) and its
    largest mass forms the null distribution. Latency = time of the first window of the earliest cluster with p < alpha.
    Returns dict(latency, p, n_clusters, first_supra)."""
    obs = np.asarray(obs, float); null = np.asarray(null, float)
    if null.shape[0] < 20 or not np.isfinite(obs).all():
        return dict(latency=np.nan, p=np.nan, n_clusters=0, first_supra=np.nan)
    thr = np.percentile(null, q, axis=0); mu = null.mean(0)

    def clusters(x):
        above = x > thr; out = []; i = 0
        while i < len(x):
            if above[i]:
                j = i
                while j + 1 < len(x) and above[j + 1]:
                    j += 1
                out.append((i, j, float((x[i:j + 1] - mu[i:j + 1]).sum()))); i = j + 1
            else:
                i += 1
        return out
    null_max = np.array([max([c[2] for c in clusters(x)], default=0.0) for x in null])
    cl = clusters(obs)
    first_supra = float(t[cl[0][0]]) if cl else np.nan
    for i, j, mass in cl:
        p = (1 + (null_max >= mass).sum()) / (1 + len(null_max))
        if p < alpha:
            return dict(latency=float(t[i]), p=float(p), n_clusters=len(cl), first_supra=first_supra)
    return dict(latency=np.nan, p=np.nan, n_clusters=len(cl), first_supra=first_supra)
