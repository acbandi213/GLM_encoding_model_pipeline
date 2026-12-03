"""Statistics shared by AM1-AM4. The session is the unit; species are never pooled.

  wsr, hier_boot_ci, paired, one_sample    from analysis/reuse_separation/lib/stats.py (paired Wilcoxon signed-rank;
                                           hierarchical bootstrap: animals, then sessions; one row of a results table
                                           with per-animal means)
  cluster_signflip                         cluster-mass correction of a session-level map or curve (Maris & Oostenveld
                                           2007) by sign-flip permutation of (value - chance) across sessions
  boot_mean_ci                             plain bootstrap CI over rows (used only where animals cannot be resampled)
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.stats import t as t_dist

from analysis.adapted_methods.lib import paths as P
from analysis.reuse_separation.lib.stats import wsr, hier_boot_ci, paired, one_sample, wide   # noqa: F401


def _tmap(D):
    """One-sample t across axis 0, NaN-aware; positions with < 5 finite sessions get NaN."""
    n = np.isfinite(D).sum(0)
    with np.errstate(invalid='ignore', divide='ignore'):
        m = np.nanmean(D, 0); s = np.nanstd(D, 0, ddof=1)
        t = m / (s / np.sqrt(n))
    t[(n < 5) | ~np.isfinite(t)] = np.nan
    return t, n


def _clusters(t, tcrit):
    """Connected supra-threshold sets, positive and negative separately. Returns (labels, masses): labels > 0 positive
    clusters, < 0 negative; mass = sum of t in the cluster."""
    lab = np.zeros(t.shape, int); masses = {}
    tt = np.nan_to_num(t)
    k = 0
    for sign in (1, -1):
        L, nl = ndimage.label(sign * tt > tcrit)
        for i in range(1, nl + 1):
            k += 1
            m = L == i
            lab[m] = sign * k; masses[sign * k] = float(tt[m].sum())
    return lab, masses


def cluster_signflip(D, n_flips=P.N_FLIPS, alpha=0.05, seed=0):
    """D: (sessions, ...) of value - chance (1-D curve or 2-D map per session; NaN allowed).

    Pointwise statistic: one-sample t across sessions. Cluster-forming threshold: two-tailed p < alpha of that t (df from
    the median number of finite sessions). Cluster mass: sum of t over a connected supra-threshold set (4-connectivity in
    2-D), positive and negative clusters separately. Null: every session's whole map multiplied by +1 or -1 at random
    (n_flips times); the largest |mass| of each flip forms the null distribution (two-tailed).
    Returns dict(t, n, mean, labels, clusters=[dict(id, sign, mass, size, p)], sig (bool map: member of a cluster with p < alpha))."""
    D = np.asarray(D, float)
    t, n = _tmap(D)
    df = max(int(np.nanmedian(n[n >= 5])) - 1, 1) if (n >= 5).any() else 1
    tcrit = float(t_dist.ppf(1 - alpha / 2, df))
    lab, masses = _clusters(t, tcrit)
    rng = np.random.default_rng([P.SEED, 77, seed])
    null = np.zeros(n_flips)
    for i in range(n_flips):
        s = rng.choice([-1.0, 1.0], size=D.shape[0]).reshape((-1,) + (1,) * (D.ndim - 1))
        tn, _ = _tmap(D * s)
        _, mm = _clusters(tn, tcrit)
        null[i] = max((abs(v) for v in mm.values()), default=0.0)
    cl = []
    sig = np.zeros(t.shape, bool)
    for k, mass in masses.items():
        p = float((1 + (null >= abs(mass)).sum()) / (1 + n_flips))
        cl.append(dict(id=k, sign=int(np.sign(k)), mass=mass, size=int((lab == k).sum()), p=p))
        if p < alpha:
            sig |= lab == k
    with np.errstate(invalid='ignore'):
        mean = np.nanmean(D, 0)
    return dict(t=t, n=n, mean=mean, labels=lab, clusters=sorted(cl, key=lambda d: d['p']), sig=sig, tcrit=tcrit)


def boot_mean_ci(x, n_boot=2000, seed=0, ci=95):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 3:
        return (np.nan, np.nan)
    rng = np.random.default_rng([P.SEED, 78, seed])
    b = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return tuple(np.percentile(b, [(100 - ci) / 2, 100 - (100 - ci) / 2]))


def summarize(values, animals, mu=0.0, label=''):
    """One results-table row for a session-level quantity against a constant: n, mean, hierarchical-bootstrap CI,
    Wilcoxon p, fraction of sessions above mu, per-animal means."""
    import pandas as pd
    W = pd.DataFrame(dict(v=np.asarray(values, float), animal=np.asarray(animals)))
    return one_sample(W, 'v', mu=mu, label=label)
