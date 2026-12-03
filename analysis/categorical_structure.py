"""Categorical-structure tests from Posani, Wang, ... Fusi, Nature 2026 ("Rarely categorical, highly separable
representations along the cortical hierarchy"): ePAIRS and the silhouette-vs-unimodal-null clustering test.

Faithful port of github.com/realwsq/clustering-analysis (single_area/utils/clustering_analysis.py) with two changes:
  * nearest neighbours use a KD-tree on unit vectors (chord distance, identical ranking and angle to their cosine
    NearestNeighbors) so 5,000-draw nulls stay cheap at ~10^4 neurons;
  * every null is drawn with its own seeded generator (theirs reseeds np.random with 42 inside the sampler).

The pipeline (their Methods, "Modified ePAIRS test", and the condition-space clustering test), for a response matrix
R (neurons x conditions, trial-averaged responses):
  1. z-score every neuron across conditions        (removes gain and baseline: only the SHAPE of the profile is left)
  2. PCA, keep the components explaining 90% of the variance (at least 2)
  3. ePAIRS statistic = median over neurons of the angle to the nearest other neuron
  4. the unimodal null is fitted in the ORIGINAL space (mean + covariance of R, or of log R for the log-normal null),
     sampled with the same number of neurons, and put through steps 1-3 itself.
  z = (observed - mean(null)) / sd(null).  NEGATIVE z = neurons closer together than a unimodal population = clustered
  (their sign convention; analysis/nulls_labelfree/a4_structure.py used the opposite sign).

`null_space='post'` reproduces the older pipeline (Hirokawa et al. 2019; our a4_structure.epairs): the Gaussian is fitted
to the already z-scored, PCA-reduced profiles and sampled there, with no re-preprocessing. Posani et al. Extended Data
Fig. 5 argue that this misfits skewed data; keep it only as a comparison.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

# ── preprocessing ─────────────────────────────────────────────────────────────────────────────────────────────────


def zscore_rows(R):
    """z-score every neuron (row) across conditions; rows with zero variance are returned as NaN."""
    R = np.asarray(R, float)
    sd = R.std(1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        return (R - R.mean(1, keepdims=True)) / np.where(sd > 0, sd, np.nan)


def pca_reduce(Z, var_keep=0.9, min_comp=2, n_comp=None):
    """Their dr(method='pca', exp_var=0.9): smallest number of PCs whose cumulative variance exceeds var_keep (>= 2).
    `n_comp` fixes the number instead. Returns (scores, n_comp). Matrices with <= 2 columns are returned unchanged."""
    if Z.shape[1] <= 2:
        return Z.copy(), Z.shape[1]
    Zc = Z - Z.mean(0)
    _, s, Vt = np.linalg.svd(Zc, full_matrices=False)
    if n_comp is None:
        ev = s ** 2 / np.sum(s ** 2)
        n_comp = int(np.clip(np.flatnonzero(np.cumsum(ev) > var_keep)[0] + 1, min_comp, None))
    return Zc @ Vt[:n_comp].T, int(n_comp)


def preprocess(R, var_keep=0.9, zscore=True, n_comp=None):
    Z = zscore_rows(R) if zscore else np.asarray(R, float)
    Z = Z[np.isfinite(Z).all(1)]
    return pca_reduce(Z, var_keep, n_comp=n_comp)


# ── ePAIRS ────────────────────────────────────────────────────────────────────────────────────────────────────────


def nn_angles(X, k=1):
    """Angle (degrees) from every row to its k nearest other rows (mean over the k), cosine geometry."""
    U = X / np.linalg.norm(X, axis=1, keepdims=True)
    U = U[np.isfinite(U).all(1)]
    d, _ = cKDTree(U).query(U, k=k + 1)
    chord = np.clip(np.atleast_2d(d.T).T[:, 1:], 0, 2)
    return np.rad2deg(2 * np.arcsin(chord / 2)).mean(1)


def epairs_stat(X, k=1):
    return float(np.median(nn_angles(X, k)))


def fit_null(R, dist='gaussian'):
    """Parameters of the unimodal null in the original space: mean and covariance ('gaussian'), the same in log space
    ('lognormal'), or a Gaussian copula ('copula': every condition keeps its exact distribution across neurons, the
    dependence between conditions is a single Gaussian fitted to the normal scores). Returns (a, b) for sample_null."""
    R = np.asarray(R, float)
    if dist == 'copula':
        from scipy.stats import norm, rankdata
        Zs = norm.ppf(rankdata(R, axis=0) / (len(R) + 1))
        return np.sort(R, axis=0), np.corrcoef(Zs, rowvar=False)
    if dist == 'lognormal':
        if np.any(R <= 0):
            raise ValueError('log-normal null needs strictly positive responses (drop neurons with a zero condition mean)')
        R = np.log(R)
    elif dist != 'gaussian':
        raise ValueError(dist)
    return R.mean(0), np.cov(R, rowvar=False)


def sample_null(mu, cov, n, dist, rng):
    if dist == 'copula':          # mu = sorted data columns, cov = normal-score correlation
        from scipy.stats import norm
        U = norm.cdf(rng.multivariate_normal(np.zeros(len(cov)), cov, n, method='eigh'))
        q = np.linspace(0, 1, len(mu) + 2)[1:-1]
        return np.column_stack([np.interp(U[:, j], q, mu[:, j]) for j in range(mu.shape[1])])
    X = rng.multivariate_normal(mu, cov, n, method='eigh')
    return np.exp(X) if dist == 'lognormal' else X


def epairs(R, n_null=5000, null='gaussian', null_space='original', k=1, var_keep=0.9, zscore=True, seed=0,
           ncomp_null='own', return_null=False):
    """ePAIRS on a neurons x conditions response matrix. Returns a dict (see module docstring for the sign).
    ncomp_null: 'own' = every null draw picks its own number of PCs by the 90% rule (theirs); 'data' = every null draw
    keeps the data's number of PCs (removes the mixture that appears when the null's cumulative variance sits at 90%)."""
    R = np.asarray(R, float)
    R = R[np.isfinite(R).all(1) & (R.std(1) > 0)]
    Xobs, n_comp = preprocess(R, var_keep, zscore)
    obs_angles = nn_angles(Xobs, k)
    obs = float(np.median(obs_angles))
    rng = np.random.default_rng(seed)
    nulls = np.empty(n_null)
    if null_space == 'original':
        mu, cov = fit_null(R, null)
        for i in range(n_null):
            Rn = sample_null(mu, cov, len(R), null, rng)
            nulls[i] = epairs_stat(preprocess(Rn, var_keep, zscore, None if ncomp_null == 'own' else n_comp)[0], k)
    elif null_space == 'post':
        mu, cov = Xobs.mean(0), np.cov(Xobs, rowvar=False)
        for i in range(n_null):
            nulls[i] = epairs_stat(rng.multivariate_normal(mu, cov, len(Xobs), method='eigh'), k)
    else:
        raise ValueError(null_space)
    out = dict(n=len(R), n_cond=R.shape[1], n_comp=n_comp, angle_obs=obs, angle_null=float(nulls.mean()),
               sd_null=float(nulls.std()), z=float((obs - nulls.mean()) / nulls.std()),
               p_clustered=float((np.sum(nulls <= obs) + 1) / (n_null + 1)), null=null, null_space=null_space,
               ncomp_null=ncomp_null)
    if return_null:
        out['null_values'] = nulls
        out['obs_angles'] = obs_angles
    return out


# ── silhouette clustering test ────────────────────────────────────────────────────────────────────────────────────


def best_kmeans(X, k_range=range(3, 20), n_init=50, sample_size=None, seed=42):
    """k-means for every k, keep the k with the highest mean silhouette (their kmeans_sort, init='random').
    `sample_size` subsamples neurons for the silhouette score only (O(N^2)); None = exact."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    best = (-np.inf, None, None)
    for kk in k_range:
        if kk >= len(X):
            continue
        lab = KMeans(n_clusters=kk, init='random', n_init=n_init, max_iter=1000, random_state=seed).fit_predict(X)
        s = silhouette_score(X, lab, sample_size=sample_size, random_state=seed)
        if s > best[0]:
            best = (float(s), kk, lab)
    return dict(sscore=best[0], k=best[1], labels=best[2])


def silhouette_test(R, n_null=100, null='gaussian', zscore=True, var_keep=0.9, k_range=range(3, 20), n_init=50,
                    sample_size=None, seed=0, sessions=None, sus_thres=0.9, min_n=40):
    """Condition-space clustering test (their cluster_analysis_condition_space): observed best-k silhouette vs the
    same pipeline on unimodal nulls fitted in the original space. Clusters whose silhouette mass comes >= sus_thres from
    one session are removed and the clustering redone (their 'suspicious cluster' rule). z > 0 = clustered."""
    from sklearn.metrics import silhouette_samples
    R = np.asarray(R, float)
    keep = np.isfinite(R).all(1) & (R.std(1) > 0)
    R = R[keep]
    sessions = None if sessions is None else np.asarray(sessions)[keep]
    good = np.ones(len(R), bool)
    while True:
        if good.sum() < min_n:
            return dict(ok=False, n=int(good.sum()))
        X, _ = preprocess(R[good], var_keep, zscore)
        res = best_kmeans(X, k_range, n_init, sample_size, seed)
        if sessions is None:
            break
        ss = silhouette_samples(X, res['labels'])
        s_good = sessions[good]
        bad = np.zeros(good.sum(), bool)
        for lab in np.unique(res['labels']):
            m = res['labels'] == lab
            if m.sum() == 1:
                bad |= m
                continue
            for s in np.unique(s_good[m]):
                ms = m & (s_good == s)
                if ss[m].sum() != 0 and ss[ms].sum() / ss[m].sum() >= sus_thres:
                    bad |= ms
        if not bad.any():
            break
        idx = np.flatnonzero(good)
        good[idx[bad]] = False
    Rg = R[good]
    mu, cov = fit_null(Rg, null)
    rng = np.random.default_rng(seed)
    nulls = np.array([best_kmeans(preprocess(sample_null(mu, cov, len(Rg), null, rng), var_keep, zscore)[0],
                                  k_range, n_init, sample_size, seed)['sscore'] for _ in range(n_null)])
    return dict(ok=True, n=len(Rg), k=res['k'], sscore=res['sscore'], sscore_null=float(nulls.mean()),
                sd_null=float(nulls.std()), z=float((res['sscore'] - nulls.mean()) / nulls.std()),
                labels=res['labels'], good=good, null_values=nulls)


# ── synthetic populations (calibration) ───────────────────────────────────────────────────────────────────────────


def binary_design(n_var):
    """All 2^n_var conditions of n_var binary variables coded +-1, plus all pairwise products (their Eq. 14)."""
    import itertools
    lin = np.array(list(itertools.product([-1, 1], repeat=n_var)), float)
    pairs = [lin[:, i] * lin[:, j] for i, j in itertools.combinations(range(n_var), 2)]
    return np.column_stack([lin] + pairs) if pairs else lin


def trial_average(rates, n_trials, noise_sd, rng, poisson=False):
    """Condition means of n_trials noisy trials per condition (neurons x conditions)."""
    if poisson:
        return rng.poisson(np.clip(rates, 0, None)[..., None], size=rates.shape + (n_trials,)).mean(-1)
    return rates + rng.normal(0, noise_sd / np.sqrt(n_trials), rates.shape)


def synth_population(kind, n=500, n_trials=20, noise_sd=1.0, rng=None, **kw):
    """Neurons x conditions condition means for one calibration scenario.

    kind:
      'gaussian'  mixed selectivity, coefficients ~ isotropic Gaussian (no structure)             -> not categorical
      'uneven'    Gaussian coefficients with geometrically decaying variance (their 'uneven' model) -> not categorical
      'clusters'  k prototypes + within-cluster Gaussian spread (their 'categorical' model)        -> categorical
                  kw: k (4), spread (0.3; smaller = tighter clusters)
      'junk'      'gaussian' plus a fraction of neurons with no selectivity at all                    kw: frac_junk (0.5)
      'lognormal' positive, skewed rates: exp of a Gaussian mixed-selectivity model (Poisson trials)
      'ring'      cosine direction tuning, 8 directions x 2 tasks, preferred direction uniform on the circle and shared
                  across tasks, log-normal gain, Poisson trials (FEF-like continuum)                   -> not categorical
      'ring_flip' as 'ring' but the pursuit PD is the saccade PD rotated by 0 or 180 deg (two discrete classes)
    """
    rng = np.random.default_rng() if rng is None else rng
    if kind in ('gaussian', 'uneven', 'clusters', 'junk', 'lognormal'):
        D = binary_design(kw.get('n_var', 3))
        d = D.shape[1]
        if kind == 'uneven':
            coef = rng.normal(size=(n, d)) * kw.get('decay', 0.6) ** np.arange(d)
        elif kind == 'clusters':
            k = kw.get('k', 4)
            proto = rng.normal(size=(k, d))
            coef = proto[rng.integers(0, k, n)] + kw.get('spread', 0.3) * rng.normal(size=(n, d))
        else:
            coef = rng.normal(size=(n, d))
        if kind == 'junk':
            coef[rng.random(n) < kw.get('frac_junk', 0.5)] = 0.0
        if kind == 'lognormal':
            rates = np.exp(np.log(kw.get('base_rate', 8.0)) + kw.get('gain', 0.35) * coef @ D.T)
            return trial_average(rates, n_trials, None, rng, poisson=True)
        rates = coef @ D.T
        return trial_average(rates, n_trials, noise_sd, rng)
    if kind in ('ring', 'ring_flip'):
        theta = np.arange(8) * np.pi / 4
        pd_sac = rng.uniform(0, 2 * np.pi, n)
        if kind == 'ring_flip':
            pd_pur = pd_sac + np.pi * (rng.random(n) < kw.get('frac_flip', 0.3))
        else:
            pd_pur = pd_sac + rng.normal(0, kw.get('pd_jitter', 0.0), n)
        gain = np.exp(rng.normal(np.log(kw.get('gain', 15.0)), 0.5, n))
        base = np.exp(rng.normal(np.log(kw.get('base_rate', 20.0)), 0.5, n))
        depth = kw.get('depth', 0.8)
        g_pur = gain * np.exp(rng.normal(0, kw.get('task_gain_sd', 0.3), n))
        sac = base[:, None] + depth * gain[:, None] * np.cos(theta[None] - pd_sac[:, None])
        pur = base[:, None] + depth * g_pur[:, None] * np.cos(theta[None] - pd_pur[:, None])
        rates = np.clip(np.concatenate([sac, pur], 1), 0.1, None)
        return trial_average(rates, n_trials, None, rng, poisson=True)
    raise ValueError(kind)


def synth_invariance(kind, n=500, n_trials=20, noise_sd=1.0, rng=None, out_scale=1.0, other_scale=0.5, spread=0.25,
                     rho=0.5, frac=(0.4, 0.4, 0.2)):
    """Context x output x epoch (8 conditions, the real-data design) with the TI / TD structure planted in the output
    selectivity of the two contexts (s1, s2); every other effect is isotropic Gaussian with sd `other_scale`.
      'graded'  (s1, s2) bivariate Gaussian, correlation rho (a TI tendency, no classes)              -> not categorical
      'classes' discrete TI (s1 = s2), exclusive TD (one context only) and reversed TD (s1 = -s2) in proportions
                `frac`, log-normal amplitude with random sign, within-class spread `spread`           -> categorical
    Returns (condition means neurons x 8, design matrix 8 x 7, class labels)."""
    rng = np.random.default_rng() if rng is None else rng
    D = binary_design(3)[:, [0, 1, 2, 3, 4, 5]]             # ctx, out, epoch, ctx*out, ctx*epoch, out*epoch
    D = np.column_stack([D, D[:, 0] * D[:, 1] * D[:, 2]])   # + 3-way
    if kind == 'graded':
        s = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], n) * out_scale
        lab = np.array(['graded'] * n)
    elif kind == 'classes':
        lab = rng.choice(['TI', 'TD_excl', 'TD_rev'], n, p=list(frac))
        amp = np.exp(rng.normal(0, 0.3, n)) * rng.choice([-1, 1], n) * out_scale
        one = rng.random(n) < 0.5
        s = np.where(lab[:, None] == 'TI', np.column_stack([amp, amp]),
            np.where(lab[:, None] == 'TD_rev', np.column_stack([amp, -amp]),
                     np.column_stack([np.where(one, amp, 0), np.where(one, 0, amp)])))
        s = s + spread * out_scale * rng.normal(size=s.shape)
    else:
        raise ValueError(kind)
    coef = other_scale * rng.normal(size=(n, 7))
    coef[:, 1] = (s[:, 0] + s[:, 1]) / 2                     # output main effect
    coef[:, 3] = (s[:, 0] - s[:, 1]) / 2 * -1               # ctx * output (ctx = -1 is context 1)
    rates = coef @ D.T
    return trial_average(rates, n_trials, noise_sd, rng), D, lab


# ── invariance plane: angle-distribution test ─────────────────────────────────────────────────────────────────────

ANGLE_BINS = np.linspace(-np.pi, np.pi, 37)          # 10-degree bins


def angle_hist(S, bins=ANGLE_BINS):
    phi = np.arctan2(S[:, 1], S[:, 0])
    return np.histogram(phi, bins)[0] / len(phi)


def angle_test(S, n_null=1000, seed=0, n_ref=200000, return_hist=False):
    """Is the distribution of neurons' polar angles in a 2-D selectivity plane (e.g. output selectivity in context 1 vs
    context 2) what a single elliptical Gaussian with the data's mean and covariance predicts?

    Statistic: chi-square-like distance between the observed angle histogram (36 x 10 deg) and the histogram expected
    under the fitted Gaussian. Null: the same distance for Gaussian samples of the data's size (parametric bootstrap).
    z > 0 = the angles are distributed unlike a unimodal Gaussian (excess at some angles = candidate classes).
    Calibrated in FigS_7 on graded, heteroscedastic and class-structured synthetic populations."""
    S = np.asarray(S, float)
    S = S[np.isfinite(S).all(1)]
    rng = np.random.default_rng(seed)
    mu, cov = S.mean(0), np.cov(S, rowvar=False)
    ref = angle_hist(rng.multivariate_normal(mu, cov, n_ref))
    stat = lambda X: float(np.sum((angle_hist(X) - ref) ** 2 / ref))
    obs = stat(S)
    nulls = np.array([stat(rng.multivariate_normal(mu, cov, len(S))) for _ in range(n_null)])
    out = dict(n=len(S), stat=obs, stat_null=float(nulls.mean()), sd_null=float(nulls.std()),
               z=float((obs - nulls.mean()) / nulls.std()), p=float((np.sum(nulls >= obs) + 1) / (n_null + 1)))
    if return_hist:
        out.update(hist_obs=angle_hist(S), hist_ref=ref, null_values=nulls)
    return out


# ── heterogeneous-strength null ("scale mixture + noise", SMN) ────────────────────────────────────────────────────
# Real populations mix strong and weak neurons measured with the same noise. A graded (elliptical) selectivity
# distribution whose neurons differ in strength, plus isotropic estimation noise, is NOT a single Gaussian: the weak,
# noise-dominated neurons spread evenly over angle while the strong ones follow the signal ellipse. A single fitted
# Gaussian (the published null) calls that mixture 'categorical' (FigS_7 calibration: z up to 150 at N = 8,000).
# The SMN null keeps the mixture and removes only the classes:
#     s_i = mu + a_i * L z_i + e_i,   z_i ~ N(0, I),   a_i ~ LogNormal(-sa^2, sa) (E a^2 = 1),   e_i ~ N(0, diag(v_i))
# with v_i each neuron's own noise variance (from its trial counts), L L^T = Cov(S) - mean(v) (the signal covariance)
# and sa fitted so the null reproduces the data's radial kurtosis (how heavy-tailed the strengths are).


def _psd_sqrt(C, floor=1e-3):
    w, V = np.linalg.eigh((C + C.T) / 2)
    w = np.clip(w, floor * max(w.max(), 1e-12), None)
    return V * np.sqrt(w)


def _radial_kurtosis(S):
    X = S - S.mean(0)
    q = np.einsum('ij,jk,ik->i', X, np.linalg.pinv(np.cov(X, rowvar=False)), X)
    return float(np.mean(q ** 2) / np.mean(q) ** 2)


def smn_sample(model, rng, n_rep=1):
    """One (n_rep = 1) or several stacked null datasets from a fitted SMN model."""
    n, D = model['noise_var'].shape
    m = n * n_rep
    a = np.exp(model['sa'] * rng.normal(size=m) - model['sa'] ** 2)
    sig = a[:, None] * (rng.normal(size=(m, D)) @ model['L'].T)
    noise = np.sqrt(np.tile(model['noise_var'], (n_rep, 1))) * rng.normal(size=(m, D))
    return model['mu'] + sig + noise


def smn_fit(S, noise_var, grid=np.linspace(0, 2.0, 41), n_rep=4, seed=0):
    """Fit the SMN null to selectivity vectors S (n x D) with per-neuron noise variances noise_var (n x D or n)."""
    S = np.asarray(S, float)
    v = np.asarray(noise_var, float)
    v = np.repeat(v[:, None], S.shape[1], 1) if v.ndim == 1 else v
    mu = S.mean(0)
    L = _psd_sqrt(np.cov(S, rowvar=False) - np.diag(v.mean(0)))
    k_data = _radial_kurtosis(S)
    rng = np.random.default_rng(seed)
    base = dict(mu=mu, L=L, noise_var=v)
    k_sim = np.array([np.mean([_radial_kurtosis(smn_sample({**base, 'sa': sa}, rng)) for _ in range(n_rep)]) for sa in grid])
    k_mono = np.maximum.accumulate(k_sim)
    sa = float(np.interp(k_data, k_mono, grid)) if k_data > k_mono[0] else 0.0
    return {**base, 'sa': sa, 'kurt_data': k_data, 'kurt_grid': (grid, k_sim)}


def angle_test_smn(S, noise_var, n_null=1000, seed=0, n_ref=100, return_hist=False):
    """angle_test with the SMN null instead of a single Gaussian (see above). z > 0 = excess structure over angle."""
    S = np.asarray(S, float)
    ok = np.isfinite(S).all(1)
    S, noise_var = S[ok], np.asarray(noise_var)[ok]
    model = smn_fit(S, noise_var, seed=seed)
    rng = np.random.default_rng(seed + 1)
    ref = angle_hist(smn_sample(model, rng, n_ref))
    ref = np.clip(ref, 1e-6, None)
    stat = lambda X: float(np.sum((angle_hist(X) - ref) ** 2 / ref))
    obs = stat(S)
    nulls = np.array([stat(smn_sample(model, rng)) for _ in range(n_null)])
    out = dict(n=len(S), stat=obs, stat_null=float(nulls.mean()), sd_null=float(nulls.std()),
               z=float((obs - nulls.mean()) / nulls.std()), p=float((np.sum(nulls >= obs) + 1) / (n_null + 1)),
               sa=model['sa'], kurt=model['kurt_data'])
    if return_hist:
        out.update(hist_obs=angle_hist(S), hist_ref=ref, null_values=nulls, model=model)
    return out


def unit_rows(S):
    return S / np.linalg.norm(S, axis=1, keepdims=True)


def epairs_smn(S, noise_var, n_null=1000, k=1, var_keep=0.9, seed=0, return_null=False):
    """ePAIRS on selectivity vectors with the SMN null. Rows are unit-normalised before PCA, which for a full set of
    orthogonal contrasts is exactly the published condition-space pipeline (z-score each neuron, PCA, NN angle): the
    z-scored condition profile and the unit contrast vector differ by a fixed rotation. Null draws keep the data's
    number of PCs. NEGATIVE z = clustered (published sign)."""
    S = np.asarray(S, float)
    ok = np.isfinite(S).all(1) & (np.linalg.norm(S, axis=1) > 0)
    S, noise_var = S[ok], np.asarray(noise_var)[ok]
    Xobs, n_comp = pca_reduce(unit_rows(S), var_keep)
    obs = epairs_stat(Xobs, k)
    model = smn_fit(S, noise_var, seed=seed)
    rng = np.random.default_rng(seed + 1)
    nulls = np.array([epairs_stat(pca_reduce(unit_rows(smn_sample(model, rng)), var_keep, n_comp=n_comp)[0], k)
                      for _ in range(n_null)])
    out = dict(n=len(S), n_comp=n_comp, angle_obs=obs, angle_null=float(nulls.mean()), sd_null=float(nulls.std()),
               z=float((obs - nulls.mean()) / nulls.std()), p_clustered=float((np.sum(nulls <= obs) + 1) / (n_null + 1)),
               sa=model['sa'], kurt=model['kurt_data'])
    if return_null:
        out['null_values'] = nulls
    return out
