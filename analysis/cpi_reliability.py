"""
cpi_reliability.py
==================
Controls for the Fig 6 claim that "CD identity is regime-flexible."

The worry a reviewer will raise: |CPI| is a ratio that inflates toward +-1 when one
context-FDE is small, so low cross-regime CD->CD persistence (2.6%) could be pure
measurement noise (regression to the mean) rather than real reorganization.

This module calibrates the observed cross-regime confusion matrix against two
benchmarks:

  (1) CHANCE FLOOR  -- a magnitude-stratified permutation null. Destroys any true
      neuron-to-neuron correspondence while preserving each regime's CPI marginal
      AND the FDE-magnitude -> |CPI| coupling that drives regression to the mean.
      Answer: "is observed agreement above what RTM alone would give?"
      Runs immediately on `cpi_overlap` -- NO refit, NO trial data.

  (2) NOISE CEILING -- within-regime split-half. Recompute CPI from two disjoint
      halves of held-out trials WITHIN one regime, build the same 3x3 matrix.
      Answer: "given realistic noise, how repeatable is a CD label AT ALL?"
      This is the control that actually answers the reviewer. Needs per-trial
      held-out (observed, predicted) per context -> see `build_splithalf_table`.

Interpretation logic:
  - If within-regime split-half CD->CD persistence is HIGH but cross-regime is LOW,
    the CD reorganization is REAL (Sense 1 survives -> headline result).
  - If split-half CD->CD persistence is ALSO ~low, a CD label is barely repeatable
    even within a regime; retreat to "CD identity does not transfer" (Sense 2),
    lead Fig 6 with the coupling-stability result instead.

Conventions match Figure_6_analysis_plots.ipynb exactly:
  CPI column   = 'vis_aud_ci'
  KEY          = ['mouse_ID', 'date', 'neuron_idx']
  |CPI| edges  = [0, 0.33, 0.67, 1.0001]  (CI / Int / CD)
  RESP         = 0.1
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency

KEY        = ['mouse_ID', 'date', 'neuron_idx']
CATS       = ['CI', 'Int', 'CD']
CPI_EDGES  = [0, 0.33, 0.67, 1.0001]
RESP       = 0.1
EPS        = 1e-8


# ──────────────────────────────────────────────────────────────────────────
# Core: 3x3 confusion + agreement statistics for ANY two CPI vectors
# ──────────────────────────────────────────────────────────────────────────
def _cat(abs_cpi):
    """|CPI| -> CI/Int/CD label, identical binning to plot2_contingency."""
    return pd.cut(np.asarray(abs_cpi), bins=CPI_EDGES, labels=CATS, right=False)


def _weighted_kappa(counts):
    """
    Linearly-weighted Cohen's kappa for an ordinal 3x3 table (CI<Int<CD).
    A single number summarising agreement-beyond-chance. 0 = chance, 1 = perfect.
    Robust to the heavy CI mass that makes raw diagonal % misleading.
    """
    counts = np.asarray(counts, float)
    n = counts.sum()
    if n == 0:
        return np.nan
    po = counts / n
    r, c = po.sum(1), po.sum(0)
    pe = np.outer(r, c)
    idx = np.arange(len(CATS))
    w = 1.0 - np.abs(idx[:, None] - idx[None, :]) / (len(CATS) - 1)  # linear weights
    obs = (w * po).sum()
    exp = (w * pe).sum()
    return (obs - exp) / (1 - exp) if (1 - exp) > 0 else np.nan


def cpi_confusion_stats(cpi_a, cpi_b):
    """
    Build the 3x3 |CPI| confusion matrix for two paired CPI vectors and return
    the agreement statistics. Rows = b (e.g. ICG / split-2), cols = a (Uni / split-1).

    Returns dict: counts, prop, diag_frac, cd_to_cd, ci_to_ci, kappa, chi2, p.
    """
    a = np.asarray(cpi_a, float)
    b = np.asarray(cpi_b, float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]

    ca, cb = _cat(np.abs(a)), _cat(np.abs(b))
    table = (pd.crosstab(cb, ca)
             .reindex(index=CATS, columns=CATS, fill_value=0))
    counts = table.to_numpy()
    total  = counts.sum()
    prop   = counts / total if total else counts * np.nan
    # chi2 needs non-empty rows AND cols; guard the degenerate cases.
    if total and (counts.sum(0) > 0).all() and (counts.sum(1) > 0).all():
        chi2, p, _, _ = chi2_contingency(counts)
    else:
        chi2, p = np.nan, np.nan

    return dict(
        counts    = counts,
        prop      = prop,
        n         = int(total),
        diag_frac = np.trace(counts) / total,
        ci_to_ci  = prop[0, 0],                       # CI(a) & CI(b)
        cd_to_cd  = prop[2, 2],                        # CD(a) & CD(b)
        cd_persist= counts[2, 2] / counts[:, 2].sum() if counts[:, 2].sum() else np.nan,  # P(CD_b | CD_a)
        kappa     = _weighted_kappa(counts),
        chi2      = chi2,
        p         = p,
    )


# ──────────────────────────────────────────────────────────────────────────
# (1) CHANCE FLOOR -- magnitude-stratified permutation null (runs now)
# ──────────────────────────────────────────────────────────────────────────
def permutation_floor(cpi_overlap, n_perm=2000, n_strata=10, seed=0,
                      cpi_a='cpi_uni', cpi_b='cpi_multi',
                      fde_a='fde_uni', fde_b='fde_multi'):
    """
    Null distribution of confusion-matrix statistics under NO true correspondence,
    while preserving the FDE-magnitude -> |CPI| relationship (so the null still
    contains regression-to-the-mean). For each permutation we shuffle the regime-b
    CPI labels WITHIN strata of total predictive magnitude, then recompute stats.

    Use: if observed cd_to_cd / ci_to_ci / kappa sit ABOVE this null, there is real
    cross-regime correspondence on top of RTM. If they sit inside it, the agreement
    is what magnitude-driven noise alone produces.

    Returns dict with observed_* and null_* arrays + empirical p-values.
    """
    df = cpi_overlap.dropna(subset=[cpi_a, cpi_b]).copy()
    a = df[cpi_a].to_numpy(float)
    b = df[cpi_b].to_numpy(float)

    # stratify by combined magnitude so the shuffle respects RTM structure
    mag = (df[fde_a].to_numpy(float) + df[fde_b].to_numpy(float)) if fde_a in df else np.abs(a) + np.abs(b)
    ranks = pd.qcut(mag.argsort().argsort(), n_strata, labels=False)

    obs = cpi_confusion_stats(a, b)
    rng = np.random.default_rng(seed)

    keys = ['cd_to_cd', 'ci_to_ci', 'kappa', 'diag_frac']
    null = {k: np.empty(n_perm) for k in keys}
    for i in range(n_perm):
        b_shuf = b.copy()
        for s in np.unique(ranks):
            idx = np.where(ranks == s)[0]
            b_shuf[idx] = b[rng.permutation(idx)]
        st = cpi_confusion_stats(a, b_shuf)
        for k in keys:
            null[k][i] = st[k]

    out = dict(observed=obs, null=null)
    for k in keys:
        out[f'p_{k}'] = (null[k] >= obs[k]).mean()  # one-sided: observed > null
    return out


# ──────────────────────────────────────────────────────────────────────────
# (2) NOISE CEILING -- within-regime split-half CPI
# ──────────────────────────────────────────────────────────────────────────
def frac_dev_explained(y, mu, mu_null, eps=EPS):
    """
    Poisson fraction-of-deviance-explained per neuron over a set of frames.
    y, mu, mu_null : (T, N) observed counts, model rate, null (mean) rate.
    Replace with your pipeline's own FDE util if it differs (keep the signature).
    """
    y      = np.asarray(y, float)
    mu     = np.clip(np.asarray(mu, float),      eps, None)
    mu_null= np.clip(np.asarray(mu_null, float), eps, None)

    def _dev(m):
        # 2*sum[ y*log(y/m) - (y - m) ];  y*log(y/0)->0 handled by where
        term = np.where(y > 0, y * np.log(np.clip(y, eps, None) / m), 0.0)
        return 2.0 * (term - (y - m)).sum(axis=0)

    d_model = _dev(mu)
    d_null  = _dev(mu_null)
    return 1.0 - d_model / np.where(d_null == 0, np.nan, d_null)


def splithalf_cpi_for_session(y, mu, context, vis_code=1, aud_code=2,
                              seed=0):
    """
    Two within-regime CPI estimates per neuron from disjoint halves of held-out
    trials. Splits the VISUAL frames in half and the AUDIO frames in half
    independently (so each half has both contexts), recomputes per-context FDE
    on each half, and forms CPI per half.

    y, mu   : (T, N) observed and model-predicted rate on held-out frames.
    context : (T,) context code per frame.
    Returns (cpi_h1, cpi_h2) : arrays length N.

    NOTE: the null rate is the per-neuron mean over the *same* frame subset, matching
    the standard within-fold null. If your pipeline stores an explicit null
    prediction, pass it through frac_dev_explained instead.
    """
    rng = np.random.default_rng(seed)
    y, mu, context = np.asarray(y, float), np.asarray(mu, float), np.asarray(context)
    N = y.shape[1]

    def _half_indices(code):
        idx = np.where(context == code)[0]
        rng.shuffle(idx)
        h = len(idx) // 2
        return idx[:h], idx[h:]

    v1, v2 = _half_indices(vis_code)
    a1, a2 = _half_indices(aud_code)

    def _cpi(vis_idx, aud_idx):
        fv = frac_dev_explained(y[vis_idx], mu[vis_idx],
                                np.tile(y[vis_idx].mean(0), (len(vis_idx), 1)))
        fa = frac_dev_explained(y[aud_idx], mu[aud_idx],
                                np.tile(y[aud_idx].mean(0), (len(aud_idx), 1)))
        return (fv - fa) / (fv + fa + EPS), (fv + fa)

    cpi_h1, tot1 = _cpi(v1, a1)
    cpi_h2, tot2 = _cpi(v2, a2)
    # responsiveness gate per half (mean FDE across contexts > RESP), mirror notebook
    ok = (tot1 / 2 > RESP) & (tot2 / 2 > RESP)
    cpi_h1[~ok] = np.nan
    cpi_h2[~ok] = np.nan
    return cpi_h1, cpi_h2


def validate_reconstruction(full_res, X, Y, vis_ctx=1, aud_ctx=2, clip=20.0):
    """
    Sanity gate: recompute per-context FDE on the FULL held-out masks from rebuilt
    predictions and compare to full_res['test_frac_dev_per_ctx']. If these agree,
    the X/Y/weights wiring + FDE definition are correct and the split-half is trustworthy.

    Returns dict with per-context Pearson r and max|diff| vs stored values.
    """
    W  = np.asarray(full_res['weights'])
    w0 = np.asarray(full_res['w0']).reshape(1, -1)
    mu = np.exp(np.clip(np.asarray(X, float) @ W + w0, -clip, clip))
    Y  = np.asarray(Y, float)
    tmask, stored = full_res['test_masks'], full_res['test_frac_dev_per_ctx']

    out = {}
    for name, c in [('visual', vis_ctx), ('audio', aud_ctx)]:
        if c not in tmask or c not in stored:
            print(f'  {name:7s}: context {c} absent (skipped)')
            out[name] = dict(r=np.nan, max_abs_diff=np.nan, median_abs_diff=np.nan)
            continue
        idx = np.where(np.asarray(tmask[c]))[0]
        fde = frac_dev_explained(Y[idx], mu[idx], np.tile(Y[idx].mean(0), (len(idx), 1)))
        ref = np.asarray(stored[c], float)
        good = np.isfinite(fde) & np.isfinite(ref)
        r = np.corrcoef(fde[good], ref[good])[0, 1] if good.sum() > 2 else np.nan
        out[name] = dict(r=r, max_abs_diff=np.nanmax(np.abs(fde[good] - ref[good])),
                         median_abs_diff=np.nanmedian(np.abs(fde[good] - ref[good])))
        print(f'  {name:7s}: r={r:.4f}  median|Δ|={out[name]["median_abs_diff"]:.4f}  '
              f'max|Δ|={out[name]["max_abs_diff"]:.4f}')
    rs = [out['visual']['r'], out['audio']['r']]
    if not np.all(np.isfinite(rs)):
        print('  -> PARTIAL: a context was absent; verified available context(s) only.')
    elif min(rs) > 0.99:
        print('  -> reconstruction MATCHES stored FDE; split-half is trustworthy.')
    else:
        print('  -> MISMATCH: check X scaling/smoothing, column order, or null definition '
              'before trusting the ceiling.')
    return out


def splithalf_cpi_from_weights(full_res, X, Y, vis_ctx=1, aud_ctx=2,
                               clip=20.0, seed=0):
    """
    Within-regime split-half CPI using the ALREADY-FITTED model parameters.
    No refit: predictions are mu = exp(X @ weights + w0), matching the Poisson
    exp-link GLM. Held-out, per-context frames come straight from full_res['test_masks'].

    full_res : one session's results dict (has 'weights', 'w0', 'test_masks').
    X        : (T, P) stacked design matrix for the session (scaled/smoothed exactly
               as fitting saw it -- same array the pipeline built).
    Y        : (T, N) stacked responses for the session (same scaling/smoothing).

    Returns (cpi_h1, cpi_h2): length-N arrays, NaN where a half is sub-threshold.
    """
    rng = np.random.default_rng(seed)
    W   = np.asarray(full_res['weights'])          # (P, N)
    w0  = np.asarray(full_res['w0']).reshape(1, -1) # (1, N)
    N   = W.shape[1]

    tmask = full_res['test_masks']                  # {1: bool(T,), 2: bool(T,)}
    # Some sessions drop a context at fit time (no balanced L/R trials), so its
    # mask is absent. A visual-audio split-half CPI is undefined without both
    # contexts -> return all-NaN so the caller can skip the session cleanly.
    if vis_ctx not in tmask or aud_ctx not in tmask:
        return np.full(N, np.nan), np.full(N, np.nan)

    X   = np.asarray(X, float)
    Y   = np.asarray(Y, float)

    lin = X @ W + w0
    mu  = np.exp(np.clip(lin, -clip, clip))         # (T, N) Poisson rate

    v_idx = np.where(np.asarray(tmask[vis_ctx]))[0]
    a_idx = np.where(np.asarray(tmask[aud_ctx]))[0]
    rng.shuffle(v_idx); rng.shuffle(a_idx)
    v1, v2 = np.array_split(v_idx, 2)
    a1, a2 = np.array_split(a_idx, 2)

    def _cpi(vi, ai):
        fv = frac_dev_explained(Y[vi], mu[vi], np.tile(Y[vi].mean(0), (len(vi), 1)))
        fa = frac_dev_explained(Y[ai], mu[ai], np.tile(Y[ai].mean(0), (len(ai), 1)))
        return (fv - fa) / (fv + fa + EPS), 0.5 * (fv + fa)

    c1, tot1 = _cpi(v1, a1)
    c2, tot2 = _cpi(v2, a2)
    ok = (tot1 > RESP) & (tot2 > RESP)
    c1 = c1.copy(); c2 = c2.copy()
    c1[~ok] = np.nan; c2[~ok] = np.nan
    return c1, c2


def build_splithalf_table_from_weights(sessions, load_XY, vis_ctx=1, aud_ctx=2, seed=0):
    """
    Split-half CPI table for ONE regime, reconstructing predictions from stored weights.

    sessions : list from load_sessions(...).
    load_XY  : callable(mouse_ID, date) -> (X, Y). YOU supply this one line using your
               pipeline's stacked-data loader, e.g.:
                   from core.session_pipeline import open_glm_stacked_data
                   def load_XY(m, d):
                       X, Y, *_ = open_glm_stacked_data(m, d)   # confirm return order
                       return X, Y
               X must be (T, P=weights.shape[0]); Y must be (T, N) with the SAME
               scaling/smoothing used at fit time (Y_SCALE, Y_SMOOTH_SIGMA).
    Returns DataFrame KEY + ['cpi_h1', 'cpi_h2'].
    """
    rows = []
    for s in sessions:
        m, d, fr = s['mouse_ID'], s['date'], s['full_res']
        try:
            X, Y = load_XY(m, d)
        except Exception as e:
            print(f'  [SKIP] {m}/{d}: load_XY failed ({e})'); continue
        P = fr['weights'].shape[0]
        if X.shape[1] != P:
            print(f'  [SKIP] {m}/{d}: X has {X.shape[1]} cols, weights expect {P} '
                  f'-- check predictor order / velocity inclusion'); continue
        if vis_ctx not in fr['test_masks'] or aud_ctx not in fr['test_masks']:
            print(f'  [SKIP] {m}/{d}: missing context mask '
                  f'(keys={sorted(fr["test_masks"].keys())})'); continue
        c1, c2 = splithalf_cpi_from_weights(fr, X, Y, vis_ctx, aud_ctx, seed=seed)
        n = len(c1)
        rows.append(pd.DataFrame({'mouse_ID': m, 'date': d,
                                  'neuron_idx': np.arange(n),
                                  'cpi_h1': c1, 'cpi_h2': c2}))
    if not rows:
        raise RuntimeError('No split-half tables built -- check load_XY.')
    out = pd.concat(rows, ignore_index=True)
    print(f'Split-half table: {len(out):,} neurons, '
          f'{out[["cpi_h1","cpi_h2"]].notna().all(1).sum():,} with both halves valid')
    return out


def build_splithalf_table(sessions, get_heldout, vis_code=1, aud_code=2, seed=0):
    """
    Loop sessions, build a per-neuron split-half CPI table for ONE regime.

    sessions    : the list returned by load_sessions(...) in your notebook.
    get_heldout : callable(session) -> (y, mu, context) arrays of held-out frames.
                  YOU implement this one hook against whatever your GLM stores.
                  Example, if full_res keeps held-out arrays:
                      def get_heldout(s):
                          r = s['full_res']
                          return r['heldout_y'], r['heldout_mu'], r['heldout_context']
    Returns DataFrame with KEY + ['cpi_h1', 'cpi_h2'].
    """
    rows = []
    for s in sessions:
        try:
            y, mu, ctx = get_heldout(s)
        except Exception as e:
            print(f"  [SKIP] {s['mouse_ID']}/{s['date']}: get_heldout failed ({e})")
            continue
        c1, c2 = splithalf_cpi_for_session(y, mu, ctx, vis_code, aud_code, seed)
        n = len(c1)
        rows.append(pd.DataFrame({
            'mouse_ID': s['mouse_ID'], 'date': s['date'],
            'neuron_idx': np.arange(n), 'cpi_h1': c1, 'cpi_h2': c2}))
    if not rows:
        raise RuntimeError("No sessions produced split-half CPI -- wire up get_heldout().")
    return pd.concat(rows, ignore_index=True)


# ──────────────────────────────────────────────────────────────────────────
# Top-level: assemble the comparison and plot
# ──────────────────────────────────────────────────────────────────────────
def _draw_matrix(ax, prop, counts, title):
    im = ax.imshow(prop, cmap='Blues', vmin=0, vmax=prop.max())
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f'{counts[i,j]:,}\n{prop[i,j]*100:.1f}%',
                    ha='center', va='center', fontsize=6,
                    color='white' if prop[i, j] > prop.max() * 0.6 else '#222')
    ax.set_xticks(range(3)); ax.set_xticklabels(CATS, fontsize=7)
    ax.set_yticks(range(3)); ax.set_yticklabels(CATS, fontsize=7)
    ax.set_title(title, fontsize=7)
    return im


def run_cpi_reliability(cpi_overlap,
                        splithalf_uni=None, splithalf_icg=None,
                        n_perm=2000, seed=0):
    """
    One-call driver. Produces:
      - cross-regime matrix (Uni vs ICG)  [from cpi_overlap]
      - permutation chance floor          [always]
      - within-regime split-half matrices [if split-half tables supplied]
      - a summary figure + printed verdict

    splithalf_uni / splithalf_icg : output of build_splithalf_table(...) for each
        regime, with columns cpi_h1, cpi_h2. Optional; if None, only the floor runs.

    Returns dict of all computed stats.
    """
    res = {}

    # --- cross-regime observed ---
    obs = cpi_confusion_stats(cpi_overlap['cpi_uni'], cpi_overlap['cpi_multi'])
    res['cross'] = obs

    # --- chance floor ---
    floor = permutation_floor(cpi_overlap, n_perm=n_perm, seed=seed)
    res['floor'] = floor

    # --- noise ceilings ---
    ceil = {}
    for name, tbl in [('uni', splithalf_uni), ('icg', splithalf_icg)]:
        if tbl is not None:
            ceil[name] = cpi_confusion_stats(tbl['cpi_h1'], tbl['cpi_h2'])
    res['ceiling'] = ceil

    # ---------- figure ----------
    npan = 1 + len(ceil)
    fig, axes = plt.subplots(1, npan + 1, figsize=(2.0 * (npan + 1), 2.1), dpi=300)
    axes = np.atleast_1d(axes)

    _draw_matrix(axes[0], obs['prop'], obs['counts'], f"Cross-regime\nUni x ICG (n={obs['n']:,})")
    k = 1
    for name in ('uni', 'icg'):
        if name in ceil:
            c = ceil[name]
            _draw_matrix(axes[k], c['prop'], c['counts'],
                         f"Split-half {name.upper()}\n(noise ceiling, n={c['n']:,})")
            k += 1
    for a in axes[:k]:
        a.set_xlabel('split 1 / Uni', fontsize=6.5)
        a.set_ylabel('split 2 / ICG', fontsize=6.5)

    # summary bar: CD->CD persistence, observed vs floor vs ceilings
    axb = axes[-1]
    labels, vals, errs, colors = [], [], [], []
    labels.append('Cross\n(obs)'); vals.append(obs['cd_to_cd']); errs.append(0); colors.append('#f26522')
    labels.append('Chance\nfloor');  vals.append(floor['null']['cd_to_cd'].mean())
    errs.append(floor['null']['cd_to_cd'].std()); colors.append('#AAAAAA')
    for name in ('uni', 'icg'):
        if name in ceil:
            labels.append(f'Ceil\n{name.upper()}'); vals.append(ceil[name]['cd_to_cd'])
            errs.append(0); colors.append('#27AE60')
    axb.bar(range(len(vals)), vals, yerr=errs, color=colors, alpha=0.85,
            error_kw=dict(elinewidth=1, capsize=3))
    axb.set_xticks(range(len(labels))); axb.set_xticklabels(labels, fontsize=6)
    axb.set_ylabel('CD & CD fraction', fontsize=7)
    axb.set_title('CD co-classification', fontsize=7)
    fig.tight_layout()
    res['fig'] = fig

    # ---------- verdict ----------
    print('=' * 64)
    print('CPI CROSS-REGIME RELIABILITY')
    print('=' * 64)
    print(f"Cross-regime (Uni x ICG), n={obs['n']:,}")
    print(f"  CI->CI = {obs['ci_to_ci']*100:5.1f}%   "
          f"CD&CD = {obs['cd_to_cd']*100:4.1f}%   "
          f"P(CD|CD_uni) = {obs['cd_persist']*100:4.1f}%   "
          f"weighted kappa = {obs['kappa']:.3f}")
    print(f"\nChance floor (magnitude-stratified shuffle, {n_perm} perms):")
    print(f"  CD&CD null = {floor['null']['cd_to_cd'].mean()*100:4.1f}% "
          f"+/- {floor['null']['cd_to_cd'].std()*100:.1f}%   "
          f"-> observed p = {floor['p_cd_to_cd']:.4f}")
    print(f"  kappa null = {floor['null']['kappa'].mean():.3f} "
          f"+/- {floor['null']['kappa'].std():.3f}   "
          f"-> observed p = {floor['p_kappa']:.4f}")
    if ceil:
        print("\nNoise ceiling (within-regime split-half):")
        for name in ('uni', 'icg'):
            if name in ceil:
                c = ceil[name]
                print(f"  {name.upper()}: CD&CD = {c['cd_to_cd']*100:4.1f}%   "
                      f"CI->CI = {c['ci_to_ci']*100:5.1f}%   kappa = {c['kappa']:.3f}")
        print("\nRead-out:")
        print("  * ceiling CD&CD HIGH & cross CD&CD LOW  -> real reorganization (Sense 1, headline).")
        print("  * ceiling CD&CD ~ cross CD&CD (both low) -> CD barely repeatable; use Sense 2,")
        print("    lead Fig 6 with coupling stability.")
    else:
        print("\n(No split-half tables supplied -- chance floor only.")
        print(" Wire build_splithalf_table(get_heldout) to add the noise ceiling.)")
    print('=' * 64)
    return res
