"""Single-neuron CCGP (snCCGP) — an FDE-free estimator of cross-context choice generalisation.

The population measure of Fig. 2g, evaluated one cell at a time. Same estimator, same CV,
one neuron as the feature matrix.

    sn_within_c(i)   stratified 5-fold CV accuracy, trained and tested within context c
    sn_within(i)     mean over the two contexts
    snCCGP(i)        mean of (train ctx1 -> test ctx2) and (train ctx2 -> test ctx1)
    snGap(i)         sn_within - snCCGP

**snCCGP is signed and may fall below 0.5.** It is never folded to |snCCGP - 0.5|. A neuron whose
choice preference reverses across contexts gives below-chance cross-context accuracy; a neuron
undriven in one context sits at chance. That difference is the taxonomy.

Gate 0 (results_2026-07-28_snccgp_gate0.html) constrains the design in three ways:

1.  **Never correct-only.** In this task `outcome = (choice == stimulus)` exactly, so on correct
    trials choice and stimulus are the same vector: decoding either returns identical numbers, and
    permuting choice within (context x stimulus) cells is a no-op. `trial_set='all'` is the default.
2.  **Matched window.** The published Fig. 3f gave its CI arm 105 frames and its CD arm 75. One
    window is used for every neuron here; `window='fig3f'` is the CI arm's, raw[0:60] + raw[75:120].
3.  **Signed.** The published Fig. 2 estimator returns `max(acc, 1-acc)`; nothing here folds.

Cross-context generalisation alone cannot separate "choice" from an *abstract stimulus category* --
a modality-general code for "the cue meaning left" generalises exactly like choice does. The
discriminator is `sn_transfer`: train on correct trials, test on error trials, label by choice. On
errors the stimulus predicts the opposite choice, so a stimulus-driven cell falls below 0.5 while a
choice-driven cell stays above. See `transfer_correct_to_error`.

Two estimators, both here:
  method='linearsvc'  the exact Fig. 3f pipeline. Point estimates.
  method='fast'       vectorised nearest-centroid threshold over all neurons at once. For a 1-D
                      feature the boundary is a threshold, so this is ~10^4x faster and is what
                      makes a 200-permutation null over 60k neurons tractable. V2 checks it agrees.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold

CONTEXTS = (1, 2)

# Windows on the raw 179-frame trial (baseline 0:15, stimulus 15:60, choice 60:105, iti 105:179).
# 'fig3f' is frame_range=(0,105) applied to epochs [(0,60),(75,105),(105,150)] -- the window the
# published CI arm decoded on, and the one used for every neuron here.
WINDOWS = {
    'fig3f':  [slice(0, 60), slice(75, 120)],
    'choice': [slice(60, 105)],
    'stim':   [slice(15, 60)],
}


def _pipeline(C: float = 1.0) -> Pipeline:
    """The Fig. 3f classifier, unchanged."""
    return Pipeline([('scaler', StandardScaler()),
                     ('svm', LinearSVC(C=C, class_weight='balanced', max_iter=5000))])


# ─────────────────────────────────────────────────────────────────────────────
# trial tables and trial sets
# ─────────────────────────────────────────────────────────────────────────────

def trial_table(session_data) -> pd.DataFrame:
    """Normalise either cache entry or raw task_df to columns context/ch/oc/stim in {-1,+1}.

    Also returns `row`: the position of each surviving trial along the ORIGINAL trial axis. Context-0
    (congruent) trials are dropped here but are still present in a raw session's activity array, so
    features must always be taken as `X[t['row']]` -- never positionally. Cache entries are already
    subset, so their `row` is the identity. `prepare_session` does this for you; use it.

    Verified identity (Gate 0, 39/39 sessions): stim == ch * oc.
    """
    if isinstance(session_data, dict):
        # cache entry -> 'trials'; raw AVC session dict -> 'task_df'
        t = session_data.get('trials', session_data.get('task_df'))
        if t is None:
            raise KeyError("session_data has neither 'trials' nor 'task_df'")
    else:
        t = session_data
    t = pd.DataFrame(t).copy()
    if set(('ch', 'oc', 'stim')).issubset(t.columns):
        out = t[['context', 'ch', 'oc', 'stim']].reset_index(drop=True)
        out['row'] = np.arange(len(out))          # cache epochs are already trial-subset
        return out
    # raw task_df: keep positions into the full activity array
    pos = np.arange(len(t))
    m = (t['context'].isin(CONTEXTS) & t['choice'].isin([0, 1])
         & t['outcome'].isin([0, 1])).to_numpy()
    t = t[m]
    out = pd.DataFrame({
        'context': t['context'].to_numpy(),
        'ch': np.where(t['choice'].to_numpy() == 1, 1, -1),
        'oc': np.where(t['outcome'].to_numpy() == 1, 1, -1),
    })
    out['stim'] = out['ch'] * out['oc']
    out['row'] = pos[m]
    return out.reset_index(drop=True)


def prepare_session(session_data, window='fig3f'):
    """(trials, X) guaranteed row-aligned. The only supported way to pair the two."""
    t = trial_table(session_data)
    X = session_features(session_data, window)
    if X.shape[0] < len(t):
        raise ValueError(f'feature array shorter than trial table: {X.shape[0]} < {len(t)}')
    return t, np.asarray(X, dtype=float)[t['row'].to_numpy()]


def _cells(t: pd.DataFrame) -> np.ndarray:
    """0..7 index of the (context, stimulus, choice) cell."""
    return ((t['context'].to_numpy() == 2).astype(int) * 4
            + (t['stim'].to_numpy() > 0).astype(int) * 2
            + (t['ch'].to_numpy() > 0).astype(int))


def build_balanced_trial_sets(task_df, contexts=CONTEXTS, min_per_cell=15,
                              n_repeats=20, seed=0) -> list:
    """Trial-index sets with equal counts in each (context, stimulus, choice) cell.

    Gate 0: at min_per_cell=15 only 2 of 39 sessions qualify, because balancing stimulus against
    choice is algebraically equivalent to demanding a 50%-correct subsample. Returns [] when the
    session cannot support the requested floor -- callers must handle that, not assume success.
    Use `ipw_weights` for the default analysis and reserve this for robustness checks.
    """
    t = trial_table(task_df)
    keep = t['context'].isin(contexts).to_numpy()
    cid = _cells(t)
    pools = {c: np.flatnonzero(keep & (cid == c)) for c in np.unique(cid[keep])}
    if len(pools) < 4 * len(contexts):
        return []                                   # a cell is structurally empty
    k = min(len(v) for v in pools.values())
    if k < min_per_cell:
        return []
    rng = np.random.default_rng(seed)
    return [np.sort(np.concatenate([rng.choice(v, k, replace=False) for v in pools.values()]))
            for _ in range(n_repeats)]


def ipw_weights(task_df, contexts=CONTEXTS) -> np.ndarray:
    """Inverse-propensity weights over the four (stimulus, choice) cells within each context.

    Orthogonalises stimulus from choice while keeping every trial. Weights are normalised to sum to
    n within each context so the two contexts stay comparable. Returns NaN for trials outside
    `contexts`, and all-NaN if any cell is empty.
    """
    t = trial_table(task_df)
    w = np.full(len(t), np.nan)
    for c in contexts:
        m = (t['context'].to_numpy() == c)
        if not m.any():
            continue
        sub = t[m]
        cid = ((sub['stim'].to_numpy() > 0).astype(int) * 2
               + (sub['ch'].to_numpy() > 0).astype(int))
        cnt = np.array([(cid == j).sum() for j in range(4)])
        if cnt.min() < 1:
            return np.full(len(t), np.nan)
        ww = 1.0 / cnt[cid]
        w[m] = ww * (m.sum() / ww.sum())
    return w


def select_trials(t: pd.DataFrame, trial_set='all', rng=None, min_per_cell=1):
    """Row positions for the requested trial set. `balanced` draws one balanced subsample."""
    n = len(t)
    if trial_set == 'all':
        return np.arange(n)
    if trial_set == 'correct':
        return np.flatnonzero(t['oc'].to_numpy() > 0)
    if trial_set == 'error':
        return np.flatnonzero(t['oc'].to_numpy() < 0)
    if trial_set == 'balanced':
        cid = _cells(t)
        pools = {c: np.flatnonzero(cid == c) for c in np.unique(cid)}
        if len(pools) < 8:
            return None
        k = min(len(v) for v in pools.values())
        if k < min_per_cell:
            return None
        rng = rng or np.random.default_rng(0)
        return np.sort(np.concatenate([rng.choice(v, k, replace=False) for v in pools.values()]))
    raise ValueError(trial_set)


# ─────────────────────────────────────────────────────────────────────────────
# estimators
# ─────────────────────────────────────────────────────────────────────────────

def _folds(y, ctx, c, n_splits=5, seed=42):
    """Stratified folds within one context; returns list of (train_pos, test_pos) into the
    full-length arrays. Trial-wise by construction."""
    idx = np.flatnonzero(ctx == c)
    yy = y[idx]
    if len(np.unique(yy)) < 2:
        return []
    k = min(n_splits, int(np.bincount(yy).min()))
    if k < 2:
        return []
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return [(idx[tr], idx[te]) for tr, te in cv.split(idx.reshape(-1, 1), yy)]


def _centroid_acc(Xtr, ytr, Xte, yte, wtr=None, wte=None):
    """Vectorised nearest-centroid threshold. X: (n_trials, n_neurons) -> acc (n_neurons,)."""
    def wmean(X, m, w):
        if w is None:
            return X[m].mean(0)
        ww = w[m][:, None]
        return (X[m] * ww).sum(0) / ww.sum()

    m0, m1 = ytr == 0, ytr == 1
    if not m0.any() or not m1.any():
        return np.full(Xtr.shape[1], np.nan)
    c0, c1 = wmean(Xtr, m0, wtr), wmean(Xtr, m1, wtr)
    thr = (c0 + c1) / 2.0
    sgn = np.sign(c1 - c0)
    sgn[sgn == 0] = 1.0
    pred = (((Xte - thr) * sgn) > 0).astype(np.int8)
    ok = (pred == yte[:, None])
    if wte is None:
        return ok.mean(0)
    ww = wte[:, None]
    return (ok * ww).sum(0) / ww.sum()


def _svc_acc(Xtr, ytr, Xte, yte, wtr=None, wte=None, C=1.0):
    """One LinearSVC fit. X may be (n,1) for a single neuron or (n,p) for a population."""
    clf = _pipeline(C)
    if wtr is None:
        clf.fit(Xtr, ytr)
    else:
        clf.fit(Xtr, ytr, svm__sample_weight=wtr)
    return clf.score(Xte, yte) if wte is None else clf.score(Xte, yte, sample_weight=wte)


def _decode_matrix(X, y, ctx, method='fast', n_splits=5, seed=42, w=None, C=1.0):
    """Core: 2x2 accuracy matrix for every column of X at once.

    Diagonal entries are stratified k-fold CV within a context; off-diagonal entries train on all of
    one context and score the other. Nothing is folded about 0.5.
    """
    n_out = X.shape[1]
    M = {}
    for a in CONTEXTS:
        ia = np.flatnonzero(ctx == a)
        for b in CONTEXTS:
            key = f'{a}_{b}'
            if a == b:
                folds = _folds(y, ctx, a, n_splits, seed)
                if not folds:
                    M[key] = np.full(n_out, np.nan)
                    continue
                accs = []
                for tr, te in folds:
                    if len(np.unique(y[tr])) < 2:
                        continue
                    f = _centroid_acc if method == 'fast' else None
                    if f is not None:
                        accs.append(f(X[tr], y[tr], X[te], y[te],
                                      None if w is None else w[tr], None if w is None else w[te]))
                    else:
                        accs.append(np.array([
                            _svc_acc(X[tr, j:j + 1], y[tr], X[te, j:j + 1], y[te],
                                     None if w is None else w[tr], None if w is None else w[te], C)
                            for j in range(n_out)]))
                M[key] = np.nanmean(accs, axis=0) if accs else np.full(n_out, np.nan)
            else:
                ib = np.flatnonzero(ctx == b)
                if len(np.unique(y[ia])) < 2 or len(np.unique(y[ib])) < 2:
                    M[key] = np.full(n_out, np.nan)
                    continue
                if method == 'fast':
                    M[key] = _centroid_acc(X[ia], y[ia], X[ib], y[ib],
                                           None if w is None else w[ia],
                                           None if w is None else w[ib])
                else:
                    M[key] = np.array([
                        _svc_acc(X[np.ix_(ia, [j])], y[ia], X[np.ix_(ib, [j])], y[ib],
                                 None if w is None else w[ia], None if w is None else w[ib], C)
                        for j in range(n_out)])
    return M


def _summarise(M):
    w1, w2 = M['1_1'], M['2_2']
    within = np.nanmean([w1, w2], axis=0)
    ccgp = np.nanmean([M['1_2'], M['2_1']], axis=0)
    return {'sn_within_1': w1, 'sn_within_2': w2, 'sn_within': within,
            'snCCGP': ccgp, 'snGap': within - ccgp, 'acc_matrix': M}


def single_neuron_decode(x, y, ctx, method='linearsvc', n_splits=5, seed=42,
                         sample_weight=None, C=1.0) -> dict:
    """sn_within per context, snCCGP, and the 2x2 accuracy matrix for ONE neuron.

    `x` may be (n_trials,) for a single neuron or (n_trials, p) to use a whole population as the
    feature matrix -- the latter is what V1 compares against GLMCodingDirectionAnalyzer.
    """
    X = np.asarray(x, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    y = np.asarray(y).astype(int)
    ctx = np.asarray(ctx)
    if method == 'linearsvc' and X.shape[1] > 1:
        # population mode: one fit per fold on the full matrix
        M = {}
        for a in CONTEXTS:
            ia = np.flatnonzero(ctx == a)
            for b in CONTEXTS:
                if a == b:
                    folds = _folds(y, ctx, a, n_splits, seed)
                    accs = [_svc_acc(X[tr], y[tr], X[te], y[te],
                                     None if sample_weight is None else sample_weight[tr],
                                     None if sample_weight is None else sample_weight[te], C)
                            for tr, te in folds if len(np.unique(y[tr])) > 1]
                    M[f'{a}_{b}'] = float(np.mean(accs)) if accs else np.nan
                else:
                    ib = np.flatnonzero(ctx == b)
                    M[f'{a}_{b}'] = _svc_acc(
                        X[ia], y[ia], X[ib], y[ib],
                        None if sample_weight is None else sample_weight[ia],
                        None if sample_weight is None else sample_weight[ib], C) \
                        if min(len(np.unique(y[ia])), len(np.unique(y[ib]))) > 1 else np.nan
        out = {'sn_within_1': M['1_1'], 'sn_within_2': M['2_2'],
               'sn_within': float(np.nanmean([M['1_1'], M['2_2']])),
               'snCCGP': float(np.nanmean([M['1_2'], M['2_1']])), 'acc_matrix': M}
        out['snGap'] = out['sn_within'] - out['snCCGP']
        return out
    M = _decode_matrix(X, y, ctx, method=('fast' if method == 'fast' else 'linearsvc'),
                       n_splits=n_splits, seed=seed, w=sample_weight, C=C)
    r = _summarise(M)
    return {k: (float(v[0]) if isinstance(v, np.ndarray) else
                {kk: float(vv[0]) for kk, vv in v.items()}) for k, v in r.items()}


# ─────────────────────────────────────────────────────────────────────────────
# per-session drivers
# ─────────────────────────────────────────────────────────────────────────────

def session_features(session_data, window='fig3f') -> np.ndarray:
    """(n_trials, n_neurons) epoch-averaged activity. Cache entries carry these precomputed."""
    if isinstance(session_data, dict) and 'epochs' in session_data:
        ep = session_data['epochs']
        if window in ep:
            return np.asarray(ep[window], dtype=float)
        raise KeyError(f"window {window!r} not in cache; have {sorted(ep)}")
    raw = session_data['normalized_activity']
    return np.concatenate([raw[:, s, :] for s in WINDOWS[window]], axis=1).mean(axis=1)


def compute_snccgp_session(session_data, variable='choice', window='fig3f', trial_set='all',
                           weights=None, method='fast', n_splits=5, seed=42,
                           session_id=None) -> pd.DataFrame:
    """One row per neuron: sn_within_1, sn_within_2, sn_within, snCCGP, snGap, n_trials, mean_rate.

    `variable`: 'choice' (default) | 'outcome' | 'stimulus'.
    `weights`: None | 'ipw'  (Gate 0 recommends 'ipw' for the headline).
    """
    col = {'choice': 'ch', 'outcome': 'oc', 'stimulus': 'stim'}[variable]
    t, X = prepare_session(session_data, window)

    rows = select_trials(t, trial_set, np.random.default_rng(seed))
    if rows is None or len(rows) < 16:
        return pd.DataFrame()
    t2, X2 = t.iloc[rows].reset_index(drop=True), X[rows]
    y = (t2[col].to_numpy() > 0).astype(int)
    ctx = t2['context'].to_numpy()
    w = ipw_weights(t2) if weights == 'ipw' else None
    if w is not None and not np.isfinite(w).all():
        w = None                                    # a cell was empty; fall back to unweighted

    M = _decode_matrix(X2, y, ctx, method=method, n_splits=n_splits, seed=seed, w=w)
    r = _summarise(M)
    neu = session_data['neurons'] if 'neurons' in session_data else None
    out = pd.DataFrame({
        'session_id': session_id or session_data.get('session_id', ''),
        'neuron_idx': neu['neuron_idx'].to_numpy() if neu is not None else np.arange(X.shape[1]),
        'sn_within_1': r['sn_within_1'], 'sn_within_2': r['sn_within_2'],
        'sn_within': r['sn_within'], 'snCCGP': r['snCCGP'], 'snGap': r['snGap'],
        'acc_1_2': M['1_2'], 'acc_2_1': M['2_1'],
        'n_trials': len(t2), 'n_trials_1': int((ctx == 1).sum()), 'n_trials_2': int((ctx == 2).sum()),
        'mean_rate': X2.mean(0),
    })
    if neu is not None:
        for c in ('test_frac_dev', 'frac_dev_visual', 'frac_dev_audio', 'vis_aud_ci',
                  'is_responsive', 'neuron_class'):
            if c in neu.columns:
                out[c] = neu[c].to_numpy()
    return out


def transfer_correct_to_error(session_data, window='fig3f', method='fast') -> np.ndarray:
    """Per-neuron: train within a context on CORRECT trials, test on that context's ERROR trials,
    labelled by CHOICE. Balanced accuracy, averaged over the two contexts.

    >0.5 -> the neuron tracks the animal's choice.  <0.5 -> it tracks the stimulus.
    This is the only measure here that separates choice from an abstract stimulus category, because
    on error trials the two hypotheses predict opposite labels (Gate 0).
    """
    t, X = prepare_session(session_data, window)
    ch = (t['ch'].to_numpy() > 0).astype(int)
    out = []
    for c in CONTEXTS:
        m = t['context'].to_numpy() == c
        tr = np.flatnonzero(m & (t['oc'].to_numpy() > 0))
        te = np.flatnonzero(m & (t['oc'].to_numpy() < 0))
        if len(tr) < 8 or len(te) < 6:
            continue
        if len(np.unique(ch[tr])) < 2 or np.bincount(ch[te], minlength=2).min() < 3:
            continue
        # balanced accuracy: mean of the two per-class recalls
        c0, c1 = X[tr][ch[tr] == 0].mean(0), X[tr][ch[tr] == 1].mean(0)
        thr, sgn = (c0 + c1) / 2.0, np.sign(c1 - c0)
        sgn[sgn == 0] = 1.0
        pred = (((X[te] - thr) * sgn) > 0).astype(np.int8)
        out.append(np.mean([(pred[ch[te] == k] == k).mean(0) for k in (0, 1)], axis=0))
    return np.nanmean(out, axis=0) if out else np.full(X.shape[1], np.nan)


# ─────────────────────────────────────────────────────────────────────────────
# null and reliability
# ─────────────────────────────────────────────────────────────────────────────

def permutation_null(session_data, variable='choice', window='fig3f', trial_set='all',
                     weights=None, n_perm=200, n_splits=5, seed=42,
                     stats=('sn_within', 'snCCGP')) -> dict:
    """Permute the label WITHIN (context x stimulus) cells so the null preserves stimulus structure.

    On correct-only trials every (context, stimulus) cell has a constant choice, so this permutation
    is a no-op -- one more reason the default trial set is 'all'.

    Returns {stat: (n_perm, n_neurons) array}. Labels are shared across neurons, so one permutation
    scores every neuron at once.
    """
    col = {'choice': 'ch', 'outcome': 'oc', 'stimulus': 'stim'}[variable]
    t, X = prepare_session(session_data, window)
    rows = select_trials(t, trial_set, np.random.default_rng(seed))
    if rows is None or len(rows) < 16:
        return {}
    t2, X2 = t.iloc[rows].reset_index(drop=True), X[rows]
    y = (t2[col].to_numpy() > 0).astype(int)
    ctx = t2['context'].to_numpy()
    w = ipw_weights(t2) if weights == 'ipw' else None
    if w is not None and not np.isfinite(w).all():
        w = None

    strata = (t2['context'].to_numpy().astype(int) * 2 + (t2['stim'].to_numpy() > 0).astype(int))
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    rng = np.random.default_rng(seed)
    out = {s: np.full((n_perm, X2.shape[1]), np.nan) for s in stats}
    for p in range(n_perm):
        yp = y.copy()
        for g in groups:
            yp[g] = rng.permutation(y[g])
        r = _summarise(_decode_matrix(X2, yp, ctx, method='fast', n_splits=n_splits,
                                      seed=seed + p, w=w))
        for s in stats:
            out[s][p] = r[s]
    return out


def null_pvalues(obs: np.ndarray, null: np.ndarray, pool=True, tail='greater') -> np.ndarray:
    """p-values against a null pooled over neurons, LEAVE-ONE-NEURON-OUT.

    `obs` (n_neurons,), `null` (n_perm, n_neurons). Pooling sharpens the null; excluding the
    neuron's own permutations keeps it from contributing to its own criterion.
    """
    obs = np.asarray(obs, float)
    n_perm, n_neu = null.shape
    if not pool:
        if tail == 'greater':
            return (np.nansum(null >= obs[None, :], axis=0) + 1) / (n_perm + 1)
        return (np.nansum(null <= obs[None, :], axis=0) + 1) / (n_perm + 1)
    flat = null[np.isfinite(null)].ravel()
    order = np.sort(flat)
    tot = len(order)
    if tail == 'greater':
        ge_all = tot - np.searchsorted(order, obs, side='left')
        own = np.nansum(null >= obs[None, :], axis=0)
    else:
        ge_all = np.searchsorted(order, obs, side='right')
        own = np.nansum(null <= obs[None, :], axis=0)
    own_tot = np.isfinite(null).sum(axis=0)
    return (ge_all - own + 1) / (tot - own_tot + 1)


def classify_taxonomy(p_within_1, p_within_2, p_ccgp_hi, p_ccgp_lo,
                      alpha=0.05, alpha_within=None) -> np.ndarray:
    """The §1 three-way taxonomy, from activity alone.

    The WITHIN-context profile is tested first, then snCCGP. That ordering is not cosmetic: V5
    showed that classifying on snCCGP first shatters the Absent class. A neuron driven in only one
    context has an arbitrary coding direction in the silent context, so the train-on-silent
    direction is a coin flip and snCCGP scatters above and below 0.5 — such cells were being called
    Invariant or Remapping about 30% of the time each. Requiring BOTH contexts to code before
    reading snCCGP removes that failure mode entirely.

        Invariant  both contexts code, snCCGP > 0.5     generalising choice code
        Remapping  both contexts code, snCCGP < 0.5     context-specific, sign-reversed
        Absent     exactly one context codes            undriven in one context
        NonCoding  neither context codes                excluded from the headline

    `alpha_within` defaults to the Sidak correction for the two within-context tests, so the
    family-wise false-positive rate of the coding criterion is `alpha` (V3).
    """
    if alpha_within is None:
        alpha_within = 1 - (1 - alpha) ** 0.5
    c1 = np.asarray(p_within_1) < alpha_within
    c2 = np.asarray(p_within_2) < alpha_within
    both, one = c1 & c2, c1 ^ c2
    return np.where(both & (np.asarray(p_ccgp_hi) < alpha / 2), 'Invariant',
           np.where(both & (np.asarray(p_ccgp_lo) < alpha / 2), 'Remapping',
           np.where(both, 'Ambiguous', np.where(one, 'Absent', 'NonCoding'))))


def split_half_reliability(session_data, variable='choice', window='fig3f', trial_set='all',
                           weights=None, n_repeats=20, n_splits=5, seed=42,
                           stats=('snCCGP', 'sn_within')) -> pd.DataFrame:
    """Trial-wise split-half reliability, stratified by (context x stimulus x choice).

    Spearman-Brown corrected. Reported, not thresholded -- if corrected r < 0.3 the per-neuron
    measure is too noisy and Gate 2 must be read against that ceiling.
    """
    t, X = prepare_session(session_data, window)
    rows = select_trials(t, trial_set, np.random.default_rng(seed))
    if rows is None or len(rows) < 32:
        return pd.DataFrame()
    t2, X2 = t.iloc[rows].reset_index(drop=True), X[rows]
    col = {'choice': 'ch', 'outcome': 'oc', 'stimulus': 'stim'}[variable]
    y = (t2[col].to_numpy() > 0).astype(int)
    ctx = t2['context'].to_numpy()
    cid = _cells(t2)
    rec = []
    for rep in range(n_repeats):
        rng = np.random.default_rng(seed + 1000 * rep)
        A = []
        for c in np.unique(cid):                      # stratified halves
            g = np.flatnonzero(cid == c)
            A.append(rng.permutation(g)[:len(g) // 2])
        A = np.concatenate(A)
        mask = np.zeros(len(t2), bool)
        mask[A] = True
        vals = {}
        for half, m in (('A', mask), ('B', ~mask)):
            w = ipw_weights(t2[m].reset_index(drop=True)) if weights == 'ipw' else None
            if w is not None and not np.isfinite(w).all():
                w = None
            vals[half] = _summarise(_decode_matrix(X2[m], y[m], ctx[m], method='fast',
                                                   n_splits=n_splits, seed=seed, w=w))
        for s in stats:
            a, b = vals['A'][s], vals['B'][s]
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() < 10:
                continue
            r = float(np.corrcoef(a[ok], b[ok])[0, 1])
            rec.append({'repeat': rep, 'stat': s, 'r_half': r,
                        'r_sb': 2 * r / (1 + r) if r > -1 else np.nan, 'n_neurons': int(ok.sum())})
    return pd.DataFrame(rec)
