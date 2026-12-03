"""Per-cell table (gate + snCCGP) for one dataset, its shuffle-null centre, and bootstrap CIs of the dataset mean.

snCCGP is the paper's estimator (`sn._decode_matrix(method='fast')`: per-cell nearest-centroid threshold, 5-fold within
each task, train-one-task / test-the-other across). Two versions per cell:
  snCCGP      choice-balanced scoring (weights = inverse choice frequency within task, `choice_balanced_weights`):
              the centroid fit is unchanged, the score becomes balanced accuracy. PRIMARY — M2 12-27 (37 / 10) and the
              human tasks (P(yes) 0.26 vs 0.67) are too unbalanced for plain accuracy.
  snCCGP_raw  unweighted, exactly the paper's index (setup_population.snccgp). Used for the GLM-group regression check.
All trials (as the Fig 3 histogram, half 'all').
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import analysis.sn_ccgp as sn
from analysis.transfer_extremes import data_human as _H   # noqa: F401  (puts Human_MFC/src on sys.path)
from analysis.transfer_extremes.gate import decoder_weight_gate
from minxha.preprocessing import choice_balanced_weights


def _sn(X, y, ctx, w=None):
    r = sn._summarise(sn._decode_matrix(np.asarray(X, float), y, ctx, method='fast', w=w))
    return r['snCCGP'], r['sn_within'], r['sn_within_1'], r['sn_within_2']


def neuron_table(S, dataset, ctx_key='ctx', n_perm=1000, seed=0):
    """One row per cell of every session in S: gate (w1, w2, p1, p2, choice), snCCGP (balanced), snCCGP_raw, glm."""
    parts = []
    for i, (sid, e) in enumerate(S.items()):
        X, y, ctx = e['X'], np.asarray(e['y'], int), np.asarray(e[ctx_key], int)
        G = decoder_weight_gate(X, y, ctx, n_perm=n_perm, seed=[seed, i])
        wb = choice_balanced_weights(y, ctx)
        cb, wib, w1b, w2b = _sn(X, y, ctx, wb) if wb is not None else (np.full(X.shape[1], np.nan),) * 4
        cr, wir, _, _ = _sn(X, y, ctx)
        d = pd.DataFrame(dict(dataset=dataset, sid=sid, animal=e['animal'], col=np.arange(X.shape[1]),
                              w1=G['w1'], w2=G['w2'], p1=G['p1'], p2=G['p2'], choice=G['choice'],
                              snCCGP=cb, sn_within=wib, sn_within_1=w1b, sn_within_2=w2b,
                              snCCGP_raw=cr, sn_within_raw=wir))
        glm = e.get('glm_group')
        d['glm'] = np.isin(d.col, glm) if glm is not None else False
        if 'neurons' in e:                                   # human: area / participant / key
            nl = e['neurons']
            d['region'] = nl.region.to_numpy()
            d['participant'] = nl.participant.to_numpy()
            d['neuron_key'] = nl.neuron_key.to_numpy()
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def shuffle_null(S, T, ctx_key='ctx', within='ctx', n_perm=200, seed=1, weighted=True, cell_mask='choice'):
    """Null of the dataset-mean snCCGP over the gated cells: choice shuffled within each task (`within='ctx'`) or within
    task x stimulus (`'ctx_stim'`, the mouse stimulus-preserving null), the SAME pipeline as the observed index.
    Returns dict(centre = pooled mean over permutations and cells, dist = the dataset mean in each permutation)."""
    rng = np.random.default_rng(seed)
    acc = np.zeros(n_perm)
    cnt = np.zeros(n_perm)
    for sid, e in S.items():
        d = T[T.sid == sid]
        keep = d[cell_mask] & np.isfinite(d.snCCGP) if cell_mask else np.isfinite(d.snCCGP)
        cols = d.col[keep].to_numpy()                 # only cells that have an observed snCCGP (as in the histogram)
        if len(cols) == 0:
            continue
        X = np.asarray(e['X'][:, cols], float)
        y, ctx = np.asarray(e['y'], int), np.asarray(e[ctx_key], int)
        strata = ctx * 2 + (np.asarray(e['stim'], int) if within == 'ctx_stim' else 0)
        groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
        for p in range(n_perm):
            yp = y.copy()
            for g in groups:
                yp[g] = y[rng.permutation(g)]
            w = choice_balanced_weights(yp, ctx) if weighted else None
            c = _sn(X, yp, ctx, w)[0] if (w is not None or not weighted) else np.full(len(cols), np.nan)
            acc[p] += np.nansum(c)
            cnt[p] += np.isfinite(c).sum()
    dist = acc / np.maximum(cnt, 1)
    return dict(centre=float(dist.mean()), lo=float(np.percentile(dist, 2.5)), hi=float(np.percentile(dist, 97.5)),
                dist=dist, n_cells=int(cnt.mean()), within=within)


def boot_mean(v, cluster, n_boot=2000, seed=0):
    """Two-stage cluster bootstrap of a mean: resample clusters (sessions / participants), then cells within each."""
    v = np.asarray(v, float)
    cluster = np.asarray(cluster)
    ok = np.isfinite(v)
    v, cluster = v[ok], cluster[ok]
    groups = [v[cluster == c] for c in np.unique(cluster)]
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        draws = [g[rng.integers(0, len(g), len(g))] for g in (groups[k] for k in pick)]
        out[b] = np.concatenate(draws).mean()
    return float(v.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


# ═══ held-out version: pick choice neurons on one half of the trials, score them on the other ═════════════════════════
# Picking and scoring on the same trials lets cells that pass the gate by chance look tuned within a task (selected) but
# not across (independent), which pulls the share that survives down — most where few cells pass (human, M2).
def halves(y, ctx, seed):
    """Two disjoint halves, balanced within every (context x choice) cell."""
    rng = np.random.default_rng(seed)
    A = np.zeros(len(y), bool)
    for c in np.unique(ctx):
        for k in (0, 1):
            idx = np.flatnonzero((ctx == c) & (y == k))
            rng.shuffle(idx)
            A[idx[: len(idx) // 2]] = True
    return A, ~A


def _heldout_session(i, sid, e, gate_key, measure_key, n_splits, n_perm, seed):
    X, y = np.asarray(e['X'], float), np.asarray(e['y'], int)
    cg, cm = np.asarray(e[gate_key], int), np.asarray(e[measure_key], int)
    extra = {}
    if 'neurons' in e:
        extra = dict(region=e['neurons'].region.to_numpy(), participant=e['neurons'].participant.to_numpy())
    rows = []
    for s in range(n_splits):
        A, B = halves(y, cg, [seed, i, s])
        for d, (g, m) in enumerate(((A, B), (B, A))):
            G = decoder_weight_gate(X[g], y[g], cg[g], n_perm=n_perm, seed=[seed, i, s, d])
            cols = np.flatnonzero(G['choice'])
            w = choice_balanced_weights(y[m], cm[m])
            if not len(cols) or w is None or len(np.unique(cm[m])) < 2:
                continue
            c, wi, w1, w2 = _sn(X[m][:, cols], y[m], cm[m], w)
            r = pd.DataFrame(dict(sid=sid, animal=e['animal'], col=cols, split=s, dir=d, snCCGP=c, sn_within=wi,
                                  sn_within_1=w1, sn_within_2=w2))
            for k, v in extra.items():
                r[k] = v[cols]
            rows.append(r)
    return pd.concat(rows, ignore_index=True) if rows else None


def heldout_table(S, dataset, gate_key='ctx', measure_key='ctx', n_splits=10, n_perm=1000, seed=0, n_jobs=8):
    """Rows (session, cell, split, direction) for every cell that passed the gate on the OTHER half of the trials, with
    its snCCGP and within-task accuracy on the scoring half. Human effector: gate_key='ctx' (task), measure_key='eff'."""
    from joblib import Parallel, delayed
    out = Parallel(n_jobs=n_jobs)(delayed(_heldout_session)(i, sid, e, gate_key, measure_key, n_splits, n_perm, seed)
                                  for i, (sid, e) in enumerate(S.items()))
    H = pd.concat([o for o in out if o is not None], ignore_index=True)
    H.insert(0, 'dataset', dataset)
    return H


def survival(H, cluster='sid', n_boot=2000, seed=0):
    """Share of single-cell choice accuracy that survives the switch: (mean snCCGP − 0.5) / (mean within-task − 0.5),
    pooled over (cell, split, direction) rows; 1 = every cell keeps its preference as well as it codes it, 0 = none
    carries over, < 0 = reversal. Two-stage bootstrap: clusters (sessions / participants), then cells within them."""
    H = H[np.isfinite(H.snCCGP) & np.isfinite(H.sn_within)]
    keys = [cluster, 'col'] if cluster == 'sid' else [cluster, 'sid', 'col']
    C = H.groupby(keys).agg(c=('snCCGP', 'sum'), w=('sn_within', 'sum'), n=('snCCGP', 'size')).reset_index()
    ratio = lambda c, w, n: (c.sum() / n.sum() - .5) / (w.sum() / n.sum() - .5)
    est = ratio(C.c, C.w, C.n)
    groups = [g[['c', 'w', 'n']].to_numpy() for _, g in C.groupby(cluster)]
    rng = np.random.default_rng(seed)
    bs = np.empty(n_boot)
    for b in range(n_boot):
        pick = [groups[k] for k in rng.integers(0, len(groups), len(groups))]
        A = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in pick])
        bs[b] = ratio(A[:, 0], A[:, 1], A[:, 2])
    return dict(survives=float(est), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                snCCGP=float(C.c.sum() / C.n.sum()), within=float(C.w.sum() / C.n.sum()),
                cells=int(len(C)), clusters=len(groups))
