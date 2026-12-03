"""Part B — finding TI neurons from ONE task.

Rule: for a transfer direction A→B (task A = the task the decoder is trained on), everything used to CHOOSE neurons
comes from task A — and only from the label half of the trial split (plus, for FEF, the 90° / 270° trials, which never
enter any decoding half). Task-B trials are used only to evaluate the decoder. Both directions are run (mouse
visual→audio and audio→visual; FEF saccade→pursuit and pursuit→saccade) and reported separately. 10 interleaved splits
× both label halves, as in Fig. 4.

Neuron pool (primary): candidate neurons (mouse: every ROI; FEF: every spike-sorting-QC unit) with a task-A selectivity
test on the label half (Welch t, p < 0.01). Robustness: the Choice / Direction class (whose GLM saw both tasks).

Features (task A, label half):
  f1  |d′_A|                                                   (control covariate, not a finding)
  f2  same-side coupling: mean of the k largest within-condition residual correlations with same-preference pool
      neurons minus the same for opposite-preference neurons (k = 5, 10, 20)
  f3  mouse only — error-trial action following: choice-d′ on task-A error trials, signed by the neuron's
      correct-trial preference; empirical-Bayes shrinkage within session (few error trials)
  f4  timing: half-maximum onset of |d′(t)| and preference stability Σ d′(t)·sign(d′_A) / Σ |d′(t)|
      (mouse 10 × 1 s bins from trial start; FEF 16 × 50 ms bins, −400…+400 ms around movement onset)
  f5  FEF only — task-A profile: visual-epoch d′ (saccade task), premovement d′ (−400…−100 ms), tuning width
      (circular variance of the 8-direction curve), |cos PD| (reported with and without)
  f6  shared-variability loading: fraction of the neuron's residual variance in the top 5 residual PCs
Targets: snCCGP / sn_within of the pool neurons on the label half (oracle labels, pooled quartiles as comp_labels) and on
the decode half (independent trials: the target for B2 correlations and for training the models).
"""
from __future__ import annotations

import os
import zlib
import shutil

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.model_selection import StratifiedKFold

from analysis.nulls_labelfree import reuse, surrogate as SG, partb_data as PD

OUT = os.path.join(reuse.SCRATCH, 'partb')
SPLITS = list(range(10))
P_SEL, MIN_POOL = 0.01, 12
KS = (5, 10, 20)
TASK_NAME = {'mouse': {1: 'visual', 2: 'audio'}, 'fef': {1: 'saccade', 2: 'pursuit'}}
THETA = np.deg2rad(np.arange(8) * 45.0)


# ═══ the directional version of the paper's cd_decode (validated in validate_cd_dir) ════════════════════════════════
def cd_decode_dir(X, y, ctx, min_per=8, seed=42):
    """Exactly setup_population.cd_decode, but returning the per-context within and per-direction across accuracies."""
    Xs, ys = {}, {}
    for c in (1, 2):
        m = ctx == c; yy = y[m]
        if len(np.unique(yy)) < 2 or np.bincount(yy).min() < min_per:
            return None
        Xs[c], ys[c] = X[m], yy

    def fit(Xt, yt):
        cd = Xt[yt == 1].mean(0) - Xt[yt == 0].mean(0); n = np.linalg.norm(cd)
        if n == 0:
            return None
        cd = cd / n; pr = Xt @ cd; thr = .5 * (pr[yt == 1].mean() + pr[yt == 0].mean()); return cd, thr

    def score(model, Xe, ye):
        cd, thr = model; return float(((Xe @ cd > thr).astype(int) == ye).mean())
    within = {}
    for c in (1, 2):
        acc = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xs[c], ys[c]):
            mdl = fit(Xs[c][tr], ys[c][tr])
            if mdl is not None:
                acc.append(score(mdl, Xs[c][te], ys[c][te]))
        if not acc:
            return None
        within[c] = np.mean(acc)
    m1, m2 = fit(Xs[1], ys[1]), fit(Xs[2], ys[2])
    if m1 is None or m2 is None:
        return None
    return dict(within_1=float(within[1]), within_2=float(within[2]), across_12=score(m1, Xs[2], ys[2]),
                across_21=score(m2, Xs[1], ys[1]), cos=float(m1[0] @ m2[0]))


def validate_cd_dir(n=200, seed=0):
    """cd_decode_dir vs the paper's cd_decode on random real subsets: must agree exactly."""
    ns = reuse.function_namespace(); rng = np.random.default_rng(seed); worst = 0.0
    from analysis.nulls_labelfree import engine
    for tag in ('mouse', 'fef'):
        S = engine.load_sessions(tag)
        for sid in list(S)[:8]:
            e = S[sid]
            for _ in range(n // 16):
                cols = rng.choice(e['X'].shape[1], min(10, e['X'].shape[1]), replace=False)
                X = ns['prep'](e['X'], e['ctx'], 'zctx')[:, cols]
                a, b = ns['cd_decode'](X, e['y'], e['ctx']), cd_decode_dir(X, e['y'], e['ctx'])
                if a is None:
                    assert b is None; continue
                worst = max(worst, abs(a['within_cd'] - .5 * (b['within_1'] + b['within_2'])),
                            abs(a['across_cd'] - .5 * (b['across_12'] + b['across_21'])), abs(a['cos_cd'] - b['cos']))
    return worst


# ═══ features ═══════════════════════════════════════════════════════════════════════════════════════════════════════
def _topk_mean(v, k):
    v = v[np.isfinite(v)]
    return np.sort(v)[-k:].mean() if len(v) else np.nan


def _dprime_rows(X, y):
    return SG.task_stats(X, y, np.ones(len(y), bool))['d']


def unit_table(tag, sid, seed, lh, a, pool_mode='A_only'):
    """One row per pool neuron: task-A features (label half) + targets. None if the pool is too small."""
    ns = reuse.function_namespace()
    D = PD.load(tag, sid)
    X, y, ctx = D['X'], D['y'], D['ctx']
    A, B = ns['make_halves'](y, ctx, seed=seed, mode='interleaved')
    Lm = A if lh == 'A' else B; Dm = ~Lm
    TA = Lm & (ctx == a)
    cand = D['cand']
    if pool_mode == 'A_only':
        x1, x0 = X[TA & (y == 1)][:, cand], X[TA & (y == 0)][:, cand]
        with np.errstate(invalid='ignore', divide='ignore'):
            p = stats.ttest_ind(x1, x0, equal_var=False).pvalue
        pool = cand[np.nan_to_num(p, nan=1.0) < P_SEL]
    else:
        pool = D['group']
    if len(pool) < MIN_POOL:
        return None
    XA, yA = X[TA][:, pool].astype(float), y[TA]
    dA = _dprime_rows(XA, yA)
    T = pd.DataFrame(dict(species=tag, sid=sid, animal=D['animal'], seed=seed, lh=lh, a=a, pool_mode=pool_mode, col=pool,
                          in_class=np.isin(pool, D['group']), f1=np.abs(dA), dA=dA))
    # f2 / f6: within-condition residuals of task A (label half)
    R = XA.copy()
    for k in (0, 1):
        R[yA == k] -= XA[yA == k].mean(0)
    sd = R.std(0); sd[sd == 0] = np.inf; Z = R / sd
    C = Z.T @ Z / len(Z); np.fill_diagonal(C, np.nan)
    sgn = np.sign(dA)
    for k in KS:
        T[f'f2_{k}'] = [_topk_mean(C[i, sgn == sgn[i]], k) - _topk_mean(C[i, sgn != sgn[i]], k) for i in range(len(pool))]
    U, s, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    npc = min(5, len(s))
    load = (Vt[:npc] ** 2 * (s[:npc, None] ** 2)).sum(0); tot = (Vt ** 2 * (s[:, None] ** 2)).sum(0)
    T['f6'] = np.where(tot > 0, load / np.maximum(tot, 1e-12), np.nan)
    # f3 (mouse): error-trial action following, shrunk
    if tag == 'mouse':
        oc = D['oc'][TA]
        ok_err = (oc < 0)
        n_e = [(ok_err & (yA == k)).sum() for k in (0, 1)]
        if min(n_e) >= 2 and (oc > 0).sum() >= 10:
            d_c = SG.task_stats(XA, yA, oc > 0)['d']; d_e = SG.task_stats(XA, yA, ok_err)['d']
            raw = np.sign(d_c) * d_e
            se2 = 1 / n_e[0] + 1 / n_e[1] + d_e ** 2 / (2 * sum(n_e))
            mu = np.nanmean(raw); tau2 = max(np.nanvar(raw) - np.nanmean(se2), 1e-6)
            T['f3'] = mu + tau2 / (tau2 + se2) * (raw - mu)
        else:
            T['f3'] = np.nan
        T['n_err'] = int(ok_err.sum())
    # f4 timing
    if tag == 'mouse':
        from analysis.nulls_labelfree import timecache as TC
        Bt = TC.load(sid)[TA][:, :, pool].astype(float)                     # (trials, 10, pool)
        dt = np.stack([_dprime_rows(Bt[:, b, :], yA) for b in range(Bt.shape[1])])   # (bins, pool)
        bin_s = 1.0
    else:
        full_rows = D['pipe_rows'][np.flatnonzero(TA)]
        pos = np.searchsorted(D['cand'], pool)
        Bn = D['binned'][full_rows][:, pos, :].astype(float)
        Bn = np.where(Bn < 0, np.nan, Bn)
        Bn = Bn.reshape(Bn.shape[0], Bn.shape[1], 16, 2).sum(-1)             # 50-ms bins
        okr = np.isfinite(Bn).all((1, 2))
        dt = np.stack([_dprime_rows(Bn[okr][:, :, b], yA[okr]) for b in range(16)])
        bin_s = 0.05
    ad = np.abs(dt); peak = ad.max(0)
    onset = np.array([np.argmax(ad[:, i] >= .5 * peak[i]) if peak[i] > 0 else np.nan for i in range(len(pool))], float)
    T['f4_onset'] = onset * bin_s
    T['f4_stab'] = np.where(ad.sum(0) > 0, (dt * np.sign(dA)[None, :]).sum(0) / np.maximum(ad.sum(0), 1e-12), np.nan)
    # f5 FEF task-A profile (8-direction tuning also uses the 90 / 270 trials of task A, which no decoder ever sees)
    if tag == 'fef':
        pos = np.searchsorted(D['cand'], pool)
        vert = np.flatnonzero((D['ctx_full'] == a) & np.isin(D['dir8'], [2, 6]))
        rows8 = np.union1d(D['pipe_rows'][np.flatnonzero(TA)], vert)
        Xf = D['Xfull'][rows8][:, pos].astype(float); d8 = D['dir8'][rows8]
        R8 = np.stack([Xf[d8 == d].mean(0) if (d8 == d).any() else np.full(len(pool), np.nan) for d in range(8)])
        V = (R8 * np.exp(1j * THETA)[:, None]).sum(0); tot8 = np.clip(R8.sum(0), 1e-12, None)
        T['f5_width'] = 1 - np.abs(V) / tot8                                # circular variance: 0 = sharp, 1 = flat
        T['f5_abscos'] = np.abs(np.cos(np.angle(V)))
        if a == 1:
            xv = D['Xvis'][D['pipe_rows'][np.flatnonzero(TA)]][:, pos].astype(float)
            T['f5_vis'] = np.abs(_dprime_rows(xv, yA))
        else:
            T['f5_vis'] = np.nan
        pre = D['binned'][D['pipe_rows'][np.flatnonzero(TA)]][:, pos, :12].astype(float)
        pre = np.where(pre < 0, np.nan, pre).sum(-1)
        okr = np.isfinite(pre).all(1)
        T['f5_premove'] = np.abs(_dprime_rows(pre[okr], yA[okr]))
    # targets (both tasks): label half (oracle) and decode half (independent)
    for h, m in (('lab', Lm), ('dec', Dm)):
        cc, ww = ns['snccgp'](X[m][:, pool], y[m], ctx[m])
        T[f'sn_{h}'], T[f'within_{h}'] = cc, ww
    with np.errstate(divide='ignore', invalid='ignore'):
        T['accidx_dec'] = np.where(T.within_dec >= .55, (T.sn_dec - .5) / (T.within_dec - .5), np.nan)
    return T


def build_units(pool_mode='A_only', n_jobs=20):
    f = os.path.join(OUT, f'units_{pool_mode}.parquet')
    if os.path.exists(f):
        return pd.read_parquet(f)
    jobs = [(tag, sid, seed, lh, a, pool_mode) for tag in ('mouse', 'fef') for sid in PD.sessions(tag)
            for seed in SPLITS for lh in ('A', 'B') for a in (1, 2)]
    out = Parallel(n_jobs=n_jobs, backend='loky')(delayed(unit_table)(*j) for j in jobs)
    U = pd.concat([o for o in out if o is not None], ignore_index=True)
    # oracle labels: quartiles of label-half snCCGP pooled over sessions, per (species, split, half, task A)
    U['oracle'] = 'Int'
    for _, g in U.groupby(['species', 'seed', 'lh', 'a']):
        v = g.sn_lab; hi, lo = v.quantile(.75), v.quantile(.25)
        U.loc[g.index, 'oracle'] = np.where(v >= hi, 'TI', np.where(v <= lo, 'TD', 'Int'))
    os.makedirs(OUT, exist_ok=True); U.to_parquet(f)
    return U


# ═══ B2: which features predict TI? ══════════════════════════════════════════════════════════════════════════════════
FEATURES = {'mouse': ['f1', 'f2_5', 'f2_10', 'f2_20', 'f3', 'f4_onset', 'f4_stab', 'f6'],
            'fef': ['f1', 'f2_5', 'f2_10', 'f2_20', 'f4_onset', 'f4_stab', 'f5_vis', 'f5_premove', 'f5_width', 'f5_abscos', 'f6']}
UNIT_KEY = ['species', 'sid', 'seed', 'lh', 'a']


def zscore_within(U, cols):
    Z = U.copy()
    g = Z.groupby(UNIT_KEY)
    for c in cols:
        mu, sd = g[c].transform('mean'), g[c].transform('std').replace(0, np.nan)
        Z[c] = ((Z[c] - mu) / sd).fillna(0.0)
    return Z


def univariate(U, tag, a, targets=('sn_dec', 'accidx_dec')):
    """Within-session Spearman (session-demeaned ranks) of each feature with the target; partial on f1."""
    d = U[(U.species == tag) & (U.a == a)]
    rows = []
    for tgt in targets:
        for f in FEATURES[tag]:
            cols = list(dict.fromkeys([f, tgt, 'f1']))
            x = d[cols + UNIT_KEY].dropna()
            if len(x) < 50:
                continue
            r = x.groupby(UNIT_KEY)[cols].rank(pct=True)
            r = r - r.groupby([x[k] for k in UNIT_KEY]).transform('mean')
            rho = stats.pearsonr(r[f], r[tgt])[0]
            if f != 'f1':
                bx = np.polyfit(r.f1, r[f], 1); by = np.polyfit(r.f1, r[tgt], 1)
                pr = stats.pearsonr(r[f] - np.polyval(bx, r.f1), r[tgt] - np.polyval(by, r.f1))[0]
            else:
                pr = np.nan
            # per-session sign consistency (one value per session: mean over splits of the within-unit Spearman)
            ps = x.groupby(UNIT_KEY).apply(lambda g: stats.spearmanr(g[f], g[tgt])[0] if len(g) > 5 else np.nan)
            ps = ps.groupby(level='sid').mean().dropna()
            rows.append(dict(species=tag, task_A=TASK_NAME[tag][a], target=tgt, feature=f, rho=rho, partial_rho_f1=pr,
                             n_units=len(x), n_sessions=len(ps), frac_sessions_pos=float((ps > 0).mean()),
                             p_sessions=float(stats.wilcoxon(ps).pvalue) if len(ps) >= 5 else np.nan))
    return pd.DataFrame(rows)


def fit_predict(train, test, feats, kind):
    from sklearn.linear_model import Ridge, LogisticRegression
    Xtr, Xte = train[feats].to_numpy(float), test[feats].to_numpy(float)
    if kind == 'ridge':
        m = Ridge(alpha=10.0).fit(Xtr, train.sn_dec.to_numpy(float)); return m.predict(Xte), m.coef_
    ytr = (train.oracle_dec == 'TI').astype(int).to_numpy()
    m = LogisticRegression(C=0.1, max_iter=2000).fit(Xtr, ytr); return m.decision_function(Xte), m.coef_[0]


def heldout_scores(U, tag, a, feats, groups='animal', kind='ridge'):
    """Out-of-group predicted TI score for every unit row (leave-one-animal-out, or leave-one-session-out)."""
    d = zscore_within(U[(U.species == tag) & (U.a == a)].copy(), feats)
    d['oracle_dec'] = 'Int'
    for _, g in d.groupby(['seed', 'lh']):
        v = g.sn_dec; hi, lo = v.quantile(.75), v.quantile(.25)
        d.loc[g.index, 'oracle_dec'] = np.where(v >= hi, 'TI', np.where(v <= lo, 'TD', 'Int'))
    d['score'] = np.nan; coefs = []
    for gval in d[groups].unique():
        te = d[groups] == gval
        pred, coef = fit_predict(d[~te], d[te], feats, kind)
        d.loc[te, 'score'] = pred; coefs.append(pd.Series(coef, index=feats, name=gval))
    return d, pd.DataFrame(coefs)


def model_summary(d):
    """Held-out Spearman of score with sn_dec (within session-split, averaged) and AUC TI vs TD (oracle, decode half)."""
    from sklearn.metrics import roc_auc_score
    rs = d.groupby(UNIT_KEY).apply(lambda g: stats.spearmanr(g.score, g.sn_dec)[0] if len(g) > 5 else np.nan)
    x = d[d.oracle_dec.isin(['TI', 'TD'])]
    aucs = x.groupby(UNIT_KEY).apply(lambda g: roc_auc_score(g.oracle_dec == 'TI', g.score) if g.oracle_dec.nunique() == 2 else np.nan)
    per_sess = pd.DataFrame(dict(rho=rs.groupby(level='sid').mean(), auc=aucs.groupby(level='sid').mean()))
    return dict(rho_mean=float(per_sess.rho.mean()), auc_mean=float(per_sess.auc.mean()), n_sessions=int(per_sess.auc.notna().sum()),
                frac_auc_gt_half=float((per_sess.auc > .5).mean()),
                p_auc=float(stats.wilcoxon(per_sess.auc.dropna() - .5).pvalue) if per_sess.auc.notna().sum() >= 5 else np.nan), per_sess


# ═══ B3: blind readout ══════════════════════════════════════════════════════════════════════════════════════════════
def _groups_by_score(g, col):
    v = g[col]; hi, lo = v.quantile(.75), v.quantile(.25)
    return g.col[v >= hi].to_numpy(), g.col[v <= lo].to_numpy()


def _nn(targets, pool, strength, rng):
    return _nn_pairs(targets, pool, strength, rng)[1]


def _nn_pairs(targets, pool, strength, rng):
    """(targets in matching order, matches, |Δ strength|); nearest neighbour without replacement."""
    pool = list(pool); t_out, m_out, d_out = [], [], []
    for t in rng.permutation(targets):
        if not pool:
            break
        j = int(np.argmin(np.abs(strength[pool] - strength[t]))); m = pool.pop(j)
        t_out.append(t); m_out.append(m); d_out.append(abs(strength[m] - strength[t]))
    return np.array(t_out, int), np.array(m_out, int), np.array(d_out)


# Logged change (2026-09-24, before any Part-B null comparison exists): plain nearest-neighbour matching on |d′_A| left
# the predicted / oracle TI groups far stronger than their "matched" controls (mouse z 1.16 vs 0.28), so B3 also reports a
# caliper-matched version (as A0): only class neurons with a partner within CAL_B3 (z units of |d′_A| within the
# session-split) and those partners. Both versions are reported.
CAL_B3 = 0.1


def decode_unit(tag, sid, seed, lh, a, rows, n_draws=5):
    """Decode (on the decode half) the predicted / rule / oracle TI and TD groups and |d′_A|-matched random groups."""
    ns = reuse.function_namespace()
    D = PD.load(tag, sid)
    X, y, ctx = D['X'], D['y'], D['ctx']
    A, B = ns['make_halves'](y, ctx, seed=seed, mode='interleaved')
    Dm = B if lh == 'A' else A
    Xd = ns['prep'](X[Dm], ctx[Dm], 'zctx'); yd, cd = y[Dm], ctx[Dm]
    b = 2 if a == 1 else 1
    strength = pd.Series(rows.f1.to_numpy(), index=rows.col.to_numpy())
    st = np.zeros(X.shape[1]); st[strength.index] = strength.to_numpy()
    sets = {'oracle': (rows.col[rows.oracle == 'TI'].to_numpy(), rows.col[rows.oracle == 'TD'].to_numpy())}
    for c in [c for c in rows.columns if c.startswith('score_')]:
        r = rows[np.isfinite(rows[c])]
        if len(r) >= MIN_POOL:
            sets[c[6:]] = _groups_by_score(r, c)
    pool = rows.col.to_numpy()
    n = min(min(len(t), len(d)) for t, d in sets.values())
    if n < 6:
        return []
    rng = np.random.default_rng([55, 0 if tag == 'mouse' else 1, seed, 0 if lh == 'A' else 1, a, zlib.crc32(sid.encode()) % 10_000])
    out = []
    for i in range(n_draws):
        rnd = rng.choice(pool, n, replace=False)
        r = cd_decode_dir(Xd[:, rnd], yd, cd, seed=42 + i)
        if r:
            out.append(dict(rule='random', grp='random', draw=i, n=n, strength=st[rnd].mean(), within_A=r[f'within_{a}'],
                            across_AB=r[f'across_{a}{b}'], within_B=r[f'within_{b}']))
        for rule, (ti, td) in sets.items():
            for grp, cls in (('TI', ti), ('TD', td)):
                pick = cls if len(cls) == n else rng.choice(cls, n, replace=False)
                matched = _nn(pick, np.setdiff1d(pool, cls), st, rng)
                tt, mm, dd = _nn_pairs(cls, np.setdiff1d(pool, cls), st, rng)
                keep = np.flatnonzero(dd <= CAL_B3)
                cal = []
                if len(keep) >= 6:
                    sel = rng.choice(keep, min(len(keep), n), replace=False)
                    cal = [(f'cal_{grp}', tt[sel]), (f'cal_matched_{grp}', mm[sel])]
                for gname, cols in [(grp, pick), (f'matched_{grp}', matched)] + cal:
                    if len(cols) < (n if not gname.startswith('cal') else 6):
                        continue
                    r = cd_decode_dir(Xd[:, cols], yd, cd, seed=42 + i)
                    if r:
                        out.append(dict(rule=rule, grp=gname, draw=i, n=n, strength=st[cols].mean(), within_A=r[f'within_{a}'],
                                        across_AB=r[f'across_{a}{b}'], within_B=r[f'within_{b}']))
    for o in out:
        o.update(species=tag, sid=sid, animal=D['animal'], seed=seed, lh=lh, a=a)
    return out


def soft_and_subspace(tag, sid, seed, lh, a, rows, betas=(0, .5, 1, 2, 4), Cs=(0.01, 0.1, 1.0), ks=(1, 2, 3, 5, 10), n_rand=20):
    """Soft readout (L2 logistic with per-neuron penalty ∝ exp(−β·score)) and decoders restricted to the top-k shared
    residual dimensions of task A (label half), vs random k-dim subspaces and the unrestricted decoder."""
    from sklearn.linear_model import LogisticRegression
    ns = reuse.function_namespace()
    D = PD.load(tag, sid)
    X, y, ctx = D['X'], D['y'], D['ctx']
    A, B = ns['make_halves'](y, ctx, seed=seed, mode='interleaved')
    Lm, Dm = (A, B) if lh == 'A' else (B, A)
    pool = rows.col.to_numpy(); b = 2 if a == 1 else 1
    Xd = ns['prep'](X[Dm], ctx[Dm], 'zctx')[:, pool]; yd, cd = y[Dm], ctx[Dm]
    XA, yA, XB, yB = Xd[cd == a], yd[cd == a], Xd[cd == b], yd[cd == b]
    out = []
    s = np.nan_to_num(rows.score_model.to_numpy(float)); s = (s - s.mean()) / (s.std() + 1e-12)
    for beta in betas:
        w = np.exp(beta * s / 2)
        for C in Cs:
            acc = []
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(XA, yA):
                acc.append(LogisticRegression(C=C, max_iter=2000).fit(XA[tr] * w, yA[tr]).score(XA[te] * w, yA[te]))
            m = LogisticRegression(C=C, max_iter=2000).fit(XA * w, yA)
            out.append(dict(kind='soft', beta=beta, C=C, within_A=np.mean(acc), across_AB=m.score(XB * w, yB)))
    # shared residual subspace of task A, label half
    XL, yL = X[Lm & (ctx == a)][:, pool].astype(float), y[Lm & (ctx == a)]
    R = XL.copy()
    for k in (0, 1):
        R[yL == k] -= XL[yL == k].mean(0)
    R = (R - R.mean(0)) / np.where(R.std(0) > 0, R.std(0), 1)
    _, _, Vt = np.linalg.svd(R, full_matrices=False)
    rng = np.random.default_rng([66, seed, a, zlib.crc32(sid.encode()) % 10_000])
    full = cd_decode_dir(Xd, yd, cd)
    if full:
        out.append(dict(kind='unrestricted', k=len(pool), within_A=full[f'within_{a}'], across_AB=full[f'across_{a}{b}']))
    for k in ks:
        if k >= min(Vt.shape[0], len(pool)):
            continue
        r = cd_decode_dir(Xd @ Vt[:k].T, yd, cd)
        if r:
            out.append(dict(kind='shared', k=k, within_A=r[f'within_{a}'], across_AB=r[f'across_{a}{b}']))
        for j in range(n_rand):
            Q, _ = np.linalg.qr(rng.standard_normal((len(pool), k)))
            r = cd_decode_dir(Xd @ Q, yd, cd)
            if r:
                out.append(dict(kind='random_subspace', k=k, draw=j, within_A=r[f'within_{a}'], across_AB=r[f'across_{a}{b}']))
    for o in out:
        o.update(species=tag, sid=sid, animal=D['animal'], seed=seed, lh=lh, a=a)
    return out


# ═══ drivers ════════════════════════════════════════════════════════════════════════════════════════════════════════
def score_tables(U):
    """Held-out model scores (mouse: leave-one-animal-out; FEF: leave-one-monkey-out, and leave-one-session-out as a
    check) + the single-rule scores, for every unit row. Returns (scored unit table, B2 model summaries, coefficients)."""
    parts, summ, coefs = [], [], []
    for tag in ('mouse', 'fef'):
        for a in (1, 2):
            feats = [f for f in FEATURES[tag] if not (tag == 'fef' and a == 2 and f == 'f5_vis')]
            variants = [('model', feats, 'animal')]
            if tag == 'fef':
                variants += [('model_noabscos', [f for f in feats if f != 'f5_abscos'], 'animal'), ('model_loso', feats, 'sid')]
            base = None
            for name, fs, grp in variants:
                for kind in ('ridge', 'logistic'):
                    d, cf = heldout_scores(U, tag, a, fs, groups=grp, kind=kind)
                    s, _ = model_summary(d)
                    summ.append(dict(species=tag, task_A=TASK_NAME[tag][a], variant=name, kind=kind, n_features=len(fs), **s))
                    coefs.append(cf.mean().rename(f'{tag}|{TASK_NAME[tag][a]}|{name}|{kind}'))
                    if kind == 'ridge':
                        if base is None:
                            base = d.copy()
                        base[f'score_{name}'] = d.score.values
            base['score_f2'] = base['f2_10']
            if tag == 'mouse':                      # sessions without enough error trials have no f3 (not a zero)
                base['score_f3'] = np.where(U.loc[base.index, 'f3'].isna(), np.nan, base['f3'])
            parts.append(base.drop(columns='score'))
    return pd.concat(parts, ignore_index=True), pd.DataFrame(summ), pd.DataFrame(coefs)


def _decode_job(key, rows):
    tag, sid, seed, lh, a = key
    r = rows[['col', 'f1', 'oracle'] + [c for c in rows.columns if c.startswith('score_')]]
    out = decode_unit(tag, sid, seed, lh, a, r)
    out2 = soft_and_subspace(tag, sid, seed, lh, a, r) if len(r) >= MIN_POOL else []
    return out, out2


def run_decoding(S, n_jobs=20):
    f1, f2 = os.path.join(OUT, 'b3_groups.parquet'), os.path.join(OUT, 'b3_soft_subspace.parquet')
    if os.path.exists(f1) and os.path.exists(f2):
        return pd.read_parquet(f1), pd.read_parquet(f2)
    jobs = list(S.groupby(UNIT_KEY))
    out = Parallel(n_jobs=n_jobs, backend='loky')(delayed(_decode_job)(k, g) for k, g in jobs)
    G = pd.DataFrame([r for o in out for r in o[0]]); SS = pd.DataFrame([r for o in out for r in o[1]])
    G.to_parquet(f1); SS.to_parquet(f2)
    return G, SS


def recovery(G, rule, measure='across_AB', version='nn'):
    """Per species and task A: per session the predicted-TI advantage over its |d′_A|-matched random, divided by the
    oracle-TI advantage over its matched random. Returns per-session table and the pooled ratio of means.
    version 'nn' = nearest-neighbour matching (same n); 'caliper' = only pairs within CAL_B3 (tuning actually equal)."""
    rows = []
    G = G.copy()
    if version == 'caliper':
        G = G[G.grp.str.startswith('cal_') | (G.grp == 'random')].copy()
        G['grp'] = G.grp.str.replace('cal_', '', regex=False)
    else:
        G = G[~G.grp.str.startswith('cal_')]
    for (tag, a), g in G.groupby(['species', 'a']):
        m = g.groupby(['sid', 'animal', 'rule', 'grp'])[measure].mean().unstack(['rule', 'grp'])
        need = [(rule, 'TI'), (rule, 'matched_TI'), ('oracle', 'TI'), ('oracle', 'matched_TI'), (rule, 'TD'), (rule, 'matched_TD'),
                ('oracle', 'TD'), ('oracle', 'matched_TD'), ('random', 'random')]
        if not all(c in m.columns for c in need):
            continue
        d = pd.DataFrame(dict(num=m[(rule, 'TI')] - m[(rule, 'matched_TI')], den=m[('oracle', 'TI')] - m[('oracle', 'matched_TI')],
                              num_TD=m[(rule, 'TD')] - m[(rule, 'matched_TD')], den_TD=m[('oracle', 'TD')] - m[('oracle', 'matched_TD')],
                              pred_TI=m[(rule, 'TI')], pred_TD=m[(rule, 'TD')], oracle_TI=m[('oracle', 'TI')], oracle_TD=m[('oracle', 'TD')],
                              random=m[('random', 'random')], matched_pred_TI=m[(rule, 'matched_TI')],
                              matched_oracle_TI=m[('oracle', 'matched_TI')])).dropna().reset_index()
        d['species'], d['task_A'], d['rule'], d['measure'] = tag, TASK_NAME[tag][a], rule, measure
        rows.append(d)
    D = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    summ = []
    for (tag, ta), d in D.groupby(['species', 'task_A']):
        rng = np.random.default_rng(0); boots = []
        groups = {an: g for an, g in d.groupby('animal')}; names = list(groups)
        for _ in range(2000):
            pick = rng.integers(0, len(names), len(names))
            bb = pd.concat([groups[names[i]].sample(len(groups[names[i]]), replace=True, random_state=int(rng.integers(1e9))) for i in pick])
            boots.append(bb.num.sum() / bb.den.sum() if bb.den.sum() != 0 else np.nan)
        rec = d.num.sum() / d.den.sum()
        summ.append(dict(species=tag, task_A=ta, rule=rule, measure=measure, version=version, n_sessions=len(d), recovery=rec,
                         ci_lo=float(np.nanpercentile(boots, 2.5)), ci_hi=float(np.nanpercentile(boots, 97.5)),
                         pred_TI_adv=d.num.mean(), oracle_TI_adv=d.den.mean(),
                         p_pred_adv=float(stats.wilcoxon(d.num).pvalue) if len(d) >= 5 else np.nan,
                         recovery_TD=d.num_TD.sum() / d.den_TD.sum() if d.den_TD.sum() != 0 else np.nan,
                         pred_TI=d.pred_TI.mean(), matched_pred_TI=d.matched_pred_TI.mean(), oracle_TI=d.oracle_TI.mean(),
                         matched_oracle_TI=d.matched_oracle_TI.mean(), pred_TD=d.pred_TD.mean(), oracle_TD=d.oracle_TD.mean(),
                         random=d.random.mean()))
    return D, pd.DataFrame(summ)


def soft_summary(SS):
    """β chosen in the other animals (C per β by within-A CV); held-out across and within vs β = 0."""
    s = SS[SS.kind == 'soft'].copy()
    best = s.loc[s.groupby(UNIT_KEY + ['animal', 'beta']).within_A.idxmax()]            # C chosen by within-A accuracy
    sess = best.groupby(['species', 'a', 'animal', 'sid', 'beta'])[['within_A', 'across_AB']].mean().reset_index()
    rows = []
    for (tag, a), g in sess.groupby(['species', 'a']):
        for an in g.animal.unique():
            tr = g[g.animal != an].groupby('beta').across_AB.mean()
            bstar = float(tr.idxmax()) if len(tr) else 0.0
            te = g[g.animal == an]
            for sid, h in te.groupby('sid'):
                h = h.set_index('beta')
                if bstar in h.index and 0.0 in h.index:
                    rows.append(dict(species=tag, task_A=TASK_NAME[tag][a], animal=an, sid=sid, beta=bstar,
                                     across_soft=h.loc[bstar, 'across_AB'], across_ridge=h.loc[0.0, 'across_AB'],
                                     within_soft=h.loc[bstar, 'within_A'], within_ridge=h.loc[0.0, 'within_A']))
    R = pd.DataFrame(rows)
    out = []
    for (tag, ta), g in R.groupby(['species', 'task_A']):
        d = g.across_soft - g.across_ridge; w = g.within_soft - g.within_ridge
        out.append(dict(species=tag, task_A=ta, n_sessions=len(g), beta_chosen=';'.join(f'{b:g}' for b in sorted(g.beta.unique())),
                        across_soft=g.across_soft.mean(), across_ridge=g.across_ridge.mean(), d_across=d.mean(),
                        p_across=float(stats.wilcoxon(d).pvalue) if (d != 0).sum() >= 5 else np.nan,
                        within_soft=g.within_soft.mean(), within_ridge=g.within_ridge.mean(), d_within=w.mean(),
                        p_within=float(stats.wilcoxon(w).pvalue) if (w != 0).sum() >= 5 else np.nan))
    return R, pd.DataFrame(out)


def subspace_summary(SS):
    s = SS[SS.kind.isin(['shared', 'random_subspace', 'unrestricted'])]
    m = s.groupby(['species', 'a', 'sid', 'kind', 'k']).across_AB.mean().reset_index()
    rows = []
    for (tag, a), g in m.groupby(['species', 'a']):
        un = g[g.kind == 'unrestricted'].groupby('sid').across_AB.mean()
        for k in sorted(g[g.kind == 'shared'].k.unique()):
            sh = g[(g.kind == 'shared') & (g.k == k)].set_index('sid').across_AB
            rd = g[(g.kind == 'random_subspace') & (g.k == k)].set_index('sid').across_AB
            idx = sh.index.intersection(rd.index)
            d = sh[idx] - rd[idx]
            rows.append(dict(species=tag, task_A=TASK_NAME[tag][a], k=int(k), n_sessions=len(idx), shared=sh[idx].mean(),
                             random=rd[idx].mean(), d_shared_random=d.mean(), p=float(stats.wilcoxon(d).pvalue) if len(d) >= 5 else np.nan,
                             unrestricted=un.reindex(idx).mean()))
    return pd.DataFrame(rows)
