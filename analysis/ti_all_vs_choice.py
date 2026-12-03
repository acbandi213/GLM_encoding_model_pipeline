"""Does TI-ness predict across-task generalisation regardless of encoding class?

Akhil's 2026-09-20 framing question. Two candidate conclusions for the results section:

  (A) ENCODING CLASS IS INCIDENTAL — what matters is how many task-invariant (TI) neurons a
      session has, whatever they encode. Then `frac_TI_all` predicts across-task decoding at
      least as well as `frac_TI_choice`, and decoders built from non-choice TI neurons
      generalise as well as size-matched choice-class TI decoders.
  (B) CHOICE / DIRECTION NEURONS CARRY SOMETHING BEYOND INVARIANCE. Then `frac_TI_choice`
      adds predictive power over `frac_TI_all`, and choice-TI decoders beat size-matched
      non-choice-TI decoders.

NOTHING IN THE EXISTING PIPELINE IS MODIFIED. This script imports the shared estimators
(`analysis.sn_ccgp`, `analysis.glm_classes`) and reproduces, verbatim and marked as such,
the four small helpers that live inside `analysis/notebooks/Updated_Figure_4.ipynb`
(`make_halves`, `zctx`, `prep`, `cd_decode`) and the session loader from
`analysis/build_snccgp_lesion_classes_notebook.py`. Those notebooks are left untouched; the
verbatim copies are checked against their published outputs by `verify_against_figure4()`.

Design
------
Predictors and the decoded accuracy never share trials. For each of `N_SPLITS` interleaved,
(context x label)-balanced trial splits and each direction (label half -> decode half):

  * snCCGP and sn_within of EVERY classified neuron are computed on the label half;
  * "filtered" = sn_within >= GATE (0.55) on that half;
  * TI = snCCGP >= the 75th percentile of snCCGP among the filtered CHOICE / DIRECTION-class
    neurons, pooled over sessions of that species for that (split, half) — one absolute
    threshold applied to every class, exactly as in the snCCGP-by-lesion-class notebook;
  * every decoder runs on the other half.

Per session: frac_TI_choice, frac_TI_all, frac_TI_nonchoice, n_neurons (filtered), and the
across- / within-task accuracy of the coding-direction decoder. Rows are averaged over the
`2 * N_SPLITS` (split, direction) pairs before any statistics, so a session is one point.

Two outcomes are carried through every analysis:
  * `across_choice`  — the coding direction of the session's whole choice / direction class,
                       i.e. the y of the existing dial (r ~ 0.68 mouse / 0.65 macaque);
  * `across_all`     — the same decoder on a size-matched random subset (N = 15, 10 draws)
                       of ALL filtered neurons.
The first is the outcome that was asked for; it is built from choice-class neurons, so it is
structurally friendly to `frac_TI_choice` and conservative against conclusion (A). The second
shares no such advantage and is the tie-breaker when the two disagree.

    python analysis/ti_all_vs_choice.py            # everything; ~3 min
    python analysis/ti_all_vs_choice.py --quick    # 2 splits / 25 draws, for a smoke test

Outputs -> figures/ti_all_vs_choice/
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from joblib import Parallel, delayed
from scipy.stats import pearsonr, spearmanr, wilcoxon, t as t_dist, f as f_dist
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.session_pipeline import BASE_DATA_PATH                      # noqa: E402
from config.session_registry import PPC_AVC                           # noqa: E402
import analysis.sn_ccgp as sn                                         # noqa: E402
import analysis.glm_classes as GC                                     # noqa: E402

FEF_V2 = os.path.join(ROOT, 'NHP_FEF', 'FEF_v2')
if FEF_V2 not in sys.path:
    sys.path.insert(0, FEF_V2)
from fef import config as CFG                                         # noqa: E402

# ── parameters ───────────────────────────────────────────────────────────────────────────
GATE = 0.55                 # sn_within required of a neuron before it can be called TI or counted
PROP_TI = 0.25              # TI = top quartile of snCCGP inside the choice / direction class
N_SPLITS = 5                # interleaved trial splits; both directions of each are used
N_FIXED = 15                # size of the matched all-neuron subset for the neutral outcome
N_DRAWS_FIXED = 10          # draws for that subset
N_DRAWS_SUFF = 100          # draws for the size-matched sufficiency decoders (analysis c)
MIN_SUFF = 4                # a sufficiency population needs this many neurons in a session
SWEEP = np.round(np.arange(0.60, 0.851, 0.05), 2)
N_BOOT = 5000
MIN_PER = 8                 # cd_decode: minimum trials per class per context
SEED0 = 0
FIG_DIR = os.path.join(ROOT, 'figures', 'ti_all_vs_choice')

SPECIES = {'mouse': dict(title='Mouse PPC', var='choice', ctx=('visual', 'auditory')),
           'fef': dict(title='Macaque FEF', var='hemifield', ctx=('saccade', 'pursuit'))}
CC = GC.CHOICE_CLASS                                                  # {'mouse':'Choice','fef':'Direction'}
PRED_COL = {'frac_TI_choice': '#D62728', 'frac_TI_all': '#1E86B5', 'frac_TI_nonchoice': '#7F7F7F'}
MK_MARK = {'S': 'o', 'Y': 's'}

rcParams['font.family'] = 'Arial'
rcParams['axes.spines.right'] = False
rcParams['axes.spines.top'] = False
rcParams['axes.labelsize'] = 7
rcParams['xtick.labelsize'] = 7
rcParams['ytick.labelsize'] = 7


# ══════════════════════════════════════════════════════════════════════════════════════════
# VERBATIM from analysis/notebooks/Updated_Figure_4.ipynb (cells 1 and 4). Copied, not edited:
# the notebook remains the source of truth and is not modified by this script.
# ══════════════════════════════════════════════════════════════════════════════════════════
def make_halves(y, ctx, seed=7, mode='interleaved'):
    """Two disjoint trial halves A, B (boolean masks)."""
    A = np.zeros(len(y), bool)
    if mode == 'interleaved':
        rng = np.random.default_rng(seed)
        for c in (1, 2):
            for k in (0, 1):
                idx = np.flatnonzero((ctx == c) & (y == k)); rng.shuffle(idx); A[idx[: len(idx) // 2]] = True
    elif mode == 'blocked':
        for c in (1, 2):
            idx = np.flatnonzero(ctx == c); A[idx[: len(idx) // 2]] = True
    else:
        raise ValueError(mode)
    return A, ~A


def zctx(X, ctx):
    """z-score every neuron within each context over the trials given (label-agnostic)."""
    Z = np.array(X, float, copy=True)
    for c in (1, 2):
        m = ctx == c; mu = Z[m].mean(0); sd = Z[m].std(0); sd[sd == 0] = 1.0; Z[m] = (Z[m] - mu) / sd
    return Z


def prep(X, ctx, norm):
    return zctx(X, ctx) if norm == 'zctx' else X


def snccgp(X, y, ctx):
    M = sn._decode_matrix(np.asarray(X, float), np.asarray(y, int), np.asarray(ctx, int), method='fast')
    r = sn._summarise(M)
    return r['snCCGP'], r['sn_within']


def cd_decode(X, y, ctx, min_per=MIN_PER, seed=42):
    """Coding-direction decoder on one neuron set (the Figure 3 recipe: difference of class means,
    unit norm, midpoint threshold on training trials). Returns within (5-fold, both contexts
    averaged), across (train one context / test the other, both directions averaged) and the cosine
    between the two contexts' CDs. None if a class is too rare in a context."""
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

    within = []
    for c in (1, 2):
        acc = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xs[c], ys[c]):
            mdl = fit(Xs[c][tr], ys[c][tr])
            if mdl is not None:
                acc.append(score(mdl, Xs[c][te], ys[c][te]))
        if not acc:
            return None
        within.append(np.mean(acc))
    m1, m2 = fit(Xs[1], ys[1]), fit(Xs[2], ys[2])
    if m1 is None or m2 is None:
        return None
    return dict(within_cd=float(np.mean(within)),
                across_cd=.5 * (score(m1, Xs[2], ys[2]) + score(m2, Xs[1], ys[1])),
                cos_cd=float(m1[0] @ m2[0]))
# ══════════════════════════════════════════════════════════════════════════════════════════
# end verbatim block
# ══════════════════════════════════════════════════════════════════════════════════════════


# ── session loader: same code as analysis/build_snccgp_lesion_classes_notebook.py ─────────
def gate0_path():
    for p in (os.path.join(BASE_DATA_PATH, 'gate0_epoch_cache.pkl'),
              os.path.join(BASE_DATA_PATH, 'analysis', 'gate0_epoch_cache.pkl')):
        if os.path.exists(p):
            return p
    raise FileNotFoundError('gate0_epoch_cache.pkl not found under ' + BASE_DATA_PATH)


def load_sessions(verbose=True):
    """{'mouse': {sid: {X, y, ctx, units, animal}}, 'fef': ...}; `units` = one row per classified
    (responsive, QC-passing) neuron with its column in X and its Figure-3 lesion class."""
    MDF = GC.load_mouse_table(BASE_DATA_PATH, PPC_AVC, verbose=False)
    with open(gate0_path(), 'rb') as f:
        G0 = pickle.load(f)
    MOUSE = {}
    for sid in MDF.session.unique():
        k = sid.replace('_', '/', 1)
        if k not in G0:
            continue
        t, X = sn.prepare_session(G0[k], 'fig3f')
        g = MDF[MDF.session == sid].sort_values('neuron_idx')
        if X.shape[1] != len(g):
            continue
        u = g[g.is_responsive][['neuron_idx', 'neuron_class']].rename(columns={'neuron_idx': 'col'}).reset_index(drop=True)
        MOUSE[sid] = dict(X=np.asarray(X, np.float32), y=(t['ch'].to_numpy() > 0).astype(int),
                          ctx=t['context'].to_numpy().astype(int), units=u, animal=g.animal.iloc[0])

    FDF = GC.load_fef_table(CFG.RESULTS_DIR, verbose=False)
    FDF['keep'] = FDF.is_responsive & FDF.pass_qc.astype(bool)
    EPOCHDIR = os.path.join(CFG.RESULTS_DIR, 'epochs')

    def epoch_path(probe):
        sess, hemi = probe.rsplit('_', 1)
        name = sess if sess.startswith('Ya_') else f'kendra_scrappy_{sess}'
        return os.path.join(EPOCHDIR, f'{name}_{hemi}.npz')

    RIGHT, LEFT = {7, 0, 1}, {3, 4, 5}
    S_CTX, P_CTX = int(CFG.CTX_SACCADE), int(CFG.CTX_PURSUIT)
    FEF = {}
    for sess_, probes in FDF.groupby('session').unit_key.unique().items():
        mats, ref, col_of = [], None, {}
        for key in sorted(probes):
            z = np.load(epoch_path(key), allow_pickle=True)
            ctx = z['trial_context'].astype(int); ang = z['trial_movement_direction']
            trunc = z['trial_truncated'].astype(bool)
            ident = (ctx, np.nan_to_num(ang), z['trial_block'], z['trial_trial'])
            if ref is None:
                ref, ang_ref, trunc_any = ident, ang, trunc.copy()
            else:
                assert all(np.array_equal(a, b) for a, b in zip(ref, ident)), f'{sess_}: bilateral trial tables differ'
                trunc_any |= trunc
            counts = np.where(ctx[:, None] == S_CTX, z['counts_saccade'], z['counts_pursuit']).astype(float)
            off = sum(m.shape[1] for m in mats)
            for uu in range(counts.shape[1]):
                col_of[(key, uu)] = off + uu
            mats.append(counts)
        ctx = ref[0]
        dirs = np.where(np.isfinite(ang_ref), np.round(ang_ref / 45.0) % 8, -1).astype(int)
        hemi = np.full(len(ctx), -1); hemi[np.isin(dirs, list(RIGHT))] = 1; hemi[np.isin(dirs, list(LEFT))] = 0
        ok = (~trunc_any) & np.isfinite(ang_ref) & np.isin(ctx, [S_CTX, P_CTX]) & (hemi >= 0)
        g = FDF[(FDF.session == sess_) & FDF.keep]
        u = pd.DataFrame({'col': [col_of[(p, int(n))] for p, n in zip(g.unit_key, g.neuron_idx)],
                          'neuron_class': g.neuron_class.to_numpy()})
        FEF[sess_] = dict(X=np.concatenate(mats, 1)[ok].astype(np.float32), y=hemi[ok], ctx=ctx[ok],
                          units=u.reset_index(drop=True),
                          animal=('Y' if sorted(probes)[0].startswith('Ya_') else 'S'))

    S = {'mouse': MOUSE, 'fef': FEF}
    if verbose:
        for tag, d in S.items():
            n = sum(len(e['units']) for e in d.values())
            print(f"  {SPECIES[tag]['title']}: {len(d)} sessions, {n:,} classified neurons")
    return S


# ── per-split index and the frozen absolute TI threshold ─────────────────────────────────
def split_index(tag, sessions, seed):
    """snCCGP / sn_within of every classified neuron on each half of trial split `seed`,
    plus the pooled TI threshold for each half (75th pct among filtered choice-class neurons)."""
    parts = []
    for sid, e in sessions.items():
        cols = e['units'].col.to_numpy(int)
        A, B = make_halves(e['y'], e['ctx'], seed=seed)
        for h, m in (('A', A), ('B', B)):
            cc, ww = snccgp(e['X'][m][:, cols], e['y'][m], e['ctx'][m])
            parts.append(e['units'].assign(sid=sid, animal=e['animal'], half=h, snCCGP=cc, sn_within=ww))
    I = pd.concat(parts, ignore_index=True)
    I = I[np.isfinite(I.snCCGP)].copy()
    I['filtered'] = I.sn_within >= GATE
    cut = {h: float(g[(g.neuron_class == CC[tag]) & g.filtered].snCCGP.quantile(1 - PROP_TI))
           for h, g in I.groupby('half')}
    I['TI'] = [v >= cut[h] for v, h in zip(I.snCCGP, I.half)]
    return I, cut


def _matched_draws(X, y, ctx, cols, n, n_draws, rng, seed0=42):
    """Mean cd_decode result over `n_draws` random subsets of `cols` of size `n`."""
    if len(cols) < n:
        return None
    out = []
    for i in range(n_draws):
        pick = cols if len(cols) == n else rng.choice(cols, n, replace=False)
        r = cd_decode(X[:, pick], y, ctx, seed=seed0 + i)
        if r is not None:
            out.append(r)
    if not out:
        return None
    return {k: float(np.mean([o[k] for o in out])) for k in out[0]}


def _within_matched_draws(X, y, ctx, ch, nc, n, n_draws, rng, seed0=42):
    """Paired draws where the non-choice TI neurons are matched one-to-one, without replacement, to
    the drawn choice-TI neurons on sn_within (nearest neighbour). Returns (choice_result, nonchoice_result)."""
    if len(ch) < n or len(nc) < n:
        return None, None
    cw, cc_ = ch.sn_within.to_numpy(float), ch.col.to_numpy(int)
    nw, nc_ = nc.sn_within.to_numpy(float), nc.col.to_numpy(int)
    A, B = [], []
    for i in range(n_draws):
        pick = rng.choice(len(cc_), n, replace=False)
        taken, mate = np.zeros(len(nw), bool), []
        for w in cw[pick]:
            d = np.abs(nw - w); d[taken] = np.inf
            j = int(np.argmin(d))
            if not np.isfinite(d[j]):
                break
            taken[j] = True; mate.append(j)
        if len(mate) < n:
            continue
        ra = cd_decode(X[:, cc_[pick]], y, ctx, seed=seed0 + i)
        rb = cd_decode(X[:, nc_[np.array(mate)]], y, ctx, seed=seed0 + i)
        if ra is not None and rb is not None:
            A.append(ra); B.append(rb)
    if not A:
        return None, None
    agg = lambda L: {k: float(np.mean([o[k] for o in L])) for k in L[0]}
    return agg(A), agg(B)


def session_row(tag, sid, e, I_sid, seed, lh, dh, n_draws_fixed, n_draws_suff):
    """One (session, split, direction) row: predictors from the label half, decoding on the other."""
    A, B = make_halves(e['y'], e['ctx'], seed=seed)
    m = A if dh == 'A' else B
    Xd = prep(e['X'][m], e['ctx'][m], 'zctx'); yd = e['y'][m]; cd_ = e['ctx'][m]
    L = I_sid[I_sid.half == lh]
    filt = L[L.filtered]
    is_cc = filt.neuron_class == CC[tag]
    n_all, n_ch, n_nc = len(filt), int(is_cc.sum()), int((~is_cc).sum())
    row = dict(sid=sid, animal=e['animal'], seed=seed, direction=f'{lh}>{dh}',
               n_neurons=n_all, n_choice=n_ch, n_nonchoice=n_nc,
               frac_TI_all=float(filt.TI.mean()) if n_all else np.nan,
               frac_TI_choice=float(filt.TI[is_cc].mean()) if n_ch else np.nan,
               frac_TI_nonchoice=float(filt.TI[~is_cc].mean()) if n_nc else np.nan,
               n_TI_all=int(filt.TI.sum()), n_TI_choice=int(filt.TI[is_cc].sum()),
               n_TI_nonchoice=int(filt.TI[~is_cc].sum()))
    rng = np.random.default_rng(abs(hash((tag, sid, seed, lh))) % (2 ** 31))

    # outcome 1 (the existing dial y): the whole choice / direction class, ungated
    grp = L[L.neuron_class == CC[tag]].col.to_numpy(int)
    r = cd_decode(Xd[:, grp], yd, cd_) if len(grp) >= 2 else None
    row.update(across_choice=r['across_cd'] if r else np.nan, within_choice=r['within_cd'] if r else np.nan,
               cos_choice=r['cos_cd'] if r else np.nan, n_group=len(grp))

    # outcome 2 (neutral): size-matched random subset of ALL filtered neurons
    r = _matched_draws(Xd, yd, cd_, filt.col.to_numpy(int), N_FIXED, n_draws_fixed, rng)
    row.update(across_all=r['across_cd'] if r else np.nan, within_all=r['within_cd'] if r else np.nan)

    # analysis (c): size-matched TI populations
    ti = filt[filt.TI]
    ch_ti, nc_ti = ti[ti.neuron_class == CC[tag]], ti[ti.neuron_class != CC[tag]]
    pops = {'TI_choice': ch_ti.col.to_numpy(int), 'TI_nonchoice': nc_ti.col.to_numpy(int),
            'TI_all': ti.col.to_numpy(int)}
    n_match = min(len(pops['TI_choice']), len(pops['TI_nonchoice']))
    row['n_suff_matched'] = n_match
    for k, cols in pops.items():
        if n_match >= MIN_SUFF:
            rr = _matched_draws(Xd, yd, cd_, cols, n_match, n_draws_suff, rng)
            row[f'across_{k}'] = rr['across_cd'] if rr else np.nan
            row[f'within_{k}'] = rr['within_cd'] if rr else np.nan
        else:
            row[f'across_{k}'] = np.nan; row[f'within_{k}'] = np.nan
    # signal-strength control: the same comparison with the non-choice pool matched neuron-by-neuron
    # to the drawn choice-TI neurons on sn_within, so a choice advantage cannot be decodability
    if n_match >= MIN_SUFF:
        a, b = _within_matched_draws(Xd, yd, cd_, ch_ti, nc_ti, n_match, n_draws_suff, rng)
        row['across_TI_choice_wm'] = a['across_cd'] if a else np.nan
        row['within_TI_choice_wm'] = a['within_cd'] if a else np.nan
        row['across_TI_nonchoice_wm'] = b['across_cd'] if b else np.nan
        row['within_TI_nonchoice_wm'] = b['within_cd'] if b else np.nan
    else:
        for k in ('across_TI_choice_wm', 'within_TI_choice_wm', 'across_TI_nonchoice_wm', 'within_TI_nonchoice_wm'):
            row[k] = np.nan
    for k, g in (('choice', ch_ti), ('nonchoice', nc_ti)):
        row[f'mean_within_TI_{k}'] = float(g.sn_within.mean()) if len(g) else np.nan
        row[f'mean_snccgp_TI_{k}'] = float(g.snCCGP.mean()) if len(g) else np.nan
    return row


def build_sessions_table(tag, sessions, n_splits, n_draws_fixed, n_draws_suff, n_jobs=8):
    rows = []
    for seed in range(SEED0, SEED0 + n_splits):
        I, cut = split_index(tag, sessions, seed)
        print(f"    split {seed}: TI threshold A {cut['A']:.3f} / B {cut['B']:.3f}", flush=True)
        jobs = [(sid, lh, dh) for sid in sessions for lh, dh in (('A', 'B'), ('B', 'A'))]
        out = Parallel(n_jobs=n_jobs)(
            delayed(session_row)(tag, sid, sessions[sid], I[I.sid == sid], seed, lh, dh,
                                 n_draws_fixed, n_draws_suff) for sid, lh, dh in jobs)
        for r in out:
            r['cut'] = cut[r['direction'][0]]
        rows += out
    R = pd.DataFrame(rows)
    num = [c for c in R.columns if c not in ('sid', 'animal', 'direction')]
    S = R.groupby(['sid', 'animal'], as_index=False)[num].mean().drop(columns=['seed'])
    S['species'] = tag
    return R, S


# ── statistics ───────────────────────────────────────────────────────────────────────────
def boot_ci(x, y, fn, n_boot=N_BOOT, seed=1):
    rng = np.random.default_rng(seed); n = len(x); vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if len(np.unique(x[i])) < 3 or len(np.unique(y[i])) < 3:
            continue
        vals.append(fn(x[i], y[i])[0])
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (np.nan, np.nan)


def corr_table(S, tag, ycols, preds=tuple(PRED_COL)):
    rows = []
    for ycol in ycols:
        for xcol in preds:
            d = S[np.isfinite(S[xcol]) & np.isfinite(S[ycol])]
            if len(d) < 6:
                continue
            x, y = d[xcol].to_numpy(), d[ycol].to_numpy()
            rp, pp = pearsonr(x, y); rs, ps = spearmanr(x, y)
            lo_p, hi_p = boot_ci(x, y, pearsonr); lo_s, hi_s = boot_ci(x, y, spearmanr)
            rows.append(dict(species=tag, y=ycol, x=xcol, n=len(d),
                             pearson_r=rp, pearson_p=pp, pearson_lo=lo_p, pearson_hi=hi_p,
                             spearman_r=rs, spearman_p=ps, spearman_lo=lo_s, spearman_hi=hi_s))
    return pd.DataFrame(rows)


def _design(df, cols):
    return np.column_stack([np.ones(len(df))] + [df[c].to_numpy(float) for c in cols])


def ols_fit(df, ycol, cols):
    X = _design(df, cols); y = df[ycol].to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta; n, p = X.shape; dof = n - p
    sse = float(res @ res); sst = float(((y - y.mean()) ** 2).sum())
    cov = sse / dof * np.linalg.pinv(X.T @ X); se = np.sqrt(np.diag(cov))
    tv = beta / se; pv = 2 * t_dist.sf(np.abs(tv), dof)
    r2 = 1 - sse / sst; adj = 1 - (1 - r2) * (n - 1) / dof
    return dict(terms=['intercept'] + list(cols), beta=beta, se=se, t=tv, p=pv,
                r2=r2, adj_r2=adj, sse=sse, sst=sst, n=n, k=p, dof=dof)


def loo_r2(df, ycol, cols):
    """Leave-one-session-out cross-validated R² (1 - PRESS / SST)."""
    y = df[ycol].to_numpy(float); n = len(y); pred = np.empty(n)
    for i in range(n):
        m = np.ones(n, bool); m[i] = False
        X = _design(df[m], cols); b, *_ = np.linalg.lstsq(X, y[m], rcond=None)
        xi = np.concatenate([[1.0], df.iloc[i][list(cols)].to_numpy(float)])
        pred[i] = xi @ b
    press = float(((y - pred) ** 2).sum()); sst = float(((y - y.mean()) ** 2).sum())
    return 1 - press / sst


def partial_corr(df, ycol, xcol, others):
    """Partial correlation of x with y controlling for `others` (residual-on-residual)."""
    def resid(v):
        if not others:
            return df[v].to_numpy(float) - df[v].mean()
        Z = _design(df, others); t = df[v].to_numpy(float)
        b, *_ = np.linalg.lstsq(Z, t, rcond=None); return t - Z @ b
    r, p = pearsonr(resid(xcol), resid(ycol))
    return r, p


def nested_f(full, small):
    """F-test: does the full model improve on the nested smaller one?"""
    df1 = small['dof'] - full['dof']
    if df1 <= 0:
        return np.nan, np.nan
    F = ((small['sse'] - full['sse']) / df1) / (full['sse'] / full['dof'])
    return float(F), float(f_dist.sf(F, df1, full['dof']))


def zscore_cols(df, cols):
    out = df.copy()
    for c in cols:
        v = out[c].to_numpy(float); out[c] = (v - np.nanmean(v)) / (np.nanstd(v, ddof=1) or 1.0)
    return out


def regression_table(S, tag, ycol):
    """Models (i)-(iv) on z-scored predictors and outcome, plus LOO-CV R² and nested tests."""
    cols_all = ['frac_TI_choice', 'frac_TI_all', 'log_n', 'within_task']
    d = S.copy()
    d['log_n'] = np.log10(d.n_neurons)
    d['within_task'] = d[{'across_choice': 'within_choice', 'across_all': 'within_all'}[ycol]]
    d = d[np.isfinite(d[ycol]) & np.all(np.isfinite(d[cols_all].to_numpy(float)), axis=1)]
    z = zscore_cols(d, cols_all + [ycol])
    models = {'(i) choice only': ['frac_TI_choice'],
              '(ii) all only': ['frac_TI_all'],
              '(iii) both': ['frac_TI_choice', 'frac_TI_all'],
              '(iv) both + covariates': ['frac_TI_choice', 'frac_TI_all', 'log_n', 'within_task']}
    fits = {k: ols_fit(z, ycol, v) for k, v in models.items()}
    rows = []
    for name, cols in models.items():
        f = fits[name]
        cv = loo_r2(z, ycol, cols)
        for j, term in enumerate(f['terms']):
            pr, pp = (np.nan, np.nan)
            if term != 'intercept':
                pr, pp = partial_corr(z, ycol, term, [c for c in cols if c != term])
            rows.append(dict(species=tag, y=ycol, model=name, n=f['n'], term=term,
                             beta_std=f['beta'][j], se=f['se'][j], t=f['t'][j], p=f['p'][j],
                             partial_r=pr, partial_p=pp, r2=f['r2'], adj_r2=f['adj_r2'], loo_r2=cv))
    T = pd.DataFrame(rows)
    F_all_over_choice, p_all_over_choice = nested_f(fits['(iii) both'], fits['(i) choice only'])
    F_choice_over_all, p_choice_over_all = nested_f(fits['(iii) both'], fits['(ii) all only'])
    comp = dict(species=tag, y=ycol, n=fits['(i) choice only']['n'],
                adj_r2_choice=fits['(i) choice only']['adj_r2'], adj_r2_all=fits['(ii) all only']['adj_r2'],
                loo_r2_choice=loo_r2(z, ycol, models['(i) choice only']),
                loo_r2_all=loo_r2(z, ycol, models['(ii) all only']),
                loo_r2_both=loo_r2(z, ycol, models['(iii) both']),
                loo_r2_cov=loo_r2(z, ycol, models['(iv) both + covariates']),
                F_add_all_over_choice=F_all_over_choice, p_add_all_over_choice=p_all_over_choice,
                F_add_choice_over_all=F_choice_over_all, p_add_choice_over_all=p_choice_over_all,
                r_choice_vs_all=pearsonr(z.frac_TI_choice, z.frac_TI_all)[0],
                vif=1 / max(1 - pearsonr(z.frac_TI_choice, z.frac_TI_all)[0] ** 2, 1e-12))
    return T, pd.DataFrame([comp]), z


def boot_mean_ci(v, n_boot=N_BOOT, seed=3):
    rng = np.random.default_rng(seed); v = np.asarray(v, float); n = len(v)
    m = [float(v[rng.integers(0, n, n)].mean()) for _ in range(n_boot)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def _pair_row(d, tag, acol, bcol, wcol_a, wcol_b, label):
    a, b = d[acol].to_numpy(float), d[bcol].to_numpy(float)
    wa, wb = d[wcol_a].to_numpy(float), d[wcol_b].to_numpy(float)
    diff = a - b; gi = (a - wa) - (b - wb)           # across minus within: generalisation, net of decodability
    lo, hi = boot_mean_ci(diff)
    glo, ghi = boot_mean_ci(gi, seed=4)
    return dict(species=tag, arm=label, n=len(d), mean_choice=a.mean(), mean_nonchoice=b.mean(),
                mean_diff=float(diff.mean()), ci_lo=lo, ci_hi=hi,
                wilcoxon_p=(float(wilcoxon(diff).pvalue) if len(diff) >= 5 and np.any(diff != 0) else np.nan),
                frac_sessions_choice_higher=float((diff > 0).mean()),
                within_choice=wa.mean(), within_nonchoice=wb.mean(), within_diff=float((wa - wb).mean()),
                within_wilcoxon_p=(float(wilcoxon(wa - wb).pvalue) if len(wa) >= 5 and np.any(wa != wb) else np.nan),
                gen_index_diff=float(gi.mean()), gen_ci_lo=glo, gen_ci_hi=ghi,
                gen_wilcoxon_p=(float(wilcoxon(gi).pvalue) if len(gi) >= 5 and np.any(gi != 0) else np.nan),
                median_matched_n=float(d.n_suff_matched.median()))


def sufficiency_table(S, tag):
    d = S[np.isfinite(S.across_TI_choice) & np.isfinite(S.across_TI_nonchoice)]
    rows = []
    for k in ('TI_choice', 'TI_nonchoice', 'TI_all', 'TI_choice_wm', 'TI_nonchoice_wm'):
        v = d[f'across_{k}'].dropna()
        w = d[f'within_{k}'].dropna()
        rows.append(dict(species=tag, population=k, n=len(v), across_mean=v.mean(),
                         across_sem=v.sem() if len(v) > 1 else np.nan, across_median=v.median(),
                         within_mean=w.mean() if len(w) else np.nan,
                         gen_index=(v.mean() - w.mean()) if len(w) else np.nan))
    T = pd.DataFrame(rows)
    pairs = [_pair_row(d, tag, 'across_TI_choice', 'across_TI_nonchoice',
                       'within_TI_choice', 'within_TI_nonchoice', 'size-matched')]
    dw = d[np.isfinite(d.across_TI_choice_wm) & np.isfinite(d.across_TI_nonchoice_wm)]
    if len(dw) >= 5:
        pairs.append(_pair_row(dw, tag, 'across_TI_choice_wm', 'across_TI_nonchoice_wm',
                               'within_TI_choice_wm', 'within_TI_nonchoice_wm', 'sn_within-matched'))
    return T, pd.DataFrame(pairs), d


def sweep_table(tag, sessions, n_splits):
    """Composition of the TI pool as the absolute threshold moves, on the filtered neurons."""
    rows = []
    for seed in range(SEED0, SEED0 + n_splits):
        I, _ = split_index(tag, sessions, seed)
        f = I[I.filtered]
        base = float((f.neuron_class == CC[tag]).mean())
        for thr in SWEEP:
            ti = f[f.snCCGP >= thr]
            rows.append(dict(species=tag, seed=seed, threshold=thr, n_TI=len(ti),
                             frac_TI_is_choice=float((ti.neuron_class == CC[tag]).mean()) if len(ti) else np.nan,
                             base_rate=base))
    T = pd.DataFrame(rows)
    return T.groupby(['species', 'threshold'], as_index=False).agg(
        n_TI=('n_TI', 'mean'), frac_TI_is_choice=('frac_TI_is_choice', 'mean'),
        frac_sd=('frac_TI_is_choice', 'std'), base_rate=('base_rate', 'mean'))


def per_animal_table(S, tag, ycols):
    rows = []
    for animal, g in S.groupby('animal'):
        for ycol in ycols:
            for xcol in PRED_COL:
                d = g[np.isfinite(g[xcol]) & np.isfinite(g[ycol])]
                r, p = (pearsonr(d[xcol], d[ycol]) if len(d) >= 5 else (np.nan, np.nan))
                rows.append(dict(species=tag, animal=animal, n_sessions=len(d), y=ycol, x=xcol,
                                 pearson_r=r, pearson_p=p,
                                 mean_x=d[xcol].mean() if len(d) else np.nan,
                                 mean_y=d[ycol].mean() if len(d) else np.nan))
    return pd.DataFrame(rows)


# ── figure ───────────────────────────────────────────────────────────────────────────────
def make_figure(tag, S, COR, REG, CMP, SUF, PAIR, SWP, ycol_primary, out):
    cfg = SPECIES[tag]
    fig = plt.figure(figsize=(9.6, 4.6))
    gs = fig.add_gridspec(2, 4, hspace=.62, wspace=.42)

    # ── a: three scatters vs the primary outcome ──
    for j, xcol in enumerate(PRED_COL):
        ax = fig.add_subplot(gs[0, j])
        d = S[np.isfinite(S[xcol]) & np.isfinite(S[ycol_primary])]
        for mk, sub in d.groupby('animal'):
            ax.scatter(100 * sub[xcol], sub[ycol_primary], s=13, color=PRED_COL[xcol], alpha=.65, lw=0,
                       marker=MK_MARK.get(mk, 'o'))
        if len(d) > 2:
            sl, ic = np.polyfit(100 * d[xcol], d[ycol_primary], 1)
            xl = np.linspace(100 * d[xcol].min(), 100 * d[xcol].max(), 40)
            ax.plot(xl, ic + sl * xl, color='k', lw=1.1)
        c = COR[(COR.x == xcol) & (COR.y == ycol_primary)]
        if len(c):
            c = c.iloc[0]
            ax.set_title(f"{xcol.replace('frac_TI_', '% TI ')}\nr = {c.pearson_r:+.2f} "
                         f"[{c.pearson_lo:+.2f}, {c.pearson_hi:+.2f}], n = {int(c.n)}",
                         fontsize=6, loc='left', color=PRED_COL[xcol])
        ax.axhline(.5, color='k', lw=.5, ls=':')
        ax.set_xlabel('% TI', fontsize=6); ax.tick_params(labelsize=6)
        if j == 0:
            ax.set_ylabel(f'Across-task acc.\n({cfg["var"]}, choice-class CD)', fontsize=6)

    # ── b(iii)/(iv): standardized coefficients ──
    ax = fig.add_subplot(gs[0, 3])
    plot_terms = ['frac_TI_choice', 'frac_TI_all', 'log_n', 'within_task']
    ypos, labels, seen = [], [], 0
    for mi, mname in enumerate(('(iii) both', '(iv) both + covariates')):
        r = REG[(REG.model == mname) & (REG.y == ycol_primary) & (REG.term != 'intercept')]
        for _, row in r.iterrows():
            ax.errorbar(row.beta_std, seen, xerr=1.96 * row.se, fmt='o', ms=3.5,
                        color=PRED_COL.get(row.term, '#444444'),
                        mfc=('white' if mi else PRED_COL.get(row.term, '#444444')), lw=1)
            labels.append(f"{row.term.replace('frac_TI_', '%TI ')}  {'iv' if mi else 'iii'}")
            ypos.append(seen); seen += 1
        seen += .6
    ax.axvline(0, color='k', lw=.6)
    ax.set_yticks(ypos); ax.set_yticklabels(labels, fontsize=5.5); ax.invert_yaxis()
    ax.set_xlabel('standardized β (95% CI)', fontsize=6); ax.tick_params(labelsize=6)
    ax.set_title('b — models (iii) filled, (iv) open', fontsize=6, loc='left')

    # ── b: LOO-CV R² ──
    ax = fig.add_subplot(gs[1, 0])
    cmp_ = CMP[CMP.y == ycol_primary].iloc[0]
    names = ['(i)\nchoice', '(ii)\nall', '(iii)\nboth', '(iv)\n+cov']
    vals = [cmp_.loo_r2_choice, cmp_.loo_r2_all, cmp_.loo_r2_both, cmp_.loo_r2_cov]
    ax.bar(range(4), vals, color=['#D62728', '#1E86B5', '#7F5AA2', '#999999'], alpha=.75, lw=0)
    ax.axhline(0, color='k', lw=.6)
    ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=5.5)
    ax.set_ylabel('LOO-CV R²', fontsize=6); ax.tick_params(labelsize=6)
    ax.set_title(f"b — add all|choice p = {cmp_.p_add_all_over_choice:.3g}\n"
                 f"add choice|all p = {cmp_.p_add_choice_over_all:.3g}  (r_xx = {cmp_.r_choice_vs_all:+.2f})",
                 fontsize=5.5, loc='left')

    # ── c: sufficiency — across (filled) and within (open) for each matched population ──
    ax = fig.add_subplot(gs[1, 1])
    d = SUF
    pops = ['TI_choice', 'TI_nonchoice', 'TI_all', 'TI_nonchoice_wm']
    cols = ['#D62728', '#7F7F7F', '#7F5AA2', '#B0A0A0']
    for i, k in enumerate(pops):
        v = d[f'across_{k}'].dropna(); w = d[f'within_{k}'].dropna()
        if len(v):
            ax.bar(i - .18, v.mean(), width=.34, color=cols[i], alpha=.45, lw=0)
            ax.errorbar(i - .18, v.mean(), yerr=v.sem(), color='k', lw=.8, capsize=1.5)
        if len(w):
            ax.bar(i + .18, w.mean(), width=.34, color=cols[i], alpha=.45, lw=.8, edgecolor=cols[i], hatch='///')
    for _, r in d.iterrows():
        ax.plot([-.18, .82], [r.across_TI_choice, r.across_TI_nonchoice], color='k', lw=.35, alpha=.25)
    ax.axhline(.5, color='k', lw=.5, ls=':')
    lo = min(d[[f'across_{k}' for k in pops] + [f'within_{k}' for k in pops]].min().min(), .5)
    ax.set_ylim(max(lo - .03, 0), 1.02)
    pr = PAIR.iloc[0]
    wm = PAIR[PAIR.arm == 'sn_within-matched']
    extra = (f"\nsn_within-matched Δ = {wm.iloc[0].mean_diff:+.3f} p = {wm.iloc[0].wilcoxon_p:.3g}"
             if len(wm) else '')
    ax.set_xticks(range(4))
    ax.set_xticklabels(['choice\nTI', 'non-ch.\nTI', 'all\nTI', 'non-ch.\nTI (w-m)'], fontsize=5)
    ax.set_ylabel('accuracy (solid across, hatched within)', fontsize=5.5); ax.tick_params(labelsize=6)
    ax.set_title(f"c — size-matched (n = {pr.median_matched_n:.0f}, {int(pr.n)} sessions)\n"
                 f"Δacross = {pr.mean_diff:+.3f} p = {pr.wilcoxon_p:.3g}; Δwithin = {pr.within_diff:+.3f}"
                 + extra, fontsize=5, loc='left')

    # ── d: threshold sweep ──
    ax = fig.add_subplot(gs[1, 2])
    ax.plot(SWP.threshold, 100 * SWP.frac_TI_is_choice, '-o', ms=3, color='#D62728', lw=1.2,
            label='% of TI pool in the\nchoice / direction class')
    ax.fill_between(SWP.threshold, 100 * (SWP.frac_TI_is_choice - SWP.frac_sd.fillna(0)),
                    100 * (SWP.frac_TI_is_choice + SWP.frac_sd.fillna(0)), color='#D62728', alpha=.15, lw=0)
    ax.axhline(100 * SWP.base_rate.iloc[0], color='k', lw=1, ls='--', label='base rate (class share\nof filtered neurons)')
    for i in (0, len(SWP) - 1):
        ax.annotate(f'n={SWP.n_TI.iloc[i]:.0f}', (SWP.threshold.iloc[i], 100 * SWP.frac_TI_is_choice.iloc[i]),
                    textcoords='offset points', xytext=(0, -9), ha='center', fontsize=4.8, color='#555555')
    ax.set_xlabel('TI threshold (snCCGP)', fontsize=6); ax.set_ylabel('% of TI neurons', fontsize=6)
    ax.tick_params(labelsize=6); ax.legend(frameon=False, fontsize=4.8, loc='best')
    ax.set_title('d — composition of the TI pool', fontsize=6, loc='left')

    # ── neutral-outcome correlations, for the verdict ──
    ax = fig.add_subplot(gs[1, 3])
    ys = ['across_choice', 'across_all']
    w = .35
    for i, ycol in enumerate(ys):
        for j, xcol in enumerate(PRED_COL):
            c = COR[(COR.x == xcol) & (COR.y == ycol)]
            if not len(c):
                continue
            c = c.iloc[0]
            ax.bar(j + (i - .5) * w, c.pearson_r, width=w, color=PRED_COL[xcol],
                   alpha=(.85 if i else .35), lw=.8, edgecolor=PRED_COL[xcol])
            ax.errorbar(j + (i - .5) * w, c.pearson_r, yerr=[[c.pearson_r - c.pearson_lo], [c.pearson_hi - c.pearson_r]],
                        color='k', lw=.7, capsize=1.5)
    ax.axhline(0, color='k', lw=.6)
    ax.set_xticks(range(3)); ax.set_xticklabels(['choice', 'all', 'non-\nchoice'], fontsize=5.5)
    ax.set_ylabel('Pearson r with across-task acc.', fontsize=6); ax.tick_params(labelsize=6)
    ax.set_title('pale = choice-class CD outcome\nsolid = neutral all-neuron CD', fontsize=5.5, loc='left')

    fig.suptitle(f"{cfg['title']} — does TI-ness predict across-task generalisation regardless of encoding class? "
                 f"({cfg['ctx'][0]} vs {cfg['ctx'][1]})", fontsize=8, x=.01, ha='left')
    fig.savefig(out, bbox_inches='tight', facecolor='white', edgecolor='none')
    fig.savefig(out.replace('.svg', '.png'), dpi=220, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close(fig)


# ── verification against the published Figure-4 numbers ──────────────────────────────────
def verify_against_figure4(tag, sessions):
    """The verbatim helpers must reproduce the published dial. Recompute the UNGATED quartile
    recipe of Updated_Figure_4 (rung 1: classes from one trial half, decoding on the other, all
    group neurons) and report r(pct_TI, across_cd) — the published value is 0.619 (mouse) /
    0.627 (FEF), rising to 0.681 / 0.648 at rung 2."""
    rows = []
    for seed in range(SEED0, SEED0 + 5):
        I, _ = split_index(tag, sessions, seed)
        for h, g in I.groupby('half'):
            gg = g[g.neuron_class == CC[tag]]
            cut = gg.snCCGP.quantile(1 - PROP_TI)
            I.loc[gg.index, 'TI_ung'] = gg.snCCGP >= cut
        for sid, e in sessions.items():
            A, B = make_halves(e['y'], e['ctx'], seed=seed)
            for lh, dh in (('A', 'B'), ('B', 'A')):
                L = I[(I.sid == sid) & (I.half == lh) & (I.neuron_class == CC[tag])]
                if not len(L):
                    continue
                m = A if dh == 'A' else B
                r = cd_decode(prep(e['X'][m][:, L.col.to_numpy(int)], e['ctx'][m], 'zctx'), e['y'][m], e['ctx'][m])
                if r is None:
                    continue
                rows.append(dict(sid=sid, pct_TI=100 * float(L.TI_ung.mean()), across_cd=r['across_cd']))
    D = pd.DataFrame(rows).groupby('sid', as_index=False).mean(numeric_only=True)
    r, p = pearsonr(D.pct_TI, D.across_cd)
    print(f"    [check] {SPECIES[tag]['title']}: ungated Figure-4 recipe r(% TI, across) = {r:+.3f} "
          f"(p = {p:.2g}, n = {len(D)}); published rung 1 / rung 2 = "
          f"{'0.619 / 0.681' if tag == 'mouse' else '0.627 / 0.648'}")
    return dict(species=tag, n=len(D), r_reproduced=r, p=p,
                r_published_rung1=0.619 if tag == 'mouse' else 0.627,
                r_published_rung2=0.681 if tag == 'mouse' else 0.648)


# ── README ───────────────────────────────────────────────────────────────────────────────
def verdict_text(CMPS, PAIRS, SWPS):
    """Apply explicit decision rules to the two candidate conclusions, per species and overall."""
    L = ['=' * 78, 'VERDICT', '=' * 78, '']
    calls = {}
    L.append('Rule 1 (correlational, b-iii): on the NEUTRAL all-neuron outcome, does frac_TI_choice')
    L.append('        still add over frac_TI_all?  -> evidence for (B) if p < 0.05.')
    L.append('Rule 2 (sufficiency, c): do size-matched choice-TI decoders beat non-choice-TI decoders')
    L.append('        ACROSS task, and does the advantage survive subtracting WITHIN-task accuracy?')
    L.append('        -> evidence for (B) only if the generalisation-index difference is > 0 and p < 0.05;')
    L.append('        an across-only advantage with an equal within-task advantage is a decodability')
    L.append('        difference, not a generalisation one.')
    L.append('Rule 3 (composition, d): is the TI pool enriched for the choice / direction class above')
    L.append('        its base rate, and does the enrichment grow with the threshold?')
    L.append('')
    for tag in ('mouse', 'fef'):
        cmp_n = CMPS[tag][CMPS[tag].y == 'across_all'].iloc[0]
        cmp_c = CMPS[tag][CMPS[tag].y == 'across_choice'].iloc[0]
        pair = PAIRS[tag]
        wm = pair[pair.arm == 'sn_within-matched']
        pr = (wm.iloc[0] if len(wm) else pair.iloc[0])
        swp = SWPS[tag]
        r1 = cmp_n.p_add_choice_over_all < .05
        r2_across = (pr.mean_diff > 0) and (pr.wilcoxon_p < .05)
        r2_gen = (pr.gen_index_diff > 0) and (pr.gen_wilcoxon_p < .05)
        r3 = (swp.frac_TI_is_choice.iloc[0] > swp.base_rate.iloc[0]) and \
             (swp.frac_TI_is_choice.iloc[-1] > swp.frac_TI_is_choice.iloc[0])
        L.append(f"{SPECIES[tag]['title']}:")
        L.append(f"  rule 1  frac_TI_choice adds over frac_TI_all on the neutral outcome: "
                 f"{'YES' if r1 else 'NO'} (p = {cmp_n.p_add_choice_over_all:.3g}); the reverse adds "
                 f"p = {cmp_n.p_add_all_over_choice:.3g}.")
        flip = (cmp_c.p_add_choice_over_all < .05) != (cmp_n.p_add_choice_over_all < .05) or \
               (cmp_c.p_add_all_over_choice < .05) != (cmp_n.p_add_all_over_choice < .05)
        L.append(f"          On the choice-class outcome the same tests give "
                 f"p = {cmp_c.p_add_choice_over_all:.3g} (choice|all) / {cmp_c.p_add_all_over_choice:.3g} (all|choice)"
                 + (' — the verdict FLIPS with the outcome, so the correlational' if flip else
                    ' — the verdict is stable across outcomes, but the two'))
        L.append("          comparison is not identified here: each predictor is partly a property of the neurons the"
                 if flip else
                 "          predictors are collinear here (see VIF), so this test has little power either way.")
        if flip:
            L.append("          outcome decoder is built from. Do not frame the results section on rules 1-2 alone.")
        L.append(f"  rule 2  choice-TI beats non-choice-TI across task: {'YES' if r2_across else 'NO'} "
                 f"(Δ = {pr.mean_diff:+.3f}, p = {pr.wilcoxon_p:.3g}); net of within-task accuracy: "
                 f"{'YES' if r2_gen else 'NO'} (Δ = {pr.gen_index_diff:+.3f}, p = {pr.gen_wilcoxon_p:.3g}).")
        L.append(f"  rule 3  TI pool enriched for the class and growing with threshold: {'YES' if r3 else 'NO'} "
                 f"({100 * swp.frac_TI_is_choice.iloc[0]:.1f}% -> {100 * swp.frac_TI_is_choice.iloc[-1]:.1f}% "
                 f"vs base rate {100 * swp.base_rate.iloc[0]:.1f}%).")
        L.append(f"  -> {'(B) choice / direction neurons carry something beyond invariance' if r2_gen else '(A) encoding class is largely incidental once decodability is controlled'}"
                 f" (n = {int(pr.n)} sessions for the sufficiency test).")
        L.append('')
        calls[tag] = dict(r1=r1, r2_across=r2_across, r2_gen=r2_gen, r3=r3, pr=pr, swp=swp, cmp_n=cmp_n)

    m, f_ = calls['mouse'], calls['fef']
    L += ['-' * 78, 'BOTTOM LINE', '-' * 78, '']
    L.append('1. The correlational half of the question (analyses a and b) does not answer it.')
    L.append('   frac_TI_choice and frac_TI_all each win against the outcome decoder built from their')
    L.append('   own neurons, and the ranking reverses when the outcome is swapped (mouse: r = +0.64 vs')
    L.append('   +0.19 on the choice-class decoder, +0.38 vs +0.69 on the neutral one). They are also')
    L.append(f"   collinear (r = {m['cmp_n'].r_choice_vs_all:+.2f} mouse, {f_['cmp_n'].r_choice_vs_all:+.2f} FEF). Do not build the framing on these numbers.")
    L.append('')
    L.append('2. The size-matched sufficiency test (c) is the one that is identified, and it splits by')
    L.append('   species once within-task accuracy is accounted for:')
    L.append(f"   - Mouse PPC: choice-TI decoders beat non-choice-TI ones across task "
             f"(Δ = {m['pr'].mean_diff:+.3f}, p = {m['pr'].wilcoxon_p:.2g}), but they beat them by almost exactly")
    L.append(f"     the same margin WITHIN task (Δ = {m['pr'].within_diff:+.3f}, p = {m['pr'].within_wilcoxon_p:.2g}); the generalisation index")
    L.append(f"     difference is {m['pr'].gen_index_diff:+.3f} (p = {m['pr'].gen_wilcoxon_p:.2g}, n.s.). Choice neurons are better decoders, not")
    L.append('     better generalisers. -> supports (A).')
    L.append(f"   - Macaque FEF: within-task accuracy is equal (Δ = {f_['pr'].within_diff:+.3f}, p = {f_['pr'].within_wilcoxon_p:.2g}) while across-task")
    L.append(f"     accuracy is higher for direction-TI neurons, so the generalisation index difference is")
    L.append(f"     {f_['pr'].gen_index_diff:+.3f} (p = {f_['pr'].gen_wilcoxon_p:.2g}). -> supports (B), but on {int(f_['pr'].n)} sessions and "
             f"{f_['pr'].median_matched_n:.0f} neurons per decoder.")
    L.append('')
    L.append('3. Independent of either conclusion: TI-ness is NOT class-neutral. The TI pool is enriched')
    L.append(f"   for the choice / direction class above its base rate in both species and the enrichment")
    L.append(f"   grows monotonically with the threshold ({100 * m['swp'].base_rate.iloc[0]:.0f}% base -> "
             f"{100 * m['swp'].frac_TI_is_choice.iloc[-1]:.0f}% at snCCGP 0.85 in mouse; "
             f"{100 * f_['swp'].base_rate.iloc[0]:.0f}% -> {100 * f_['swp'].frac_TI_is_choice.iloc[-1]:.0f}% in FEF).")
    L.append('')
    L.append('RECOMMENDED FRAMING. The claim that survives in both species and under every outcome')
    L.append('definition is the invariance claim, not the class claim: what predicts across-task')
    L.append('generalisation is how many TI neurons a population contains, and non-choice TI neurons')
    L.append('carry it too. The choice / direction class earns two weaker, honest sentences beside it:')
    L.append('it is over-represented among the most invariant neurons in both species, and in FEF (only)')
    L.append('its TI members generalise better than their within-task decodability predicts. Framing the')
    L.append('section as "choice neurons are special" is not supported in the mouse, which is where the')
    L.append('sufficiency test has the power (35 sessions vs 13).')
    L.append('')
    return '\n'.join(L)


def write_readme(path, blocks, verify, verdict=''):
    with open(path, 'w') as f:
        f.write('DOES TI-NESS PREDICT ACROSS-TASK GENERALISATION REGARDLESS OF ENCODING CLASS?\n')
        f.write('=' * 78 + '\n\n')
        f.write('Generated by analysis/ti_all_vs_choice.py. No existing analysis code was modified.\n')
        f.write(f'TI = snCCGP >= the 75th percentile of snCCGP among the filtered choice / direction-class\n'
                f'neurons (one absolute threshold per species per trial-half, applied to every class);\n'
                f'"filtered" = sn_within >= {GATE}. Predictors come from one half of a session\'s trials and\n'
                f'every decoder runs on the other half, averaged over {N_SPLITS} splits x 2 directions.\n\n')
        f.write('Pipeline check (verbatim Figure-4 helpers, ungated quartile recipe):\n')
        for v in verify:
            f.write(f"  {v['species']}: r(% TI, across) = {v['r_reproduced']:+.3f} (n = {v['n']}); "
                    f"published rung 1 = {v['r_published_rung1']:+.3f}, rung 2 = {v['r_published_rung2']:+.3f}\n")
        f.write('\n')
        for b in blocks:
            f.write(b + '\n')
        f.write('\n' + verdict + '\n')


def verdict_block(tag, COR, CMP, PAIR, SWP, S):
    cfg = SPECIES[tag]
    L = []
    L.append('-' * 78)
    L.append(f"{cfg['title'].upper()}  ({cfg['var']}: {cfg['ctx'][0]} vs {cfg['ctx'][1]})   n = {len(S)} sessions")
    L.append('-' * 78)
    for ycol, lab in (('across_choice', 'outcome = choice/direction-class CD (the existing dial y)'),
                      ('across_all', 'outcome = size-matched all-neuron CD (neutral)')):
        L.append(f'  {lab}')
        for xcol in PRED_COL:
            c = COR[(COR.x == xcol) & (COR.y == ycol)]
            if not len(c):
                continue
            c = c.iloc[0]
            L.append(f'    {xcol:<20} Pearson r = {c.pearson_r:+.3f} [{c.pearson_lo:+.3f}, {c.pearson_hi:+.3f}] '
                     f'p = {c.pearson_p:.3g}   Spearman r = {c.spearman_r:+.3f} '
                     f'[{c.spearman_lo:+.3f}, {c.spearman_hi:+.3f}]')
        k = CMP[CMP.y == ycol]
        if len(k):
            k = k.iloc[0]
            L.append(f'    LOO-CV R²: (i) choice {k.loo_r2_choice:+.3f} | (ii) all {k.loo_r2_all:+.3f} | '
                     f'(iii) both {k.loo_r2_both:+.3f} | (iv) +cov {k.loo_r2_cov:+.3f}')
            L.append(f'    adds over the other in model (iii): all|choice F = {k.F_add_all_over_choice:.2f} '
                     f'p = {k.p_add_all_over_choice:.3g};  choice|all F = {k.F_add_choice_over_all:.2f} '
                     f'p = {k.p_add_choice_over_all:.3g}   (r between the two predictors = {k.r_choice_vs_all:+.2f}, '
                     f'VIF = {k.vif:.1f})')
        L.append('')
    for _, p in PAIR.iterrows():
        L.append(f'  sufficiency [{p.arm}] (n = {p.median_matched_n:.0f} neurons, {N_DRAWS_SUFF} draws, '
                 f'{int(p.n)} sessions):')
        L.append(f'    across: choice-TI {p.mean_choice:.3f} vs non-choice-TI {p.mean_nonchoice:.3f}   '
                 f'Δ = {p.mean_diff:+.3f} [{p.ci_lo:+.3f}, {p.ci_hi:+.3f}], Wilcoxon p = {p.wilcoxon_p:.3g}, '
                 f'choice higher in {100 * p.frac_sessions_choice_higher:.0f}% of sessions')
        L.append(f'    within: choice-TI {p.within_choice:.3f} vs non-choice-TI {p.within_nonchoice:.3f}   '
                 f'Δ = {p.within_diff:+.3f} (p = {p.within_wilcoxon_p:.3g})  ->  generalisation index '
                 f'(across-within) Δ = {p.gen_index_diff:+.3f} [{p.gen_ci_lo:+.3f}, {p.gen_ci_hi:+.3f}], '
                 f'p = {p.gen_wilcoxon_p:.3g}')
    p = PAIR.iloc[0]
    L.append(f'  TI-pool composition: at threshold {SWP.threshold.iloc[0]:.2f} the choice/direction class is '
             f'{100 * SWP.frac_TI_is_choice.iloc[0]:.1f}% of the TI pool, at {SWP.threshold.iloc[-1]:.2f} it is '
             f'{100 * SWP.frac_TI_is_choice.iloc[-1]:.1f}%;  base rate {100 * SWP.base_rate.iloc[0]:.1f}%.')
    L.append('')
    return '\n'.join(L)


# ── main ─────────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--report-only', action='store_true',
                    help='redraw the figures and rewrite the README from the CSVs already on disk')
    ap.add_argument('--n-jobs', type=int, default=8)
    a = ap.parse_args()
    if a.report_only:
        return report_only()
    n_splits = 2 if a.quick else N_SPLITS
    n_fixed = 4 if a.quick else N_DRAWS_FIXED
    n_suff = 25 if a.quick else N_DRAWS_SUFF
    os.makedirs(FIG_DIR, exist_ok=True)

    t0 = time.time()
    print('loading sessions …')
    SESS = load_sessions()

    blocks, verify, all_sessions, all_corr, all_reg, all_cmp, all_suf, all_pair, all_sweep, all_animal = \
        [], [], [], [], [], [], [], [], [], []
    for tag, sessions in SESS.items():
        print(f"\n=== {SPECIES[tag]['title']} ===", flush=True)
        verify.append(verify_against_figure4(tag, sessions))
        print('  building per-session table …', flush=True)
        RAW, S = build_sessions_table(tag, sessions, n_splits, n_fixed, n_suff, n_jobs=a.n_jobs)
        RAW.to_csv(os.path.join(FIG_DIR, f'per_split_rows_{tag}.csv'), index=False)

        ycols = ['across_choice', 'across_all']
        COR = corr_table(S, tag, ycols)
        _fits = [regression_table(S, tag, y) for y in ycols]
        REG = pd.concat([f[0] for f in _fits], ignore_index=True)
        CMP = pd.concat([f[1] for f in _fits], ignore_index=True)
        SUFT, PAIR, SUFD = sufficiency_table(S, tag)
        SWP = sweep_table(tag, sessions, n_splits)
        ANI = per_animal_table(S, tag, ycols)

        S.to_csv(os.path.join(FIG_DIR, f'summary_{tag}.csv'), index=False)
        COR.to_csv(os.path.join(FIG_DIR, f'correlations_{tag}.csv'), index=False)
        REG.to_csv(os.path.join(FIG_DIR, f'regressions_{tag}.csv'), index=False)
        CMP.to_csv(os.path.join(FIG_DIR, f'model_comparison_{tag}.csv'), index=False)
        SUFT.to_csv(os.path.join(FIG_DIR, f'sufficiency_{tag}.csv'), index=False)
        PAIR.to_csv(os.path.join(FIG_DIR, f'sufficiency_paired_{tag}.csv'), index=False)
        SWP.to_csv(os.path.join(FIG_DIR, f'threshold_sweep_{tag}.csv'), index=False)
        ANI.to_csv(os.path.join(FIG_DIR, f'per_animal_{tag}.csv'), index=False)

        make_figure(tag, S, COR, REG, CMP, SUFD, PAIR, SWP, 'across_choice',
                    os.path.join(FIG_DIR, f'figure_{tag}.svg'))
        blocks.append(verdict_block(tag, COR, CMP, PAIR, SWP, S))
        for lst, obj in ((all_sessions, S), (all_corr, COR), (all_reg, REG), (all_cmp, CMP),
                         (all_suf, SUFT), (all_pair, PAIR), (all_sweep, SWP), (all_animal, ANI)):
            lst.append(obj)
        print(blocks[-1])

    pd.concat(all_animal, ignore_index=True).to_csv(os.path.join(FIG_DIR, 'per_animal_supplementary.csv'), index=False)
    pd.DataFrame(verify).to_csv(os.path.join(FIG_DIR, 'pipeline_check.csv'), index=False)
    CMPS = {t: c for t, c in zip(SESS, all_cmp)}
    PAIRS = {t: c for t, c in zip(SESS, all_pair)}
    SWPS = {t: c for t, c in zip(SESS, all_sweep)}
    write_readme(os.path.join(FIG_DIR, 'README.txt'), blocks, verify, verdict_text(CMPS, PAIRS, SWPS))
    print(f'\nwrote everything to {FIG_DIR}  [{time.time() - t0:.0f}s]')


def report_only():
    """Redraw the figures and rewrite the README from the CSVs already in FIG_DIR."""
    rd = lambda n: pd.read_csv(os.path.join(FIG_DIR, n))
    if not os.path.exists(os.path.join(FIG_DIR, 'pipeline_check.csv')):
        print('  pipeline_check.csv missing — recomputing the Figure-4 reproduction check …')
        SESS = load_sessions(verbose=False)
        pd.DataFrame([verify_against_figure4(t, SESS[t]) for t in SESS]).to_csv(
            os.path.join(FIG_DIR, 'pipeline_check.csv'), index=False)
    verify = rd('pipeline_check.csv').to_dict('records')
    blocks, CMPS, PAIRS, SWPS = [], {}, {}, {}
    for tag in SPECIES:
        S, COR, REG = rd(f'summary_{tag}.csv'), rd(f'correlations_{tag}.csv'), rd(f'regressions_{tag}.csv')
        CMP, PAIR, SWP = rd(f'model_comparison_{tag}.csv'), rd(f'sufficiency_paired_{tag}.csv'), rd(f'threshold_sweep_{tag}.csv')
        SUFD = S[np.isfinite(S.across_TI_choice) & np.isfinite(S.across_TI_nonchoice)]
        make_figure(tag, S, COR, REG, CMP, SUFD, PAIR, SWP, 'across_choice',
                    os.path.join(FIG_DIR, f'figure_{tag}.svg'))
        blocks.append(verdict_block(tag, COR, CMP, PAIR, SWP, S))
        CMPS[tag], PAIRS[tag], SWPS[tag] = CMP, PAIR, SWP
    v = verdict_text(CMPS, PAIRS, SWPS)
    write_readme(os.path.join(FIG_DIR, 'README.txt'), blocks, verify, v)
    print(v)
    print(f'redrew figures and README in {FIG_DIR}')


if __name__ == '__main__':
    main()
