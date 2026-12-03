"""Tseng et al. 2022 (DANDI 000579) reversal pilot: the paper's TI / TD read-out on one PPC session.

Task: virtual Y-maze. Rule A = black cue -> left, white -> right. Rule B = the reverse. The rule switches without a
signal 2-3 times per session, so the same neurons are recorded under both mappings.
"Tasks" here = the two rules (ctx 1 = rule A, ctx 2 = rule B); label = choice (1 = left).

The read-out copies the paper's sandbox defaults (analysis/sandbox/sandbox.py), re-implemented here so that no paper
code is edited. The only paper code used is `analysis.sn_ccgp._decode_matrix` / `_summarise`, imported read-only.
- per-neuron snCCGP with the nearest-centroid threshold decoder, unweighted trials, all trials (not correct-only)
- labels on one half of the trials, read-out on the other (interleaved halves balanced in rule x choice), both directions
- TI = top 2 of 10 equal-count bins of snCCGP, TD = bottom 2 (the mouse rule)
- population decoder: per-rule z-score, mean-difference coding direction, midpoint threshold; within = 5-fold CV inside a
  rule, across = train one rule, test the other; size-matched TI-only / TD-only / random populations

There is no GLM: the choice-neuron gate is a label-shuffle test on the best-rule within-rule choice accuracy
(the sandbox gate ('shuffle', 0.05)).
"""
from __future__ import annotations
import os, sys, numpy as np, pandas as pd, h5py
from sklearn.model_selection import StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
import analysis.sn_ccgp as sn                                   # read-only import of the paper's estimator

N_BINS, K_TAIL = 10, 2                                          # mouse rule: TD = bins 1-2, TI = bins 9-10
MIN_PER = 8

# ─────────────────────────────────────────────────────────────────────────────────────────────────
# 1. loading
# ─────────────────────────────────────────────────────────────────────────────────────────────────
def load_session(path):
    """Deconvolved activity of every neuron, with time-from-choice-point and trial number on each plane's own frames."""
    with h5py.File(path, 'r') as h:
        t = h['intervals/trials']
        trials = pd.DataFrame({k: t[k][:] for k in ['is_vis', 'is_ruleA', 'is_switch', 'is_cueB', 'is_choL', 'is_correct',
                                                     'rule_belief', 'start_time', 'stop_time']})
        b = h['processing/behavior']
        tc = b['frame_aligned_time_from_choice_point/data'][:]
        # single-plane sessions have no plane index: every imaging frame belongs to plane 0
        plane = b['plane_idx_for_imaging_frames/data'][:] if 'plane_idx_for_imaging_frames' in b else np.zeros(len(tc), int)
        tn = b['frame_aligned_trial_number/data'][:]
        pos = b['frame_aligned_position/frame_aligned_forward_and_lateral_position/data'][:]
        vel = b['frame_aligned_velocity/frame_aligned_pitch_roll_yaw_velocity/data'][:]
        op = h['processing/ophys']
        planes = sorted(int(k.rsplit('_', 1)[1]) for k in op if k.startswith('deconvolved_activity_plane_'))
        P = []
        for p in planes:
            D = op[f'deconvolved_activity_plane_{p}/data'][:]
            m = plane == p
            assert m.sum() == D.shape[0], (p, m.sum(), D.shape)
            seg = op[f'ImageSegmentation/PlaneSegmentation_{p}']
            P.append(dict(plane=p, D=D, tc=tc[m], tn=tn[m], pos=pos[m], vel=vel[m],
                          area=np.array([a.decode() if isinstance(a, bytes) else a for a in seg['area'][:]])))
    return dict(trials=trials, planes=P, path=path)


def trial_matrix(S, window=(-2.0, -1.0)):
    """(n_trials, n_neurons) mean deconvolved activity over frames with time-from-choice-point in [a, b).
    Also returns the trial-mean forward velocity (pitch) and lateral (roll) velocity in the same window."""
    a, b = window; nt = len(S['trials'])
    cols, area = [], []
    vel = np.full((nt, 2), np.nan)
    for P in S['planes']:
        m = (P['tc'] >= a) & (P['tc'] < b) & np.isfinite(P['tn'])
        k = P['tn'][m].astype(int)
        cnt = np.bincount(k, minlength=nt)[:nt].astype(float)
        X = np.zeros((nt, P['D'].shape[1]))
        np.add.at(X, k[k < nt], P['D'][m][k < nt])
        with np.errstate(invalid='ignore', divide='ignore'):
            X = X / cnt[:, None]
        X[cnt == 0] = np.nan
        cols.append(X); area += list(P['area'])
        if P['plane'] == S['planes'][0]['plane']:
            for j, c in enumerate((0, 1)):
                v = np.zeros(nt); np.add.at(v, k[k < nt], P['vel'][m][k < nt, c])
                with np.errstate(invalid='ignore', divide='ignore'): vel[:, j] = v / cnt
    return np.concatenate(cols, 1), np.array(area), vel


def trial_set(S, drop_after_switch=0):
    """Rows kept: not visually-guided, optionally without the first n trials after each rule switch."""
    t = S['trials']; keep = ~t.is_vis.astype(bool).to_numpy()
    if drop_after_switch:
        A = t.is_ruleA.astype(int).to_numpy(); sw = np.flatnonzero(np.diff(A) != 0) + 1
        for s in sw: keep[s:s + drop_after_switch] = False
    return np.flatnonzero(keep)


PPC_AREAS = ('A', 'MM')                                         # Allen CCF labels: A = visA (anterior visual / PPC), MM = mediomedial; AM is a secondary visual area


def features(S, window=(-2.0, -1.0), drop_after_switch=0, areas=PPC_AREAS):
    """Everything one analysis needs: X (trials x neurons in `areas`), y, ctx, cue, the kept trial rows and the neurons' columns.
    Trials without any frame in the window (very short arm runs) are dropped."""
    Xall, area, vel = trial_matrix(S, window)
    rows = trial_set(S, drop_after_switch)
    cols = np.flatnonzero(np.isin(area, areas))
    X = Xall[rows][:, cols]; ok = np.isfinite(X).all(1)
    rows = rows[ok]; X = X[ok]
    y, ctx, cue = labels(S, rows)
    return dict(X=X, y=y, ctx=ctx, cue=cue, rows=rows, cols=cols, vel=vel[rows], area=area[cols])


def labels(S, rows):
    t = S['trials'].iloc[rows]
    y = t.is_choL.astype(int).to_numpy()                       # 1 = left
    ctx = np.where(t.is_ruleA.astype(bool), 1, 2)               # 1 = rule A (black-left), 2 = rule B (black-right)
    cue = t.is_cueB.astype(int).to_numpy()                      # 1 = black
    return y, ctx, cue

# ─────────────────────────────────────────────────────────────────────────────────────────────────
# 2. per-neuron index, gate, classes (sandbox section 3)
# ─────────────────────────────────────────────────────────────────────────────────────────────────
def make_halves(y, ctx, seed):
    """Interleaved halves, balanced within every (rule x choice) cell (setup_population.make_halves)."""
    A = np.zeros(len(y), bool); rng = np.random.default_rng(seed)
    for c in (1, 2):
        for k in (0, 1):
            idx = np.flatnonzero((ctx == c) & (y == k)); rng.shuffle(idx); A[idx[: len(idx) // 2]] = True
    return A, ~A


def neuron_index(X, y, ctx, n_shuffle=200, seed=0):
    """snCCGP, sn_within, w1, w2, wmax and the label-shuffle p-value of wmax, for every neuron at once."""
    M = sn._decode_matrix(X, y, ctx, method='fast'); r = sn._summarise(M)
    wmax = np.fmax(M['1_1'], M['2_2'])
    rng = np.random.default_rng(seed); null = np.zeros((n_shuffle, X.shape[1]))
    for p in range(n_shuffle):
        yp = y.copy()
        for c in (1, 2):
            m = np.flatnonzero(ctx == c); yp[m] = yp[rng.permutation(m)]
        Mp = sn._decode_matrix(X, yp, ctx, method='fast'); null[p] = np.fmax(Mp['1_1'], Mp['2_2'])
    pval = (1 + (null >= wmax[None]).sum(0)) / (1 + n_shuffle)
    return pd.DataFrame(dict(snCCGP=r['snCCGP'], sn_within=r['sn_within'], w1=M['1_1'], w2=M['2_2'], wmax=wmax, p_shuffle=pval))


def classify(L, gate=0.05):
    """Gate (p_shuffle < gate; None = keep every neuron), then 10 equal-count bins: TD = bins 1-2, TI = bins 9-10."""
    L = L.copy(); keep = np.isfinite(L.snCCGP.to_numpy())
    if gate is not None: keep &= (L.p_shuffle < gate).to_numpy()
    L['cls'] = 'out'; x = L.snCCGP[keep]
    if keep.sum() >= N_BINS:
        b = pd.qcut(x.rank(method='first'), N_BINS, labels=False).astype(int) + 1
        L.loc[x.index, 'cls'] = np.where(b > N_BINS - K_TAIL, 'TI', np.where(b <= K_TAIL, 'TD', 'Int'))
    return L

# ─────────────────────────────────────────────────────────────────────────────────────────────────
# 3. population decoder (sandbox cd_decode, defaults norm='zctx', axis='meandiff', metric='plain')
# ─────────────────────────────────────────────────────────────────────────────────────────────────
def zctx(X, ctx):
    Z = np.array(X, float, copy=True)
    for c in (1, 2):
        m = ctx == c; mu = Z[m].mean(0); sd = Z[m].std(0); sd[sd == 0] = 1.0; Z[m] = (Z[m] - mu) / sd
    return Z


def _fit(X, y):
    w = X[y == 1].mean(0) - X[y == 0].mean(0); n = np.linalg.norm(w)
    if n == 0: return None
    w = w / n; p = X @ w; return w, .5 * (p[y == 1].mean() + p[y == 0].mean())


def cd_decode(Z, y, ctx, seed=42):
    out = {}; Xs = {c: Z[ctx == c] for c in (1, 2)}; ys = {c: y[ctx == c] for c in (1, 2)}
    for c in (1, 2):
        if len(np.unique(ys[c])) < 2 or np.bincount(ys[c]).min() < MIN_PER: return None
    sc = lambda mdl, X, yy: float((((X @ mdl[0]) > mdl[1]).astype(int) == yy).mean())
    full = {c: _fit(Xs[c], ys[c]) for c in (1, 2)}
    if full[1] is None or full[2] is None: return None
    for c in (1, 2):
        acc = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xs[c], ys[c]):
            mdl = _fit(Xs[c][tr], ys[c][tr])
            if mdl is not None: acc.append(sc(mdl, Xs[c][te], ys[c][te]))
        out[f'within_{c}'] = float(np.mean(acc))
    out['across_12'], out['across_21'] = sc(full[1], Xs[2], ys[2]), sc(full[2], Xs[1], ys[1])
    out['within'] = .5 * (out['within_1'] + out['within_2']); out['across'] = .5 * (out['across_12'] + out['across_21'])
    return out

# ─────────────────────────────────────────────────────────────────────────────────────────────────
# 4. the pilot: labels on one half, size-matched class populations decoded on the other
# ─────────────────────────────────────────────────────────────────────────────────────────────────
def run(X, y, ctx, n_splits=10, n_draws=5, gate=0.05, n_shuffle=200, min_units=6):
    """Returns (label table over splits x halves, decoding table)."""
    good = np.isfinite(X).all(0) & (np.nanstd(X, 0) > 0)
    X = X[:, good]; cols = np.flatnonzero(good)
    Ls, R = [], []
    for s in range(n_splits):
        A, B = make_halves(y, ctx, seed=s)
        H = {'A': A, 'B': B}; lab = {}
        for h, m in H.items():
            L = neuron_index(X[m], y[m], ctx[m], n_shuffle=n_shuffle, seed=1000 * s + (h == 'B'))
            L = classify(L, gate); L['col'] = cols; L['seed'] = s; L['half'] = h
            lab[h] = L; Ls.append(L)
        for lh, dh in (('A', 'B'), ('B', 'A')):
            L = lab[lh]; m = H[dh]; Z = zctx(X[m], ctx[m])
            ti = np.flatnonzero(L.cls == 'TI'); td = np.flatnonzero(L.cls == 'TD'); kept = np.flatnonzero(L.cls != 'out')
            k = min(len(ti), len(td))
            if k < min_units: continue
            rng = np.random.default_rng([s, lh == 'A'])
            for pop, pool in (('TI', ti), ('TD', td), ('random', kept)):
                for d in range(n_draws):
                    pick = rng.choice(pool, k, replace=False)
                    r = cd_decode(Z[:, pick], y[m], ctx[m], seed=d)
                    if r: R.append(dict(seed=s, dir=f'{lh}>{dh}', pop=pop, draw=d, k=k, **r))
            r = cd_decode(Z[:, kept], y[m], ctx[m])
            if r: R.append(dict(seed=s, dir=f'{lh}>{dh}', pop='all gated', draw=0, k=len(kept), **r))
    return pd.concat(Ls, ignore_index=True), pd.DataFrame(R)


def all_trial_index(X, y, ctx, n_shuffle=200, gate=0.05):
    """One label row per neuron from ALL trials (for the histogram, as sandbox seed -1)."""
    good = np.isfinite(X).all(0) & (np.nanstd(X, 0) > 0)
    L = neuron_index(X[:, good], y, ctx, n_shuffle=n_shuffle, seed=99)
    L = classify(L, gate); L['col'] = np.flatnonzero(good); return L


def cue_index(X, cue, ctx):
    """Same estimator with the CUE as the label: a cue neuron keeps its cue preference across rules (cue snCCGP high)."""
    good = np.isfinite(X).all(0) & (np.nanstd(X, 0) > 0)
    M = sn._decode_matrix(X[:, good], cue, ctx, method='fast'); r = sn._summarise(M)
    return pd.DataFrame(dict(col=np.flatnonzero(good), cue_snCCGP=r['snCCGP'], cue_within=r['sn_within']))


def paper_reference(label_csv=os.path.join(ROOT, 'analysis', 'sandbox', 'cache', '066f0f72', 'labels.csv')):
    """Read-only: the current paper label table (sandbox 'full', window pre_2_1, no gate). All-trial rows + split cuts."""
    L = pd.read_csv(label_csv)
    allrows = L[L.half == 'all']
    cuts = L[L.seed >= 0].groupby('dataset')[['cut_lo', 'cut_hi']].median()
    return allrows, cuts
