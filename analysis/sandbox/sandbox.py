"""Sandbox helper module for `analysis/notebooks/Sandbox_TI_TD.ipynb`: data, index, decoders and runners. ALL FIGURE CODE LIVES IN THE NOTEBOOK.

One dataset (the paper's GLM choice / direction neurons, fig3f window, from `analysis/paper/setup_population.py`), one settings
dict, one cache keyed by a hash of the settings. Every section of the notebook reads the same label table, so a change to how
snCCGP is computed (section 3) propagates to sections 4-8.

Nothing here
writes into the paper cache (`_ti_td_snccgp_dial_cache`) or the paper figure folders.
"""
import os, sys, json, hashlib, runpy, warnings, time
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats
from scipy.stats import wilcoxon, pearsonr, spearmanr, linregress
from sklearn.model_selection import StratifiedKFold
from joblib import Parallel, delayed
warnings.filterwarnings('ignore')

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
import analysis.sn_ccgp as sn
MIN_UNITS, MIN_PER = 6, 8                 # as in setup_population.py (redefined there after init(); same values)

def make_halves(y, ctx, seed=7, mode='interleaved'):
    """setup_population.make_halves: two disjoint trial halves.
    interleaved: random, balanced within every (task x label) cell (the paper)
    blocked:     within each task, the first half of that task's trials in time -> A, the second half -> B (seed ignored)"""
    A = np.zeros(len(y), bool)
    if mode == 'blocked':
        for c in (1, 2):
            idx = np.flatnonzero(ctx == c); A[idx[: len(idx) // 2]] = True
        return A, ~A
    if mode != 'interleaved': raise ValueError(mode)
    rng = np.random.default_rng(seed)
    for c in (1, 2):
        for k in (0, 1):
            idx = np.flatnonzero((ctx == c) & (y == k)); rng.shuffle(idx); A[idx[: len(idx) // 2]] = True
    return A, ~A

def zctx(X, ctx):
    """setup_population.zctx: z-score every neuron within each task (label-agnostic)."""
    Z = np.array(X, float, copy=True)
    for c in (1, 2):
        m = ctx == c; mu = Z[m].mean(0); sd = Z[m].std(0); sd[sd == 0] = 1.0; Z[m] = (Z[m] - mu) / sd
    return Z
CACHE_ROOT = os.path.join(ROOT, 'analysis', 'sandbox', 'cache')
NS = {}                                   # the setup_population namespace after init()
NS_NAMES = ('MOUSE', 'FEF', 'G0', 'RES', 'mdf', 'LES', 'fdf', 'BEH', 'CACHE', 'PANEL_SIZE', 'MK_MARK', 'POP_COL', 'SP_COL', 'wsr', '_save', 'fig_dir', 'partial_r', 'ols', 'N_FIXED', 'PROP_TI', 'PROP_TD')
CLS_COL = {'TI': '#1E86B5', 'TD': '#111111', 'Int': '#BBBBBB', 'out': '#FFFFFF'}   # Fig3 / Fig4 class colours
SHORT = {'Mouse PPC — choice': 'Mouse PPC', 'Macaque FEF — hemifield': 'Macaque FEF'}
tag_of = lambda name: 'mouse' if 'Mouse' in name else 'fef'
pstr = lambda p: '***' if p < .001 else ('**' if p < .01 else ('*' if p < .05 else f'p={p:.2f}'))
stars = lambda p: 'ns' if not p < .05 else ('***' if p < .001 else ('**' if p < .01 else '*'))
N_JOBS = -1

# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 1. data: the paper's loaders
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
INIT_WINDOW = None                        # the mouse window the session matrices were loaded with (set by init)

def init(fig_dir, window='fig3f'):
    """Run `setup_population.py` (choice / direction neurons, the paper's snCCGP and decoder helpers) with the mouse matrices averaged
    over `window` (paper_figures/windows.py; default the legacy 'fig3f') and expose its names in this module. Pass the same window as
    settings(window=...). Adds the stimulus label to every mouse session (needed for inverse-propensity weights)."""
    global NS, INIT_WINDOW
    os.makedirs(fig_dir, exist_ok=True)
    NS = runpy.run_path(os.path.join(ROOT, 'analysis', 'paper', 'setup_population.py'), init_globals={'fig_dir': fig_dir, 'MOUSE_WINDOW': window})
    INIT_WINDOW = window
    # only what this module needs: the setup also defines classify / cd_decode / make_halves etc., which must not shadow the sandbox versions
    globals().update({k: NS[k] for k in NS_NAMES if k in NS})
    for sid, e in MOUSE.items():
        t = sn.trial_table(G0[sid.replace('_', '/', 1)])
        e['stim'] = (t['stim'].to_numpy() > 0).astype(int)
    for e in FEF.values(): e['stim'] = None            # hemifield task: no stimulus / choice distinction
    globals()['SESS_OF'] = {'Mouse PPC — choice': MOUSE, 'Macaque FEF — hemifield': FEF}
    globals()['SID_IX'] = {name: {sid: i for i, sid in enumerate(S)} for name, S in SESS_OF.items()}
    return NS

# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 2. settings and cache
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
DEFAULTS = dict(
    mode='fast',                        # 'fast' (2 splits, few draws) | 'full' (the paper's 10 splits and draw counts)
    window='fig3f',                     # mouse window (paper_figures/windows.py): 'fig3f' = legacy v1-v4 | 'pre_2_1' = the paper from v5; must match init(window=)
    # ── section 3: the per-neuron index and the TI / Int / TD labels every later section uses ──
    sn_method='fast',                   # per-neuron decoder: 'fast' (nearest-centroid threshold, the paper) | 'linearsvc' (the Fig3f SVM, slow)
    sn_weights=None,                    # trial weighting: None | 'ipw' (inverse-propensity over stimulus x choice cells; mouse only)
    gate=None,                          # neurons kept before the cut: None | ('wmax', 0.55) best-task accuracy | ('shuffle', 0.05) label-shuffle test
    index='snCCGP',                     # 'snCCGP' | 'contribution' (d1 * d2: the neuron's share of the cosine between the two tasks' coding directions)
    rule=('bins', {'Mouse PPC — choice': 2, 'Macaque FEF — hemifield': 1}),   # ('bins', {species: k}) TD = lowest k bins, TI = highest k bins | ('quartiles', p_TD, p_TI) | ('fixed', TD_cut, TI_cut)
    n_bins={'Mouse PPC — choice': 10, 'Macaque FEF — hemifield': 5},           # equal-count bins of the index per species (pooled over sessions, per split and half); sections 3 and 9
    n_shuffle=200,                      # permutations for the shuffle gate
    # ── population sizes (sections 4-9) ──
    halves='interleaved',               # trial halves for labels vs readout: 'interleaved' (the paper) | 'blocked' (first / second half of each task in time)
    metric='plain',                     # readout score: 'plain' accuracy (the paper) | 'balanced' (mean of the two choices' recalls)
    match=None,                         # section 5 only: None | 'wmax5' also draws random populations matched, neuron for neuron, to the quintile
                                        # (within session and label half) of best-task accuracy of each TI and TD draw: pops 'random_mTI', 'random_mTD'
    min_units=6,                        # smallest size-matched population; sessions with fewer TI or TD neurons than this drop out of sections 5, 7 (and the lesion floor in 8)
    n_per_bin={'Mouse PPC — choice': 10, 'Macaque FEF — hemifield': 6},        # neurons drawn from each index bin in section 9 (and for its random reference)
    # ── sections 2, 4-8: the population decoder ──
    norm='zctx',                        # 'zctx' (per-task z-score, the paper) | 'raw' | 'zsrc' (mean / SD from the source task's training trials only, target not recentred)
    axis='meandiff',                    # coding direction: 'meandiff' (difference of class means) | 'dprime' (divided by sqrt of the summed variances)
)
MODES = dict(fast=dict(splits=2, draws_cls=3, draws_fixed=5, draws_lesion=10, align_reps=20, nc_splits=3),
             full=dict(splits=10, draws_cls=5, draws_fixed=10, draws_lesion=50, align_reps=50, nc_splits=10))

def settings(**over):
    S = dict(DEFAULTS); S.update(over)
    bad = set(S) - set(DEFAULTS)
    assert not bad, f'unknown settings: {bad}'
    S.update(MODES[S['mode']])
    return S

LEGACY_DEFAULTS = {'window': 'fig3f', 'match': None, 'halves': 'interleaved', 'metric': 'plain'}   # settings added later: at these values they are left out of the hash / settings.json

def _hashed(S, keys):
    return {k: S[k] for k in keys if not (k in LEGACY_DEFAULTS and S[k] == LEGACY_DEFAULTS[k])}

def shash(S, keys=None):
    """Short hash of the settings that matter for a cached table. The legacy window is left out of the hash, so every cache built before
    the window setting existed keeps its name."""
    d = _hashed(S, keys or DEFAULTS); return hashlib.md5(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:8]

LABEL_KEYS = ('mode', 'window', 'halves', 'sn_method', 'sn_weights', 'gate', 'index', 'rule', 'n_bins', 'n_shuffle')      # what the label table depends on
DEC_KEYS = LABEL_KEYS + ('norm', 'axis', 'min_units', 'match', 'metric')                                                        # what every decoding table depends on

def cache_path(S, name, keys=DEC_KEYS):
    d = os.path.join(CACHE_ROOT, shash(S, keys)); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'settings.json'), 'w') as f: json.dump(_hashed(S, keys), f, indent=1, default=str)
    return os.path.join(d, name + '.csv')

def describe(S):
    g = S['gate']; r = S['rule']
    print(f"mode: {S['mode']} ({S['splits']} trial splits x 2 directions; {S['draws_cls']} draws per class population, {S['draws_lesion']} per random lesion)")
    print(f"index: {S['index']} from the {'threshold' if S['sn_method'] == 'fast' else 'linear-SVM'} per-neuron decoder, "
          f"{'inverse-propensity weighted trials' if S['sn_weights'] == 'ipw' else 'unweighted trials'}")
    print('gate: ' + ('none (every choice neuron enters)' if g is None else (f'best-task accuracy >= {g[1]}' if g[0] == 'wmax' else f'label-shuffle test p < {g[1]} ({S["n_shuffle"]} shuffles)')))
    print('classes: ' + (f'TD = bottom {100 * r[1]:.0f} %, TI = top {100 * r[2]:.0f} % of the index (pooled over sessions, per split and half)' if r[0] == 'quartiles' else
                        f'TD <= {r[1]}, TI >= {r[2]}' if r[0] == 'fixed' else ', '.join(f'{SHORT[n]}: TD = lowest {r[1][n]} of {S["n_bins"][n]} bins, TI = highest {r[1][n]}' for n in r[1])))
    print(f"population floor {S['min_units']} neurons; neurons per index bin " + ', '.join(f'{SHORT[n]} {k}' for n, k in S['n_per_bin'].items()))
    print(f"decoder: coding direction ({S['axis']}), {dict(zctx='per-task z-score', raw='raw activity', zsrc='z-score from the source-task training trials only (frozen)')[S['norm']]}, midpoint threshold, 5-fold within task")
    print('cache:', os.path.join(CACHE_ROOT, shash(S, DEC_KEYS)))

# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 3. per-neuron index, gate and classes  (section 3)
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
def ipw(y, ctx, stim):
    """Inverse-propensity weights over the four (stimulus, choice) cells within each task, normalised to sum to n per task
    (sn_ccgp.ipw_weights, on arrays). None if a cell is empty."""
    w = np.ones(len(y), float)
    for c in (1, 2):
        m = ctx == c; cid = 2 * stim[m] + y[m]; cnt = np.bincount(cid, minlength=4)
        if cnt.min() < 1: return None
        ww = 1.0 / cnt[cid]; w[m] = ww * (m.sum() / ww.sum())
    return w

def unit_cd(X, y, ctx):
    """Unit-norm coding direction of each task on per-task z-scored activity (for the contribution index)."""
    Z = zctx(X, ctx); d = {}
    for c in (1, 2):
        m = ctx == c; dd = Z[m][y[m] == 1].mean(0) - Z[m][y[m] == 0].mean(0); d[c] = dd / (np.linalg.norm(dd) or 1.0)
    return d

def neuron_index(X, y, ctx, stim, S, rng):
    """Per-neuron numbers on one set of trials. Columns: snCCGP, sn_within, w1, w2 (within-task accuracy of each task),
    wmax, contribution, and p_shuffle when the shuffle gate is on."""
    X = np.asarray(X, float); y = np.asarray(y, int); ctx = np.asarray(ctx, int)
    w = ipw(y, ctx, stim) if (S['sn_weights'] == 'ipw' and stim is not None) else None
    M = sn._decode_matrix(X, y, ctx, method=S['sn_method'], w=w); r = sn._summarise(M)
    d = unit_cd(X, y, ctx)
    out = dict(snCCGP=r['snCCGP'], sn_within=r['sn_within'], w1=M['1_1'], w2=M['2_2'], wmax=np.fmax(M['1_1'], M['2_2']), contribution=d[1] * d[2])
    if S['gate'] is not None and S['gate'][0] == 'shuffle':
        null = np.zeros((S['n_shuffle'], X.shape[1]))
        for p in range(S['n_shuffle']):
            yp = y.copy()
            for c in (1, 2): m = np.flatnonzero(ctx == c); yp[m] = yp[rng.permutation(m)]
            Mp = sn._decode_matrix(X, yp, ctx, method='fast'); null[p] = np.fmax(Mp['1_1'], Mp['2_2'])
        out['p_shuffle'] = (1 + (null >= out['wmax'][None]).sum(0)) / (1 + S['n_shuffle'])
    return out

def _index_job(name, sid, seed, e, six, S):
    g = np.asarray(e['group'], int); rows = []
    rng = np.random.default_rng([17, seed + 1, six])
    halves = [('all', np.ones(len(e['y']), bool))] if seed < 0 else list(zip(('A', 'B'), make_halves(e['y'], e['ctx'], seed=seed, mode=S['halves'])))
    for h, m in halves:
        r = neuron_index(e['X'][m][:, g], e['y'][m], e['ctx'][m], None if e['stim'] is None else e['stim'][m], S, rng)
        rows.append(pd.DataFrame(dict(dataset=name, sid=sid, seed=seed, half=h, col=g, **r)))
    return rows

def label_table(S, verbose=True):
    """One row per (dataset, session, split seed, half, neuron): the index numbers, the gate, the class.
    seed -1 / half 'all' = all trials (for the histogram); seeds 0..splits-1 with halves A, B (for every decoding section)."""
    assert S['window'] == INIT_WINDOW, f"settings window {S['window']!r} but the session matrices were loaded with init(window={INIT_WINDOW!r})"
    f = cache_path(S, 'labels', LABEL_KEYS)
    if os.path.exists(f): L = pd.read_csv(f)
    else:
        t0 = time.time()
        jobs = [(name, sid, seed, SESS_OF[name][sid], SID_IX[name][sid]) for name in SESS_OF for sid in SESS_OF[name] for seed in [-1] + list(range(S['splits']))]
        out = Parallel(n_jobs=N_JOBS)(delayed(_index_job)(*j, S) for j in jobs)
        L = pd.concat([r for rr in out for r in rr], ignore_index=True); L = L[np.isfinite(L.snCCGP)].copy()
        L = classify(L, S); L.to_csv(f, index=False)
        if verbose: print(f'label table built in {time.time() - t0:.0f} s -> {f}')
    if verbose:
        for name, d in L[L.half == 'all'].groupby('dataset', sort=False):
            n_out = int((d.cls == 'out').sum())
            print(f"{name}: {len(d):,} neurons, {n_out:,} gated out; TI {int((d.cls == 'TI').sum()):,} / Int {int((d.cls == 'Int').sum()):,} / TD {int((d.cls == 'TD').sum()):,}")
    return L

def classify(L, S):
    """Gate, then equal-count bins of the chosen index and the class rule, pooled over sessions within each (dataset, seed, half).
    'bins': TD = lowest k bins, TI = highest k bins (k per species); 'quartiles' / 'fixed' as before. cut_lo / cut_hi = the index at the class boundaries."""
    L = L.copy(); g = S['gate']; r = S['rule']
    keep = np.ones(len(L), bool) if g is None else (L.wmax >= g[1]).to_numpy() if g[0] == 'wmax' else (L.p_shuffle < g[1]).to_numpy()
    L['kept'] = keep; L['cls'] = 'out'; L['bin'] = -1; v = L[S['index']]
    for (name, seed, h), d in L[keep].groupby(['dataset', 'seed', 'half']):
        x = v[d.index]; nb = S['n_bins'][name]
        b = pd.qcut(x.rank(method='first'), nb, labels=False).astype(int) + 1; L.loc[d.index, 'bin'] = b      # equal-count bins, 1 = lowest index
        if r[0] == 'bins':
            k = r[1][name]; cls = np.where(b > nb - k, 'TI', np.where(b <= k, 'TD', 'Int')); lo, hi = x[b <= k].max(), x[b > nb - k].min()
        else:
            lo, hi = (x.quantile(r[1]), x.quantile(1 - r[2])) if r[0] == 'quartiles' else (r[1], r[2]); cls = np.where(x >= hi, 'TI', np.where(x <= lo, 'TD', 'Int'))
        L.loc[d.index, 'cls'] = cls; L.loc[d.index, 'cut_lo'] = lo; L.loc[d.index, 'cut_hi'] = hi
    return L

def label_summary(L, S):
    """Per (dataset, half 'all'): counts, cuts, and what the TD tail is made of (best-task accuracy >= 0.55 in both / one / neither task)."""
    rows = []
    for name, d in L[L.half == 'all'].groupby('dataset', sort=False):
        td = d[d.cls == 'TD']; t1, t2 = td.w1 >= .55, td.w2 >= .55
        rows.append(dict(dataset=SHORT[name], n_neurons=len(d), gated_out=int((d.cls == 'out').sum()), n_TI=int((d.cls == 'TI').sum()), n_Int=int((d.cls == 'Int').sum()), n_TD=len(td),
                         TD_cut=round(float(td.cut_lo.iloc[0]), 3) if len(td) else np.nan, TI_cut=round(float(d.cut_hi.dropna().iloc[0]), 3) if d.cut_hi.notna().any() else np.nan,
                         TD_tuned_both=round(float((t1 & t2).mean()), 2), TD_tuned_one=round(float((t1 ^ t2).mean()), 2), TD_tuned_neither=round(float((~t1 & ~t2).mean()), 2),
                         TD_mean_wmax=round(float(td.wmax.mean()), 3), TI_mean_wmax=round(float(d[d.cls == 'TI'].wmax.mean()), 3)))
    return pd.DataFrame(rows)

def label_reliability(L, S):
    """How well the classes reproduce between the two halves of the same split: share of half-A TD (TI) neurons that are TD (TI)
    on half B (chance = the class proportion), and the rank correlation of the index between halves. Mean over splits."""
    rows = []
    for (name, seed), d in L[L.seed >= 0].groupby(['dataset', 'seed']):
        A = d[d.half == 'A'].set_index(['sid', 'col']); B = d[d.half == 'B'].set_index(['sid', 'col']); ix = A.index.intersection(B.index)
        A, B = A.loc[ix], B.loc[ix]; r = spearmanr(A[S['index']], B[S['index']]).correlation
        rows.append(dict(dataset=SHORT[name], seed=seed, rho_index=r, TD_agree=float((B.cls[A.cls == 'TD'] == 'TD').mean()), TI_agree=float((B.cls[A.cls == 'TI'] == 'TI').mean()),
                         chance_TD=float((A.cls == 'TD').mean()), chance_TI=float((A.cls == 'TI').mean())))
    return pd.DataFrame(rows).groupby('dataset', sort=False).mean(numeric_only=True).drop(columns='seed').round(3).reset_index()

# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 4. the population decoder  (Fig4 `cd_decode`, with the Fig2 axis option and per-task / per-direction outputs)
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
def cd_fit(Xt, yt, axis, scale=None):
    """Coding direction (unit norm) + midpoint threshold from training trials. None if the two classes coincide.
    scale='train' (norm 'zsrc'): z-score every neuron with the mean and SD of these training trials only, fit there, and return the
    rule in the units of Xt (weights w / sd, threshold shifted by (mu / sd) . w), so it applies unchanged to any later trials."""
    if scale == 'train':
        mu, sd = Xt.mean(0), Xt.std(0); sd = np.where(sd > 0, sd, 1.0); r = cd_fit((Xt - mu) / sd, yt, axis)
        return None if r is None else (r[0] / sd, r[1] + (mu / sd) @ r[0])
    A0, A1 = Xt[yt == 0], Xt[yt == 1]; w = A1.mean(0) - A0.mean(0)
    if axis == 'dprime':
        with np.errstate(divide='ignore', invalid='ignore'): w = w / np.sqrt(A0.var(0) + A1.var(0))
        w = np.where(np.isfinite(w), w, 0.0)
    n = np.linalg.norm(w)
    if n == 0: return None
    w = w / n; p = Xt @ w; return w, .5 * (p[yt == 1].mean() + p[yt == 0].mean())

def cd_decode(X, y, ctx, S, seed=42, min_per=None, proj=False):
    """Within each task (5-fold, stratified) and across tasks (train one, test the other), both directions.
    Returns within_1, within_2, within_cd (mean), across_12, across_21, across_cd (mean), cos_cd; with proj=True also the
    threshold-centred projections (within: held-out folds; across: frozen rule of the other task), in train-SD units."""
    min_per = MIN_PER if min_per is None else min_per; axis = S['axis']; Xs, ys = {}, {}
    sc_ = 'train' if S['norm'] == 'zsrc' else None          # zsrc: X arrives raw; every rule standardises on its own training trials
    for c in (1, 2):
        m = ctx == c; yy = y[m]
        if len(np.unique(yy)) < 2 or np.bincount(yy).min() < min_per: return None
        Xs[c], ys[c] = X[m], yy
    if S['metric'] == 'balanced':
        score = lambda mdl, Xe, ye: float(np.mean([((Xe[ye == k] @ mdl[0] > mdl[1]).astype(int) == k).mean() for k in (0, 1)]))
    else:
        score = lambda mdl, Xe, ye: float(((Xe @ mdl[0] > mdl[1]).astype(int) == ye).mean())
    out, P = {}, {'within': ([], []), 'across': ([], [])}
    full = {c: cd_fit(Xs[c], ys[c], axis, sc_) for c in (1, 2)}
    if full[1] is None or full[2] is None: return None
    for c in (1, 2):
        acc, pin = [], np.full(len(ys[c]), np.nan)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xs[c], ys[c]):
            mdl = cd_fit(Xs[c][tr], ys[c][tr], axis, sc_)
            if mdl is None: continue
            acc.append(score(mdl, Xs[c][te], ys[c][te])); pin[te] = Xs[c][te] @ mdl[0] - mdl[1]
        if not acc: return None
        out[f'within_{c}'] = float(np.mean(acc))
        if proj:
            sc = (Xs[c] @ full[c][0]).std() or 1.0; o = 3 - c
            P['within'][0].append(pin / sc); P['within'][1].append(ys[c])
            P['across'][0].append((Xs[o] @ full[c][0] - full[c][1]) / sc); P['across'][1].append(ys[o])
    out['across_12'], out['across_21'] = score(full[1], Xs[2], ys[2]), score(full[2], Xs[1], ys[1])
    out['within_cd'] = .5 * (out['within_1'] + out['within_2']); out['across_cd'] = .5 * (out['across_12'] + out['across_21']); out['cos_cd'] = float(full[1][0] @ full[2][0]) if sc_ is None else float(full[1][0] @ full[2][0] / (np.linalg.norm(full[1][0]) * np.linalg.norm(full[2][0])))
    if proj: out['proj'] = {k: (np.concatenate(v[0]), np.concatenate(v[1])) for k, v in P.items()}
    return out

def prep_X(e, m, S):
    # 'zctx': z-score each task with its own mean / SD (all trials of that task in the decoding half); 'raw' and 'zsrc': activity as
    # stored ('zsrc' standardises inside cd_fit with the training trials of the source task only, and never recentres the target task)
    X = e['X'][m]; return zctx(X, e['ctx'][m]) if S['norm'] == 'zctx' else np.asarray(X, float)

def mean_res(accs):
    accs = [a for a in accs if a is not None]
    return {k: float(np.mean([a[k] for a in accs])) for k in accs[0] if k != 'proj'} if accs else None

def run_cached(job, name, S, L, keys=DEC_KEYS, verbose=True):
    """Run `job(dataset, sid, seed, session entry, session index, that session's label rows, S)` over every session and split in
    parallel; cache the rows under the settings hash."""
    assert S['window'] == INIT_WINDOW, f"settings window {S['window']!r} but the session matrices were loaded with init(window={INIT_WINDOW!r})"
    f = cache_path(S, name, keys)
    if os.path.exists(f): return pd.read_csv(f)
    t0 = time.time(); jobs = [(n, s, sd, SESS_OF[n][s], SID_IX[n][s], L[(L.dataset == n) & (L.sid == s) & (L.seed == sd)], S) for n in SESS_OF for s in SESS_OF[n] for sd in range(S['splits'])]
    out = Parallel(n_jobs=N_JOBS)(delayed(job)(*j) for j in jobs)
    T = pd.DataFrame([r for rows in out for r in rows]); T.to_csv(f, index=False)
    if verbose: print(f'{name}: {len(T):,} rows in {time.time() - t0:.0f} s -> {f}')
    return T

def split_setup(e, seed, Ls, S):
    """For both directions of one split: (dir, ti, td, group, X_decode, y_decode, ctx_decode, X_raw_decode). Labels from one half, trials of the other.
    `group` = the neurons that passed the gate (what 'random' draws from).
    Optional e['decode_mask'] (bool per trial): the readout half keeps only these trials (the halves themselves, and so the labels, are
    unchanged) -- e.g. one pursuit step direction (reviewer checks, Stage 3). Absent = every trial, as in the paper."""
    A, B = make_halves(e['y'], e['ctx'], seed=seed, mode=S['halves'])
    for lh, dh in (('A', 'B'), ('B', 'A')):
        cl = Ls[Ls.half == lh].set_index('col').cls; g = np.array([c for c in e['group'] if cl.get(c, 'out') != 'out'], int)
        ti = np.array([c for c in g if cl.get(c) == 'TI'], int); td = np.array([c for c in g if cl.get(c) == 'TD'], int); m = A if dh == 'A' else B
        if 'decode_mask' in e: m = m & e['decode_mask']
        yield f'{lh}>{dh}', ti, td, g, prep_X(e, m, S), e['y'][m], e['ctx'][m], e['X'][m]

def add_animal(T):
    T['animal'] = [SESS_OF[n][s]['animal'] for n, s in zip(T.dataset, T.sid)]; return T

# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 5. section 2: all choice neurons, within vs across  (Fig2 g / h / e-f style, on the sandbox decoder)
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
def _all_job(name, sid, e, six, S):
    g = np.asarray(e['group'], int); m = np.ones(len(e['y']), bool)
    if len(g) < S['min_units']: return [], None
    X, y, ctx = prep_X(e, m, S)[:, g], e['y'], e['ctx']; r = cd_decode(X, y, ctx, S, proj=True)
    if r is None: return [], None
    proj = r.pop('proj'); rng = np.random.default_rng(six); cw, ca, cs = [], [], []
    for _ in range(S['align_reps']):                                                     # Fig2 cell 15 `pg_alignment`: split-half cosines
        h = {}
        for c in (1, 2):
            idx = np.flatnonzero(ctx == c); a, b = [], []
            for v in (0, 1):
                ii = rng.permutation(idx[y[idx] == v]); a.append(ii[: len(ii) // 2]); b.append(ii[len(ii) // 2:])
            h[c] = (np.concatenate(a), np.concatenate(b))
        w = {(c, k): cd_fit(X[h[c][k]], y[h[c][k]], S['axis']) for c in (1, 2) for k in (0, 1)}
        if any(v is None for v in w.values()): continue
        cw.append(.5 * (w[1, 0][0] @ w[1, 1][0] + w[2, 0][0] @ w[2, 1][0])); ca.append(.5 * (w[1, 0][0] @ w[2, 0][0] + w[1, 1][0] @ w[2, 1][0]))
        m2 = ctx == 2; ys = y.copy(); ys[m2] = rng.permutation(y[m2]); ws = cd_fit(X[m2], ys[m2], S['axis'])
        if ws is not None: cs.append(cd_fit(X[ctx == 1], y[ctx == 1], S['axis'])[0] @ ws[0])
    row = dict(dataset=name, sid=sid, n_neurons=len(g), n_trials=len(y), **r, cos_within=float(np.mean(cw)), cos_across=float(np.mean(ca)), cos_shuffle=float(np.mean(cs)))
    return [row], dict(dataset=name, sid=sid, proj=proj)

def all_neurons(S):
    """Session table (within / across accuracy, cosines) + pooled projections for the histograms. The projections are not cached."""
    out = Parallel(n_jobs=N_JOBS)(delayed(_all_job)(n, s, SESS_OF[n][s], SID_IX[n][s], S) for n in SESS_OF for s in SESS_OF[n])
    T = add_animal(pd.DataFrame([r for rows, _ in out for r in rows])); T.to_csv(cache_path(S, 's2_all_neurons', DEC_KEYS), index=False)
    PR = {name: {k: (np.concatenate([p['proj'][k][0] for p in [q for _, q in out if q and q['dataset'] == name]]), np.concatenate([p['proj'][k][1] for p in [q for _, q in out if q and q['dataset'] == name]])) for k in ('within', 'across')} for name in SESS_OF}
    return T, PR

# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 6. section 4: session heterogeneity vs % TI / % TD  (Fig3 cells 21-23, non-circular design A; plus the plain session dial)
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
def _nc_job(name, sid, seed, e, six, Ls, S):
    rows = []; rng = np.random.default_rng([3, seed, six])
    for d, ti, td, g, Xd, yd, cd, _ in split_setup(e, seed, Ls, S):
        if len(g) < S['min_units']: continue
        def add(design, pct_ti, pct_td, draws, split=-1):
            res = mean_res([cd_decode(Xd[:, np.asarray(c, int)], yd, cd, S, seed=42 + i) for i, c in enumerate(draws)])
            if res is not None: rows.append(dict(dataset=name, sid=sid, seed=seed, dir=d, design=design, split=split, pct_TI=pct_ti, pct_TD=pct_td, n_units=len(draws[0]), **res))
        add('session', 100 * len(ti) / len(g), 100 * len(td) / len(g), [g])                       # the plain dial: % of the session's neurons, decode with all of them
        if len(g) < 2 * S['min_units']: continue
        for s in range(S['nc_splits']):                                                             # non-circular: count on one half of the neurons, decode with the other
            perm = rng.permutation(g); P, Q = perm[: len(g) // 2], perm[len(g) // 2:]
            for pc, dc in ((P, Q), (Q, P)): add('neuron_split', 100 * np.isin(pc, ti).mean(), 100 * np.isin(pc, td).mean(), [dc], split=s)
    return rows

def heterogeneity(L, S):
    T = run_cached(_nc_job, 's4_heterogeneity', S, L)
    D = T.groupby(['dataset', 'sid', 'design'], as_index=False).agg(pct_TI=('pct_TI', 'mean'), pct_TD=('pct_TD', 'mean'), within_cd=('within_cd', 'mean'), across_cd=('across_cd', 'mean'), cos_cd=('cos_cd', 'mean'), n_units=('n_units', 'mean'))
    return add_animal(D)

# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 7. sections 5, 6: TI-only / random / TD-only populations and the 10-neuron sweep  (Fig4 cells 6, 8)
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
def _three_job(name, sid, seed, e, six, Ls, S):
    rows = []
    for d, ti, td, g, Xd, yd, cd, _ in split_setup(e, seed, Ls, S):
        n = min(len(ti), len(td))
        if n < S['min_units']: continue
        rng = np.random.default_rng([1, seed, six])
        pops = {'TI': [ti if len(ti) == n else rng.choice(ti, n, replace=False) for _ in range(S['draws_cls'])], 'TD': [td if len(td) == n else rng.choice(td, n, replace=False) for _ in range(S['draws_cls'])],
                'random': [rng.choice(g, n, replace=False) for _ in range(S['draws_cls'])]}
        if S['match'] == 'wmax5':          # strength-matched random: same quintile histogram of best-task accuracy as each TI / TD draw (own rng: the draws above are unchanged)
            rng2 = np.random.default_rng([8, seed, six]); w = Ls[Ls.half == d[0]].set_index('col').wmax.reindex(g)
            q = pd.Series(pd.qcut(w.rank(method='first'), 5, labels=False).to_numpy(), index=g)
            match = lambda draw: np.concatenate([rng2.choice(g[q.to_numpy() == k], int((q[draw] == k).sum()), replace=False) for k in range(5)])
            pops['random_mTI'] = [match(c) for c in pops['TI']]; pops['random_mTD'] = [match(c) for c in pops['TD']]
        for pop, draws in pops.items():
            res = mean_res([cd_decode(Xd[:, c], yd, cd, S, seed=42 + i) for i, c in enumerate(draws)])
            if res:
                r = dict(dataset=name, sid=sid, seed=seed, dir=d, pop=pop, n_units=n, **res)
                if S['match'] == 'wmax5': r['wmax_mean'] = float(Ls[Ls.half == d[0]].set_index('col').wmax.reindex(np.concatenate(draws)).mean())
                rows.append(r)
    return rows

def three_point(L, S):
    T = run_cached(_three_job, 's5_three_point', S, L)
    C = T.groupby(['dataset', 'sid', 'pop'], as_index=False).agg(within_cd=('within_cd', 'mean'), across_cd=('across_cd', 'mean'), within_1=('within_1', 'mean'), within_2=('within_2', 'mean'), cos_cd=('cos_cd', 'mean'), n_units=('n_units', 'mean'))
    return add_animal(C)

def three_point_stats(C):
    rows = []
    for name, d in C.groupby('dataset', sort=False):
        W = d.pivot(index='sid', columns='pop', values=['across_cd', 'within_cd']).dropna()
        for ycol in ('across_cd', 'within_cd'):
            w = W[ycol]; rows.append(dict(dataset=SHORT[name], y=ycol, n=len(w), TD=w.TD.mean(), random=w.random.mean(), TI=w.TI.mean(), d_TI_random=(w.TI - w.random).mean(), p_TI_random=wsr(w.TI, w.random),
                                          d_TD_random=(w.TD - w.random).mean(), p_TD_random=wsr(w.TD, w.random), p_TI_TD=wsr(w.TI, w.TD)))
    return pd.DataFrame(rows)

def _pref_job(name, sid, seed, e, six, Ls, S):
    """TD-only decoder in the preferred vs the non-preferred task (Fig. S4 d, j). Each TD neuron's preferred task is set on the LABEL
    half: the task with the higher cross-validated single-neuron choice accuracy (w1 / w2, the values behind its index; ties -> the
    larger |d'|). On the DECODE half, all TD neurons that prefer task c form one population, scored within c (preferred) and within
    the other task (non-preferred). Same session rule as the three-point panels: >= min_units TI and TD neurons on the label half."""
    rows = []; A, B = make_halves(e['y'], e['ctx'], seed=seed, mode=S['halves'])
    def dprime(X, y):
        a, b = X[y == 1], X[y == 0]; s = np.sqrt(.5 * (a.var(0) + b.var(0))); s[s == 0] = np.inf
        return np.abs(a.mean(0) - b.mean(0)) / s
    for d, ti, td, g, Xd, yd, cd, _ in split_setup(e, seed, Ls, S):
        if min(len(ti), len(td)) < S['min_units']: continue
        lab = Ls[Ls.half == d[0]].set_index('col'); w1, w2 = lab.w1.reindex(td).to_numpy(), lab.w2.reindex(td).to_numpy()
        m = A if d[0] == 'A' else B; X = np.asarray(e['X'][m][:, td], float); c_, y_ = e['ctx'][m], e['y'][m]
        d1, d2 = dprime(X[c_ == 1], y_[c_ == 1]), dprime(X[c_ == 2], y_[c_ == 2])
        pref = np.where(w1 == w2, np.where(d1 >= d2, 1, 2), np.where(w1 > w2, 1, 2))
        for c in (1, 2):
            cols = td[pref == c]
            if len(cols) < 1: continue
            r = cd_decode(Xd[:, cols], yd, cd, S, seed=42)
            if r: rows.append(dict(dataset=name, sid=sid, seed=seed, dir=d, task=c, n_units=len(cols), n_td=len(td), w_pref=r[f'within_{c}'], w_non=r[f'within_{3 - c}']))
    return rows

def td_pref_task(L, S):
    T = run_cached(_pref_job, 's5b_td_pref_task', S, L)
    P = T.groupby(['dataset', 'sid'], as_index=False).agg(w_pref=('w_pref', 'mean'), w_non=('w_non', 'mean'), n_units=('n_units', 'mean'), share_task1=('task', lambda t: float((t == 1).mean())))
    return add_animal(P)

def common_sessions(C):
    """The sessions that enter the three-point panels (TD-only, random and TI-only all decodable), per dataset: the one session set
    used in every decoding panel of Figures 4 and S4."""
    return {name: set(d.pivot(index='sid', columns='pop', values=['within_cd', 'across_cd']).dropna().index) for name, d in C.groupby('dataset', sort=False)}

N_SWEEP = 10; SWEEP_K = np.arange(0, N_SWEEP + 1, 2)

def _sweep_job(name, sid, seed, e, six, Ls, S):
    rows = []
    for d, ti, td, g, Xd, yd, cd, _ in split_setup(e, seed, Ls, S):
        rng = np.random.default_rng([2, seed, six])
        for cls, pool in (('TI', ti), ('TD', td)):
            rest = np.setdiff1d(g, pool)
            for k in SWEEP_K:
                if len(pool) < k or len(rest) < N_SWEEP - k: continue
                draws = [np.concatenate([rng.choice(pool, k, replace=False), rng.choice(rest, N_SWEEP - k, replace=False)]) for _ in range(S['draws_cls'])]
                res = mean_res([cd_decode(Xd[:, c], yd, cd, S, seed=42 + i) for i, c in enumerate(draws)])
                if res: rows.append(dict(dataset=name, sid=sid, seed=seed, dir=d, cls=cls, k=int(k), pct=100 * k / N_SWEEP, **res))
    return rows

def sweep(L, S):
    T = run_cached(_sweep_job, 's6_sweep', S, L)
    W = T.groupby(['dataset', 'sid', 'cls', 'pct'], as_index=False).agg(within_cd=('within_cd', 'mean'), across_cd=('across_cd', 'mean'), cos_cd=('cos_cd', 'mean'))
    return add_animal(W)

def sweep_slopes(W, min_levels=3):
    rows = []
    for (name, sid, cls), g in W.groupby(['dataset', 'sid', 'cls']):
        if len(g) < min_levels: continue
        rows.append(dict(dataset=name, sid=sid, cls=cls, n_levels=len(g), pct_max=g.pct.max(), slope_across=10 * linregress(g.pct, g.across_cd).slope, slope_within=10 * linregress(g.pct, g.within_cd).slope))
    return pd.DataFrame(rows)

def sweep_stats(SL):
    rows = []
    for (name, cls), g in SL.groupby(['dataset', 'cls'], sort=False):
        rows.append(dict(dataset=SHORT[name], cls=cls, n=len(g), n_full_range=int((g.pct_max == 100).sum()), slope_across=g.slope_across.mean(), sem_across=g.slope_across.sem(), p_across=wsr(g.slope_across),
                         slope_within=g.slope_within.mean(), sem_within=g.slope_within.sem(), p_within=wsr(g.slope_within)))
    return pd.DataFrame(rows)

# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 8. XOR and task identity  (Fig7 cell 3: the dichotomy decoder on balanced draws of the four conditions)
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
DICH = {'xor': np.array([-1, 1, 1, -1]), 'task': np.array([-1, -1, 1, 1])}      # class of T1-L, T1-R, T2-L, T2-R

def zpool(X):
    Z = np.array(X, float, copy=True); mu = Z.mean(0); sd = Z.std(0); sd[sd == 0] = 1.0; return (Z - mu) / sd

def balanced_draw(cond, m, rng): return np.stack([rng.permutation(np.flatnonzero(cond == k))[:m] for k in range(4)])

def fit_test(Xtr, Xte, sign):
    mu = Xtr.mean(1); mu1, mu0 = mu[sign > 0].mean(0), mu[sign < 0].mean(0); w = mu1 - mu0; nrm = np.linalg.norm(w)
    if nrm == 0: return np.nan
    w = w / nrm; hit = Xte @ w > .5 * (w @ mu1 + w @ mu0); return .5 * (hit[sign > 0].mean() + (~hit[sign < 0]).mean())

def dichotomy_cv(Xb, sign, n_folds=5):
    fold = np.arange(Xb.shape[1]) % n_folds; return float(np.nanmean([fit_test(Xb[:, fold != f], Xb[:, fold == f], sign) for f in range(n_folds)]))

def _xor_job(name, sid, seed, e, six, Ls, S):
    """Section 7: XOR and task from size-matched TI-only / random / TD-only populations (same draws as section 5)."""
    rows = []
    for d, ti, td, g, Xd, yd, cd, Xraw in split_setup(e, seed, Ls, S):
        n = min(len(ti), len(td)); cond = 2 * (cd - 1) + yd; n_min = int(np.bincount(cond, minlength=4).min())
        if n < S['min_units'] or n_min < MIN_PER: continue
        rng = np.random.default_rng([4, seed, six]); Zp = zpool(Xraw)
        pops = {'TI': [ti if len(ti) == n else rng.choice(ti, n, replace=False) for _ in range(S['draws_cls'])], 'TD': [td if len(td) == n else rng.choice(td, n, replace=False) for _ in range(S['draws_cls'])],
                'random': [rng.choice(g, n, replace=False) for _ in range(S['draws_cls'])]}
        for pop, draws in pops.items():
            acc = {k: [] for k in DICH}
            for i, c in enumerate(draws):
                for _ in range(max(1, S['draws_lesion'] // S['draws_cls'])):
                    Xb = Zp[balanced_draw(cond, n_min, rng)][:, :, c]
                    for k, s in DICH.items(): acc[k].append(dichotomy_cv(Xb, s))
            rows.append(dict(dataset=name, sid=sid, seed=seed, dir=d, pop=pop, n_units=n, trials_per_condition=n_min, xor=float(np.nanmean(acc['xor'])), task=float(np.nanmean(acc['task']))))
    return rows

def xor_task(L, S):
    T = run_cached(_xor_job, 's7_xor_task', S, L)
    return add_animal(T.groupby(['dataset', 'sid', 'pop'], as_index=False).agg(xor=('xor', 'mean'), task=('task', 'mean'), n_units=('n_units', 'mean')))

# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 9. section 8: lesions of the whole choice population  (Fig7 cells 3, 5, 7)
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
def lesion_sets(cls, rng, n_draws, min_units=MIN_UNITS):
    pos = np.arange(len(cls)); pools = {k: np.flatnonzero(cls == k) for k in ('TI', 'TD', 'Int')}
    drop = lambda pool, k: np.stack([np.setdiff1d(pos, rng.choice(pool, k, replace=False)) for _ in range(n_draws)]); sets = {'all': pos[None]}
    for c in ('TI', 'TD'):
        k = len(pools[c])
        if k < 1 or len(pos) - k < min_units: continue
        sets[f'-{c}'] = np.setdiff1d(pos, pools[c])[None]; sets[f'-rand_{c}'] = drop(pos, k)
        if len(pools['Int']) >= k: sets[f'-Int_{c}'] = drop(pools['Int'], k)
    return sets

def _lesion_job(name, sid, seed, e, six, Ls, S):
    rows = []; A, B = make_halves(e['y'], e['ctx'], seed=seed, mode=S['halves'])
    for di, (lh, dh) in enumerate((('A', 'B'), ('B', 'A'))):
        cl = Ls[Ls.half == lh].set_index('col').cls; g = np.array([c for c in e['group'] if cl.get(c, 'out') != 'out'], int)
        if len(g) < 2 * S['min_units']: continue
        cls = cl.reindex(g).to_numpy(); m = A if dh == 'A' else B; y, ctx = e['y'][m], e['ctx'][m]; cond = 2 * (ctx - 1) + y; n_min = int(np.bincount(cond, minlength=4).min())
        if n_min < MIN_PER: continue
        X = e['X'][m][:, g]; Zc, Zp = (zctx(X, ctx) if S['norm'] == 'zctx' else np.asarray(X, float)), zpool(X); rng = np.random.default_rng([5, seed, di, six])
        for lesion, cols in lesion_sets(cls, rng, S['draws_lesion'], S['min_units']).items():
            ch = mean_res([cd_decode(Zc[:, c], y, ctx, S, seed=42 + i) for i, c in enumerate(cols)])
            if ch is None: continue
            acc = {k: [] for k in DICH}
            for i in range(S['draws_lesion']):
                Xb = Zp[balanced_draw(cond, n_min, rng)][:, :, cols[i % len(cols)]]
                for k, s in DICH.items(): acc[k].append(dichotomy_cv(Xb, s))
            rows.append(dict(dataset=name, sid=sid, seed=seed, dir=f'{lh}>{dh}', lesion=lesion, n_group=len(g), n_removed=len(g) - cols.shape[1], n_TI=int((cls == 'TI').sum()), n_Int=int((cls == 'Int').sum()), n_TD=int((cls == 'TD').sum()),
                             within=ch['within_cd'], across=ch['across_cd'], xor=float(np.nanmean(acc['xor'])), task=float(np.nanmean(acc['task']))))
    return rows

VARS = ('within', 'across', 'xor', 'task'); CONTROL = {'-TI': '-rand_TI', '-TD': '-rand_TD', '-Int_TI': '-rand_TI', '-Int_TD': '-rand_TD'}
LESIONS = {'random': ('-rand_TI', '-rand_TD'), 'TI': ('-TI',), 'Int': ('-Int_TI', '-Int_TD'), 'TD': ('-TD',)}

def lesions(L, S):
    T = run_cached(_lesion_job, 's8_lesions', S, L); return lesion_session_table(T)

def lesion_session_table(T, variables=VARS):
    """Fig7 `session_table`: mean over split x direction; d_all_* = after lesion − whole population; d_rand_* = after lesion − its size-matched random lesion."""
    key = ['dataset', 'sid', 'seed', 'dir']; T = T.copy(); vars = list(variables)
    A = T[T.lesion == 'all'][key + vars].rename(columns={v: 'all_' + v for v in vars})
    C = T[T.lesion.isin(set(CONTROL.values()))][key + ['lesion'] + vars].rename(columns={v: 'ctrl_' + v for v in vars} | {'lesion': 'control'}); T['control'] = T.lesion.map(CONTROL)
    T = T.merge(A, on=key, how='left').merge(C, on=key + ['control'], how='left')
    for v in vars: T['d_all_' + v] = T[v] - T['all_' + v]; T['d_rand_' + v] = T[v] - T['ctrl_' + v]
    num = [p + v for v in vars for p in ('', 'd_all_', 'd_rand_')] + ['n_group', 'n_removed', 'n_TI', 'n_Int', 'n_TD']
    return add_animal(T.groupby(['dataset', 'sid', 'lesion'], as_index=False, sort=False).agg(n_rows=('seed', 'size'), **{c: (c, 'mean') for c in num}))

def lesion_values(St, name, var, kind=''):
    W = St[St.dataset == name].pivot(index='sid', columns='lesion', values=kind + var); V = pd.DataFrame({k: W.reindex(columns=list(sets)).mean(1) for k, sets in LESIONS.items()})
    if kind == '': V.insert(0, 'all', W['all'])
    return V[W[['-TI', '-TD']].notna().all(1)]

LES_LABEL = {'all': 'all', 'random': '− random', 'TI': '− TI', 'Int': '− Int', 'TD': '− TD'}; LES_ORDER = ('random', 'TI', 'Int', 'TD')
PANELS = (('within', 'within', False), ('across', 'across', True), ('xor', 'XOR', True), ('task', 'task', True))   # (variable, label, filled marker) — also used by the notebook's plots

def lesion_stats(St):
    rows = []
    for name in SESS_OF:
        for v, lab, _ in PANELS:
            A, D, R = lesion_values(St, name, v), lesion_values(St, name, v, 'd_all_'), lesion_values(St, name, v, 'd_rand_')
            for k in LES_ORDER:
                d = D[k].dropna(); r = dict(species=SHORT[name], variable=lab, lesion=LES_LABEL[k], n_sessions=len(d), acc_all=A['all'][d.index].mean(), acc_lesion=A[k][d.index].mean(), change=d.mean(), change_sem=d.sem())
                if k != 'random': c = R[k].dropna(); r.update(vs_random=c.mean(), vs_random_sem=c.sem(), p=wsr(c), stars=stars(wsr(c)), sessions_below_random=f'{int((c < 0).sum())}/{len(c)}')
                rows.append(r)
    return pd.DataFrame(rows)

# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# 10. section 9: decode every variable from neurons of one index bin  (equal-count bins, fixed neurons per bin)
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════

def _bin_job(name, sid, seed, e, six, Ls, S):
    rows = []; A, B = make_halves(e['y'], e['ctx'], seed=seed, mode=S['halves']); k = S['n_per_bin'][name]; nb = S['n_bins'][name]
    for lh, dh in (('A', 'B'), ('B', 'A')):
        lab = Ls[Ls.half == lh].set_index('col'); g = np.array([c for c in e['group'] if lab.cls.get(c, 'out') != 'out'], int)
        m = A if dh == 'A' else B; y, ctx = e['y'][m], e['ctx'][m]; cond = 2 * (ctx - 1) + y; n_min = int(np.bincount(cond, minlength=4).min())
        if n_min < MIN_PER or len(g) < k: continue
        Zc, Zp = prep_X(e, m, S), zpool(e['X'][m]); rng = np.random.default_rng([6, seed, six]); bins = lab.bin.reindex(g).to_numpy()
        pools = {b: g[bins == b] for b in range(1, nb + 1)}; pools[0] = g                                   # bin 0 = random from the whole gated population
        for b, pool in pools.items():
            if len(pool) < k: continue
            draws = [rng.choice(pool, k, replace=False) for _ in range(S['draws_cls'])]
            ch = mean_res([cd_decode(Zc[:, c], y, ctx, S, seed=42 + i) for i, c in enumerate(draws)])
            if ch is None: continue
            acc = {v: [] for v in DICH}
            for c in draws:
                for _ in range(max(1, S['draws_lesion'] // S['draws_cls'])):
                    Xb = Zp[balanced_draw(cond, n_min, rng)][:, :, c]
                    for v, sgn in DICH.items(): acc[v].append(dichotomy_cv(Xb, sgn))
            rows.append(dict(dataset=name, sid=sid, seed=seed, dir=f'{lh}>{dh}', bin=b, n_units=k, n_in_bin=len(pool), index_mean=float(lab.loc[pool, S['index']].mean()),
                             within=ch['within_cd'], across=ch['across_cd'], xor=float(np.nanmean(acc['xor'])), task=float(np.nanmean(acc['task']))))
    return rows

def index_bins(L, S):
    """Session table: within / across / XOR / task from S['n_per_bin'] neurons drawn from each index bin of the label table (bin 0 = random
    from the whole gated population), labels from one half, decoding on the other."""
    T = run_cached(_bin_job, 's9_bins_' + '_'.join(f'{tag_of(n)}x{S["n_per_bin"][n]}' for n in SESS_OF), S, L)
    B = T.groupby(['dataset', 'sid', 'bin'], as_index=False).agg(within=('within', 'mean'), across=('across', 'mean'), xor=('xor', 'mean'), task=('task', 'mean'), index_mean=('index_mean', 'mean'), n_in_bin=('n_in_bin', 'mean'), n_rows=('seed', 'size'))
    return add_animal(B)

def bin_neuron_table(L, S):
    """What the neurons in each bin look like (all trials): mean index, best-task accuracy, share tuned (>= 0.55) in both / one / neither task."""
    d = L[(L.half == 'all') & (L.bin > 0)].copy(); d['cls_'] = d.cls; d['both'] = (d.w1 >= .55) & (d.w2 >= .55); d['one'] = (d.w1 >= .55) ^ (d.w2 >= .55); d['neither'] = (d.w1 < .55) & (d.w2 < .55)
    T = d.groupby(['dataset', 'bin']).agg(cls=('cls', lambda c: '/'.join(sorted(set(c)))), n=('col', 'size'), index_mean=(S['index'], 'mean'), index_lo=(S['index'], 'min'), index_hi=(S['index'], 'max'), wmax=('wmax', 'mean'), tuned_both=('both', 'mean'), tuned_one=('one', 'mean'), tuned_neither=('neither', 'mean')).reset_index()
    T['dataset'] = T.dataset.map(SHORT); return T.round(3)

def bin_stats(B, variables=('within', 'across', 'xor', 'task'), min_bins=4):
    """Per session: Spearman correlation of each variable with the bin (bins only, sessions with >= min_bins bins); Wilcoxon over sessions.
    Also the mean over sessions in the lowest and highest bin and for the random reference."""
    rows = []
    for name, d in B.groupby('dataset', sort=False):
        nb = int(d.bin.max()); rand = d[d.bin == 0].set_index('sid')
        for v in variables:
            rho = [spearmanr(g.bin, g[v]).correlation for _, g in d[d.bin > 0].groupby('sid') if len(g) >= min_bins and g[v].std() > 0]
            lo, hi = d[d.bin == 1][v], d[d.bin == nb][v]
            rows.append(dict(dataset=SHORT[name], variable=v, n_sessions_rho=len(rho), rho_mean=np.mean(rho), p_rho=wsr(rho), frac_rho_pos=np.mean(np.array(rho) > 0),
                             lowest_bin=lo.mean(), highest_bin=hi.mean(), random=rand[v].mean(), n_sessions_lowest=len(lo), n_sessions_highest=len(hi)))
    return pd.DataFrame(rows)
