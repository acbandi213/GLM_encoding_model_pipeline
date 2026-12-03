#!/usr/bin/env python3
"""Cross-species titration: does ONE function relate ensemble composition to cross-task transfer in mouse PPC and macaque FEF?

Groups: the GLM Choice class (mouse PPC, 8,187 neurons, 39 sessions) and the Direction class (macaque FEF, 1,123 QC-passed neurons, 26 sessions).
Ensembles of N neurons are drawn from a session's group so that their MEAN single-neuron snCCGP (measured on one trial half, the INDEX half)
covers as wide a range as the session allows; the same ensemble is then decoded on the OTHER trial half with the Figure-4 coding-direction
decoder (axis, threshold and sign frozen in the training context). x = mean index-half snCCGP, y = within / across / generalisation index.

Reused, not re-implemented: analysis/paper/setup_population.py is exec'd exactly as the notebooks `%run -i` it (loaders, make_halves, zctx/prep,
snccgp, cd_decode, colours, PANEL_SIZE, CACHE). comp_labels / comp_rng / comp_setup / sweep_job live only inside Fig4_composition.ipynb (cells a0d9f9f8,
70fbb4e6) and cannot be imported: comp_labels and comp_rng are copied VERBATIM below; comp_setup and sweep_job are re-expressed (session_arrays,
sweep_task) and validated against the notebook's cached tables (validate(): all_group rows; run_sweeps(): every cached quartile-TI sweep row).

Stages (python analysis/cross_species_titration.py [--stage ens|stats|sweep|all] [--quick] [--recompute] [--jobs N]):
  ens    ensemble table (cached in CACHE as parquet)                       item 1
  stats  curves + figures + mixed model + cross-fit + animals + area diff  items 2, 3, 4
  sweep  the %TI sweep with ONE absolute TI cut for both species           item 5
Outputs: figures/paper/Fig4/titration_*.svg / .csv ; analysis/README_cross_species_titration.md is written by hand from them.
"""
import os, sys, json, time, hashlib, argparse, warnings
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ.setdefault(_v, '1')
os.environ.setdefault('MPLBACKEND', 'Agg')

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..'))
_ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
_ap.add_argument('--stage', default='all', choices=['ens', 'stats', 'sweep', 'all']); _ap.add_argument('--quick', action='store_true', help='tiny smoke run (2 seeds, 12 ensembles); writes to a scratch tag, never to the real outputs')
_ap.add_argument('--recompute', action='store_true'); _ap.add_argument('--jobs', type=int, default=12); _ap.add_argument('--outdir', default=None)
ARGS = _ap.parse_args() if __name__ == '__main__' else _ap.parse_args([])

# ═══ 0. the paper's own setup (loaders, halves, decoder, colours) ═══════════════════════════════════════════════════════════════════
fig_dir = os.path.join(ROOT, 'figures', 'paper', 'Fig4') + '/'          # absolute, as in the notebooks; setup_population asserts it exists in the namespace
SETUP = os.path.join(ROOT, 'analysis', 'paper', 'setup_population.py')
_NS = {'fig_dir': fig_dir, '__file__': SETUP, '__name__': 'setup_population'}
exec(compile(open(SETUP).read(), SETUP, 'exec'), _NS)
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr, wilcoxon, mannwhitneyu, linregress
from joblib import Parallel, delayed
MOUSE, FEF, RES, CACHE, SESS_OF = (_NS[k] for k in ('MOUSE', 'FEF', 'RES', 'CACHE', 'SESS_OF'))
SP_COL, PANEL_SIZE, MK_MARK, wsr, pstr, _mean_res = (_NS[k] for k in ('SP_COL', 'PANEL_SIZE', 'MK_MARK', 'wsr', 'pstr', '_mean_res'))
make_halves, prep, snccgp, cd_decode = (_NS[k] for k in ('make_halves', 'prep', 'snccgp', 'cd_decode'))
PROP_TI, PROP_TD, MIN_PER = _NS['PROP_TI'], _NS['PROP_TD'], _NS['MIN_PER']

# ═══ 1. parameters — fixed before any titration result was looked at ════════════════════════════════════════════════════════════════
QUICK = ARGS.quick
N_LIST, N_PRIMARY = (5, 10, 15, 20), 10
N_UNI, N_WIN = (6, 6) if QUICK else (100, 100)   # per (session, split, direction, N): uniform-random draws + rank-window draws  (= 200 ensembles)
WIN_FACTOR = 1.5                                  # rank-window width = ceil(1.5 N) neurons of the index-sorted group
BIN_W, MIN_CELL, MIN_SESS = 0.05, 10, 5           # x bin (snCCGP); min ensembles in a session-bin cell; min sessions for a bin to be shown / fitted
WITHIN_MIN, X_REF = 0.55, 0.55                    # gen_index is NaN when within < 0.55; the mixed model's species effect is evaluated at x = X_REF
ABS_CUT_MOUSE, N_BOOT, RNG_TAG = 0.644, 2000, 20260921
COMP_NORM = 'zctx'                                # decoder normalisation (index stays raw, as in RES)
SPLITS = ([('interleaved', s) for s in range(2 if QUICK else 10)] + [('blocked', 0)])
COMP_DIRS = (('A', 'B'), ('B', 'A'))              # (index half, decode half)
DIRS = tuple(f'{a}>{b}' for a, b in COMP_DIRS)
SID_IX = {name: {sid: i for i, sid in enumerate(SESS)} for name, SESS in SESS_OF.items()}   # stable per-session RNG offset
TAG = {'Mouse PPC — choice': 'mouse', 'Macaque FEF — hemifield': 'fef'}; SPECIES = {'Mouse PPC — choice': 'mouse', 'Macaque FEF — hemifield': 'FEF'}
SPC = {'mouse': SP_COL['Mouse PPC — choice'], 'FEF': SP_COL['Macaque FEF — hemifield']}
OUT = ARGS.outdir or (os.path.join(ROOT, 'analysis', '_titration_quick') if QUICK else fig_dir.rstrip('/')); OUT = OUT.rstrip('/') + '/'; os.makedirs(OUT, exist_ok=True)
TAGQ = '_quick' if QUICK else ''
t_start = time.time()
def log(*a): print(f'[{time.time() - t_start:6.0f}s]', *a, flush=True)

# ═══ 2. helpers copied VERBATIM from Fig4_composition.ipynb (cell a0d9f9f8) ═══════════════════════════════════════════════════════════
def comp_labels(name, mode, seed):
    tag = 'mouse' if 'Mouse' in name else 'fef'
    f = os.path.join(CACHE, f'comp_labels_{tag}_{mode}_s{seed}.csv')
    if os.path.exists(f): return pd.read_csv(f)
    parts = []
    for sid, e in SESS_OF[name].items():
        A, B = make_halves(e['y'], e['ctx'], seed=seed, mode=mode)
        for h, m in (('A', A), ('B', B)):
            cc, ww = snccgp(e['X'][m][:, e['group']], e['y'][m], e['ctx'][m])
            parts.append(pd.DataFrame({'sid': sid, 'col': e['group'], 'half': h, 'snCCGP': cc, 'sn_within': ww}))
    L = pd.concat(parts, ignore_index=True); L = L[np.isfinite(L.snCCGP)].copy(); L['cls'] = 'Int'
    for h, g in L.groupby('half'):
        hi, lo = g.snCCGP.quantile(1 - PROP_TI), g.snCCGP.quantile(PROP_TD)
        L.loc[g.index, 'cls'] = np.where(g.snCCGP >= hi, 'TI', np.where(g.snCCGP <= lo, 'TD', 'Int'))
    L.to_csv(f, index=False); return L

def comp_rng(name, sid, seed, salt): return np.random.default_rng(1_000_003 * salt + 1_009 * seed + SID_IX[name][sid])

LABELS = {}
def get_labels(name, mode, seed):
    if (name, mode, seed) not in LABELS: LABELS[(name, mode, seed)] = comp_labels(name, mode, seed)
    return LABELS[(name, mode, seed)]

def session_arrays(name, sid, mode, seed):
    """Per direction: dict(s, sw, cl, cols, Xd, yd, cd) for the session's group — index-half snCCGP / sn_within / TI-Int-TD label of every group neuron,
    the neurons' original column ids, and the DECODE half's zctx-normalised group columns. Same halves, labels and normalisation as comp_setup
    (verified against the cached all_group and sweep tables in validate())."""
    e = SESS_OF[name][sid]; g = np.asarray(e['group'], int); A, B = make_halves(e['y'], e['ctx'], seed=seed, mode=mode)
    L = get_labels(name, mode, seed); L = L[L.sid == sid]; out = {}
    for lh, dh in COMP_DIRS:
        Lh = L[L.half == lh].set_index('col'); s = Lh.snCCGP.reindex(g).to_numpy(float); sw = Lh.sn_within.reindex(g).to_numpy(float); cl = Lh.cls.reindex(g).to_numpy(object)
        keep = np.isfinite(s); m = A if dh == 'A' else B
        out[f'{lh}>{dh}'] = dict(s=s[keep], sw=sw[keep], cl=cl[keep], cols=g[keep], Xd=prep(e['X'][m][:, g[keep]], e['ctx'][m], COMP_NORM), yd=e['y'][m], cd=e['ctx'][m])
    return out

# ═══ 3. validation: every claim the analysis leans on about the reused code is checked on every run ══════════════════════════════════
def validate(n_rows=2):
    log('validate: label caches vs the current neuron groups (every species x split x half) ...')
    for name in SESS_OF:
        want = {(s, int(c)) for s, e in SESS_OF[name].items() for c in e['group']}
        for mode, seed in SPLITS:
            L = get_labels(name, mode, seed)
            for h in ('A', 'B'):
                have = set(zip(L[L.half == h].sid.astype(str), L[L.half == h].col.astype(int)))
                assert have == want, f'{name} {mode} s{seed} half {h}: cached labels cover {len(have)} neurons, the current group has {len(want)} - move comp_labels_* out of {CACHE} and re-run the notebook'
    if ('interleaved', 7) in SPLITS:
        for name in SESS_OF:
            I, L = RES[name]['IDX'], get_labels(name, 'interleaved', 7)
            for h0, h1 in (('0', 'A'), ('1', 'B')):
                j = I[I.half == h0].set_index(['sid', 'col']).snCCGP.to_frame('a').join(L[L.half == h1].set_index(['sid', 'col']).snCCGP.to_frame('b'), how='inner')
                assert len(j) and np.abs(j.a - j.b).max() == 0, 'RES[IDX] (seed 7) and LABELS (seed 7) disagree'
    TA = pd.read_csv(os.path.join(CACHE, 'comp_ablation_zctx.csv')); none = TA[TA.removed == 'none']; mx, n = 0.0, 0
    for name in SESS_OF:
        for sid in list(SESS_OF[name])[::11][:3]:
            for mode, seed in [('interleaved', SPLITS[0][1]), ('blocked', 0)]:
                for d, a in session_arrays(name, sid, mode, seed).items():
                    s, Xd, yd, cd = a['s'], a['Xd'], a['yd'], a['cd']
                    row = none[(none.dataset == name) & (none.sid == sid) & (none['mode'] == mode) & (none.seed == seed) & (none['dir'] == d)]
                    r = cd_decode(Xd, yd, cd) if len(s) >= 12 else None
                    if r is None or len(row) != 1: continue
                    mx = max(mx, abs(r['within_cd'] - row.within_cd.iloc[0]), abs(r['across_cd'] - row.across_cd.iloc[0])); n += 1
    assert n > 0 and mx < 1e-9, f'full-group decoder does not reproduce the cached all_group rows (n={n}, max diff {mx})'
    log(f'validate OK: {len(SESS_OF) * len(SPLITS) * 2} label sets complete; RES seed-7 == LABELS seed-7; {n} cached all_group rows reproduced (max |diff| {mx:.1e})')

# ═══ 4. item 1: the ensemble table ═══════════════════════════════════════════════════════════════════════════════════════════════════
def draw_ensembles(rng, s, N, P):
    """Index sets (into the session's group) for one (session, split, direction, N): P['n_uni'] uniform draws + P['n_win'] draws stratified on the
    INDEX-half snCCGP rank — a window of ceil(1.5 N) neurons slid over the rank-sorted group in P['n_win'] evenly spaced positions (bottom ... top),
    N drawn uniformly from each window. n == N has a single ensemble (the whole group)."""
    n = len(s)
    if n == N: return [np.arange(n)], np.zeros(1, np.int8)
    sets = [rng.choice(n, N, replace=False) for _ in range(P['n_uni'])]
    order = np.argsort(s, kind='stable'); W = min(n, int(np.ceil(P['win'] * N)))
    for st in np.rint(np.linspace(0, n - W, P['n_win'])).astype(int): sets.append(rng.choice(order[st:st + W], N, replace=False))
    return sets, np.r_[np.zeros(P['n_uni'], np.int8), np.ones(P['n_win'], np.int8)]

def ens_task(arrays, seed_key, P):
    """One (session, split): every direction x N. arrays = session_arrays(...). Returns (rows[dir_ix, N, kind, x, sw, within, across, cos, x_sd, x_rev], meta)."""
    rows, meta = [], []
    for di, (d, a) in enumerate(arrays.items()):
        s, sw, Xd, yd, cd = a['s'], a['sw'], a['Xd'], a['yd'], a['cd']
        ok_half = all(np.bincount(yd[cd == c], minlength=2).min() >= P['min_per'] for c in (1, 2))   # cd_decode's own None rule (MIN_PER per class per context)
        for N in P['Ns']:
            m = dict(dir=d, N=N, n_group=len(s), n_trials=len(yd), decode_half_ok=bool(ok_half), n_ok=0, n_none=0)
            if not (ok_half and len(s) >= N): meta.append(m); continue
            sets, kind = draw_ensembles(np.random.default_rng(list(seed_key) + [di, N]), s, N, P)
            out = np.full((len(sets), 10), np.nan)
            for j, idx in enumerate(sets):
                r = cd_decode(Xd[:, idx], yd, cd)
                if r is None: m['n_none'] += 1; continue
                out[j] = (di, N, kind[j], s[idx].mean(), sw[idx].mean(), r['within_cd'], r['across_cd'], r['cos_cd'], s[idx].std(), (s[idx] < .5).mean())
            keep = np.isfinite(out[:, 0]); m['n_ok'] = int(keep.sum()); rows.append(out[keep]); meta.append(m)
    return (np.concatenate(rows) if rows else np.empty((0, 10))), meta

def group_signature():
    h = hashlib.md5()
    for name in sorted(SESS_OF):
        for sid in sorted(SESS_OF[name]): h.update(f'{name}|{sid}|'.encode()); h.update(np.asarray(sorted(SESS_OF[name][sid]['group']), np.int64).tobytes())
    return h.hexdigest()[:10]

def selfcheck_cache(E, P, n_tasks=3):
    """A cached ensemble table must equal a fresh re-run: re-run a few (session, split) tasks and compare x, sn_within, within, across bit for bit."""
    mode_ix = {'interleaved': 0, 'blocked': 1}; jobs = [(n, sid, m, sd) for n in SESS_OF for sid in list(SESS_OF[n])[:: max(1, len(SESS_OF[n]) // 2)][:2] for m, sd in SPLITS[:1] + SPLITS[-1:]][:n_tasks + 1]
    for name, sid, mode, seed in jobs[:n_tasks]:
        arr, _ = ens_task(session_arrays(name, sid, mode, seed), [RNG_TAG, mode_ix[mode], seed, SID_IX[name][sid]], P)
        S = E[(E.sid == sid) & (E['mode'] == mode) & (E.seed == seed)]
        assert len(S) == len(arr) and all(np.array_equal(S[c].to_numpy(), arr[:, i]) for c, i in (('x', 3), ('sw', 4), ('within_cd', 5), ('across_cd', 6))), f'cached ensemble table differs from a fresh run for {sid} {mode} s{seed} - re-run with --recompute'
    log(f'ensemble table self-check OK: {n_tasks} (session, split) tasks re-run and identical to the cache')

def build_ensembles(n_jobs, recompute=False):
    P = dict(Ns=N_LIST, n_uni=N_UNI, n_win=N_WIN, win=WIN_FACTOR, min_per=MIN_PER)
    key = hashlib.md5(json.dumps([P, [list(s) for s in SPLITS], COMP_NORM, RNG_TAG, group_signature(), 'v2']).encode()).hexdigest()[:10]
    fe, fm = os.path.join(CACHE, f'titration_ens_{key}.parquet'), os.path.join(CACHE, f'titration_meta_{key}.csv')
    if os.path.exists(fe) and os.path.exists(fm) and not recompute:
        log(f'ensemble table: cache hit {os.path.basename(fe)}'); E, META = pd.read_parquet(fe), pd.read_csv(fm); selfcheck_cache(E, P); return E, META
    jobs = [(name, sid, mode, seed) for name in SESS_OF for sid in SESS_OF[name] for mode, seed in SPLITS]
    log(f'ensemble table: {len(jobs)} (session, split) tasks x 2 directions x {len(N_LIST)} N x {N_UNI + N_WIN} ensembles, {n_jobs} workers')
    mode_ix = {m: i for i, m in enumerate(('interleaved', 'blocked'))}
    res = Parallel(n_jobs=n_jobs, verbose=0)(delayed(ens_task)(session_arrays(*j), [RNG_TAG, mode_ix[j[2]], j[3], SID_IX[j[0]][j[1]]], P) for j in jobs)
    frames, metas = [], []
    for (name, sid, mode, seed), (arr, meta) in zip(jobs, res):
        animal = SESS_OF[name][sid]['animal']
        for m in meta: metas.append(dict(species=SPECIES[name], animal=animal, sid=sid, mode=mode, seed=seed, **m))
        if len(arr):
            frames.append(pd.DataFrame(dict(species=SPECIES[name], animal=animal, sid=sid, mode=mode, seed=seed, dir=np.array(DIRS)[arr[:, 0].astype(int)], N=arr[:, 1].astype(int),
                                            kind=np.where(arr[:, 2] == 0, 'uniform', 'window'), x=arr[:, 3], sw=arr[:, 4], within_cd=arr[:, 5], across_cd=arr[:, 6], cos_cd=arr[:, 7], x_sd=arr[:, 8], x_rev=arr[:, 9])))
    E = pd.concat(frames, ignore_index=True); META = pd.DataFrame(metas)
    E['gen_index'] = np.where(E.within_cd >= WITHIN_MIN, (E.across_cd - .5) / (E.within_cd - .5), np.nan)
    for c in ('species', 'animal', 'sid', 'mode', 'dir', 'kind'): E[c] = E[c].astype('category')
    E.to_parquet(fe, index=False); META.to_csv(fm, index=False); log(f'ensemble table: {len(E):,} ensembles written to {os.path.basename(fe)}'); return E, META

# ═══ 5. session x x-bin cells, species curves, overlap ═══════════════════════════════════════════════════════════════════════════════
from scipy.stats import norm
from scipy.optimize import curve_fit
from sklearn.isotonic import IsotonicRegression
OUTS = {'gen': 'gen_index', 'across': 'across_cd', 'within': 'within_cd'}
YLAB = {'gen': 'Generalization index\n(across − .5) / (within − .5)', 'across': 'Across-task decoding acc.', 'within': 'Within-task decoding acc.'}
YLIM = {'gen': (-.45, 1.45), 'across': (.38, 1.02), 'within': (.38, 1.02)}; REF_LINE = {'gen': 0.0, 'across': .5, 'within': .5}
XLAB = 'Ensemble mean snCCGP\n(from the other trial half)'; SPS = ('mouse', 'FEF')

def cells(E, mode, N):
    """Session x x-bin cells. Everything is averaged WITHIN a session first (over splits, directions and the ensembles that fall in the bin)."""
    d = E[(E['mode'] == mode) & (E.N == N)]
    C = (d.assign(bin=np.floor(d.x.to_numpy() / BIN_W + 1e-9).astype(int)).groupby(['species', 'animal', 'sid', 'bin'], observed=True)
          .agg(n_ens=('x', 'size'), x=('x', 'mean'), sw=('sw', 'mean'), sd=('x_sd', 'mean'), rev=('x_rev', 'mean'), within=('within_cd', 'mean'), across=('across_cd', 'mean'), gen=('gen_index', 'mean'), n_gen=('gen_index', 'count')).reset_index())
    for c in ('species', 'animal', 'sid'): C[c] = C[c].astype(str)
    C['center'] = (C.bin + .5) * BIN_W; return C

def vcells(C, y): return C[(C.n_gen if y == 'gen' else C.n_ens) >= MIN_CELL]           # a cell needs >= MIN_CELL ensembles (valid ones, for gen_index)

def sp_curve(C, y):
    T = vcells(C, y).groupby(['species', 'bin']).agg(mean=(y, 'mean'), sem=(y, 'sem'), n=('sid', 'nunique'), x=('x', 'mean')).reset_index()
    T['center'] = (T.bin + .5) * BIN_W; return T[T.n >= MIN_SESS].reset_index(drop=True)   # a bin is shown / fitted when >= MIN_SESS sessions contribute

def overlap_bins(T):
    p = T.pivot(index='bin', columns='species', values='n')
    return sorted(p.dropna().index) if set(SPS) <= set(p.columns) else []

# ═══ 6. statistics ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════
def design(V):
    xc = V.x.to_numpy(float) - X_REF; sp = (V.species.to_numpy() == 'FEF').astype(float)
    return np.column_stack([np.ones(len(V)), xc, sp, xc * sp, V.sw.to_numpy(float) - V.sw.mean()])

LMM_LABEL = {'Intercept': 'intercept (mouse, x = 0.55)', 'xc': 'x slope, mouse (per 1.0 snCCGP)', 'sp': 'species FEF − mouse at x = 0.55', 'xc:sp': 'x:species (FEF − mouse slope)', 'swc': 'mean sn_within'}
def lmm(V, y):
    """y ~ x * species + mean_sn_within + (1 | session), REML, on session x bin cells (x centred at 0.55, sn_within centred at its mean)."""
    import statsmodels.formula.api as smf
    d = pd.DataFrame(dict(yv=V[y].to_numpy(float), xc=V.x.to_numpy(float) - X_REF, sp=(V.species.to_numpy() == 'FEF').astype(float), sw=V.sw.to_numpy(float), sid=V.sid.to_numpy()))
    d['swc'] = d.sw - d.sw.mean(); md = smf.mixedlm('yv ~ xc * sp + swc', d, groups=d['sid'])
    for meth in ('lbfgs', 'powell', 'nm'):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore'); f = md.fit(reml=True, method=meth)
            if np.isfinite(f.llf) and np.all(np.isfinite(f.bse_fe.to_numpy())): return f
        except Exception: continue
    return None

def lmm_table(f, x_lo, x_hi):
    fe, se, pv = f.fe_params, f.bse_fe, f.pvalues; rows = [dict(term=k, label=LMM_LABEL[k], coef=fe[k], se=se[k], lo=fe[k] - 1.96 * se[k], hi=fe[k] + 1.96 * se[k], p=pv[k]) for k in fe.index]
    cov = f.cov_params().loc[fe.index, fe.index].to_numpy(); b = fe.to_numpy()
    for tag, xv in (('lower edge', x_lo), ('x = 0.55', X_REF), ('upper edge', x_hi)):
        c = np.array([0, 0, 1, xv - X_REF, 0.]); est, s_ = c @ b, np.sqrt(c @ cov @ c)
        rows.append(dict(term=f'species diff @ {tag}', label=f'FEF − mouse at x = {xv:.3f}', coef=est, se=s_, lo=est - 1.96 * s_, hi=est + 1.96 * s_, p=2 * norm.sf(abs(est / s_))))
    rows.append(dict(term='session_var', label='random-intercept variance (session)', coef=float(f.cov_re.iloc[0, 0]), se=np.nan, lo=np.nan, hi=np.nan, p=np.nan)); return pd.DataFrame(rows)

def lmm_explore(V, y):
    """EXPLORATORY (post hoc, not part of the pre-specified analysis): the same mixed model plus two descriptors of the ensemble's members that the mean
    hides — SD of member snCCGP and the fraction of members below 0.5 (reversed). Asks whether the species offset survives once these are held fixed."""
    import statsmodels.formula.api as smf
    d = pd.DataFrame(dict(yv=V[y].to_numpy(float), xc=V.x.to_numpy(float) - X_REF, sp=(V.species.to_numpy() == 'FEF').astype(float), sw=V.sw.to_numpy(float), sd=V.sd.to_numpy(float), rev=V.rev.to_numpy(float), sid=V.sid.to_numpy()))
    for c in ('sw', 'sd', 'rev'): d[c + 'c'] = d[c] - d[c].mean()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); f = smf.mixedlm('yv ~ xc * sp + swc + sdc + revc', d, groups=d['sid']).fit(reml=True, method='lbfgs')
    except Exception: return None
    fe, se = f.fe_params, f.bse_fe
    return pd.DataFrame([dict(term=k, coef=fe[k], se=se[k], lo=fe[k] - 1.96 * se[k], hi=fe[k] + 1.96 * se[k], p=f.pvalues[k]) for k in fe.index])

def boot_species(V, y, by, reps=N_BOOT, seed=0):
    """Fixed-effect (OLS) coefficients over cluster-bootstrap resamples: whole sessions or whole ANIMALS drawn with replacement within each species."""
    rng = np.random.default_rng(seed); units = {sp: V.loc[V.species == sp, by].unique() for sp in SPS}; grp = {u: g for u, g in V.groupby(by)}; out = np.full((reps, 5), np.nan)
    for r in range(reps):
        B = pd.concat([grp[u] for sp in SPS for u in rng.choice(units[sp], len(units[sp]), replace=True)])
        try: out[r] = np.linalg.lstsq(design(B), B[y].to_numpy(float), rcond=None)[0]
        except np.linalg.LinAlgError: pass
    return out

def loao(V, y):
    rows = []
    for a in sorted(V.animal.unique()):
        f = lmm(V[V.animal != a], y)
        if f is not None: rows.append(dict(dropped=a, species_eff=f.fe_params['sp'], inter=f.fe_params['xc:sp'], p_species=f.pvalues['sp'], p_inter=f.pvalues['xc:sp'], n_sessions=V[V.animal != a].sid.nunique()))
    return pd.DataFrame(rows)

def ws_slope(g, y):
    """Within-session slope of y on x (session fixed effects) per +0.1 snCCGP, session-clustered SE (CR1). -> slope, se, n_sessions"""
    x, yy, sid = g.x.to_numpy(float), g[y].to_numpy(float), g.sid.to_numpy(); G = len(np.unique(sid))
    xd = x - pd.Series(x).groupby(sid).transform('mean').to_numpy(); yd = yy - pd.Series(yy).groupby(sid).transform('mean').to_numpy(); sxx = (xd ** 2).sum()
    if sxx == 0 or G < 3: return np.nan, np.nan, G
    b = (xd * yd).sum() / sxx; sc = pd.Series(xd * (yd - b * xd)).groupby(sid).sum().to_numpy()
    return .1 * b, .1 * np.sqrt(G / (G - 1) * (sc ** 2).sum()) / sxx, G

def fit_curve(x, y, kind='iso'):
    """Monotone curve x -> y. 'iso': isotonic (increasing, clipped outside the fitted range). 'logit': 4-parameter logistic L + (U-L)/(1+exp(-k(x-x0)))."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 4: return None
    if kind == 'iso': return IsotonicRegression(increasing=True, out_of_bounds='clip').fit(x, y).predict
    lo, hi = y.min(), y.max(); r = max(hi - lo, 1e-6); lg = lambda t, L, U, k, x0: L + (U - L) / (1 + np.exp(-np.clip(k * (np.asarray(t, float) - x0), -60, 60)))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); p, _ = curve_fit(lg, x, y, p0=[lo, hi, 10., np.median(x)], bounds=([lo - r, lo, .1, 0.], [hi, hi + r, 200., 1.]), maxfev=20000)
    except Exception: return None
    return lambda t: lg(t, *p)

def _met(obs, pred):
    ok = np.isfinite(obs) & np.isfinite(pred); obs, pred = obs[ok], pred[ok]
    if len(obs) < 2: return dict(R2=np.nan, RMSE=np.nan, bias=np.nan, r=np.nan)
    tot = ((obs - obs.mean()) ** 2).sum()
    return dict(R2=1 - ((obs - pred) ** 2).sum() / tot if tot > 0 else np.nan, RMSE=float(np.sqrt(((obs - pred) ** 2).mean())), bias=float((obs - pred).mean()),
                r=float(pearsonr(obs, pred)[0]) if len(obs) >= 3 and np.std(pred) > 0 and np.std(obs) > 0 else np.nan)

def split_half_reference(Va, Vs, ov, y, kind, reps=300, seed=5, min_test_sessions=3):
    """What R2 / RMSE would a curve from the SAME species achieve? Random half of the target species' sessions -> fit; the other half -> bin means
    (overlap bins with >= 3 test sessions). The source-species curve (fit once, all its sessions) is scored on the SAME held-out bin means, so the
    two RMSEs are directly comparable (same target sample noise). Medians over `reps` random session splits."""
    fc = fit_curve(Vs.x, Vs[y], kind); rng = np.random.default_rng(seed); sess = Va.sid.unique(); out = []
    if fc is None or len(sess) < 8: return {}
    for _ in range(reps):
        perm = rng.permutation(sess); tr, te = perm[:len(perm) // 2], perm[len(perm) // 2:]; ft = fit_curve(Va[Va.sid.isin(tr)].x, Va[Va.sid.isin(tr)][y], kind); T = Va[Va.sid.isin(te) & Va.bin.isin(ov)]
        if ft is None or T.empty: continue
        B = T.assign(pw=ft(T.x.to_numpy()), pc=fc(T.x.to_numpy())).groupby('bin').agg(obs=(y, 'mean'), pw=('pw', 'mean'), pc=('pc', 'mean'), n=('sid', 'nunique')); B = B[B.n >= min_test_sessions]
        if len(B) < 3: continue
        mw, mc = _met(B.obs.to_numpy(), B.pw.to_numpy()), _met(B.obs.to_numpy(), B.pc.to_numpy()); out.append((mw['RMSE'], mc['RMSE'], mw['R2'], mc['R2'], mw['bias'], mc['bias']))
    if not out: return {}
    o = np.array(out); return dict(ref_reps=len(o), RMSE_within_half=float(np.median(o[:, 0])), RMSE_cross_same_bins=float(np.median(o[:, 1])), R2_within_half=float(np.median(o[:, 2])), R2_cross_same_bins=float(np.median(o[:, 3])),
                                   bias_within_half=float(np.median(o[:, 4])), bias_cross_same_bins=float(np.median(o[:, 5])), frac_splits_cross_worse=float((o[:, 1] > o[:, 0]).mean()))

def crossfit(C, y, kind='iso'):
    """Fit the curve on ONE species' session-bin cells, predict the OTHER species' bin means (bins where both species have >= MIN_SESS sessions).
    Reference: the same target cells predicted from the target species' own other sessions (leave-one-session-out)."""
    V, ov = vcells(C, y), overlap_bins(sp_curve(C, y)); rows, bins = [], []
    for tgt, src in (('FEF', 'mouse'), ('mouse', 'FEF')):
        rec = dict(target=tgt, source=src, kind=kind, n_overlap_bins=len(ov)); Vs, Va = V[V.species == src], V[V.species == tgt]; Vt = Va[Va.bin.isin(ov)].copy()
        fc = fit_curve(Vs.x, Vs[y], kind)
        if fc is None or len(ov) < 2 or Vt.empty: rows.append(rec); continue
        Vt['pc'] = fc(Vt.x.to_numpy()); Vt['pw'] = np.nan
        for sid in Vt.sid.unique():
            ft = fit_curve(Va[Va.sid != sid].x, Va[Va.sid != sid][y], kind); m = Vt.sid == sid
            if ft is not None: Vt.loc[m, 'pw'] = ft(Vt.loc[m, 'x'].to_numpy())
        B = Vt.groupby('bin').agg(center=('center', 'first'), obs=(y, 'mean'), sem=(y, 'sem'), pc=('pc', 'mean'), n=('sid', 'nunique')).reset_index(); mc = _met(B.obs.to_numpy(), B.pc.to_numpy())
        se_c, se_w = ((Vt[y] - Vt.pc) ** 2).groupby(Vt.sid).mean(), ((Vt[y] - Vt.pw) ** 2).groupby(Vt.sid).mean()      # held-out-SESSION squared error, cross-species vs own-species
        rec.update({f'{k}_cross': v for k, v in mc.items()}); rec.update(split_half_reference(Va, Vs, ov, y, kind))
        rec.update(n_bins=len(B), n_sessions=Vt.sid.nunique(), n_cells=len(Vt), rmse_cell_cross=float(np.sqrt(se_c.mean())), rmse_cell_within_loso=float(np.sqrt(se_w.mean())),
                   frac_sessions_cross_worse=float((se_c > se_w).mean()), p_cross_vs_within=wsr(se_c.to_numpy(), se_w.to_numpy()))
        rows.append(rec); bins.append(B.assign(target=tgt, source=src, kind=kind))
    return rows, (pd.concat(bins) if bins else pd.DataFrame())

def animal_table(C, y):
    V = vcells(C, y); ov = overlap_bins(sp_curve(C, y)); rows = []
    for a, g in V.groupby('animal'):
        o = V[V.animal != a]; f = fit_curve(o.x, o[y], 'iso'); go = g[g.bin.isin(ov)]; b, se, G = ws_slope(g, y)
        rows.append(dict(animal=a, species=g.species.iloc[0], n_sessions=g.sid.nunique(), n_cells=len(g), n_cells_overlap=len(go), x_lo=g.x.min(), x_hi=g.x.max(), slope_per_0p1=b, slope_se=se,
                         offset_vs_pooled_loao=float((go[y] - f(go.x.to_numpy())).mean()) if len(go) and f is not None else np.nan))
    return pd.DataFrame(rows).sort_values(['species', 'animal']).reset_index(drop=True)

def config_stats(C, mode, N, y, full=False):
    """Everything for one (mode, N, outcome): overlap, mixed models (overlap bins / all valid cells), within-session slopes, cross-fits."""
    T = sp_curve(C, y); ov = overlap_bins(T); V = vcells(C, y); out = dict(mode=mode, N=N, y=y, overlap_bins=ov, lmm=[], slopes=[], cross=[], bins=[], loao=None, boot=None, explore=None)
    cnt = {sp: V[V.species == sp].sid.nunique() for sp in SPS}; cnt_ov = {sp: V[(V.species == sp) & V.bin.isin(ov)].sid.nunique() for sp in SPS}
    out['counts'] = dict(mode=mode, N=N, y=y, sessions_mouse=cnt['mouse'], sessions_FEF=cnt['FEF'], sessions_mouse_overlap=cnt_ov['mouse'], sessions_FEF_overlap=cnt_ov['FEF'], n_overlap_bins=len(ov),
                         overlap_x_lo=(ov[0] * BIN_W if ov else np.nan), overlap_x_hi=((ov[-1] + 1) * BIN_W if ov else np.nan), animals_mouse=V[V.species == 'mouse'].animal.nunique(), animals_FEF=V[V.species == 'FEF'].animal.nunique())
    for scope, W in (('overlap bins', V[V.bin.isin(ov)]), ('all valid cells', V)):
        if not ov or W.species.nunique() < 2: continue
        f = lmm(W, y)
        if f is None: continue
        t = lmm_table(f, (ov[0] + .5) * BIN_W, (ov[-1] + .5) * BIN_W); t.insert(0, 'scope', scope); t['n_cells'] = len(W); t['n_sessions'] = W.sid.nunique(); out['lmm'].append(t)
        if scope == 'overlap bins' and full:
            out['loao'] = loao(W, y); out['boot'] = {by: boot_species(W, y, by, seed=1 if by == 'sid' else 2) for by in ('sid', 'animal')}; out['explore'] = lmm_explore(W, y)
    if ov:
        for sp in SPS:
            g = V[(V.species == sp) & V.bin.isin(ov)]; b, se, G = ws_slope(g, y); out['slopes'].append(dict(mode=mode, N=N, y=y, species=sp, scope='overlap bins', slope_per_0p1=b, se=se, n_sessions=G, n_cells=len(g)))
        s = out['slopes']; z = (s[1]['slope_per_0p1'] - s[0]['slope_per_0p1']) / np.sqrt(s[1]['se'] ** 2 + s[0]['se'] ** 2); out['slope_diff'] = dict(mode=mode, N=N, y=y, diff_FEF_minus_mouse=s[1]['slope_per_0p1'] - s[0]['slope_per_0p1'], z=z, p=2 * norm.sf(abs(z)))
    for kind in ('iso', 'logit') if (full or mode == 'interleaved') else ('iso',):
        r, b = crossfit(C, y, kind); out['cross'] += [dict(mode=mode, N=N, y=y, **x) for x in r]; out['bins'].append(b.assign(mode=mode, N=N, y=y) if len(b) else b)
    return out

# ═══ 7. item 4: does composition explain the area difference? ════════════════════════════════════════════════════════════════════════
def area_difference(E, C10):
    """Session-level: full-group gen_index (cached all_group decoder) vs the pooled curve applied to (p1) the whole group's mean index-half snCCGP and (p2)
    random N=10 ensembles; and the matched-size check (mean gen_index of those same random N=10 ensembles vs p2). Pooled curve = isotonic gen_index ~ x on
    both species' session-bin cells, refit WITHOUT the session being predicted (leave-one-session-out)."""
    V = vcells(C10, 'gen'); sids = sorted(V.sid.unique()); curves, curves_l = {}, {}
    for sid in sids:
        o = V[V.sid != sid]; curves[sid] = fit_curve(o.x, o.gen, 'iso'); curves_l[sid] = fit_curve(o.x, o.gen, 'logit')
    TA = pd.read_csv(os.path.join(CACHE, 'comp_ablation_zctx.csv')); ref = TA[(TA.removed == 'none') & (TA['mode'] == 'interleaved') & TA.seed.isin([s for m, s in SPLITS if m == 'interleaved'])].copy()
    ref['species'] = ref.dataset.map(SPECIES); ref['gen'] = np.where(ref.within_cd >= WITHIN_MIN, (ref.across_cd - .5) / (ref.within_cd - .5), np.nan)
    xb = []
    for name in SESS_OF:
        for seed in sorted({s for m, s in SPLITS if m == 'interleaved'}):
            L = get_labels(name, 'interleaved', seed); m = L.groupby(['sid', 'half']).snCCGP.agg(['mean', 'size']).reset_index(); m['seed'] = seed; m['dataset'] = name; xb.append(m)
    xb = pd.concat(xb); xb['dir'] = xb.half.map({'A': 'A>B', 'B': 'B>A'}); ref = ref.merge(xb.rename(columns={'mean': 'xbar', 'size': 'n_neurons'})[['dataset', 'sid', 'seed', 'dir', 'xbar', 'n_neurons']], on=['dataset', 'sid', 'seed', 'dir'], how='left')
    ref = ref[ref.sid.isin(sids)].copy(); ref['p1'] = [curves[s](np.array([x]))[0] for s, x in zip(ref.sid, ref.xbar)]
    ref['p1_logit'] = [curves_l[s](np.array([x]))[0] if curves_l[s] is not None else np.nan for s, x in zip(ref.sid, ref.xbar)]
    U = E[(E['mode'] == 'interleaved') & (E.N == N_PRIMARY) & (E.kind == 'uniform')]; U = U[U.sid.astype(str).isin(sids)]; rows = []
    for (sid, seed, d), g in U.groupby(['sid', 'seed', 'dir'], observed=True):
        sid = str(sid); rows.append(dict(sid=sid, seed=int(seed), dir=str(d), p2=float(np.mean(curves[sid](g.x.to_numpy()))), obs_ens=float(g.gen_index.mean()), n_ens=len(g),
                                         p2_logit=float(np.mean(curves_l[sid](g.x.to_numpy()))) if curves_l[sid] is not None else np.nan))
    R = ref.merge(pd.DataFrame(rows), on=['sid', 'seed', 'dir'], how='inner')
    S = R.groupby(['species', 'sid']).agg(n_rows=('gen', 'size'), n_group=('n_group', 'first'), obs_full=('gen', 'mean'), p1=('p1', 'mean'), p1_logit=('p1_logit', 'mean'),
                                          p2=('p2', 'mean'), p2_logit=('p2_logit', 'mean'), obs_ens10=('obs_ens', 'mean'), xbar=('xbar', 'mean')).reset_index()
    S.insert(1, 'animal', S.sid.map({sid: e['animal'] for name in SESS_OF for sid, e in SESS_OF[name].items()}))
    return S.dropna(subset=['obs_full', 'p1', 'p2']).reset_index(drop=True)

def frac_stats(S, pred, obs):
    m = (S.species == 'mouse').to_numpy(); d_obs = S.loc[m, obs].mean() - S.loc[~m, obs].mean(); d_pred = S.loc[m, pred].mean() - S.loc[~m, pred].mean()
    b_adj = np.linalg.lstsq(np.column_stack([np.ones(len(S)), (~m).astype(float), S[pred].to_numpy()]), S[obs].to_numpy(), rcond=None)[0][1]
    return dict(d_obs=d_obs, d_pred=d_pred, frac_direct=d_pred / d_obs, beta_raw_FEF_minus_mouse=-d_obs, beta_adj_FEF_minus_mouse=b_adj, frac_mediated=1 + b_adj / d_obs)

def area_stats(S, reps=N_BOOT):
    rows = []; rng = np.random.default_rng(3)
    for obs, pred, label in (('obs_full', 'p1', 'full group vs p1 (group mean snCCGP)'), ('obs_full', 'p2', 'full group vs p2 (mean over random N=10 draws)'), ('obs_ens10', 'p2', 'matched size: random N=10 ensembles, observed vs p2'),
                             ('obs_full', 'p1_logit', 'full group vs p1, logistic curve'), ('obs_full', 'p2_logit', 'full group vs p2, logistic curve')):
        D = S.dropna(subset=[obs, pred])
        for scope, g in (('all sessions', D), ('mouse', D[D.species == 'mouse']), ('FEF', D[D.species == 'FEF'])):
            r, p = pearsonr(g[pred], g[obs]); rho, prho = spearmanr(g[pred], g[obs]); rows.append(dict(comparison=label, obs=obs, pred=pred, scope=scope, n=len(g), r=r, p_r=p, rho=rho, p_rho=prho))
        f0 = frac_stats(D, pred, obs); boots = {}
        for by in ('sid', 'animal'):
            units = {sp: D[D.species == sp][by].unique() for sp in SPS}; grp = {u: g for u, g in D.groupby(by)}; bb = []
            for _ in range(reps):
                B = pd.concat([grp[u] for sp in SPS for u in rng.choice(units[sp], len(units[sp]), replace=True)])
                try: bb.append(frac_stats(B, pred, obs))
                except Exception: pass
            boots[by] = pd.DataFrame(bb)
        rows.append(dict(comparison=label, obs=obs, pred=pred, scope='mouse − FEF difference', n=len(D), **f0,
                         **{f'{k}_{by}_lo': np.nanpercentile(boots[by][k], 2.5) for by in boots for k in ('frac_direct', 'frac_mediated')}, **{f'{k}_{by}_hi': np.nanpercentile(boots[by][k], 97.5) for by in boots for k in ('frac_direct', 'frac_mediated')}))
    return pd.DataFrame(rows)

def index_reliability():
    rows = []
    for name in SESS_OF:
        per, pooled = [], []
        for mode, seed in SPLITS:
            if mode != 'interleaved': continue
            L = get_labels(name, mode, seed); a, b = L[L.half == 'A'].set_index(['sid', 'col']), L[L.half == 'B'].set_index(['sid', 'col']); j = a.join(b, lsuffix='_A', rsuffix='_B', how='inner').reset_index()
            pooled.append(np.corrcoef(j.snCCGP_A, j.snCCGP_B)[0, 1]); per.append(j.groupby('sid').apply(lambda d: np.corrcoef(d.snCCGP_A, d.snCCGP_B)[0, 1] if len(d) >= 5 else np.nan).mean())
        rows.append(dict(species=SPECIES[name], pooled_split_half_r=float(np.mean(pooled)), mean_within_session_r=float(np.mean(per)), n_splits=len(pooled)))
    return pd.DataFrame(rows)

# ═══ 8. figures (SVG only; PANEL_SIZE and species colours from the paper's setup) ═══════════════════════════════════════════════════════
def draw_curves(ax, C, y, session_lines=True, ylim=None, xlabel=True, ylabel=True, note=None, xlab=None):
    T = sp_curve(C, y); ov = overlap_bins(T); V = vcells(C, y)
    if ov: ax.axvspan(ov[0] * BIN_W, (ov[-1] + 1) * BIN_W, color='#888888', alpha=.09, lw=0, zorder=0)
    for sp in SPS:
        if session_lines:
            for _, g in V[V.species == sp].groupby('sid'): g = g.sort_values('bin'); ax.plot(g.center, g[y], color=SPC[sp], lw=.4, alpha=.2, zorder=1)
        t = T[T.species == sp]; ax.errorbar(t.center, t['mean'], yerr=t['sem'], color=SPC[sp], marker='o', ms=3, lw=1.4, capsize=1.5, zorder=3)
    ax.axhline(REF_LINE[y], color='k', ls='--', lw=.6); ax.set_ylim(*(ylim or YLIM[y])); ax.set_xlim(.28, .92)
    for i, sp in enumerate(SPS): ax.text(.03, .97 - .09 * i, f'{sp} n={V[V.species == sp].sid.nunique()}', color=SPC[sp], fontsize=5, va='top', transform=ax.transAxes)
    if note: ax.text(.97, .03, note, fontsize=4.5, ha='right', va='bottom', transform=ax.transAxes)
    if xlabel: ax.set_xlabel(xlab or XLAB, fontsize=6)
    if ylabel: ax.set_ylabel(YLAB[y], fontsize=6)

def fig_primary(C, y, fname, **kw):
    fig, ax = plt.subplots(figsize=PANEL_SIZE); draw_curves(ax, C, y, **kw); fig.tight_layout(); fig.savefig(OUT + fname + '.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.close(fig)

def fig_by_n(CN, y, fname, mode='interleaved'):
    fig, axs = plt.subplots(1, len(N_LIST), figsize=(PANEL_SIZE[0] * len(N_LIST), PANEL_SIZE[1]), sharey=True)
    for i, (ax, N) in enumerate(zip(axs, N_LIST)): draw_curves(ax, CN[(mode, N)], y, ylabel=(i == 0), note=f'N = {N}')
    fig.tight_layout(); fig.savefig(OUT + fname + '.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.close(fig)

def fig_raw(E, fname, y='gen_index', per_species=3000):
    """Raw ensembles before any binning: every dot is one ensemble (random subsample); black = species bin mean of session means."""
    d = E[(E['mode'] == 'interleaved') & (E.N == N_PRIMARY)]; rng = np.random.default_rng(0); fig, axs = plt.subplots(1, 2, figsize=(PANEL_SIZE[0] * 2, PANEL_SIZE[1]), sharey=True)
    for ax, sp in zip(axs, SPS):
        g = d[d.species == sp]; g = g.iloc[rng.choice(len(g), min(per_species, len(g)), replace=False)]; lim = YLIM['gen' if y == 'gen_index' else 'across']
        ax.scatter(g.x, np.clip(g[y], *lim), s=1.2, color=SPC[sp], alpha=.25, lw=0, rasterized=True, zorder=1); ax.axhline(REF_LINE['gen' if y == 'gen_index' else 'across'], color='k', ls='--', lw=.6)
        ax.set_xlim(.28, .92); ax.set_ylim(*lim); ax.set_xlabel(XLAB, fontsize=6); ax.text(.03, .97, f'{sp}: {len(g):,} of {int((d.species == sp).sum()):,} ensembles', color=SPC[sp], fontsize=5, va='top', transform=ax.transAxes)
    axs[0].set_ylabel(YLAB['gen' if y == 'gen_index' else 'across'], fontsize=6); fig.tight_layout(); fig.savefig(OUT + fname + '.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.close(fig)

def fig_crossfit(C, y, B, fname):
    V = vcells(C, y); fig, axs = plt.subplots(1, 2, figsize=(PANEL_SIZE[0] * 2, PANEL_SIZE[1]), sharey=True)
    for ax, (tgt, src) in zip(axs, (('FEF', 'mouse'), ('mouse', 'FEF'))):
        Vs = V[V.species == src]; f = fit_curve(Vs.x, Vs[y], 'iso'); xs = np.linspace(Vs.x.min(), Vs.x.max(), 200); b = B[(B.target == tgt) & (B.kind == 'iso')]
        ax.scatter(Vs.x, Vs[y], s=2, color=SPC[src], alpha=.18, lw=0, zorder=1, rasterized=True); ax.plot(xs, f(xs), color=SPC[src], lw=1.2, zorder=2)
        ax.errorbar(b.center, b.obs, yerr=b['sem'], fmt='o', ms=3, color=SPC[tgt], capsize=1.5, lw=1.2, zorder=4); ax.plot(b.center, b.pc, 's', ms=3.2, mfc='white', mec='k', mew=.7, zorder=5)
        m = _met(b.obs.to_numpy(), b.pc.to_numpy()); ax.text(.03, .97, f'{src} curve → {tgt} bins\nR² {m["R2"]:.2f}   RMSE {m["RMSE"]:.3f}', fontsize=5, va='top', transform=ax.transAxes)
        ax.axhline(REF_LINE[y], color='k', ls='--', lw=.6); ax.set_xlim(.28, .92); ax.set_ylim(*YLIM[y]); ax.set_xlabel(XLAB, fontsize=6)
    axs[0].set_ylabel(YLAB[y], fontsize=6); fig.tight_layout(); fig.savefig(OUT + fname + '.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.close(fig)

def fig_animals(C, y, fname):
    V = vcells(C, y); fig, ax = plt.subplots(figsize=PANEL_SIZE); ov = overlap_bins(sp_curve(C, y))
    if ov: ax.axvspan(ov[0] * BIN_W, (ov[-1] + 1) * BIN_W, color='#888888', alpha=.09, lw=0, zorder=0)
    for a, g in V.groupby('animal'):
        sp = g.species.iloc[0]; t = g.groupby('bin').agg(center=('center', 'first'), m=(y, 'mean'), n=('sid', 'nunique')).reset_index(); t = t[t.n >= 2]
        if len(t) < 2: continue
        ax.plot(t.center, t.m, color=SPC[sp], lw=.9 if sp == 'FEF' else .7, alpha=.95 if sp == 'FEF' else .55, marker=MK_MARK.get(a, 'o') if sp == 'FEF' else None, ms=2.6, zorder=3 if sp == 'FEF' else 2)
    ax.axhline(REF_LINE[y], color='k', ls='--', lw=.6); ax.set_ylim(*YLIM[y]); ax.set_xlim(.28, .92); ax.set_xlabel(XLAB, fontsize=6); ax.set_ylabel(YLAB[y], fontsize=6)
    ax.text(.03, .97, 'grey: mice   blue •/▪: monkeys S/Y\n(animal mean; bins with ≥ 2 sessions)', fontsize=4.5, va='top', transform=ax.transAxes)
    fig.tight_layout(); fig.savefig(OUT + fname + '.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.close(fig)

def fig_area(S, fname):
    fig, axs = plt.subplots(1, 3, figsize=(PANEL_SIZE[0] * 3.1, PANEL_SIZE[1]))
    for ax, (obs, pred, xl, yl) in zip(axs, (('obs_full', 'p1', 'Predicted: pooled curve at\nthe group mean snCCGP', 'Full-group\ngeneralization index'), ('obs_full', 'p2', 'Predicted: pooled curve, mean\nover random N=10 draws', 'Full-group\ngeneralization index'),
                                             ('obs_ens10', 'p2', 'Predicted: pooled curve, mean\nover random N=10 draws', 'Observed on those\nrandom N=10 draws'))):
        for sp in SPS:
            g = S[S.species == sp]
            for a, ga in g.groupby('animal'): ax.scatter(ga[pred], ga[obs], s=7, color=SPC[sp], alpha=.75, lw=0, marker=MK_MARK.get(a, 'o') if sp == 'FEF' else 'o', zorder=3)
        r_all, r_m, r_f = (pearsonr(g[pred], g[obs])[0] for g in (S, S[S.species == 'mouse'], S[S.species == 'FEF']))
        ax.text(.03, .97, f'r = {r_all:.2f} (n={len(S)})\nmouse {r_m:.2f} (n={(S.species == "mouse").sum()})\nFEF {r_f:.2f} (n={(S.species == "FEF").sum()})', fontsize=4.8, va='top', transform=ax.transAxes)
        ax.set_xlabel(xl, fontsize=5.5); ax.set_ylabel(yl, fontsize=5.5)
    fig.tight_layout(); fig.savefig(OUT + fname + '.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.close(fig)

# ═══ 9. stats stage ═════════════════════════════════════════════════════════════════════════════════════════════════════════════════
def run_stats(E, META):
    log('stats: session x bin cells for every (mode, N)')
    CFG = {(mode, N): cells(E, mode, N) for mode in ('interleaved', 'blocked') for N in N_LIST}; C10 = CFG[('interleaved', N_PRIMARY)]
    # -- ensemble design / coverage --
    d = E.groupby(['species', 'mode', 'N', 'kind'], observed=True).x.describe(percentiles=[.01, .05, .5, .95, .99]).reset_index(); d['frac_gen_nan'] = E.groupby(['species', 'mode', 'N', 'kind'], observed=True).gen_index.apply(lambda s: s.isna().mean()).to_numpy()
    d['n_sessions'] = E.groupby(['species', 'mode', 'N', 'kind'], observed=True).sid.nunique().to_numpy(); d.to_csv(OUT + f'titration_ensemble_design{TAGQ}.csv', index=False)
    gs = META.groupby(['species', 'animal', 'sid']).agg(n_group=('n_group', 'first'), n_trials_decode_half=('n_trials', 'median'), splits_dirs_decodable=('decode_half_ok', 'mean')).reset_index(); gs.to_csv(OUT + f'titration_session_table{TAGQ}.csv', index=False)
    REL = index_reliability(); REL.to_csv(OUT + f'titration_index_reliability{TAGQ}.csv', index=False); rel = dict(zip(REL.species, REL.mean_within_session_r))
    # -- primary figures (item 2) --
    for y in ('gen', 'across', 'within'): fig_primary(C10, y, f'titration_{OUTS[y]}{TAGQ}')
    fig_raw(E, f'titration_raw_gen_index{TAGQ}', 'gen_index'); fig_raw(E, f'titration_raw_across_cd{TAGQ}', 'across_cd')
    fig_by_n(CFG, 'gen', f'titration_by_N_gen_index{TAGQ}'); fig_by_n(CFG, 'across', f'titration_by_N_across_cd{TAGQ}')
    fig_by_n(CFG, 'gen', f'titration_blocked_by_N_gen_index{TAGQ}', mode='blocked'); fig_by_n(CFG, 'across', f'titration_blocked_by_N_across_cd{TAGQ}', mode='blocked')
    curves = pd.concat([sp_curve(C, y).assign(mode=m, N=N, y=y) for (m, N), C in CFG.items() for y in OUTS]); curves.to_csv(OUT + f'titration_species_curves{TAGQ}.csv', index=False)
    pd.concat([C.assign(mode=m, N=N) for (m, N), C in CFG.items()]).to_csv(OUT + f'titration_cells{TAGQ}.csv', index=False)
    # -- item 3 (a, b, c) and (d): every (mode, N, outcome) --
    log('stats: mixed models, cross-species curve fits, per-animal tables ...')
    LM, SL, SD, CR, BN, CN, AN, LO, BO, EX = [], [], [], [], [], [], [], [], [], []
    for (mode, N), C in CFG.items():
        for y in OUTS:
            R = config_stats(C, mode, N, y, full=(mode == 'interleaved' and N == N_PRIMARY and y in ('gen', 'across')))
            LM += [t.assign(mode=mode, N=N, y=y) for t in R['lmm']]; SL += R['slopes']; SD += [R['slope_diff']] if 'slope_diff' in R else []; CR += R['cross']; BN += [b for b in R['bins'] if len(b)]; CN.append(R['counts'])
            if R['loao'] is not None: LO.append(R['loao'].assign(mode=mode, N=N, y=y))
            if R['explore'] is not None: EX.append(R['explore'].assign(mode=mode, N=N, y=y))
            if R['boot'] is not None:
                for by, B in R['boot'].items(): BO.append(pd.DataFrame([dict(mode=mode, N=N, y=y, cluster=by, term=t, lo=np.nanpercentile(B[:, i], 2.5), hi=np.nanpercentile(B[:, i], 97.5), median=np.nanmedian(B[:, i]), n_valid=int(np.isfinite(B[:, i]).sum())) for i, t in ((1, 'x slope (mouse)'), (2, 'species FEF − mouse at x=.55'), (3, 'x:species'))]))
            if mode == 'interleaved' and N == N_PRIMARY or y in ('gen', 'across'): AN.append(animal_table(C, y).assign(mode=mode, N=N, y=y))
    RTM, RTMC, RTMS = rtm_table(E, rel, 'original data'); RTM.to_csv(OUT + f'titration_rtm_lmm{TAGQ}.csv', index=False); RTMC.to_csv(OUT + f'titration_rtm_crossfit{TAGQ}.csv', index=False)
    for y in ('gen', 'across'): fig_primary(RTMS[N_PRIMARY], y, f'titration_rtm_{OUTS[y]}{TAGQ}', xlab='Expected true ensemble mean\nsnCCGP, x* (x shrunk by reliability)')
    tabs = dict(lmm=LM, within_session_slopes=SL, slope_diff=SD, crossfit=CR, crossfit_bins=BN, session_counts=CN, animals=AN, loao=LO, bootstrap=BO, lmm_exploratory=EX)
    for k, v in tabs.items():
        T = pd.DataFrame(v) if k in ('within_session_slopes', 'slope_diff', 'crossfit', 'session_counts') else (pd.concat(v, ignore_index=True) if len(v) else pd.DataFrame()); T.to_csv(OUT + f'titration_{k}{TAGQ}.csv', index=False); tabs[k] = T
    # -- figures for the fits --
    for y in ('gen', 'across'):
        fig_crossfit(C10, y, tabs['crossfit_bins'][(tabs['crossfit_bins']['mode'] == 'interleaved') & (tabs['crossfit_bins']['N'] == N_PRIMARY) & (tabs['crossfit_bins']['y'] == y)], f'titration_crossfit_{OUTS[y]}{TAGQ}'); fig_animals(C10, y, f'titration_animals_{OUTS[y]}{TAGQ}')
    # -- item 4 --
    log('stats: area difference (item 4)')
    S = area_difference(E, C10); S.to_csv(OUT + f'titration_area_difference_sessions{TAGQ}.csv', index=False); A = area_stats(S); A.to_csv(OUT + f'titration_area_difference_stats{TAGQ}.csv', index=False); fig_area(S, f'titration_area_difference{TAGQ}')
    return dict(CFG=CFG, tabs=tabs, S=S, A=A)

def session_index_mean():
    """Mean index-half snCCGP of each session's group over all interleaved splits and halves = the point an ensemble drawn INSIDE that session regresses toward."""
    out = {}
    for name in SESS_OF: out.update(pd.concat([get_labels(name, m, s_) for m, s_ in SPLITS if m == 'interleaved']).groupby('sid').snCCGP.mean().to_dict())
    return out

def rtm_E(E, rel):
    """Replace every ensemble's x by x* = mu_session + lambda_species (x - mu_session)  [expected TRUE mean snCCGP given the measured one]."""
    mu = session_index_mean(); Ea = E.copy(); m = Ea.sid.astype(str).map(mu).to_numpy(float); lam = Ea.species.astype(str).map(rel).to_numpy(float)
    Ea['x'] = m * (1 - lam) + lam * Ea.x.to_numpy(); return Ea

def rtm_table(E_mix, rel, label, ns=N_LIST):
    """EXPLORATORY (post hoc). Regression calibration of x. An ensemble's MEASURED mean snCCGP is a noisy estimate of its true mean, so at equal measured x the
    expected TRUE x differs between species whose neurons have different mean snCCGP: x* = mu_session + lambda (x - mu_session), lambda = within-session
    split-half reliability of that species' index (linear shrinkage; valid when the noise is independent of the true value and ensembles are selected on the
    measured value only). Everything (bins, overlap, mixed model, cross-fits) is re-run with x* in place of x."""
    Ex = rtm_E(E_mix[E_mix['mode'] == 'interleaved'], rel); rows, cf, CS = [], [], {}
    for N in ns:
        C = cells(Ex, 'interleaved', N); CS[N] = C
        for y in ('gen', 'across'):
            R = config_stats(C, 'interleaved', N, y); t = R['lmm'][0] if R['lmm'] else None
            if t is None: continue
            t = t[(t.scope == 'overlap bins') & t.term.isin(['xc', 'sp', 'xc:sp'])]; rows.append(t.assign(control=label, N=N, y=y, lambda_mouse=rel['mouse'], lambda_FEF=rel['FEF'], overlap_bins=len(R['overlap_bins'])))
            cf += [dict(control=label, **r) for r in R['cross'] if r['kind'] == 'iso']
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()), pd.DataFrame(cf), CS

# ═══ 9b. control: is the species offset a trial-count artifact? (FEF halves subsampled to the mouse's trials per half) ═════════════════════
def matched_arrays(name, sid, mode, seed, t_half, rng_seed):
    """Like session_arrays, but BOTH halves are stratified-subsampled (per context x choice cell, proportionally) to ~t_half trials, and the index
    (snCCGP, sn_within) is recomputed on the subsampled INDEX half — so x is as noisy and y as noisy as in a mouse session of that size."""
    e = SESS_OF[name][sid]; g = np.asarray(e['group'], int); A, B = make_halves(e['y'], e['ctx'], seed=seed, mode=mode); rng = np.random.default_rng(rng_seed)
    def sub(m):
        idx = np.flatnonzero(m); f = min(1.0, t_half / len(idx)); keep = []
        for c in (1, 2):
            for k in (0, 1):
                cell = idx[(e['ctx'][idx] == c) & (e['y'][idx] == k)]; keep.append(rng.choice(cell, min(len(cell), max(MIN_PER, int(round(len(cell) * f)))), replace=False))
        out = np.zeros(len(m), bool); out[np.concatenate(keep)] = True; return out
    A2, B2 = sub(A), sub(B); out = {}
    for lh, dh in COMP_DIRS:
        mi, md = (A2 if lh == 'A' else B2), (A2 if dh == 'A' else B2); s_, sw_ = snccgp(e['X'][mi][:, g], e['y'][mi], e['ctx'][mi]); keep = np.isfinite(s_)
        out[f'{lh}>{dh}'] = dict(s=s_[keep], sw=sw_[keep], cl=None, cols=g[keep], Xd=prep(e['X'][md][:, g[keep]], e['ctx'][md], COMP_NORM), yd=e['y'][md], cd=e['ctx'][md])
    return out

def matched_task(name, sid, mode, seed, t_half, seed_key, P):
    return ens_task(matched_arrays(name, sid, mode, seed, t_half, RNG_TAG + 7 * seed + 13 * SID_IX[name][sid]), seed_key, P)

def run_control(E, n_jobs, recompute=False):
    t_half = int(np.median([len(e['y']) for e in MOUSE.values()]) // 2); P = dict(Ns=N_LIST, n_uni=N_UNI, n_win=N_WIN, win=WIN_FACTOR, min_per=MIN_PER)
    name = [n for n in SESS_OF if SPECIES[n] == 'FEF'][0]; splits = [(m, s_) for m, s_ in SPLITS if m == 'interleaved']
    key = hashlib.md5(json.dumps([P, [list(x) for x in splits], t_half, COMP_NORM, RNG_TAG, group_signature(), 'ctl-v1']).encode()).hexdigest()[:10]; f = os.path.join(CACHE, f'titration_ctl_{key}.parquet')
    jobs = [(name, sid, m, sd) for sid in SESS_OF[name] for m, sd in splits]
    if os.path.exists(f) and not recompute: EC = pd.read_parquet(f); log('control: cache hit')
    else:
        log(f'control: FEF halves subsampled to ~{t_half} trials; {len(jobs)} (session, split) tasks')
        res = Parallel(n_jobs=n_jobs)(delayed(matched_task)(j[0], j[1], j[2], j[3], t_half, [RNG_TAG, 0, j[3], SID_IX[j[0]][j[1]], 99], P) for j in jobs); frames = []
        for (nm, sid, mode, seed), (arr, meta) in zip(jobs, res):
            if len(arr): frames.append(pd.DataFrame(dict(species='FEF', animal=SESS_OF[nm][sid]['animal'], sid=sid, mode=mode, seed=seed, dir=np.array(DIRS)[arr[:, 0].astype(int)], N=arr[:, 1].astype(int), kind=np.where(arr[:, 2] == 0, 'uniform', 'window'),
                                                x=arr[:, 3], sw=arr[:, 4], within_cd=arr[:, 5], across_cd=arr[:, 6], cos_cd=arr[:, 7], x_sd=arr[:, 8], x_rev=arr[:, 9])))
        EC = pd.concat(frames, ignore_index=True); EC['gen_index'] = np.where(EC.within_cd >= WITHIN_MIN, (EC.across_cd - .5) / (EC.within_cd - .5), np.nan)
        for c in ('species', 'animal', 'sid', 'mode', 'dir', 'kind'): EC[c] = EC[c].astype('category')
        EC.to_parquet(f, index=False)
    REL = index_reliability(); rel_m = dict(zip(REL.species, REL.mean_within_session_r)); rs = []                              # reliability of the SUBSAMPLED FEF halves (same neurons, two disjoint subsamples)
    for (nm, sid, mode, seed) in jobs:
        a = matched_arrays(nm, sid, mode, seed, t_half, RNG_TAG + 7 * seed + 13 * SID_IX[nm][sid]); j = pd.DataFrame(dict(c=a['A>B']['cols'], u=a['A>B']['s'])).merge(pd.DataFrame(dict(c=a['B>A']['cols'], v=a['B>A']['s'])), on='c')
        if len(j) >= 5: rs.append((sid, np.corrcoef(j.u, j.v)[0, 1]))
    rel_m['FEF'] = float(pd.DataFrame(rs, columns=['sid', 'r']).groupby('sid').r.mean().mean()); log(f'control: within-session split-half reliability of the subsampled FEF index = {rel_m["FEF"]:.3f} (full data: {dict(zip(REL.species, REL.mean_within_session_r))["FEF"]:.3f})')
    Em = E[(E.species == 'mouse') & (E['mode'] == 'interleaved')]; rows, LM, CM = [], [], {}
    for N in N_LIST:
        Cm = cells(Em, 'interleaved', N); Cf = cells(EC, 'interleaved', N); Cmix = pd.concat([Cm[Cm.species == 'mouse'], Cf[Cf.species == 'FEF']], ignore_index=True); CM[('interleaved', N)] = Cmix
        for y in OUTS:
            R = config_stats(Cmix, 'interleaved', N, y)
            for t in R['lmm']: LM.append(t.assign(N=N, y=y, control=f'FEF subsampled to {t_half} trials/half'))
            rows.append(dict(R['counts'], control=f'FEF subsampled to {t_half} trials/half'))
            if N == N_PRIMARY and y in ('gen', 'across'):
                fig_primary(Cmix, y, f'titration_control_trial_matched_{OUTS[y]}{TAGQ}', note=f'FEF: {t_half} trials/half')
    Emix = pd.concat([E[(E.species == 'mouse') & (E['mode'] == 'interleaved')], EC], ignore_index=True); RM, RMC, _ = rtm_table(Emix, rel_m, f'FEF subsampled to {t_half} trials/half')
    RM.to_csv(OUT + f'titration_rtm_lmm_trial_matched{TAGQ}.csv', index=False); RMC.to_csv(OUT + f'titration_rtm_crossfit_trial_matched{TAGQ}.csv', index=False)
    pd.concat(LM, ignore_index=True).to_csv(OUT + f'titration_control_trial_matched_lmm{TAGQ}.csv', index=False); pd.DataFrame(rows).to_csv(OUT + f'titration_control_trial_matched_counts{TAGQ}.csv', index=False)
    return dict(EC=EC, t_half=t_half, lmm=pd.concat(LM, ignore_index=True))

# ═══ 10. item 5: the %TI sweep with ONE absolute TI cut for both species ════════════════════════════════════════════════════════════════
N_SWEEP, SWEEP_K, N_DRAWS_CLS = 10, np.arange(0, 11, 2), _NS['N_DRAWS_CLS']
def sweep_task(arrays, rng_seed, cuts, n_draws):
    """sweep_job of Fig4_composition (cell 70fbb4e6), TI only, with the TI pool defined per `cuts`: None = the notebook's quartile TI class (per species),
    float = index-half snCCGP >= cut (one absolute cut for both species). Neurons are handled by their ORIGINAL column ids exactly as the notebook does."""
    rows = []
    for d, a in arrays.items():
        cols, cl, s, Xd, yd, cd = a['cols'], a['cl'], a['s'], a['Xd'], a['yd'], a['cd']; order = np.argsort(cols); sc = cols[order]
        for lab, cut in cuts.items():
            pool = cols[cl == 'TI'] if cut is None else cols[s >= cut]; rest = np.setdiff1d(cols, pool); rng = np.random.default_rng(rng_seed)
            for k in SWEEP_K:
                if len(pool) < k or len(rest) < N_SWEEP - k: continue
                draws = [np.concatenate([rng.choice(pool, k, replace=False), rng.choice(rest, N_SWEEP - k, replace=False)]) for _ in range(n_draws)]
                res = _mean_res([cd_decode(Xd[:, order[np.searchsorted(sc, c)]], yd, cd, seed=42 + i) for i, c in enumerate(draws)])
                if res: rows.append(dict(cut=lab, dir=d, k=int(k), pct=100 * k / N_SWEEP, n_pool=len(pool), n_group=len(cols), **res))
    return rows

def run_sweeps(n_jobs, recompute=False):
    vals = {name: np.concatenate([get_labels(name, m, s).snCCGP.to_numpy() for m, s in SPLITS if m == 'interleaved']) for name in SESS_OF}
    p75 = float(np.quantile(np.concatenate(list(vals.values())), .75)); cuts = {'quartile': None, f'abs {ABS_CUT_MOUSE}': ABS_CUT_MOUSE, f'pooled p75 {p75:.3f}': p75}
    key = hashlib.md5(json.dumps([list(cuts), [list(s) for s in SPLITS], N_DRAWS_CLS, COMP_NORM, group_signature(), 'v1'], default=str).encode()).hexdigest()[:10]; f = os.path.join(CACHE, f'titration_sweep_{key}.parquet')
    if os.path.exists(f) and not recompute: SW = pd.read_parquet(f); log('sweep table: cache hit')
    else:
        jobs = [(name, sid, mode, seed) for name in SESS_OF for sid in SESS_OF[name] for mode, seed in SPLITS]; log(f'sweeps: {len(jobs)} tasks x {len(cuts)} cuts')
        res = Parallel(n_jobs=n_jobs)(delayed(sweep_task)(session_arrays(*j), 1_000_003 * 2 + 1_009 * j[3] + SID_IX[j[0]][j[1]], cuts, N_DRAWS_CLS) for j in jobs)
        SW = pd.DataFrame([dict(dataset=j[0], sid=j[1], mode=j[2], seed=j[3], **r) for j, rows in zip(jobs, res) for r in rows]); SW.to_parquet(f, index=False)
    # validation: the quartile baseline must reproduce the notebook's cached sweep rows exactly (TI class, every session / split / level)
    TS = pd.read_csv(os.path.join(CACHE, 'comp_sweep_zctx.csv')); TS = TS[TS.cls == 'TI']; b = SW[SW.cut == 'quartile'].merge(TS, on=['dataset', 'sid', 'mode', 'seed', 'dir', 'k'], suffixes=('', '_cache'))
    mx = float(max(np.abs(b.across_cd - b.across_cd_cache).max(), np.abs(b.within_cd - b.within_cd_cache).max())); n_b = int((SW.cut == 'quartile').sum())
    if not QUICK: assert len(b) == n_b and mx < 1e-9, f'quartile baseline does not reproduce comp_sweep_zctx.csv (matched {len(b)} of {n_b}, max diff {mx})'
    log(f'sweeps: quartile baseline reproduces the cached Fig4 sweep ({len(b):,} rows, max |diff| {mx:.1e})')
    SW['species'] = SW.dataset.map(SPECIES); SW['animal'] = [SESS_OF[d][s]['animal'] for d, s in zip(SW.dataset, SW.sid)]
    SWS = SW.groupby(['species', 'animal', 'sid', 'mode', 'cut', 'pct'], as_index=False).agg(within_cd=('within_cd', 'mean'), across_cd=('across_cd', 'mean'), n_pool=('n_pool', 'mean'), n_rows=('k', 'size'))
    SL = []
    for (sp, an, sid, mode, cut), g in SWS.groupby(['species', 'animal', 'sid', 'mode', 'cut']):
        if len(g) < 3: continue
        SL.append(dict(species=sp, animal=an, sid=sid, mode=mode, cut=cut, n_levels=len(g), pct_max=g.pct.max(), slope_across=10 * linregress(g.pct, g.across_cd).slope, slope_within=10 * linregress(g.pct, g.within_cd).slope))
    SL = pd.DataFrame(SL); rows = []
    for (mode, cut), g0 in SL.groupby(['mode', 'cut']):
        gm, gf = g0[g0.species == 'mouse'], g0[g0.species == 'FEF']
        for sp, g in (('mouse', gm), ('FEF', gf)):
            per_an = g.groupby('animal').slope_across.mean(); rows.append(dict(mode=mode, cut=cut, species=sp, n_sessions=len(g), n_animals=g.animal.nunique(), n_full_range=int((g.pct_max == 100).sum()), max_level_median=g.pct_max.median(), slope_across=g.slope_across.mean(), sem_across=g.slope_across.sem(),
                                                                                       p_across=wsr(g.slope_across), animals_pos=f'{int((per_an > 0).sum())}/{len(per_an)}', slope_within=g.slope_within.mean(), sem_within=g.slope_within.sem(), p_within=wsr(g.slope_within)))
        if len(gm) >= 3 and len(gf) >= 3: rows.append(dict(mode=mode, cut=cut, species='FEF − mouse', slope_across=gf.slope_across.mean() - gm.slope_across.mean(), p_across=float(mannwhitneyu(gf.slope_across, gm.slope_across).pvalue), slope_within=gf.slope_within.mean() - gm.slope_within.mean(), p_within=float(mannwhitneyu(gf.slope_within, gm.slope_within).pvalue)))
    ST = pd.DataFrame(rows); lev = SWS.groupby(['mode', 'cut', 'species', 'pct']).agg(across=('across_cd', 'mean'), across_sem=('across_cd', 'sem'), within=('within_cd', 'mean'), within_sem=('within_cd', 'sem'), n_sessions=('sid', 'nunique')).reset_index()
    sh = pd.DataFrame([dict(cut=lab, species=SPECIES[name], cut_value=cut, share_of_neurons_above=float((vals[name] >= cut).mean())) for lab, cut in cuts.items() if cut is not None for name in SESS_OF])
    SWS.to_csv(OUT + f'titration_abs_sweep_sessions{TAGQ}.csv', index=False); SL.to_csv(OUT + f'titration_abs_sweep_slopes{TAGQ}.csv', index=False)
    ST.to_csv(OUT + f'titration_abs_sweep_stats{TAGQ}.csv', index=False); lev.to_csv(OUT + f'titration_abs_sweep_levels{TAGQ}.csv', index=False); sh.to_csv(OUT + f'titration_abs_sweep_share_above_cut{TAGQ}.csv', index=False)
    for ycol, ylab in (('across_cd', 'Across-task decoding acc.'), ('within_cd', 'Within-task decoding acc.')):
        fig, axs = plt.subplots(1, len(cuts), figsize=(PANEL_SIZE[0] * len(cuts), PANEL_SIZE[1]), sharey=True)
        for i, (ax, lab) in enumerate(zip(axs, cuts)):
            D = SWS[(SWS['mode'] == 'interleaved') & (SWS.cut == lab)]
            for sp in SPS:
                for _, g in D[D.species == sp].groupby('sid'): ax.plot(g.pct, g[ycol], color=SPC[sp], lw=.4, alpha=.2, zorder=1)
                m = D[D.species == sp].groupby('pct')[ycol].agg(['mean', 'sem', 'size']); m = m[m['size'] >= MIN_SESS]; ax.errorbar(m.index, m['mean'], yerr=m['sem'], color=SPC[sp], lw=1.4, marker='o', ms=3, capsize=1.5, zorder=3)
                st = ST[(ST['mode'] == 'interleaved') & (ST.cut == lab) & (ST.species == sp)]; ns = int(st.n_sessions.iloc[0]) if len(st) else 0
                ax.text(.03, .97 - .09 * SPS.index(sp), f'{sp} n={ns}', color=SPC[sp], fontsize=5, va='top', transform=ax.transAxes)
            ax.axhline(.5, color='k', ls='--', lw=.6); ax.set_xlim(-5, 105); ax.set_ylim(.3, 1.02); ax.set_xticks([0, 50, 100]); ax.set_xlabel('% TI in the 10-neuron decoder', fontsize=6)
            ax.set_title({'quartile': 'per-species quartile\n(as Fig 4c,d)'}.get(lab, f'one cut, both species\n{lab.replace("abs ", "TI ≥ ").replace("pooled p75 ", "pooled 75th pct = ")}'), fontsize=5.5)
            if i == 0: ax.set_ylabel(ylab, fontsize=6)
        fig.tight_layout(); fig.savefig(OUT + f'titration_abs_sweep_{ycol}{TAGQ}.svg', bbox_inches='tight', facecolor='white', edgecolor='none'); plt.close(fig)
    return dict(SW=SW, SWS=SWS, SL=SL, ST=ST, lev=lev, share=sh, cuts=cuts)

# ═══ main ══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
def main():
    validate(); stage = ARGS.stage; res = {}
    E, META = build_ensembles(ARGS.jobs, ARGS.recompute); res.update(E=E, META=META)
    if stage in ('stats', 'all'): res['stats'] = run_stats(E, META)
    if stage in ('stats', 'all'): res['control'] = run_control(E, ARGS.jobs, ARGS.recompute)
    if stage in ('sweep', 'all'): res['sweep'] = run_sweeps(ARGS.jobs, ARGS.recompute)
    log('done; outputs in', OUT); return res

if __name__ == '__main__': RESULTS = main()
