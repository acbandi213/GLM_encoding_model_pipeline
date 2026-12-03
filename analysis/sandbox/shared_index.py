"""One cross-task generalization index for both species, with ONE pair of TI / TD cuts (paper_figures/extra_cross_species_index.ipynb).

Figure 4 e, k cut TI / TD inside each species (20 % each by construction). Here the two species' choice neurons are pooled, the cuts
are the bottom / top 20 % of all pooled neurons (so TD and TI have the same neuron count), and the TI / TD mix of each species is read
off those shared cuts. The mouse is 88 % of the pooled neurons, so the cuts sit close to the mouse's own Figure 4 cuts.
Everything starts from the sandbox label table (`sb.label_table(S)`), i.e. the same index and the same neurons as Figure 4.
ALL FIGURE CODE LIVES IN THE NOTEBOOK. First explored in analysis/sandbox/master_index/ (README there).
"""
import os
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from analysis.sandbox import sandbox as sb

MOUSE, FEF = 'Mouse PPC — choice', 'Macaque FEF — hemifield'
Q_TD, Q_TI = 0.20, 0.80          # shared cuts: bottom / top 20 % of all pooled neurons (both species, every neuron counted once)
MIN_NEURONS = 10                 # a session needs this many choice neurons for a % TI / % TD (2x this for the neuron-split design)
N_BOOT = 1000
NC_SPLITS = 10                   # neuron splits per trial split in link_table (the paper's 'full' setting)


# ── neuron table ────────────────────────────────────────────────────────────────────────────────────────────────
def neuron_table(L):
    """One row per choice neuron: x = the index on all trials, wmax = best-task within-task accuracy, w = 1 (neuron weight within its species)."""
    A = L[L.half == 'all'][['dataset', 'sid', 'col', 'snCCGP', 'sn_within', 'wmax']].rename(columns={'snCCGP': 'x'}).reset_index(drop=True)
    A['animal'] = [sb.SESS_OF[n][s]['animal'] for n, s in zip(A.dataset, A.sid)]; A['w'] = 1.0
    return A


def reliability(L):
    """Per species: split-half r of the index (mean over trial splits) and its Spearman-Brown value for the all-trial index."""
    H = L[L.half != 'all'].pivot_table(index=['dataset', 'sid', 'col', 'seed'], columns='half', values='snCCGP').reset_index(); out = {}
    for name, h in H.groupby('dataset'):
        r = float(np.mean([g.A.corr(g.B) for _, g in h.groupby('seed')])); out[name] = dict(r_half=r, r_full=2 * r / (1 + r))
    return out


# ── shared cuts ─────────────────────────────────────────────────────────────────────────────────────────────────
def wquantile(x, w, q):
    o = np.argsort(x); x, w = np.asarray(x)[o], np.asarray(w)[o]; c = (np.cumsum(w) - .5 * w) / w.sum()
    return float(np.interp(q, c, x))


def pooled_cuts(D):
    """(TD cut, TI cut): TD = x <= the lowest 20 % of the pooled neurons, TI = x >= the highest 20 %. With every weight 1 (all versions but
    'tuning') the cuts are order statistics, so the two classes hold the same number of neurons; otherwise weighted quantiles."""
    if np.allclose(D.w, 1.0):
        x = np.sort(D.x.to_numpy()); k = int(round(Q_TD * len(x))); return float(x[k - 1]), float(x[len(x) - k])
    return wquantile(D.x, D.w, Q_TD), wquantile(D.x, D.w, Q_TI)


def species_pct(D, cuts):
    lo, hi = cuts
    return {name: dict(TD=100 * np.average(d.x <= lo, weights=d.w), TI=100 * np.average(d.x >= hi, weights=d.w)) for name, d in D.groupby('dataset')}


def session_table(D, cuts):
    """Per session with >= MIN_NEURONS choice neurons: n, % TD and % TI under the shared cuts, mean index."""
    lo, hi = cuts
    T = D.groupby(['dataset', 'sid', 'animal']).apply(lambda d: pd.Series(dict(n=len(d), pct_TD=100 * np.mean(d.x <= lo), pct_TI=100 * np.mean(d.x >= hi), mean_x=d.x.mean()))).reset_index()
    return T[T.n >= MIN_NEURONS].reset_index(drop=True)


def species_mixed_model(T, col):
    """col ~ species with animal as a random intercept (REML). Returns the monkey − mouse estimate, its 95 % interval, p and the session count."""
    import statsmodels.formula.api as smf
    D = T.assign(fef=(T.dataset == FEF).astype(int)); m = smf.mixedlm(f'{col} ~ fef', D, groups=D.animal).fit(reml=True); ci = m.conf_int().loc['fef']
    return dict(diff=float(m.params['fef']), lo=float(ci[0]), hi=float(ci[1]), p=float(m.pvalues['fef']), n=len(D), n_animals=int(D.animal.nunique()))


# ── controls ────────────────────────────────────────────────────────────────────────────────────────────────────
def variant(A, rel, kind):
    """The neuron table for one version of the index.
    'raw'     the index as it is
    'tuning'  mouse neurons reweighted so best-task within-task accuracy (wmax, bins of 0.025) is distributed as in the monkey
    'noise'   each index shrunk toward its session mean by the reliability of the all-trial index"""
    D = A.copy()
    if kind == 'tuning':
        edges = np.arange(.40, 1.0001, .025); b = np.clip(np.digitize(D.wmax, edges), 1, len(edges) - 1); m = (D.dataset == MOUSE).to_numpy()
        pf = np.bincount(b[~m], minlength=len(edges) + 1) / (~m).sum(); pm = np.bincount(b[m], minlength=len(edges) + 1) / m.sum()
        D.loc[m, 'w'] = np.divide(pf, pm, out=np.zeros_like(pf), where=pm > 0)[b[m]]
    elif kind == 'noise':
        mu = D.groupby(['dataset', 'sid']).x.transform('mean'); r = D.dataset.map(lambda n: rel[n]['r_full']); D['x'] = mu + r * (D.x - mu)
    elif kind != 'raw': raise ValueError(kind)
    return D


def boot_diff(D, n_boot=N_BOOT, seed=0):
    """Session bootstrap (sessions resampled within species, cuts recomputed each time): columns = mouse − monkey difference in % TD, % TI."""
    groups = {name: [g for _, g in d.groupby('sid')] for name, d in D.groupby('dataset')}; rng = np.random.default_rng(seed); out = []
    for _ in range(n_boot):
        B = pd.concat([groups[n][i] for n in groups for i in rng.integers(0, len(groups[n]), len(groups[n]))], ignore_index=True)
        p = species_pct(B, pooled_cuts(B)); out.append((p[MOUSE]['TD'] - p[FEF]['TD'], p[MOUSE]['TI'] - p[FEF]['TI']))
    return np.array(out)


def control_table(A, rel, kinds=(('all neurons', 'raw'), ('tuning matched', 'tuning'), ('noise corrected', 'noise'))):
    """{label: dict(D, cuts, pct, boot)} for every version of the index."""
    R = {}
    for label, kind in kinds:
        D = variant(A, rel, kind); cuts = pooled_cuts(D); R[label] = dict(D=D, cuts=cuts, pct=species_pct(D, cuts), boot=boot_diff(D))
    return R


# ── composition vs decoding with shared cuts (the Figure 4 f, g design) ─────────────────────────────────────────
def half_cuts(L):
    """Shared cuts for every (trial split, label half): bottom / top 20 % of that half's index over all pooled neurons."""
    out = {}
    for (seed, h), d in L[L.half != 'all'].groupby(['seed', 'half']):
        out[(int(seed), h)] = pooled_cuts(pd.DataFrame(dict(x=d.snCCGP.to_numpy(), w=1.0)))
    return out


def _link_job(name, sid, e, six, Ls, cuts, S):
    g = np.asarray(e['group'], int); rows = []
    if len(g) < 2 * MIN_NEURONS: return rows
    for seed in range(S['splits']):
        A, B = sb.make_halves(e['y'], e['ctx'], seed=seed, mode=S['halves']); rng = np.random.default_rng([3, seed, six])
        for lh, m in (('A', B), ('B', A)):                      # index from trial half lh, decoding on the other half's trials m
            x = Ls[(Ls.seed == seed) & (Ls.half == lh)].set_index('col').snCCGP; lo, hi = cuts[(seed, lh)]
            Xd, yd, cd = sb.prep_X(e, m, S), e['y'][m], e['ctx'][m]
            for _ in range(NC_SPLITS):
                perm = rng.permutation(g); P, Q = perm[: len(g) // 2], perm[len(g) // 2:]
                for pc, dc in ((P, Q), (Q, P)):                 # % TI / % TD counted on pc, decoded from the other neurons dc
                    r = sb.cd_decode(Xd[:, dc], yd, cd, S)
                    if r is None: continue
                    xv = x.reindex(pc).dropna()
                    rows.append(dict(dataset=name, sid=sid, seed=seed, half=lh, pct_TI=100 * np.mean(xv >= hi), pct_TD=100 * np.mean(xv <= lo), within_cd=r['within_cd'], across_cd=r['across_cd']))
    return rows


def link_table(L, S, verbose=True):
    """Per session (>= 2 * MIN_NEURONS choice neurons): % TI and % TD under the shared cuts on one half of the neurons (index from one trial
    half) and the within- / across-task accuracy decoded from the other neurons on the other trial half; mean over trial splits, both
    directions and NC_SPLITS neuron splits. The Figure 4 f, g design (sb._nc_job 'neuron_split') with shared instead of per-species cuts."""
    f = sb.cache_path(S, 'x_shared_cuts_link_pooled20', sb.DEC_KEYS)   # cuts = 20 % of pooled neurons (the species-balanced draft was 'x_shared_cuts_link')
    if os.path.exists(f): return pd.read_csv(f)
    cuts = half_cuts(L); Lh = L[L.half != 'all']
    jobs = [(n, s, sb.SESS_OF[n][s], sb.SID_IX[n][s], Lh[(Lh.dataset == n) & (Lh.sid == s)], cuts, S) for n in sb.SESS_OF for s in sb.SESS_OF[n]]
    rows = [r for rr in Parallel(n_jobs=sb.N_JOBS)(delayed(_link_job)(*j) for j in jobs) for r in rr]
    T = pd.DataFrame(rows).groupby(['dataset', 'sid'], as_index=False)[['pct_TI', 'pct_TD', 'within_cd', 'across_cd']].mean()
    T = sb.add_animal(T); T.to_csv(f, index=False)
    if verbose: print(f'shared-cut link table: {T.groupby("dataset").size().to_dict()} sessions -> {f}')
    return T
