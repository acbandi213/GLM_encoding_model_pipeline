"""Phase 1/2/3: run the geometry battery per session on the real data.

Designs
  D4    context x choice, CORRECT trials only          -> 4 conditions,  3 dichotomies
  D8b   context x choice x prev_choice, ALL trials     -> 8 conditions, 35 dichotomies
  D8b_c same, CORRECT trials only (outcome-nuisance control)

Subpopulations (per session, responsive neurons only)
  all, CI, CD, INT                        unmatched descriptives
  CI_nm / CD_nm                           n-matched  (subsampled to min(nCI,nCD))
  CI_fm / CD_fm                           n + FDE-matched (FDE-decile stratified)
  CI_ns / CD_ns                           n-matched, sensory encoding classes removed
  rand                                    size-matched random draw (null for subpop claims)
  dec0..dec9                              |CPI| deciles, n-matched across bins
  *_shuf                                  condition labels permuted across trials

Output: tidy long CSV, one row per (session, epoch, design, subpop, draw).
"""
import os, sys, pickle, time, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from geometry import run_battery, balanced_dichotomies

N_DRAWS = 8          # draws for matched comparisons
N_DRAWS_DEC = 3       # draws per |CPI| decile
MIN_NEURONS = 15      # skip a subpopulation below this
MIN_CELL = {'D4': 8, 'D8b': 4, 'D8b_c': 4}


# ── designs ───────────────────────────────────────────────────────────────
def build_design(trials, design):
    """Return (row_mask, condition_ids, named_dichotomies) or None."""
    t = trials
    if design == 'D4':
        m = (t['oc'] == 1).to_numpy()
        keys = list(zip(t.loc[m, 'context'], t.loc[m, 'ch']))
        levels = [(c, ch) for c in (1, 2) for ch in (-1, 1)]
        named_fn = {'context': lambda k: k[0] == 1,
                    'choice':  lambda k: k[1] == -1,
                    'xor':     lambda k: (k[0] == 1) == (k[1] == -1)}
    elif design in ('D8b', 'D8b_c'):
        m = (t['oc'] == 1).to_numpy() if design == 'D8b_c' else np.ones(len(t), bool)
        keys = list(zip(t.loc[m, 'context'], t.loc[m, 'ch'], t.loc[m, 'pc']))
        levels = [(c, ch, pc) for c in (1, 2) for ch in (-1, 1) for pc in (-1, 1)]
        named_fn = {'context':     lambda k: k[0] == 1,
                    'choice':      lambda k: k[1] == -1,
                    'prev_choice': lambda k: k[2] == -1}
    else:
        raise ValueError(design)

    lut = {lv: i for i, lv in enumerate(levels)}
    cond = np.array([lut[k] for k in keys])
    if len(np.unique(cond)) != len(levels):
        return None
    named = {}
    for nm, fn in named_fn.items():
        A = [lut[lv] for lv in levels if fn(lv)]
        B = [lut[lv] for lv in levels if not fn(lv)]
        if len(A) == len(B):
            named[nm] = (A, B)
    return np.flatnonzero(m), cond, named


# ── neuron subpopulation specs ────────────────────────────────────────────
SENSORY = {'Visual', 'Audio'}


def subpop_specs(neu, rng):
    """List of (name, draw_id, positional-index-array) into the responsive matrix."""
    r = neu[neu['is_responsive']].reset_index(drop=True)
    pos = np.arange(len(r))
    cpi = r['vis_aud_ci'].abs().to_numpy()
    fde = r['test_frac_dev'].to_numpy()
    cls = r['neuron_class'].to_numpy()
    is_ci, is_cd = cpi < 0.1, cpi >= 0.8
    is_int = ~is_ci & ~is_cd
    specs = [('all', 0, pos), ('CI', 0, pos[is_ci]), ('CD', 0, pos[is_cd]),
             ('INT', 0, pos[is_int])]

    def nmatch(a, b, tag, draws=N_DRAWS):
        n = min(len(a), len(b))
        if n < MIN_NEURONS:
            return
        for d in range(draws):
            specs.append((f'CI_{tag}', d, rng.choice(a, n, replace=False)))
            specs.append((f'CD_{tag}', d, rng.choice(b, n, replace=False)))
            specs.append((f'rand_{tag}', d, rng.choice(pos, n, replace=False)))

    nmatch(pos[is_ci], pos[is_cd], 'nm')

    # n + FDE matched: stratify on deciles of the pooled CI/CD FDE distribution
    both = np.concatenate([pos[is_ci], pos[is_cd]])
    if len(both) > 20:
        edges = np.quantile(fde[both], np.linspace(0, 1, 11))
        edges[-1] += 1e-9
        bins = np.digitize(fde, edges) - 1
        for d in range(N_DRAWS):
            sel_ci, sel_cd = [], []
            for b in range(10):
                a = pos[is_ci & (bins == b)]
                c = pos[is_cd & (bins == b)]
                k = min(len(a), len(c))
                if k:
                    sel_ci.append(rng.choice(a, k, replace=False))
                    sel_cd.append(rng.choice(c, k, replace=False))
            if sel_ci and sum(len(s) for s in sel_ci) >= MIN_NEURONS:
                specs.append(('CI_fm', d, np.concatenate(sel_ci)))
                specs.append(('CD_fm', d, np.concatenate(sel_cd)))

    # non-sensory (drop Visual/Audio encoding classes), n-matched
    ns = ~np.isin(cls, list(SENSORY))
    nmatch(pos[is_ci & ns], pos[is_cd & ns], 'ns')

    # |CPI| deciles, n-matched across bins
    q = np.quantile(cpi, np.linspace(0, 1, 11))
    q[-1] += 1e-9
    dbin = np.clip(np.digitize(cpi, q) - 1, 0, 9)
    sizes = [int((dbin == b).sum()) for b in range(10)]
    nd = min(sizes)
    if nd >= MIN_NEURONS:
        for b in range(10):
            pool = pos[dbin == b]
            for d in range(N_DRAWS_DEC):
                specs.append((f'dec{b}', d, rng.choice(pool, nd, replace=False)))
    return specs, r


# ── per-session worker ────────────────────────────────────────────────────
def run_session(sid, s, epochs=('stim', 'choice'), designs=('D4', 'D8b', 'D8b_c')):
    rng = np.random.default_rng(abs(hash(sid)) % (2**32))
    specs, r_neu = subpop_specs(s['neurons'], rng)
    resp = s['neurons']['is_responsive'].to_numpy()
    rows = []
    for design in designs:
        built = build_design(s['trials'], design)
        if built is None:
            continue
        row_idx, cond, named = built
        # balance trials across conditions
        counts = np.bincount(cond, minlength=cond.max() + 1)
        if counts.min() < MIN_CELL[design]:
            continue
        dichs = balanced_dichotomies(sorted(np.unique(cond).tolist()))
        # non-task dichotomies -> CCGP/PS null distribution (sampled, for cost)
        named_sets = {frozenset(map(frozenset, v)) for v in named.values()}
        nontask = [d for d in dichs if frozenset(map(frozenset, d)) not in named_sets]
        ccgp_null = [nontask[i] for i in rng.choice(len(nontask),
                     min(6, len(nontask)), replace=False)] if nontask else None
        keep = []
        for c in np.unique(cond):
            pool = np.flatnonzero(cond == c)
            keep.append(rng.choice(pool, counts.min(), replace=False))
        keep = np.concatenate(keep)
        cond_b = cond[keep]
        cond_shuf = rng.permutation(cond_b)

        for epoch in epochs:
            Xfull = s['epochs'][epoch][:, resp][row_idx][keep]
            for name, draw, nidx in specs:
                if len(nidx) < MIN_NEURONS:
                    continue
                X = Xfull[:, nidx]
                res = run_battery(X, cond_b, dichotomies=dichs, named=named,
                                  ccgp_dichotomies=ccgp_null)
                rows.append(dict(sid=sid, epoch=epoch, design=design, subpop=name,
                                 draw=draw, shuffled=False, n_per_cond=int(counts.min()),
                                 **res))
                if name in ('all', 'CI_nm', 'CD_nm', 'CI_fm', 'CD_fm') and draw == 0:
                    res0 = run_battery(X, cond_shuf, dichotomies=dichs, named=named)
                    rows.append(dict(sid=sid, epoch=epoch, design=design, subpop=name,
                                     draw=draw, shuffled=True, n_per_cond=int(counts.min()),
                                     **res0))
    return rows


def main():
    cache = pickle.load(open(os.path.join(HERE, 'epoch_cache.pkl'), 'rb'))
    items = list(cache.items())
    t0 = time.time()
    out = Parallel(n_jobs=20, verbose=10)(delayed(run_session)(sid, s) for sid, s in items)
    df = pd.DataFrame([r for rs in out for r in rs])
    p = os.path.join(HERE, 'battery_persession.csv')
    df.to_csv(p, index=False)
    print(f'\n{len(df):,} rows in {(time.time()-t0)/60:.1f} min -> {p}')
    print(df.groupby(['design', 'subpop']).size().head(40).to_string())


if __name__ == '__main__':
    main()
