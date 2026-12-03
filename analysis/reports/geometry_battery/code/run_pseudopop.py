"""Design (c): the Bernardi-canonical 8-condition battery as a pseudo-population.

Conditions: context x stimulus x choice (ALL trials, so outcome = XOR(stim, choice)
is a genuine nonlinear dichotomy). Per-session this needs error trials and is
infeasible (median min cell = 2), so neurons are pooled across sessions and
pseudo-trials are built by sampling one real trial per session per condition.

Leakage guard (this repo has fabricated effects twice via leakage):
  real trials are split into disjoint TRAIN and TEST pools per (session, condition)
  BEFORE any resampling, so no real trial can appear on both sides. Asserted.

Saturation guard: CCGP/SD saturate when n_neurons >> n_trials, so neuron count is
swept explicitly and CI/CD are always matched on it.
"""
import os, sys, pickle, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from geometry import balanced_dichotomies, ccgp_dichotomy, decode_dichotomy_cv, parallelism_score, _clf

LEVELS = [(c, st, ch) for c in (1, 2) for st in (-1, 1) for ch in (-1, 1)]
LUT = {lv: i for i, lv in enumerate(LEVELS)}
NAMED = {
    'context':  ([i for lv, i in LUT.items() if lv[0] == 1], [i for lv, i in LUT.items() if lv[0] == 2]),
    'stimulus': ([i for lv, i in LUT.items() if lv[1] == -1], [i for lv, i in LUT.items() if lv[1] == 1]),
    'choice':   ([i for lv, i in LUT.items() if lv[2] == -1], [i for lv, i in LUT.items() if lv[2] == 1]),
    'outcome':  ([i for lv, i in LUT.items() if lv[1] * lv[2] == 1], [i for lv, i in LUT.items() if lv[1] * lv[2] == -1]),
}
DICHS = balanced_dichotomies(range(8))
N_PSEUDO = 30            # pseudo-trials per condition, per split
N_DRAWS = 10


def session_pools(s, epoch, rng, floor):
    """Per-condition disjoint train/test real-trial index pools for one session."""
    t = s['trials']
    key = list(zip(t['context'], t['stim'], t['ch']))
    cond = np.array([LUT[k] for k in key])
    pools = {}
    for c in range(8):
        idx = np.flatnonzero(cond == c)
        if len(idx) < floor:
            return None
        idx = rng.permutation(idx)
        cut = max(1, len(idx) // 2)
        tr, te = idx[:cut], idx[cut:]
        if len(te) == 0:
            return None
        assert not (set(tr.tolist()) & set(te.tolist())), 'pseudo-pop trial leakage'
        pools[c] = (tr, te)
    return pools, s['epochs'][epoch]


def build_pseudo(sessions, epoch, rng, floor):
    """Return X_tr, y_tr, X_te, y_te (pseudo-trials x pooled neurons) and neuron table."""
    parts, neu_tables = [], []
    for sid, s in sessions:
        got = session_pools(s, epoch, rng, floor)
        if got is None:
            continue
        pools, E = got
        resp = s['neurons']['is_responsive'].to_numpy()
        Xtr = np.empty((8 * N_PSEUDO, int(resp.sum())), np.float32)
        Xte = np.empty_like(Xtr)
        for c in range(8):
            tr, te = pools[c]
            sl = slice(c * N_PSEUDO, (c + 1) * N_PSEUDO)
            Xtr[sl] = E[rng.choice(tr, N_PSEUDO, replace=True)][:, resp]
            Xte[sl] = E[rng.choice(te, N_PSEUDO, replace=True)][:, resp]
        parts.append((Xtr, Xte))
        nt = s['neurons'][resp].copy()
        nt['sid'] = sid
        neu_tables.append(nt)
    if not parts:
        return None
    Xtr = np.hstack([p[0] for p in parts])
    Xte = np.hstack([p[1] for p in parts])
    y = np.repeat(np.arange(8), N_PSEUDO)
    return Xtr, Xte, y, pd.concat(neu_tables, ignore_index=True), len(parts)


def eval_pop(Xtr, Xte, y, cols):
    """CCGP / SD / PS on a fixed neuron subset, train pool -> test pool."""
    A, B = Xtr[:, cols], Xte[:, cols]
    out = {'n_neurons': len(cols)}
    sd = []
    for dA, dB in DICHS:
        m_tr = np.isin(y, dA + dB)
        ytr = np.isin(y[m_tr], dA).astype(int)
        sd.append(_clf().fit(A[m_tr], ytr).score(B[m_tr], ytr))
    out['sd'] = float(np.mean(sd))
    for label, (dA, dB) in NAMED.items():
        accs = []
        for a_out in dA:
            for b_out in dB:
                tr = np.isin(y, [c for c in dA if c != a_out] + [c for c in dB if c != b_out])
                te = np.isin(y, [a_out, b_out])
                assert not (set(y[tr]) & set(y[te])), 'CCGP leakage'
                ytr = np.isin(y[tr], dA).astype(int)
                yte = np.isin(y[te], dA).astype(int)
                accs.append(_clf().fit(A[tr], ytr).score(B[te], yte))
        out[f'ccgp_{label}'] = float(np.mean(accs))
        m = np.isin(y, dA + dB)
        out[f'dec_{label}'] = float(_clf().fit(A[m], np.isin(y[m], dA).astype(int))
                                    .score(B[m], np.isin(y[m], dA).astype(int)))
        out[f'ps_{label}'] = parallelism_score(np.vstack([A, B]), np.concatenate([y, y]), dA, dB)
    return out


def one_draw(cache, epoch, floor, draw, n_neu_list):
    rng = np.random.default_rng(1000 * draw + floor * 7 + (epoch == 'stim'))
    built = build_pseudo(list(cache.items()), epoch, rng, floor)
    if built is None:
        return []
    Xtr, Xte, y, neu, n_sess = built
    cpi = neu['vis_aud_ci'].abs().to_numpy()
    fde = neu['test_frac_dev'].to_numpy()
    cls = neu['neuron_class'].to_numpy()
    pos = np.arange(len(neu))
    is_ci, is_cd = cpi < 0.1, cpi >= 0.8
    ns = ~np.isin(cls, ['Visual', 'Audio'])

    # FDE-matched CI/CD index pools (decile-stratified over the pooled distribution)
    both = np.concatenate([pos[is_ci], pos[is_cd]])
    edges = np.quantile(fde[both], np.linspace(0, 1, 11)); edges[-1] += 1e-9
    bins = np.digitize(fde, edges) - 1
    fm_ci, fm_cd = [], []
    for b in range(10):
        a, c = pos[is_ci & (bins == b)], pos[is_cd & (bins == b)]
        k = min(len(a), len(c))
        if k:
            fm_ci.append(rng.choice(a, k, replace=False))
            fm_cd.append(rng.choice(c, k, replace=False))
    fm_ci = np.concatenate(fm_ci) if fm_ci else np.array([], int)
    fm_cd = np.concatenate(fm_cd) if fm_cd else np.array([], int)

    groups = {'CI_nm': pos[is_ci], 'CD_nm': pos[is_cd], 'rand_nm': pos,
              'CI_fm': fm_ci, 'CD_fm': fm_cd,
              'CI_ns': pos[is_ci & ns], 'CD_ns': pos[is_cd & ns]}
    rows = []
    for n_neu in n_neu_list:
        for name, pool in groups.items():
            if len(pool) < n_neu:
                continue
            cols = rng.choice(pool, n_neu, replace=False)
            r = eval_pop(Xtr, Xte, y, cols)
            rows.append(dict(epoch=epoch, floor=floor, draw=draw, subpop=name,
                             n_sessions=n_sess, n_pool=len(pool), **r))
    return rows


def main():
    cache = pickle.load(open(os.path.join(HERE, 'epoch_cache.pkl'), 'rb'))
    jobs = [(e, f, d) for e in ('stim', 'choice') for f in (2, 3, 5) for d in range(N_DRAWS)]
    out = Parallel(n_jobs=12, verbose=10)(
        delayed(one_draw)(cache, e, f, d, [50, 100, 200, 400]) for e, f, d in jobs)
    df = pd.DataFrame([r for rs in out for r in rs])
    p = os.path.join(HERE, 'battery_pseudopop.csv')
    df.to_csv(p, index=False)
    print(f'\n{len(df):,} rows -> {p}')
    if len(df):
        print(df[df.floor == 2].groupby(['epoch', 'n_neurons', 'subpop'])[
            ['sd', 'ccgp_choice', 'ccgp_outcome', 'ps_choice']].mean().to_string())


if __name__ == '__main__':
    main()
