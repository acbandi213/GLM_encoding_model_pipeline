"""Is CD's high context-CCGP circular?

CD is DEFINED by |CPI| >= 0.8, i.e. a large per-context difference in the encoding
model's held-out FDE. The worry: that might mechanically force context decodability.

But FDE is *predictive performance*, not mean activity, and a context decoder reads
mean activity. So the question is empirical, and there are two tests:

  1. How strongly does |CPI| actually relate to single-neuron context selectivity
     (a d-prime on mean activity between contexts)?
  2. THE DECISIVE ONE: match CI and CD on that d-prime (decile-stratified, exactly as
     for FDE) and re-run. If CD still carries more context CCGP at matched single-neuron
     context selectivity, the effect is population geometry, not a restatement of the label.

Also reports the reverse control: choice CCGP under the same d-prime matching.
"""
import os, sys, pickle, warnings
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr
from joblib import Parallel, delayed

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from geometry import balanced_dichotomies, run_battery

CACHE = '/Volumes/Akhil Data/Akhil/ProcessedData/geometry_epoch_cache.pkl'
N_DRAWS, MIN_N = 8, 15
LEVELS = [(c, ch, pc) for c in (1, 2) for ch in (-1, 1) for pc in (-1, 1)]
LUT = {lv: i for i, lv in enumerate(LEVELS)}
NAMED = {
    'context':     ([LUT[l] for l in LEVELS if l[0] == 1], [LUT[l] for l in LEVELS if l[0] == 2]),
    'choice':      ([LUT[l] for l in LEVELS if l[1] == -1], [LUT[l] for l in LEVELS if l[1] == 1]),
    'prev_choice': ([LUT[l] for l in LEVELS if l[2] == -1], [LUT[l] for l in LEVELS if l[2] == 1]),
}
DICHS = balanced_dichotomies(range(8))


def context_dprime(E, ctx):
    """Per-neuron |mean_vis - mean_aud| / pooled SD — what a context decoder reads."""
    a, b = E[ctx == 1], E[ctx == 2]
    sd = np.sqrt((a.var(0) + b.var(0)) / 2) + 1e-9
    return np.abs(a.mean(0) - b.mean(0)) / sd


def one_session(sid, s):
    rng = np.random.default_rng(abs(hash(sid)) % 2**32)
    neu = s['neurons']
    resp = neu['is_responsive'].to_numpy()
    r = neu[resp].reset_index(drop=True)
    pos = np.arange(len(r))
    cpi = r['vis_aud_ci'].abs().to_numpy()
    is_ci, is_cd = cpi < 0.1, cpi >= 0.8

    t = s['trials']
    cond = np.array([LUT[k] for k in zip(t['context'], t['ch'], t['pc'])])
    if len(np.unique(cond)) < 8:
        return [], []
    counts = np.bincount(cond, minlength=8)
    if counts.min() < 4:
        return [], []
    keep = np.concatenate([rng.choice(np.flatnonzero(cond == c), counts.min(), replace=False)
                           for c in range(8)])
    cond_b = cond[keep]

    corr_rows, res_rows = [], []
    for epoch in ['stim', 'choice']:
        E = s['epochs'][epoch][:, resp]
        dpr = context_dprime(E, t['context'].to_numpy())
        rho, p = spearmanr(cpi, dpr)
        corr_rows.append(dict(sid=sid, epoch=epoch, rho=rho, p=p, n=len(cpi),
                              dpr_CI=float(dpr[is_ci].mean()) if is_ci.any() else np.nan,
                              dpr_CD=float(dpr[is_cd].mean()) if is_cd.any() else np.nan))

        # d-prime-matched CI / CD, decile-stratified over the pooled CI+CD distribution
        both = np.concatenate([pos[is_ci], pos[is_cd]])
        if len(both) < 20:
            continue
        edges = np.quantile(dpr[both], np.linspace(0, 1, 11)); edges[-1] += 1e-9
        bins = np.digitize(dpr, edges) - 1
        Ek = E[keep]
        for d in range(N_DRAWS):
            sel_ci, sel_cd = [], []
            for b in range(10):
                a, c = pos[is_ci & (bins == b)], pos[is_cd & (bins == b)]
                k = min(len(a), len(c))
                if k:
                    sel_ci.append(rng.choice(a, k, replace=False))
                    sel_cd.append(rng.choice(c, k, replace=False))
            if not sel_ci or sum(len(z) for z in sel_ci) < MIN_N:
                continue
            for nm, cols in [('CI_dm', np.concatenate(sel_ci)), ('CD_dm', np.concatenate(sel_cd))]:
                out = run_battery(Ek[:, cols], cond_b, dichotomies=DICHS, named=NAMED)
                res_rows.append(dict(sid=sid, epoch=epoch, subpop=nm, draw=d,
                                     dprime=float(dpr[cols].mean()), **out))
    return corr_rows, res_rows


def main():
    cache = pickle.load(open(CACHE, 'rb'))
    out = Parallel(n_jobs=20, verbose=5)(delayed(one_session)(sid, s) for sid, s in cache.items())
    corr = pd.DataFrame([r for c, _ in out for r in c])
    res = pd.DataFrame([r for _, v in out for r in v])
    corr.to_csv(os.path.join(HERE, 'context_dprime_corr.csv'), index=False)
    res.to_csv(os.path.join(HERE, 'context_dprime_matched.csv'), index=False)

    print('\n' + '=' * 72)
    print('TEST 1 — does |CPI| track single-neuron context selectivity (d-prime)?')
    print('=' * 72)
    for ep, g in corr.groupby('epoch'):
        print(f'  {ep:6s} Spearman rho(|CPI|, context d-prime) = {g.rho.mean():+.3f} '
              f'+- {g.rho.sem():.3f}  ({(g.p<0.05).sum()}/{len(g)} sessions p<0.05)')
        print(f'         mean d-prime: CI={g.dpr_CI.mean():.3f}  CD={g.dpr_CD.mean():.3f}')

    print('\n' + '=' * 72)
    print('TEST 2 — CI vs CD matched on context d-prime  [THE DECISIVE CONTROL]')
    print('=' * 72)
    m = res.groupby(['sid', 'epoch', 'subpop'])[
        ['ccgp_context', 'ps_context', 'ccgp_choice', 'ps_choice', 'sd', 'dprime', 'n_neurons']
    ].mean().reset_index()
    for ep in ['choice', 'stim']:
        g = m[m.epoch == ep]
        print(f'\n-- {ep} epoch --')
        for meas in ['ccgp_context', 'ps_context', 'ccgp_choice', 'ps_choice', 'sd', 'dprime']:
            w = g.pivot(index='sid', columns='subpop', values=meas).dropna()
            if len(w) < 5:
                continue
            p = wilcoxon(w.CI_dm, w.CD_dm).pvalue
            print(f'  {meas:13s} CI={w.CI_dm.mean():.3f}  CD={w.CD_dm.mean():.3f}  '
                  f'd={w.CI_dm.mean()-w.CD_dm.mean():+.3f}  p={p:.2g}  '
                  f'CI>CD in {(w.CI_dm>w.CD_dm).mean()*100:3.0f}%  n={len(w)}')


if __name__ == '__main__':
    main()
