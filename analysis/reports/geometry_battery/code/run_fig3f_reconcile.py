"""Reconcile CCGP(choice | across context) with the published Fig. 3f gap (0.93 vs 0.55).

Fig. 3f differs from the battery in four ways. Peel them off one at a time:
  1. CD threshold 0.9 (not 0.8)
  2. neuron counts UNMATCHED (CI median 162 vs CD 73)
  3. correct trials only
  4. a wider concatenated window (the 'fig3f' epoch in the cache)
"""
import os, sys, pickle, warnings
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from joblib import Parallel, delayed

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from geometry import _clf

CACHE = '/Volumes/Akhil Data/Akhil/ProcessedData/geometry_epoch_cache.pkl'
N_DRAWS, MIN_N = 8, 10

VARIANTS = [
    # label,                    cd_thr, matched, correct_only, epoch
    ('battery (0.8, matched, all trials, choice ep)', 0.8, True,  False, 'choice'),
    ('+ CD threshold 0.9',                            0.9, True,  False, 'choice'),
    ('+ unmatched n',                                 0.9, False, False, 'choice'),
    ('+ correct trials only',                         0.9, False, True,  'choice'),
    ('+ Fig-3f window  == full Fig-3f recipe',        0.9, False, True,  'fig3f'),
]


def ccgp_choice_across_context(X, ctx, ch):
    """Train the choice decoder in one context, test in the other; average directions."""
    accs = []
    for a, b in [(1, 2), (2, 1)]:
        mtr, mte = ctx == a, ctx == b
        ytr, yte = (ch[mtr] == 1).astype(int), (ch[mte] == 1).astype(int)
        if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
            continue
        accs.append(_clf().fit(X[mtr], ytr).score(X[mte], yte))
    return float(np.mean(accs)) if accs else np.nan


def balance_by_choice_within_context(t, rng):
    """Equalise left/right choice counts within each context (the Fig-2/3 convention)."""
    keep = []
    for c in (1, 2):
        idx = {v: np.flatnonzero((t['context'].to_numpy() == c) & (t['ch'].to_numpy() == v))
               for v in (-1, 1)}
        n = min(len(idx[-1]), len(idx[1]))
        if n < 5:
            return None
        for v in (-1, 1):
            keep.append(rng.choice(idx[v], n, replace=False))
    return np.concatenate(keep)


def one_session(sid, s):
    rng = np.random.default_rng(abs(hash(sid)) % 2**32)
    neu = s['neurons']
    resp = neu['is_responsive'].to_numpy()
    r = neu[resp].reset_index(drop=True)
    pos = np.arange(len(r))
    cpi = r['vis_aud_ci'].abs().to_numpy()
    fde = r['test_frac_dev'].to_numpy()
    t = s['trials']
    rows = []

    for label, cd_thr, matched, correct_only, epoch in VARIANTS:
        is_ci, is_cd = cpi < 0.1, cpi >= cd_thr
        if is_ci.sum() < MIN_N or is_cd.sum() < MIN_N:
            continue
        tt = t[t['oc'] == 1] if correct_only else t
        sub = tt.index.to_numpy()
        E = s['epochs'][epoch][:, resp][sub]
        tsub = tt.reset_index(drop=True)
        keep = balance_by_choice_within_context(tsub, rng)
        if keep is None:
            continue
        Ek, ctx, ch = E[keep], tsub['context'].to_numpy()[keep], tsub['ch'].to_numpy()[keep]

        for d in range(N_DRAWS if matched else 1):
            if matched:
                # n + FDE matched, decile-stratified (as everywhere else in the battery)
                both = np.concatenate([pos[is_ci], pos[is_cd]])
                edges = np.quantile(fde[both], np.linspace(0, 1, 11)); edges[-1] += 1e-9
                bins = np.digitize(fde, edges) - 1
                sci, scd = [], []
                for b in range(10):
                    a_, c_ = pos[is_ci & (bins == b)], pos[is_cd & (bins == b)]
                    k = min(len(a_), len(c_))
                    if k:
                        sci.append(rng.choice(a_, k, replace=False))
                        scd.append(rng.choice(c_, k, replace=False))
                if not sci or sum(len(z) for z in sci) < MIN_N:
                    continue
                cols = {'CI': np.concatenate(sci), 'CD': np.concatenate(scd)}
            else:
                cols = {'CI': pos[is_ci], 'CD': pos[is_cd]}
            for nm, cc in cols.items():
                rows.append(dict(sid=sid, variant=label, subpop=nm, draw=d, n_neurons=len(cc),
                                 ccgp=ccgp_choice_across_context(Ek[:, cc], ctx, ch)))
    return rows


def main():
    cache = pickle.load(open(CACHE, 'rb'))
    out = Parallel(n_jobs=20, verbose=5)(delayed(one_session)(sid, s) for sid, s in cache.items())
    df = pd.DataFrame([r for rs in out for r in rs])
    df.to_csv(os.path.join(HERE, 'fig3f_reconcile.csv'), index=False)

    m = df.groupby(['sid', 'variant', 'subpop'])[['ccgp', 'n_neurons']].mean().reset_index()
    print('\n' + '=' * 96)
    print('CCGP(choice | across context) — peeling off the differences from Fig. 3f')
    print('=' * 96)
    print(f"{'variant':48s} {'CI':>6s} {'CD':>6s} {'gap':>7s} {'p':>9s} {'nCI':>5s} {'nCD':>5s} {'n':>3s}")
    for label, *_ in VARIANTS:
        g = m[m.variant == label]
        w = g.pivot(index='sid', columns='subpop', values='ccgp').dropna()
        nn = g.pivot(index='sid', columns='subpop', values='n_neurons').dropna()
        if len(w) < 5:
            continue
        print(f'{label:48s} {w.CI.mean():6.3f} {w.CD.mean():6.3f} {w.CI.mean()-w.CD.mean():+7.3f} '
              f'{wilcoxon(w.CI, w.CD).pvalue:9.2g} {nn.CI.mean():5.0f} {nn.CD.mean():5.0f} {len(w):3d}')
    print(f"{'PUBLISHED Fig. 3f':48s} {0.930:6.3f} {0.550:6.3f} {0.380:+7.3f}")


if __name__ == '__main__':
    main()
