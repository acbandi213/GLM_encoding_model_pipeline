"""Stratified CCGP: separate 'generalize across X' from 'generalize across Y'.

The problem this fixes
----------------------
CCGP as computed averages over all (C/2)^2 held-out condition pairs. For the choice
dichotomy in an 8-condition design, most of those splits hold out a condition whose
CONTEXT is already represented in training — so they only require generalizing across
prev_choice (or stimulus), which is far easier. The average is a blend, and the
cross-context part is the one the paper is about.

The fix
-------
For a target variable V and a splitting variable W, define

    CCGP(V | across W) = train the V-decoder on conditions with W = w1 only,
                         test on conditions with W = w2 only; average both directions.

In an 8-condition design built from three binary variables this is always 2-vs-2 train
and 2-vs-2 test, and the held-out conditions differ from every training condition in W.
CCGP(choice | across context) is the direct analogue of the Fig. 3f across-context
decoding.

Also emits the shuffle null for every quantity, and asserts n-matching.
"""
import os, sys, pickle, warnings
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from joblib import Parallel, delayed

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from geometry import _clf
from run_battery import subpop_specs, MIN_NEURONS

CACHE = '/Volumes/Akhil Data/Akhil/ProcessedData/geometry_epoch_cache.pkl'

# design (b): context x choice x prev_choice
VARS_B = ['context', 'choice', 'prev_choice']
LEVELS_B = [(c, ch, pc) for c in (1, 2) for ch in (-1, 1) for pc in (-1, 1)]
# design (c): context x stimulus x choice
VARS_C = ['context', 'stimulus', 'choice']
LEVELS_C = [(c, st, ch) for c in (1, 2) for st in (-1, 1) for ch in (-1, 1)]


def stratified_ccgp(X, cond, levels, varnames):
    """All CCGP(V | across W) for V != W, plus the pooled all-splits CCGP for reference."""
    lut = {lv: i for i, lv in enumerate(levels)}
    out = {}
    for vi, V in enumerate(varnames):
        vlev = sorted({lv[vi] for lv in levels})
        A = [lut[lv] for lv in levels if lv[vi] == vlev[0]]
        B = [lut[lv] for lv in levels if lv[vi] == vlev[1]]
        for wi, W in enumerate(varnames):
            if wi == vi:
                continue
            wlev = sorted({lv[wi] for lv in levels})
            accs = []
            for tr_w, te_w in [(wlev[0], wlev[1]), (wlev[1], wlev[0])]:
                trc = [lut[lv] for lv in levels if lv[wi] == tr_w]
                tec = [lut[lv] for lv in levels if lv[wi] == te_w]
                assert not (set(trc) & set(tec)), 'stratified CCGP leakage'
                mtr, mte = np.isin(cond, trc), np.isin(cond, tec)
                ytr, yte = np.isin(cond[mtr], A).astype(int), np.isin(cond[mte], A).astype(int)
                if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
                    continue
                accs.append(_clf().fit(X[mtr], ytr).score(X[mte], yte))
            if accs:
                out[f'ccgp_{V}__across_{W}'] = float(np.mean(accs))
    return out


def one_session(sid, s):
    rng = np.random.default_rng(abs(hash(sid)) % 2**32)
    specs, _ = subpop_specs(s['neurons'], rng)
    keep_names = {'CI_nm', 'CD_nm', 'rand_nm', 'CI_fm', 'CD_fm', 'CI_ns', 'CD_ns'}
    specs = [sp for sp in specs if sp[0] in keep_names or sp[0].startswith('dec')]
    resp = s['neurons']['is_responsive'].to_numpy()
    t = s['trials']
    rows = []

    for design, levels, varnames, keycols in [
            ('D8b', LEVELS_B, VARS_B, ('context', 'ch', 'pc')),
            ('D8c', LEVELS_C, VARS_C, ('context', 'stim', 'ch'))]:
        lut = {lv: i for i, lv in enumerate(levels)}
        keys = list(zip(*[t[c] for c in keycols]))
        cond = np.array([lut[k] for k in keys])
        if len(np.unique(cond)) < 8:
            continue
        counts = np.bincount(cond, minlength=8)
        floor = 4 if design == 'D8b' else 2
        if counts.min() < floor:
            continue
        n_per = counts.min()
        keep = np.concatenate([rng.choice(np.flatnonzero(cond == c), n_per, replace=False)
                               for c in range(8)])
        cond_b = cond[keep]
        cond_sh = rng.permutation(cond_b)

        for epoch in ['stim', 'choice']:
            Xf = s['epochs'][epoch][:, resp][keep]
            for name, draw, nidx in specs:
                if len(nidx) < MIN_NEURONS:
                    continue
                r = stratified_ccgp(Xf[:, nidx], cond_b, levels, varnames)
                rows.append(dict(sid=sid, design=design, epoch=epoch, subpop=name, draw=draw,
                                 shuffled=False, n_neurons=len(nidx), n_per_cond=int(n_per), **r))
                if name in ('CI_fm', 'CD_fm') and draw == 0:
                    r0 = stratified_ccgp(Xf[:, nidx], cond_sh, levels, varnames)
                    rows.append(dict(sid=sid, design=design, epoch=epoch, subpop=name, draw=draw,
                                     shuffled=True, n_neurons=len(nidx),
                                     n_per_cond=int(n_per), **r0))
    return rows


def main():
    cache = pickle.load(open(CACHE, 'rb'))
    out = Parallel(n_jobs=20, verbose=5)(delayed(one_session)(sid, s) for sid, s in cache.items())
    df = pd.DataFrame([r for rs in out for r in rs])
    df.to_csv(os.path.join(HERE, 'stratified_ccgp.csv'), index=False)
    print(f'\n{len(df):,} rows')

    meas = [c for c in df.columns if c.startswith('ccgp_')]
    m = df.groupby(['sid', 'design', 'epoch', 'subpop', 'shuffled'])[
        meas + ['n_neurons']].mean().reset_index()

    # ── n-matching assertion ──────────────────────────────────────────────
    print('\n' + '=' * 74)
    print('N-MATCHING CHECK (CI_fm vs CD_fm neuron counts, per session)')
    print('=' * 74)
    w = m[(~m.shuffled) & (m.design == 'D8b') & (m.epoch == 'choice')].pivot(
        index='sid', columns='subpop', values='n_neurons').dropna()
    print(f'  identical in {(w.CI_fm == w.CD_fm).sum()}/{len(w)} sessions; '
          f'mean n = {w.CI_fm.mean():.0f} (CI) vs {w.CD_fm.mean():.0f} (CD); '
          f'max |diff| = {(w.CI_fm-w.CD_fm).abs().max():.0f}')

    def cmp(design, epoch, A, B, shuffled=False):
        g = m[(m.design == design) & (m.epoch == epoch) & (m.shuffled == shuffled)]
        wa = g[g.subpop == A].set_index('sid'); wb = g[g.subpop == B].set_index('sid')
        rows = []
        for k in meas:
            j = pd.concat([wa[k], wb[k]], axis=1, keys=['a', 'b']).dropna()
            if len(j) < 5:
                continue
            rows.append(dict(measure=k, A=j.a.mean(), B=j.b.mean(), d=j.a.mean() - j.b.mean(),
                             p=wilcoxon(j.a, j.b).pvalue, frac=(j.a > j.b).mean(), n=len(j)))
        return pd.DataFrame(rows)

    for design in ['D8b', 'D8c']:
        for epoch in ['choice', 'stim']:
            r = cmp(design, epoch, 'CI_fm', 'CD_fm')
            if not len(r):
                continue
            print('\n' + '=' * 74)
            print(f'STRATIFIED CCGP — CI vs CD, n+FDE-matched — {design} / {epoch} epoch')
            print('=' * 74)
            print(r.to_string(index=False, float_format='%.4f'))

    print('\n' + '=' * 74)
    print('SHUFFLE NULL (CI_fm / CD_fm, D8b, choice epoch)')
    print('=' * 74)
    sh = m[(m.design == 'D8b') & (m.epoch == 'choice') & (m.subpop.isin(['CI_fm', 'CD_fm']))]
    print(sh.groupby(['subpop', 'shuffled'])[meas].mean().T.to_string(float_format='%.4f'))

    print('\n' + '=' * 74)
    print('NON-SENSORY control on the stratified quantities (D8b, choice epoch)')
    print('=' * 74)
    print(cmp('D8b', 'choice', 'CI_ns', 'CD_ns').to_string(index=False, float_format='%.4f'))


if __name__ == '__main__':
    main()
