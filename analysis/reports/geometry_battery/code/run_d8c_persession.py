"""Design (c) PER SESSION: context x stimulus x choice.

This is the only design containing all four variables at once —
    context, stimulus, choice, and outcome = XOR(stimulus, choice)
— so it is the only one from which a like-for-like four-variable comparison can be
drawn. It needs error trials, so coverage is much thinner than design (b)
(see the feasibility section). Floors of 2 and 3 trials/condition are both run.

For every subpopulation and every named dichotomy this emits
    ccgp_V   CCGP for that dichotomy
    dec_V    cross-validated decoding accuracy for that dichotomy
             (the per-dichotomy ingredient of shattering dimensionality)
    ps_V     parallelism score
plus `sd`, the mean of dec over ALL 35 balanced dichotomies.
"""
import os, sys, pickle, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from geometry import balanced_dichotomies, run_battery
from run_battery import subpop_specs, MIN_NEURONS

CACHE = '/Volumes/Akhil Data/Akhil/ProcessedData/geometry_epoch_cache.pkl'
LEVELS = [(c, st, ch) for c in (1, 2) for st in (-1, 1) for ch in (-1, 1)]
LUT = {lv: i for i, lv in enumerate(LEVELS)}
NAMED = {
    'context':  ([LUT[l] for l in LEVELS if l[0] == 1], [LUT[l] for l in LEVELS if l[0] == 2]),
    'stimulus': ([LUT[l] for l in LEVELS if l[1] == -1], [LUT[l] for l in LEVELS if l[1] == 1]),
    'choice':   ([LUT[l] for l in LEVELS if l[2] == -1], [LUT[l] for l in LEVELS if l[2] == 1]),
    'outcome':  ([LUT[l] for l in LEVELS if l[1] * l[2] == 1],      # correct
                 [LUT[l] for l in LEVELS if l[1] * l[2] == -1]),    # error
}
DICHS = balanced_dichotomies(range(8))
KEEP = {'CI_nm', 'CD_nm', 'rand_nm', 'CI_fm', 'CD_fm', 'CI_ns', 'CD_ns'}


def one_session(sid, s, floors=(2, 3)):
    rng = np.random.default_rng(abs(hash(sid)) % 2**32)
    specs, _ = subpop_specs(s['neurons'], rng)
    specs = [sp for sp in specs if sp[0] in KEEP]
    resp = s['neurons']['is_responsive'].to_numpy()
    t = s['trials']
    cond = np.array([LUT[k] for k in zip(t['context'], t['stim'], t['ch'])])
    if len(np.unique(cond)) < 8:
        return []
    counts = np.bincount(cond, minlength=8)
    rows = []
    for floor in floors:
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
                r = run_battery(Xf[:, nidx], cond_b, dichotomies=DICHS, named=NAMED)
                rows.append(dict(sid=sid, floor=floor, epoch=epoch, subpop=name, draw=draw,
                                 shuffled=False, n_per_cond=int(n_per), **r))
                if name in ('CI_fm', 'CD_fm') and draw == 0:
                    r0 = run_battery(Xf[:, nidx], cond_sh, dichotomies=DICHS, named=NAMED)
                    rows.append(dict(sid=sid, floor=floor, epoch=epoch, subpop=name, draw=draw,
                                     shuffled=True, n_per_cond=int(n_per), **r0))
    return rows


def main():
    cache = pickle.load(open(CACHE, 'rb'))
    out = Parallel(n_jobs=20, verbose=5)(delayed(one_session)(sid, s) for sid, s in cache.items())
    df = pd.DataFrame([r for rs in out for r in rs])
    df.to_csv(os.path.join(HERE, 'battery_d8c_persession.csv'), index=False)
    print(f'\n{len(df):,} rows')
    print('sessions per floor:', df.groupby('floor')['sid'].nunique().to_dict())

    from scipy.stats import wilcoxon
    m = df[~df.shuffled].groupby(['sid', 'floor', 'epoch', 'subpop']).mean(
        numeric_only=True).reset_index()
    for floor in sorted(df.floor.unique()):
        for epoch in ['choice', 'stim']:
            g = m[(m.floor == floor) & (m.epoch == epoch)]
            a = g[g.subpop == 'CI_fm'].set_index('sid')
            b = g[g.subpop == 'CD_fm'].set_index('sid')
            if len(a) < 5:
                continue
            print(f'\n=== D8c per session | floor {floor} | {epoch} epoch | '
                  f'CI vs CD n+FDE-matched ===')
            print(f"{'measure':16s} {'CI':>7s} {'CD':>7s} {'delta':>8s} {'p':>9s} {'n':>4s}")
            for k in ['ccgp_context', 'ccgp_stimulus', 'ccgp_choice', 'ccgp_outcome',
                      'dec_context', 'dec_stimulus', 'dec_choice', 'dec_outcome', 'sd']:
                j = pd.concat([a[k], b[k]], axis=1, keys=['a', 'b']).dropna()
                if len(j) < 5:
                    continue
                print(f'{k:16s} {j.a.mean():7.3f} {j.b.mean():7.3f} '
                      f'{j.a.mean()-j.b.mean():+8.3f} {wilcoxon(j.a, j.b).pvalue:9.2g} {len(j):4d}')


if __name__ == '__main__':
    main()
