"""Gate for SD design (b): is prev_choice actually encoded?

If prev_choice decodes at chance, the 8-condition ctx x choice x prev_choice design
is worthless (every dichotomy involving it sits at chance and SD compresses for
every subpopulation equally). Compared against choice, which we know decodes.
"""
import os, sys, pickle
import numpy as np, pandas as pd
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold

OUT = os.path.dirname(os.path.abspath(__file__))
cache = pickle.load(open(os.path.join(OUT, 'epoch_cache.pkl'), 'rb'))
rng = np.random.default_rng(0)


def clf():
    return Pipeline([('sc', StandardScaler()),
                     ('svm', LinearSVC(C=1.0, class_weight='balanced', max_iter=5000))])


def cv_acc(X, y, n_splits=5, seed=42):
    y = np.asarray(y)
    if len(np.unique(y)) < 2 or min(np.bincount((y > 0).astype(int))) < n_splits:
        return np.nan
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return float(np.mean([clf().fit(X[tr], y[tr]).score(X[te], y[te])
                          for tr, te in cv.split(X, y)]))


rows = []
for sid, s in cache.items():
    t, neu = s['trials'], s['neurons']
    resp = neu['is_responsive'].to_numpy()
    for epoch in ['stim', 'choice']:
        Xall = s['epochs'][epoch][:, resp]
        for ctx in (1, 2):
            m = (t['context'] == ctx).to_numpy()
            X, tt = Xall[m], t[m]
            for var in ['pc', 'ch', 'oc']:
                y = tt[var].to_numpy()
                acc = cv_acc(X, y)
                ysh = rng.permutation(y)
                rows.append(dict(sid=sid, epoch=epoch, ctx=ctx, var=var,
                                 acc=acc, shuf=cv_acc(X, ysh), n=len(y),
                                 n_neu=int(resp.sum())))

d = pd.DataFrame(rows)
name = {'pc': 'prev_choice', 'ch': 'choice', 'oc': 'outcome'}
print('=== full responsive population, within-context 5-fold CV decoding ===')
g = d.groupby(['epoch', 'var']).agg(acc_mean=('acc', 'mean'), acc_sem=('acc', 'sem'),
                                    shuf_mean=('shuf', 'mean'), n=('acc', 'count'))
g.index = pd.MultiIndex.from_tuples([(e, name[v]) for e, v in g.index], names=['epoch', 'variable'])
print(g.to_string(float_format='%.3f'))

print('\n=== per-session: fraction of (session x context) above shuffle ===')
for (e, v), sub in d.groupby(['epoch', 'var']):
    frac = float((sub['acc'] > sub['shuf']).mean())
    from scipy.stats import wilcoxon
    ok = sub.dropna(subset=['acc', 'shuf'])
    try:
        p = wilcoxon(ok['acc'], ok['shuf']).pvalue
    except Exception:
        p = np.nan
    print(f'  {e:6s} {name[v]:12s}  acc={sub.acc.mean():.3f}  shuffle={sub.shuf.mean():.3f}  '
          f'above-shuffle {frac*100:4.0f}%  Wilcoxon p={p:.2g}')

d.to_csv(os.path.join(OUT, 'gate_prevchoice.csv'), index=False)
print(f"\nwrote {os.path.join(OUT, 'gate_prevchoice.csv')}")
