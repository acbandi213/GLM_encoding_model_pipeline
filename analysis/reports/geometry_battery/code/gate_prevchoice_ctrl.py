"""Confound check on the prev_choice gate.

Side bias produces choice streaks -> prev_choice correlates with current choice,
so 'prev_choice decoding' could just be choice decoding. Clean test: decode
prev_choice WITHIN each (context, choice) cell, where current choice is constant.
"""
import os, sys, pickle, warnings
import numpy as np, pandas as pd
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from scipy.stats import wilcoxon
warnings.filterwarnings('ignore')

OUT = os.path.dirname(os.path.abspath(__file__))
cache = pickle.load(open(os.path.join(OUT, 'epoch_cache.pkl'), 'rb'))
rng = np.random.default_rng(0)


def clf():
    return Pipeline([('sc', StandardScaler()),
                     ('svm', LinearSVC(C=1.0, class_weight='balanced', max_iter=5000, dual=True))])


def cv_acc(X, y, n_splits=5, seed=42):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return np.nan
    counts = np.bincount((y > 0).astype(int))
    k = min(n_splits, int(counts.min()))
    if k < 2:
        return np.nan
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return float(np.mean([clf().fit(X[tr], y[tr]).score(X[te], y[te])
                          for tr, te in cv.split(X, y)]))


rows, corr_rows = [], []
for sid, s in cache.items():
    t, neu = s['trials'], s['neurons']
    resp = neu['is_responsive'].to_numpy()
    for ctx in (1, 2):
        m = (t['context'] == ctx).to_numpy()
        tt = t[m]
        corr_rows.append(dict(sid=sid, ctx=ctx,
                              r_ch_pc=float(np.corrcoef(tt['ch'], tt['pc'])[0, 1]),
                              n=len(tt)))
    for epoch in ['stim', 'choice']:
        Xall = s['epochs'][epoch][:, resp]
        for ctx in (1, 2):
            for ch in (-1, 1):
                m = ((t['context'] == ctx) & (t['ch'] == ch)).to_numpy()
                if m.sum() < 10:
                    continue
                X, y = Xall[m], t.loc[m, 'pc'].to_numpy()
                acc = cv_acc(X, y)
                rows.append(dict(sid=sid, epoch=epoch, ctx=ctx, ch=ch, n=int(m.sum()),
                                 acc=acc, shuf=cv_acc(X, rng.permutation(y))))

c = pd.DataFrame(corr_rows)
print('=== correlation between current choice and prev_choice (per session x context) ===')
print(f"  mean r = {c.r_ch_pc.mean():.3f}   |r| mean = {c.r_ch_pc.abs().mean():.3f}   "
      f"max |r| = {c.r_ch_pc.abs().max():.3f}")
print(f"  session x context with |r| > 0.3: {(c.r_ch_pc.abs()>0.3).sum()}/{len(c)}")

d = pd.DataFrame(rows).dropna(subset=['acc'])
print('\n=== prev_choice decoding WITHIN (context, choice) cells — current choice held constant ===')
for epoch, sub in d.groupby('epoch'):
    try:
        p = wilcoxon(sub['acc'], sub['shuf']).pvalue
    except Exception:
        p = np.nan
    print(f'  {epoch:6s}  acc={sub.acc.mean():.3f} +- {sub.acc.sem():.3f}  '
          f'shuffle={sub.shuf.mean():.3f}  above-shuffle {(sub.acc>sub.shuf).mean()*100:.0f}%  '
          f'n={len(sub)} cells  Wilcoxon p={p:.2g}')

print('\n  (median trials per cell: %.0f)' % d.n.median())
d.to_csv(os.path.join(OUT, 'gate_prevchoice_ctrl.csv'), index=False)
c.to_csv(os.path.join(OUT, 'gate_ch_pc_corr.csv'), index=False)
