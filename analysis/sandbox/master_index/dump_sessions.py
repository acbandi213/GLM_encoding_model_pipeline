"""Read the paper's choice / direction populations once (lab drive) and keep a small local copy for the master-index sandbox.
Out: analysis/sandbox/master_index/cache/sessions.pkl  {dataset: {sid: dict(X[trials, group neurons], col, y, ctx, animal)}}"""
import os, sys, pickle, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'paper_figures'))
from analysis.sandbox import sandbox as sb
from windows import PAPER_WINDOW
sb.init(os.path.join(ROOT, 'figures', 'sandbox', 'master_index', ''), window=PAPER_WINDOW)
out = {}
for name, SESS in sb.SESS_OF.items():
    out[name] = {}
    for sid, e in SESS.items():
        g = np.asarray(e['group'], int)
        out[name][sid] = dict(X=np.asarray(e['X'][:, g], np.float32), col=g, y=np.asarray(e['y'], int), ctx=np.asarray(e['ctx'], int), animal=e['animal'])
    n = [np.bincount(2 * (s['ctx'] == sorted(set(s['ctx']))[1]) + s['y'], minlength=4) for s in out[name].values()]
    print(name, len(out[name]), 'sessions; trials per (task x choice) cell: min over cells per session, quantiles', np.percentile([c.min() for c in n], [0, 10, 25, 50, 75, 100]).round(0), '| ctx codes', sorted(set(np.concatenate([s['ctx'] for s in out[name].values()]))))
with open(os.path.join(HERE, 'cache', 'sessions.pkl'), 'wb') as f: pickle.dump(out, f)
print('saved')
