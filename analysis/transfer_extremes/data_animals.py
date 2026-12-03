"""Mouse PPC (39 sessions) and macaque FEF (26 sessions) as ALL-CELL pools, from the paper's own setup.

`analysis/paper/setup_population.py` is executed exactly as the figure notebooks run it, through
`analysis.nulls_labelfree.reuse.load_population()`, whose write guard redirects every write away from the repo, the data
drive and the paper caches. Nothing in the paper code or cache is changed.

Pools (one gate rule is applied later to every pool):
  PPC  every ROI of the session (the matrices setup_population builds from gate0_epoch_cache.pkl, fig3f window)
  FEF  every QC-passed unit (`fdf.pass_qc`, the agreed FEF accounting rule); y = hemifield, ctx = saccade / pursuit
The paper's GLM groups (choice class, direction class) are kept as `glm_group` (column positions in X) for the check.
"""
from __future__ import annotations

import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import analysis.sn_ccgp as sn                      # noqa: E402

CACHE = os.path.join(HERE, 'cache', 'animals.pkl')


def _build(verbose=False):
    from analysis.nulls_labelfree import reuse
    ns = reuse.load_population(verbose=verbose)
    G0 = ns['G0']
    PPC = {}
    for sid, e in ns['MOUSE'].items():
        k = sid.replace('_', '/', 1)
        t, X = sn.prepare_session(G0[k], 'fig3f')
        assert np.array_equal(np.asarray(X, np.float32), e['X']), f'{k}: setup matrix differs from prepare_session'
        PPC[k] = dict(sid=k, area='PPC', animal=e['animal'], X=e['X'], y=np.asarray(e['y'], int),
                      ctx=np.asarray(e['ctx'], int), stim=(t['stim'].to_numpy() > 0).astype(int),
                      glm_group=np.asarray(e['group'], int))
    fdf, COL = ns['fdf'], ns['COL']
    FEF = {}
    for sess, e in ns['FEF'].items():
        g = fdf[fdf.session == sess]
        q = g[g.pass_qc]
        cols = np.array(sorted(COL[(p, u)] for p, u in zip(q.probe, q.neuron_idx)), int)
        pos = {c: i for i, c in enumerate(cols)}
        missing = [c for c in e['group'] if c not in pos]
        assert not missing, f'{sess}: {len(missing)} direction-class units are not QC-passed'
        FEF[sess] = dict(sid=sess, area='FEF', animal=e['animal'], X=e['X'][:, cols], y=np.asarray(e['y'], int),
                         ctx=np.asarray(e['ctx'], int), stim=None,
                         glm_group=np.array([pos[c] for c in e['group']], int), cols=cols)
    info = dict(source_hash=ns.get('_SOURCE_HASH'), redirected=list(reuse.REDIRECTED),
                n_ppc_glm=int(sum(len(e['glm_group']) for e in PPC.values())),
                n_fef_glm=int(sum(len(e['glm_group']) for e in FEF.values())))
    return PPC, FEF, info


def load_animals(rebuild=False, verbose=False):
    """({sid: PPC session}, {sid: FEF session}, info). Cached in analysis/transfer_extremes/cache/animals.pkl."""
    if os.path.exists(CACHE) and not rebuild:
        with open(CACHE, 'rb') as f:
            return pickle.load(f)
    out = _build(verbose)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, 'wb') as f:
        pickle.dump(out, f, protocol=4)
    return out
