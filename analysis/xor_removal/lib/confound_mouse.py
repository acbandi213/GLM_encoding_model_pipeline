"""Mouse confound check: on correct trials the turn equals the cue side, so the turn x task XOR is a split of the four
cues ({visual-left, audio-right} vs {visual-right, audio-left}). Error trials separate the two readings.

Per session, on the decode half of every split and direction, for TI, TD, random, tuning-matched and all choice neurons:
a decoder is fitted on CORRECT trials (balanced over the four task x turn conditions, pooled z-score) and applied to
every ERROR trial of that decode half. Predictions are scored against the label defined by the TURN:

    XOR       turn x task.   Above 0.5: the readout follows turn x task.   Below 0.5: it follows cue identity
              (on an error trial the cue-defined XOR label is the opposite of the turn-defined one).
    Choice    turn.          Above 0.5: follows the turn;  below: follows the cue side.   (the 2026-10-04 error-trial result)
    Task      task.          Cue and turn readings agree, so this is a lapse / state control.

Every error trial is predicted whenever it falls in a decode half (10 of the 20 split-directions on average); per trial
the fraction of correct predictions is pooled over draws and splits, and the session value is the mean over the four
error cells (task x turn), so each cell weighs the same. Held-out correct trials (5-fold) give the reference.
"""
from __future__ import annotations

from analysis.xor_removal.lib import paths as P                             # first

import os
import time

import numpy as np
import pandas as pd

from analysis.nulls_labelfree import reuse
from analysis.reuse_separation.lib import data as RSD, decoders as D, labels as LB
from analysis.xor_removal.lib import engine as EN

SETS = ('TI', 'TD', 'random', 'matchTI', 'matchTD', 'full')
DICHS = ('xor', 'choice', 'task')


def error_cells(sid):
    """Error and correct trial counts in each task x turn cell (all pipeline trials of the session)."""
    e = RSD.load('mouse', sid, cache=False); cond = D.conditions(e['y'], e['ctx'])
    r = dict(sid=sid, animal=e['animal'], n_trials=len(cond), n_group=len(e['group']))
    for nm, msk in (('error', e['oc'] < 0), ('correct', e['oc'] > 0)):
        n = np.bincount(cond[msk], minlength=4)
        r.update({f'n_{nm}_{k}': int(v) for k, v in zip(D.COND, n)}); r[f'min_{nm}_cell'] = int(n.min())
    return r


def session_job(sid, n_draws=P.N_DRAWS, overwrite=False):
    f = P.scratch('mouse_error', f'{sid}.parquet')
    if os.path.exists(f) and not overwrite:
        return pd.read_parquet(f)
    t0 = time.time()
    ns = reuse.function_namespace()
    e = RSD.load('mouse', sid); g = np.asarray(e['group'], int); order = RSD.sessions('mouse')
    y, c, cor = e['y'], e['ctx'], e['oc'] > 0
    cond = D.conditions(y, c); nT = len(y)
    S = {(s, k): np.zeros(nT) for s in SETS for k in DICHS}; C = {(s, k): np.zeros(nT) for s in SETS for k in DICHS}
    held = {(s, k): [] for s in SETS for k in DICHS}
    for mode, seed in P.SPLITS:
        A, B = ns['make_halves'](y, c, seed=seed, mode=mode)
        lab = LB.session_labels('mouse', sid, mode, seed, len(g))
        for di, (lh, dh) in enumerate((('A', 'B'), ('B', 'A'))):
            half = A if dh == 'A' else B
            ih = np.flatnonzero(half); Z = D.zpool(e['X'][ih])              # z-score over every decode-half trial, label-agnostic
            ic, ie = np.flatnonzero(cor[ih]), np.flatnonzero(~cor[ih])      # positions within the decode half
            m = int(np.bincount(cond[ih][ic], minlength=4).min())
            if m < P.MIN_PER or len(ie) == 0:
                continue
            rng = np.random.default_rng([P.SEED, P.TAG_CODE['mouse'], order.index(sid), seed, di, 9])
            sets = {k: v for k, v in EN.draw_sets(rng, lab[lh], g, n_draws)[0].items() if k in SETS}
            ce = cond[ih][ie]
            for name, cols in sets.items():
                idx = ic[D.balanced_index(cond[ih][ic], m, rng, n_draws)]
                Xb = D.gather(Z, idx, cols); mu = Xb.mean(-2)               # (draws, 4, m, n), (draws, 4, n)
                cv = D.within_dichotomies(Xb, DICHS)
                cl = np.broadcast_to(np.atleast_2d(cols), (n_draws, np.shape(cols)[-1]))
                Ze = Z[ie][:, cl]                                           # (error trials, draws, n)
                for k in DICHS:
                    s = D.DICH[k]
                    w, thr, ok = D.cd_rule(mu[..., s > 0, :].mean(-2), mu[..., s < 0, :].mean(-2))
                    hit = ((np.einsum('edn,dn->ed', Ze, w) > thr[None]) == (s[ce] > 0)[:, None]) & ok[None]
                    S[(name, k)][ih[ie]] += hit.sum(1); C[(name, k)][ih[ie]] += int(ok.sum())
                    held[(name, k)].append(float(np.nanmean(cv[k])))
    rows = []
    for name in SETS:
        for k in DICHS:
            k0 = C[(name, k)] > 0
            if not k0.any():
                continue
            acc = S[(name, k)][k0] / C[(name, k)][k0]; cc = cond[k0]
            cell = [acc[cc == j].mean() if (cc == j).any() else np.nan for j in range(4)]
            rows.append(dict(sid=sid, animal=e['animal'], set=name, dichotomy=k, acc_error=float(np.mean(cell)), acc_correct_heldout=float(np.mean(held[(name, k)])),
                             n_units_rows=len(held[(name, k)]), **{f'acc_error_{n}': v for n, v in zip(D.COND, cell)},
                             **{f'n_error_{n}': int((cc == j).sum()) for j, n in enumerate(D.COND)}))
    T = pd.DataFrame(rows); T['job_seconds'] = time.time() - t0
    T.to_parquet(f)
    return T


def run(sids=None, n_jobs=P.N_JOBS, **kw):
    from joblib import Parallel, delayed
    sids = P.sessions('mouse') if sids is None else sids
    t0 = time.time()
    out = Parallel(n_jobs=min(n_jobs, len(sids)), backend='loky')(delayed(session_job)(s, **kw) for s in sids)
    out = [o for o in out if len(o)]
    return (pd.concat(out, ignore_index=True) if out else pd.DataFrame()), time.time() - t0
