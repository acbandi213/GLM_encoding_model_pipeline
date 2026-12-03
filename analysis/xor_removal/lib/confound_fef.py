"""FEF confound check: is the direction x task interaction (XOR) the position of the target?

In the pursuit task the target steps and then moves (step-ramp). On backward-step trials it steps to the side opposite
to its motion, so the target is on the left when the eye will move right. In the saccade task the target is on the side
of the movement. With hemifield labels the XOR classes {saccade-L, pursuit-R} vs {saccade-R, pursuit-L} are then
{target left} vs {target right}: on backward-step trials XOR = target side. Monkey Y has backward steps only; Monkey S
also has forward-step trials (target steps to the side it then moves to), where target side = movement side.

Per session, on the decode half of every split and direction, with the same neuron sets as the main analysis:

  window_after / pre / post   XOR, Task, Choice in the decode window (-50..+50 ms around movement onset), in its first half
                              (-50..0 ms, before the movement) and in its second half, on trials whose -50 ms point lies
                              after target onset (all saccade trials; pursuit trials with latency >= 50 ms)
  bwd / fwd  (Monkey S)       the decode window with the pursuit trials restricted to backward-step (XOR = target side)
                              or forward-step trials (target side = movement side: a target-position code gives chance),
                              the same number of trials per condition in both
  pursuit    (Monkey S)       pursuit trials only, conditions step direction x movement hemifield: 'choice' = movement
                              hemifield, 'task' = step direction, 'xor' = target side
  cross      (Monkey S)       XOR rule fitted on saccade + backward-step trials, applied to forward-step pursuit trials
                              (and the reverse), scored against the movement-defined XOR label: below 0.5 = the readout
                              follows target side

The step side and the movement-locked 25-ms bins are read from the pipeline's epoch files (model_results_v2/epochs and
epochs_binned); the bins spanning -50..+50 ms must equal the stored decode-window counts for every trial and neuron.
"""
from __future__ import annotations

from analysis.xor_removal.lib import paths as P                             # first

import glob
import os
import time

import numpy as np
import pandas as pd

from analysis.nulls_labelfree import reuse
from analysis.reuse_separation.lib import data as RSD, decoders as D, labels as LB
from analysis.xor_removal.lib import engine as EN

SETS = ('TI', 'TD', 'random', 'matchTI', 'matchTD', 'full', '-TI', '-TD', '-rTI', '-rTD', '-mTI', '-mTD')
MIN_LAT_MS = 50.0


def extras(sid, overwrite=False):
    """Step side, target-to-movement latency and the -50..0 ms counts of every pipeline trial of one session, in the
    session store's trial and column order. Cached in scratch (shared by smoke and full runs)."""
    f = os.path.join(P.SCRATCH, 'fef_extra', f'{sid}.npz')
    if os.path.exists(f) and not overwrite:
        z = np.load(f); return {k: z[k] for k in z.files}
    from fef import config as C
    e = RSD.load('fef', sid, cache=False)
    rows, cand = e['rows'], e['cand']
    Ep, Bn = [], []
    for pk in e['probes']:
        fe = glob.glob(os.path.join(C.RESULTS_DIR, 'epochs', f'*{pk}.npz')); fb = glob.glob(os.path.join(C.RESULTS_DIR, 'epochs_binned', f'*{pk}.npz'))
        assert len(fe) == 1 and len(fb) == 1, (sid, pk, fe, fb)
        Ep.append(np.load(fe[0], allow_pickle=True)); Bn.append(np.load(fb[0], allow_pickle=True))
    edges = Bn[0]['bin_edges_ms'].astype(float); lo, hi = edges[:-1], edges[1:]
    pre, win = (lo >= -50) & (hi <= 0), (lo >= -50) & (hi <= 50)
    cm = np.concatenate([b['counts_move_binned'][rows] for b in Bn], axis=1)[:, cand]          # (trials, candidates, bins)
    Xwin = cm[:, :, win].sum(-1)
    assert np.array_equal(Xwin.astype(np.float32), e['X']), f'{sid}: movement-locked bins do not sum to the decode-window counts'
    assert np.array_equal(Ep[0]['trial_context'][rows].astype(int), e['ctx'])
    out = dict(Xpre=cm[:, :, pre].sum(-1).astype(np.float32), jump=Ep[0]['trial_jump'][rows].astype(float),
               lat=(e['move_onset_ms'] - e['target_on_ms']).astype(float))
    os.makedirs(os.path.dirname(f), exist_ok=True)
    np.savez(f, **out)
    return out


def trial_table(sid):
    """Per-session counts for the phi table: XOR label, target side, step side."""
    e = RSD.load('fef', sid, cache=False); x = extras(sid)
    y, pur = e['y'], e['ctx'] == 2
    fwd, bwd = pur & (x['jump'] > 0), pur & (x['jump'] < 0)
    xor = y ^ pur.astype(int)                                               # 1 = saccade-R or pursuit-L
    targ = np.where(bwd, 1 - y, y)                                          # side of the target after its step
    lat = x['lat']
    return dict(sid=sid, animal=e['animal'], n_group=len(e['group']), n_saccade=int((~pur).sum()), n_pursuit=int(pur.sum()),
                n_forward=int(fwd.sum()), n_backward=int(bwd.sum()), frac_forward=float(fwd.sum() / max(pur.sum(), 1)),
                phi_xor_target=float(np.corrcoef(xor, targ)[0, 1]), phi_xor_target_pursuit=float(np.corrcoef(xor[pur], targ[pur])[0, 1]) if fwd.any() else 1.0,
                pursuit_latency_median_ms=float(np.median(lat[pur])), pursuit_latency_p05_ms=float(np.percentile(lat[pur], 5)),
                frac_pursuit_latency_ge50=float((lat[pur] >= MIN_LAT_MS).mean()), saccade_latency_median_ms=float(np.median(lat[~pur])))


def cross_xor(Z, cond, train, m, test, sets, rng, n_draws):
    """XOR rule fitted on m balanced trials per condition of `train`, applied to every trial of `test`; accuracy against
    the movement-defined XOR label, mean over the test conditions present. {set: accuracy}."""
    s = D.DICH['xor']; itr, ite = np.flatnonzero(train), np.flatnonzero(test)
    lab = s[cond[ite]] > 0; cells = np.unique(cond[ite])
    out = {}
    for name, cols in sets.items():
        idx = itr[D.balanced_index(cond[itr], m, rng, n_draws)]
        mu = D.gather(Z, idx, cols).mean(-2)                                # (draws, 4, n)
        w, thr, ok = D.cd_rule(mu[..., s > 0, :].mean(-2), mu[..., s < 0, :].mean(-2))
        cl = np.broadcast_to(np.atleast_2d(cols), (n_draws, np.shape(cols)[-1]))
        hit = (np.einsum('edn,dn->ed', Z[ite][:, cl], w) > thr[None]) == lab[:, None]      # (test trials, draws)
        acc = np.array([hit[cond[ite] == k].mean(0) for k in cells]).mean(0)
        out[name] = float(np.nanmean(np.where(ok, acc, np.nan)))
    return out


def session_job(sid, n_draws=P.N_DRAWS, overwrite=False):
    f = P.scratch('fef_confound', f'{sid}.parquet'); fc = P.scratch('fef_confound_cross', f'{sid}.parquet')
    if os.path.exists(f) and os.path.exists(fc) and not overwrite:
        return pd.read_parquet(f), pd.read_parquet(fc)
    t0 = time.time()
    ns = reuse.function_namespace()
    e = RSD.load('fef', sid); x = extras(sid); g = np.asarray(e['group'], int); order = RSD.sessions('fef')
    y, c = e['y'], e['ctx']; sac, pur = c == 1, c == 2
    fwd, bwd = pur & (x['jump'] > 0), pur & (x['jump'] < 0)
    after = sac | (pur & (x['lat'] >= MIN_LAT_MS))
    X = e['X'].astype(float); Xpre = x['Xpre'].astype(float); Xpost = X - Xpre
    cond4 = D.conditions(y, c); cond_p = 2 * (x['jump'] > 0).astype(int) + y
    rows, cross = [], []
    for mode, seed in P.SPLITS:
        A, B = ns['make_halves'](y, c, seed=seed, mode=mode)
        lab = LB.session_labels('fef', sid, mode, seed, len(g))
        for di, (lh, dh) in enumerate((('A', 'B'), ('B', 'A'))):
            half = A if dh == 'A' else B
            rng = np.random.default_rng([P.SEED, P.TAG_CODE['fef'], order.index(sid), seed, di, 7])
            sets = {k: v for k, v in EN.draw_sets(rng, lab[lh], g, n_draws)[0].items() if k in SETS}
            if not sets:
                continue
            V = {'window_after': (X, half & after, cond4), 'pre': (Xpre, half & after, cond4), 'post': (Xpost, half & after, cond4)}
            if fwd.any():
                V.update(bwd=(X, half & (sac | bwd), cond4), fwd=(X, half & (sac | fwd), cond4), pursuit=(X, half & pur, cond_p))
            m = {k: int(np.bincount(cd[msk], minlength=4).min()) for k, (_, msk, cd) in V.items()}
            if fwd.any():
                m['bwd'] = m['fwd'] = min(m['bwd'], m['fwd'])
            key = dict(sid=sid, animal=e['animal'], mode=mode, seed=seed, dir=f'{lh}>{dh}')
            for k, (Xm, msk, cd) in V.items():
                if m[k] < P.MIN_PER:
                    continue
                for name, q in EN.evaluate(D.zpool(Xm[msk]), cd[msk], m[k], sets, rng, n_draws).items():
                    rows.append(dict(key, variant=k, set=name, m_trials=m[k], **q))
            if fwd.any() and m['bwd'] >= P.MIN_PER:
                Z = D.zpool(X[half]); ch = cond4[half]; hs, hf, hb = sac[half], fwd[half], bwd[half]
                for tr, te, nm in ((hs | hb, hf, 'train backward, test forward'), (hs | hf, hb, 'train forward, test backward')):
                    for name, a in cross_xor(Z, ch, tr, m['bwd'], te, sets, rng, n_draws).items():
                        cross.append(dict(key, test=nm, set=name, acc_xor_cross=a, n_test=int(te.sum())))
    T = pd.DataFrame(rows); T['job_seconds'] = time.time() - t0
    Cx = pd.DataFrame(cross, columns=['sid', 'animal', 'mode', 'seed', 'dir', 'test', 'set', 'acc_xor_cross', 'n_test'])
    T.to_parquet(f); Cx.to_parquet(fc)
    return T, Cx


def run(sids=None, n_jobs=P.N_JOBS, **kw):
    from joblib import Parallel, delayed
    sids = P.sessions('fef') if sids is None else sids
    for s in sids:                                                          # server reads in the parent, one session at a time
        extras(s)
    t0 = time.time()
    out = Parallel(n_jobs=min(n_jobs, len(sids)), backend='loky')(delayed(session_job)(s, **kw) for s in sids)
    T = pd.concat([o[0] for o in out if len(o[0])], ignore_index=True); Cx = pd.concat([o[1] for o in out], ignore_index=True)
    return T, Cx, time.time() - t0
