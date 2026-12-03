"""Phase 2 — validation of the time-resolved code path at the decode window, on real data, every session.

    python -m analysis.adapted_methods.run_validate

The time-resolved maps use the pipeline readout itself (closed form, batched over bins), so "fast vs pipeline" reduces
to two checks:
  A. the batched functions equal cd_decode on identical data (run_gate.py: max |difference| over sessions);
  B. the time-resolved INPUT at the decode window gives the pipeline's numbers:
       FEF    the 100-ms window centred on movement onset, cut from the 10-ms bins, is the pipeline's decode-window
              matrix (exact), so the diagonal of the movement-aligned map at t = 0 equals cd_decode's within / across.
       mouse  the pipeline's window (`fig3f`) is not time-local; it is rebuilt from the whole-trial signal (the only
              difference: the Gaussian filter runs along continuous time, not across the seams of the 179-frame array).
              Criteria of the prompt: per-neuron r > 0.99, session-mean accuracy within 0.005 (within and across),
              weight correlation > 0.9.
Writes results/validate_fast_readout.csv and results/validate_summary.json.
"""
from __future__ import annotations

import json

from analysis.adapted_methods.lib import paths as P                         # first
import numpy as np                                                          # noqa: E402
import pandas as pd                                                         # noqa: E402
from joblib import Parallel, delayed                                        # noqa: E402

from analysis.adapted_methods.lib import cache as CA, cache_mouse as CM, readout as RO, timeres as TR   # noqa: E402


def _job(tag, sid):
    c = CA.load(tag, sid, memo=False)
    dec = c['decode']; y, ctx = c['y'][dec], c['ctx'][dec]
    out = dict(tag=tag, sid=sid, animal=c['animal'], n=len(c['n_cls']))
    if not RO.can_decode(y, ctx, P.MIN_PER) or out['n'] < P.MIN_GROUP:
        return out
    Xp, _ = CA.epoch(c, 'fig3f' if tag == 'mouse' else 'move')
    ref = RO.single(RO.ztask(Xp[dec], ctx), y, ctx, seed=42)
    if ref is None:
        return out
    out.update(pipe_within=ref['within_cd'], pipe_across=ref['across_cd'], pipe_cos=ref['cos_cd'])
    if tag == 'mouse':
        rec = CM.fig3f_from_whole_trial(c)
        new = RO.single(RO.ztask(rec[dec], ctx), y, ctx, seed=42)
        r = np.array([np.corrcoef(rec[:, j], Xp[:, j])[0, 1] for j in range(Xp.shape[1])])
        w = [np.corrcoef(RO.fit(RO.ztask(a[dec], ctx)[ctx == k], y[ctx == k])[0][0], RO.fit(RO.ztask(Xp[dec], ctx)[ctx == k], y[ctx == k])[0][0])[0, 1]
             for a in (rec,) for k in (1, 2)]
        out.update(new_within=new['within_cd'], new_across=new['across_cd'], new_cos=new['cos_cd'], r_neuron_min=float(np.nanmin(r)),
                   r_neuron_median=float(np.nanmedian(r)), frac_r_gt_099=float(np.mean(r > 0.99)), weight_r_min=float(np.min(w)))
    else:
        # movement-aligned time-resolved inputs, 100-ms windows stepped 20 ms; the window centred on 0 is [-50, +50) ms
        d1 = TR.task_data(c, 1, 'sac_move'); d2 = TR.task_data(c, 2, 'pur_move')
        b = TR.bin_at(d1['t'], 0.0)
        assert abs(d1['t'][b]) < 1e-9 and abs(d2['t'][b]) < 1e-9
        raw1 = TR.task_data(c, 1, 'sac_move', norm='none')['X'][:, :, b]; raw2 = TR.task_data(c, 2, 'pur_move', norm='none')['X'][:, :, b]
        exact = bool(np.array_equal(raw1, Xp[dec][ctx == 1]) and np.array_equal(raw2, Xp[dec][ctx == 2]))
        w1 = RO.within_ct(d1['X'], d1['y'], seed=42, diag_only=True)[b]; w2 = RO.within_ct(d2['X'], d2['y'], seed=42, diag_only=True)[b]
        a12 = RO.across_ct(d1['X'], d1['y'], d2['X'], d2['y'], diag_only=True)[b]; a21 = RO.across_ct(d2['X'], d2['y'], d1['X'], d1['y'], diag_only=True)[b]
        W1, W2 = RO.fit(d1['X'], d1['y'])[0][b], RO.fit(d2['X'], d2['y'])[0][b]
        out.update(new_within=float(.5 * (w1 + w2)), new_across=float(.5 * (a12 + a21)), new_cos=float(W1 @ W2), window_exact=exact)
    out.update(d_within=abs(out['new_within'] - out['pipe_within']), d_across=abs(out['new_across'] - out['pipe_across']),
               d_cos=abs(out['new_cos'] - out['pipe_cos']))
    return out


def main():
    jobs = [(t, s) for t in P.SPECIES for s in P.RSD.sessions(t)]
    V = pd.DataFrame(Parallel(n_jobs=P.N_JOBS, backend='loky')(delayed(_job)(t, s) for t, s in jobs))
    V.to_csv(P.results('validate_fast_readout.csv'), index=False)
    S = {}
    for tag, d in V.dropna(subset=['new_across']).groupby('tag'):
        S[tag] = dict(n_sessions=len(d), pipe_within=float(d.pipe_within.mean()), new_within=float(d.new_within.mean()),
                      pipe_across=float(d.pipe_across.mean()), new_across=float(d.new_across.mean()),
                      session_mean_diff_within=float(abs(d.new_within.mean() - d.pipe_within.mean())),
                      session_mean_diff_across=float(abs(d.new_across.mean() - d.pipe_across.mean())),
                      max_session_diff_within=float(d.d_within.max()), max_session_diff_across=float(d.d_across.max()),
                      max_session_diff_cos=float(d.d_cos.max()))
        if tag == 'mouse':
            S[tag].update(r_neuron_min=float(d.r_neuron_min.min()), frac_r_gt_099_min=float(d.frac_r_gt_099.min()), weight_r_min=float(d.weight_r_min.min()))
            S[tag]['pass'] = bool(S[tag]['session_mean_diff_within'] <= 0.005 and S[tag]['session_mean_diff_across'] <= 0.005 and S[tag]['weight_r_min'] > 0.9
                                  and S[tag]['frac_r_gt_099_min'] >= 0.99)
        else:
            S[tag].update(window_exact_all=bool(d.window_exact.all()))
            S[tag]['pass'] = bool(S[tag]['window_exact_all'] and S[tag]['max_session_diff_across'] < 1e-9 and S[tag]['max_session_diff_within'] < 1e-9)
    with open(P.results('validate_summary.json'), 'w') as fh:
        json.dump(S, fh, indent=1)
    print(json.dumps(S, indent=1))


if __name__ == '__main__':
    main()
