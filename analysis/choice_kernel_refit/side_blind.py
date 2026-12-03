"""Why do some lesion-defined choice neurons show no left / right difference?

For every choice-class neuron, with all non-choice weights of the stored model frozen, four nested models are fitted on the stored
TRAIN trials and scored on the stored TEST trials (fraction of deviance explained):
  none        no choice kernels at all                                   (what a choice lesion leaves)
  side_blind  the same 30 place fields + 4 turn bases, but ONE kernel used on left and right trials alike
  side        separate left and right kernels (the stored model's structure)
  task        separate left and right kernels in each task
none -> side_blind = position / time tuning that does not depend on the side; side_blind -> side = what needs the side;
side -> task = what needs the task. Also saved: the unique choice contribution from the stored lesion fits.

    python -m analysis.choice_kernel_refit.side_blind IS-2-1L/2025-03-26 JP-2-1L/2025-09-16 KA-2-00/2026-01-14
"""
import os, sys, pickle
import numpy as np, pandas as pd
from analysis.choice_kernel_refit.refit import fit_kernels, fde, prior, ROOT, OUT


def run_session(mouse, date, cols):
    from core.session_pipeline import open_glm_stacked_data, BASE_DATA_PATH
    X, Y, meta, _, info, _ = open_glm_stacked_data(mouse, date, print_summary=False)
    d = os.path.join(BASE_DATA_PATH, mouse, date, 'GLM_uni_results')
    with open(os.path.join(d, 'glm_uni_full.pkl'), 'rb') as f: R = pickle.load(f)
    with open(os.path.join(d, 'glm_uni_lesion_all.pkl'), 'rb') as f: L = pickle.load(f)
    ch = np.r_[np.arange(info['choice_spatial']['start'], info['choice_spatial']['end']), np.arange(info['turn_onset']['start'], info['turn_onset']['end'])]
    lo, hi = np.asarray(X[:, ch], float).min(0), np.asarray(X[:, ch], float).max(0)
    keep = np.isin(meta['context'], (1, 2)); X, Y, meta = X[keep], Y[keep], {k: v[keep] for k, v in meta.items()}
    W, w0 = np.asarray(R['weights'], float), np.asarray(R['w0'], float).ravel(); other = np.setdiff1d(np.arange(X.shape[1]), ch)
    U = (np.asarray(X[:, ch], float) - lo) / (hi - lo)                        # every basis back on its own 0..1 scale (raw 0 -> 0, peak -> 1)
    left, right = np.r_[0:30, 60:64], np.r_[30:60, 64:68]; Ub = U[:, left] + U[:, right]      # side-blind design: same basis whichever side
    Yg = np.asarray(Y[:, cols], float); off = w0[cols][None, :] + np.asarray(X[:, other], float) @ W[other][:, cols]
    ctx = meta['context']; train, test = np.asarray(R['combined_train_mask'], bool), np.asarray(R['combined_test_mask'], bool); assert len(train) == len(X)
    # every model also gets one free constant per task: on its own 0..1 scale a basis is 0 when inactive, so the constant that the
    # z-scored columns of the stored fit carried has to be given back, and no model can gain just by fixing an overall level
    K = np.column_stack([ctx == 1, ctx == 2]).astype(float); pad = lambda P: np.pad(P, ((0, 2), (0, 2)))
    fitp = lambda D, P, m: fit_kernels(np.column_stack([D, K])[m], Yg[m], off[m], pad(P))[0]
    pred = lambda D, B, m: np.exp(off[m] + np.column_stack([D, K])[m] @ B)
    # the stored fit's smoothness penalty acts on z-scored-design weights; on the 0..1 scale a weight is (hi - lo) times larger, so the
    # penalty is rescaled to stay the same penalty (side-blind: the mean of the left and right scale of each basis)
    r = hi - lo; Ps = prior() / np.outer(r, r); rb = (r[left] + r[right]) / 2; Pb = prior((30, 4)) / np.outer(rb, rb)
    B0 = fitp(np.zeros((len(U), 0)), np.zeros((0, 0)), train); Bb = fitp(Ub, Pb, train); Bs = fitp(U, Ps, train)
    Bt = {c: fitp(U, Ps, train & (ctx == c)) for c in (1, 2)}
    y = Yg[test]; mu_t = np.empty_like(y)
    for c in (1, 2): m = ctx[test] == c; mu_t[m] = pred(U, Bt[c], test)[m]
    T = pd.DataFrame({'sid': f'{mouse}_{date}', 'col': cols, 'fde_none': fde(y, pred(np.zeros((len(U), 0)), B0, test)), 'fde_side_blind': fde(y, pred(Ub, Bb, test)),
                      'fde_side': fde(y, pred(U, Bs, test)), 'fde_task': fde(y, mu_t), 'fde_stored_full': np.asarray(R['test_frac_dev'], float)[cols]})
    for g in ('choice_spatial', 'turn_onset'): T[f'stored_delta_{g}'] = np.asarray(L['delta_frac_dev'][g], float)[cols]
    # kernel shape in 0..1 basis units: how much the side-blind kernel varies along the maze, and how different left and right are basis by basis
    T['blind_range'] = Bb[:30].max(0) - Bb[:30].min(0); T['lr_mean_diff'] = (Bs[30:60] - Bs[0:30]).mean(0); T['lr_mean_abs_diff'] = np.abs(Bs[30:60] - Bs[0:30]).mean(0)
    return T


if __name__ == '__main__':
    F = pd.read_csv(os.path.join(ROOT, 'analysis', 'notebooks', 'scratch_choice_clusters_cache', 'four_numbers.csv')); out = []
    for s in sys.argv[1:]:
        mouse, date = s.split('/'); out.append(run_session(mouse, date, np.sort(F[(F.sid == f'{mouse}_{date}') & (F.half == 'all')].col.unique())))
    T = pd.concat(out, ignore_index=True); T.to_csv(OUT + 'side_blind_table.csv', index=False); print('saved', OUT + 'side_blind_table.csv', T.shape)
