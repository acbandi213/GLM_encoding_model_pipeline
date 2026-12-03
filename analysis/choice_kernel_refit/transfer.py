"""A signed, model-based measure of whether a neuron's left / right preference is the same in the two tasks.

Rest of the stored model frozen. Inside each task the choice kernels are written as a part shared by left and right trials plus a
left / right DIFFERENCE kernel (right = shared + difference, left = shared - difference). Scored on the stored TEST trials of a task:
  shared only                              -> baseline
  shared + that task's own difference      -> WITHIN gain   (does the neuron care about the side in this task?  >= 0 up to noise)
  shared + the OTHER task's difference     -> TRANSFER gain (positive: same preference in both tasks; about 0: unrelated or absent;
                                                             negative: opposite preference, the borrowed kernel makes the fit worse)
    python -m analysis.choice_kernel_refit.transfer IS-2-1L/2025-03-26 JP-2-1L/2025-09-16 KA-2-00/2026-01-14
"""
import os, sys, pickle
import numpy as np, pandas as pd
from analysis.choice_kernel_refit.refit import fit_kernels, fde, prior, ROOT, OUT


def run_session(mouse, date, cols):
    from core.session_pipeline import open_glm_stacked_data, BASE_DATA_PATH
    X, Y, meta, _, info, _ = open_glm_stacked_data(mouse, date, print_summary=False)
    with open(os.path.join(BASE_DATA_PATH, mouse, date, 'GLM_uni_results', 'glm_uni_full.pkl'), 'rb') as f: R = pickle.load(f)
    ch = np.r_[np.arange(info['choice_spatial']['start'], info['choice_spatial']['end']), np.arange(info['turn_onset']['start'], info['turn_onset']['end'])]
    lo, hi = np.asarray(X[:, ch], float).min(0), np.asarray(X[:, ch], float).max(0)
    keep = np.isin(meta['context'], (1, 2)); X, Y, meta = X[keep], Y[keep], {k: v[keep] for k, v in meta.items()}
    W, w0 = np.asarray(R['weights'], float), np.asarray(R['w0'], float).ravel(); other = np.setdiff1d(np.arange(X.shape[1]), ch)
    U = (np.asarray(X[:, ch], float) - lo) / (hi - lo); left, right = np.r_[0:30, 60:64], np.r_[30:60, 64:68]
    S, Dm = U[:, left] + U[:, right], U[:, right] - U[:, left]            # shared design, difference design
    r = hi - lo; rb = (r[left] + r[right]) / 2; Pb = prior((30, 4)) / np.outer(rb, rb); one = np.ones((len(U), 1)); pad = lambda P: np.pad(P, ((0, 1), (0, 1)))
    Yg = np.asarray(Y[:, cols], float); off = w0[cols][None, :] + np.asarray(X[:, other], float) @ W[other][:, cols]
    ctx = meta['context']; train, test = np.asarray(R['combined_train_mask'], bool), np.asarray(R['combined_test_mask'], bool); assert len(train) == len(X)
    from scipy.linalg import block_diag
    Dsh = np.column_stack([S, one]); Dfull = np.column_stack([S, Dm, one]); Pfull = pad(block_diag(Pb, Pb)); diff = {}; out = {'sid': f'{mouse}_{date}', 'col': cols}
    for c in (1, 2):
        m = train & (ctx == c); diff[c] = fit_kernels(Dfull[m], Yg[m], off[m], Pfull)[0][34:68]
    for c, o in ((1, 2), (2, 1)):
        m, t = train & (ctx == c), test & (ctx == c); y = Yg[t]
        b0 = fit_kernels(Dsh[m], Yg[m], off[m], pad(Pb))[0]; f0 = fde(y, np.exp(off[t] + Dsh[t] @ b0))                                   # shared only
        own = off + Dm @ diff[c]; b1 = fit_kernels(Dsh[m], Yg[m], own[m], pad(Pb))[0]; f1 = fde(y, np.exp(own[t] + Dsh[t] @ b1))           # + own difference
        bor = off + Dm @ diff[o]; b2 = fit_kernels(Dsh[m], Yg[m], bor[m], pad(Pb))[0]; f2 = fde(y, np.exp(bor[t] + Dsh[t] @ b2))           # + other task's difference
        flp = off - Dm @ diff[o]; b3 = fit_kernels(Dsh[m], Yg[m], flp[m], pad(Pb))[0]; f3 = fde(y, np.exp(flp[t] + Dsh[t] @ b3))           # + other task's difference, sides swapped
        out[f'within{c}'] = f1 - f0; out[f'transfer_into{c}'] = f2 - f0; out[f'flipped_into{c}'] = f3 - f0; out[f'fde_shared{c}'] = f0
    np.savez_compressed(OUT + f'diff_kernels_{mouse}_{date}.npz', cols=cols, visual=diff[1].T, audio=diff[2].T)   # neurons x 34 (30 place fields, 4 turn bases)
    out['kernel_corr'] = np.array([np.corrcoef(diff[1][:30, j], diff[2][:30, j])[0, 1] for j in range(len(cols))])                           # same shape of the difference along the maze?
    return pd.DataFrame(out)


if __name__ == '__main__':
    F = pd.read_csv(os.path.join(ROOT, 'analysis', 'notebooks', 'scratch_choice_clusters_cache', 'four_numbers.csv')); res = []
    for s in sys.argv[1:]:
        mouse, date = s.split('/'); res.append(run_session(mouse, date, np.sort(F[(F.sid == f'{mouse}_{date}') & (F.half == 'all')].col.unique())))
    T = pd.concat(res, ignore_index=True); T['within'] = (T.within1 + T.within2) / 2; T['transfer'] = (T.transfer_into1 + T.transfer_into2) / 2; T['flipped'] = (T.flipped_into1 + T.flipped_into2) / 2
    I = pd.read_csv('/Volumes/Akhil Data/Akhil/ProcessedData/_ti_td_snccgp_dial_cache/mouse_raw_index.csv', dtype={'half': str}); T = T.merge(I[I.half == 'all'][['sid', 'col', 'snCCGP', 'sn_within']], on=['sid', 'col'], how='left')
    pd.set_option('display.width', 250); thr = 0.01
    print(len(T), 'neurons;  medians:', T[['within1', 'within2', 'within', 'transfer', 'flipped']].median().round(4).to_dict())
    sel = (T.within1 > thr) | (T.within2 > thr); both = (T.within1 > thr) & (T.within2 > thr)
    T['group'] = np.where(~sel, 'no side preference', np.where(T.transfer > thr, 'same preference in both tasks', np.where(T.flipped > thr, 'opposite preference', np.where(both, 'both tasks, unrelated pattern', 'one task only'))))
    order = ['same preference in both tasks', 'one task only', 'both tasks, unrelated pattern', 'opposite preference', 'no side preference']
    print(pd.DataFrame({'n': T.group.value_counts(), 'share': T.group.value_counts(normalize=True).round(3), 'within': T.groupby('group').within.median().round(3), 'transfer': T.groupby('group').transfer.median().round(3),
                        'flipped': T.groupby('group').flipped.median().round(3), 'snCCGP': T.groupby('group').snCCGP.median().round(3), 'kernel corr': T.groupby('group').kernel_corr.median().round(2)}).reindex(order).to_string())
    print('transfer < -%.2f in %d neurons; of those, sides-swapped kernel helps (> %.2f) in %d' % (thr, (T.transfer < -thr).sum(), thr, ((T.transfer < -thr) & (T.flipped > thr)).sum()))
    print('transfer vs snCCGP (spearman) %.2f ; two directions of transfer agree (spearman) %.2f' % (T[['transfer', 'snCCGP']].corr(method='spearman').iloc[0, 1], T[['transfer_into1', 'transfer_into2']].corr(method='spearman').iloc[0, 1]))
    print('per session shares:'); print(pd.crosstab(T.sid, T.group, normalize='index').reindex(columns=order).round(2).to_string())
    T.to_csv(OUT + 'transfer_table.csv', index=False)
