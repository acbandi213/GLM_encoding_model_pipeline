"""Model-based side preference and cross-task agreement for every mouse choice neuron, all sessions.

Rest of the stored model frozen. Inside each task the choice kernels are a part shared by left and right trials plus a left / right
DIFFERENCE kernel. Every trial of a task is held out once (5 folds, balanced by side) and predicted four ways:
  shared only                                   -> baseline
  shared + this task's own difference kernel    -> WITHIN   = gain over baseline (does the neuron care about the side in this task?)
  shared + the other task's difference kernel   -> TRANSFER = gain over baseline (positive: same preference in both tasks)
  shared + the other task's kernel, sides swapped -> FLIPPED = gain over baseline (positive: opposite preference)
The borrowed kernel is fitted on all trials of the other task. The whole thing is done on all trials, and again on two disjoint
halves of the trials (A, B) to see how repeatable each number is.

    python -m analysis.choice_kernel_refit.index_all            # all sessions, 6 at a time
    python -m analysis.choice_kernel_refit.index_all IS-2-1L/2025-03-26
"""
import os, sys, time, pickle
import numpy as np, pandas as pd
from scipy.linalg import block_diag
from analysis.choice_kernel_refit.refit import fit_kernels, fde, prior, halves, ROOT, OUT
INDEX = '/Volumes/Akhil Data/Akhil/ProcessedData/_ti_td_snccgp_dial_cache/mouse_raw_index.csv'      # the paper's choice neurons (sid, col)
RES = os.path.join(OUT, 'all_sessions', ''); os.makedirs(RES, exist_ok=True); N_FOLDS = 5


def prepare(mouse, date, cols):
    from core.session_pipeline import open_glm_stacked_data, BASE_DATA_PATH
    X, Y, meta, _, info, _ = open_glm_stacked_data(mouse, date, print_summary=False)
    with open(os.path.join(BASE_DATA_PATH, mouse, date, 'GLM_uni_results', 'glm_uni_full.pkl'), 'rb') as f: R = pickle.load(f)
    ch = np.r_[np.arange(info['choice_spatial']['start'], info['choice_spatial']['end']), np.arange(info['turn_onset']['start'], info['turn_onset']['end'])]
    lo, hi = np.asarray(X[:, ch], float).min(0), np.asarray(X[:, ch], float).max(0)
    keep = np.isin(meta['context'], (1, 2)); X, Y, meta = X[keep], Y[keep], {k: v[keep] for k, v in meta.items()}
    W, w0 = np.asarray(R['weights'], float), np.asarray(R['w0'], float).ravel(); other = np.setdiff1d(np.arange(X.shape[1]), ch)
    U = (np.asarray(X[:, ch], float) - lo) / (hi - lo); left, right = np.r_[0:30, 60:64], np.r_[30:60, 64:68]
    S, Dm = U[:, left] + U[:, right], U[:, right] - U[:, left]; r = hi - lo; rb = (r[left] + r[right]) / 2; Pb = prior((30, 4)) / np.outer(rb, rb); one = np.ones((len(U), 1))
    pad = lambda P: np.pad(P, ((0, 1), (0, 1)))
    trials = pd.DataFrame({'trial_id': meta['trial_id'], 'context': meta['context'], 'choice': meta['choice']}).drop_duplicates('trial_id').reset_index(drop=True)
    return dict(Dsh=np.column_stack([S, one]), Dfull=np.column_stack([S, Dm, one]), Dm=Dm, Psh=pad(Pb), Pfull=pad(block_diag(Pb, Pb)), Y=np.asarray(Y[:, cols], float),
                off=w0[cols][None, :] + np.asarray(X[:, other], float) @ W[other][:, cols], ctx=meta['context'], tid=meta['trial_id'], trials=trials)


def cv_gains(P, trial_ids, seed=0):
    """within / transfer / flipped gain per neuron and task, every trial of the set held out once. None if a task x side cell is too small."""
    tr = P['trials'][P['trials'].trial_id.isin(trial_ids)].reset_index(drop=True); rng = np.random.default_rng(seed); fold = np.zeros(len(tr), int); n_cell = []
    for c in (1, 2):
        for k in (0, 1):
            idx = np.flatnonzero((tr.context.values == c) & (tr.choice.values == k)); rng.shuffle(idx); fold[idx] = np.arange(len(idx)) % N_FOLDS; n_cell.append(len(idx))
    if min(n_cell) < N_FOLDS: return None, None, n_cell
    fold_of = dict(zip(tr.trial_id, fold)); in_set = np.isin(P['tid'], tr.trial_id); Y, off, ctx = P['Y'], P['off'], P['ctx']
    diff = {c: fit_kernels(P['Dfull'][in_set & (ctx == c)], Y[in_set & (ctx == c)], off[in_set & (ctx == c)], P['Pfull'])[0][34:68] for c in (1, 2)}
    out = {}
    for c, o in ((1, 2), (2, 1)):
        idx = np.flatnonzero(in_set & (ctx == c)); ff = np.array([fold_of[t] for t in P['tid'][idx]]); y = Y[idx]; o0 = off[idx]; bor = P['Dm'][idx] @ diff[o]
        Dsh, Dfull = P['Dsh'][idx], P['Dfull'][idx]; mu = {k: np.empty_like(y) for k in ('shared', 'own', 'borrow', 'flip')}
        for k in range(N_FOLDS):
            te, tn = ff == k, ff != k
            mu['shared'][te] = np.exp(o0[te] + Dsh[te] @ fit_kernels(Dsh[tn], y[tn], o0[tn], P['Psh'])[0])
            mu['own'][te] = np.exp(o0[te] + Dfull[te] @ fit_kernels(Dfull[tn], y[tn], o0[tn], P['Pfull'])[0])
            for name, sg in (('borrow', 1.0), ('flip', -1.0)):
                o2 = o0 + sg * bor; mu[name][te] = np.exp(o2[te] + Dsh[te] @ fit_kernels(Dsh[tn], y[tn], o2[tn], P['Psh'])[0])
        f = {k: fde(y, v) for k, v in mu.items()}
        out[f'within{c}'] = f['own'] - f['shared']; out[f'transfer{c}'] = f['borrow'] - f['shared']; out[f'flipped{c}'] = f['flip'] - f['shared']; out[f'fde_shared{c}'] = f['shared']; out[f'fde_own{c}'] = f['own']
    return out, diff, n_cell


def run_session(sid, cols):
    import torch; torch.set_num_threads(4)
    f = RES + sid + '.pkl'
    if os.path.exists(f): return sid, 0.0
    t0 = time.time(); mouse, date = sid.split('_', 1); P = prepare(mouse, date, cols); tr = P['trials']; A = halves(tr); res = {'sid': sid, 'cols': cols}
    for name, ids in (('all', tr.trial_id.values), ('A', tr.trial_id.values[A]), ('B', tr.trial_id.values[~A])):
        g, diff, n_cell = cv_gains(P, ids); res[f'n_{name}'] = n_cell
        if g is not None: res[name] = g; res[f'diff_{name}'] = diff
    res['seconds'] = time.time() - t0
    with open(f, 'wb') as fh: pickle.dump(res, fh)
    return sid, res['seconds']


if __name__ == '__main__':
    I = pd.read_csv(INDEX, dtype={'half': str}); I = I[I.half == 'all']; jobs = [(sid, np.sort(g.col.values.astype(int))) for sid, g in I.groupby('sid')]
    if len(sys.argv) > 1: want = {s.replace('/', '_', 1) for s in sys.argv[1:]}; jobs = [j for j in jobs if j[0] in want]
    jobs.sort(key=lambda j: -len(j[1])); t0 = time.time()
    from joblib import Parallel, delayed
    for sid, sec in Parallel(n_jobs=min(6, len(jobs)), verbose=0)(delayed(run_session)(*j) for j in jobs): print(f'{sid}: {sec:.0f} s', flush=True)
    print(f'{len(jobs)} sessions, {sum(len(j[1]) for j in jobs):,} neurons, wall time {time.time() - t0:.0f} s')
