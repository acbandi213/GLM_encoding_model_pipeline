"""Per-task choice kernels for the mouse unisensory GLM, without refitting the whole model.

The stored model (GLM_uni_results/glm_uni_full.pkl) has ONE left and ONE right choice kernel (30 place fields + 4 turn bases per side)
shared by the visual and the audio task. Here every other weight of the stored model is frozen (it enters as a fixed offset) and only
the choice kernels are fitted again, separately in visual-task and audio-task frames. Same Poisson / exp model and the same smoothness
penalty as the stored fit; no sparsity penalty (the per-neuron lambda of the stored fit was not saved).

Per session it writes one npz with, for every choice-class neuron:
  * the kernels (z-scored-design units, as the stored weights) for a pooled fit and a per-task fit on the stored TRAIN trials,
    and per-task fits on two disjoint halves of all trials (A, B);
  * held-out fraction of deviance explained on the stored TEST trials for the stored model, the pooled refit and the per-task refit;
  * the four numbers [left task 1, right task 1, left task 2, right task 2] = mean log-rate change produced by that side's kernel
    while it is active, for every fit;
  * timings.

    python -m analysis.choice_kernel_refit.refit IS-2-1L/2025-03-10 KO-6-00/2026-04-02
"""
import os, sys, time, pickle
import numpy as np, pandas as pd, torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, 'analysis', 'notebooks', 'scratch_choice_clusters_cache', 'kernel_refit', ''); os.makedirs(OUT, exist_ok=True)
SMOOTH = 0.1                       # smooth_strength of the stored fit
BLOCKS = (30, 30, 4, 4)            # place_left, place_right, turn_left, turn_right
torch.set_default_dtype(torch.float64)


def prior(blocks=BLOCKS):
    """block-diagonal second-difference matrix ([-1, 2, -1]) as in core.glm_class.make_prior_matrix, one block per kernel"""
    from scipy.linalg import block_diag
    return block_diag(*[np.diag(np.full(n, 2.0)) - np.diag(np.ones(n - 1), 1) - np.diag(np.ones(n - 1), -1) for n in blocks])


def fit_kernels(X, Y, off, P, lam=SMOOTH, max_iter=60, tol=1e-7):
    """Damped Newton, all neurons at once. Minimises, per neuron, mean_t[exp(off + X b) - Y (off + X b)] + lam b'Pb.
    X frames x p, Y and off frames x neurons. Returns b (p x neurons) and the number of iterations."""
    X, Y, off, P = (torch.as_tensor(np.ascontiguousarray(a)) for a in (X, Y, off, P)); T, p = X.shape; N = Y.shape[1]
    P = P + 1e-8 * torch.eye(p)                                     # keeps the solve defined when a column is unpenalised and unused
    XX = (X[:, :, None] * X[:, None, :]).reshape(T, p * p); B = torch.zeros(p, N)
    def loss(B):
        eta = torch.clamp(off + X @ B, max=30.0); return (torch.exp(eta) - Y * eta).mean(0) + lam * ((P @ B) * B).sum(0)
    L = loss(B)
    for it in range(max_iter):
        mu = torch.exp(torch.clamp(off + X @ B, max=30.0)); g = X.T @ (mu - Y) / T + 2 * lam * (P @ B)
        Hm = (mu.T @ XX / T).reshape(N, p, p) + 2 * lam * P
        step = torch.linalg.solve(Hm, g.T.unsqueeze(-1)).squeeze(-1).T; slope = (g * step).sum(0); t = torch.ones(N); done = torch.zeros(N, dtype=torch.bool)
        for _ in range(25):                                    # per-neuron backtracking
            Ln = loss(B - t * step); ok = Ln <= L - 1e-4 * t * slope; done |= ok
            if done.all(): break
            t = torch.where(done, t, t * 0.5)
        Bn = B - t * step; Ln = loss(Bn); better = Ln < L; B = torch.where(better, Bn, B); gain = torch.where(better, L - Ln, torch.zeros(N)); L = torch.minimum(L, Ln)
        if float(gain.max()) < tol: break
    return B.numpy(), it + 1


def pois_dev(y, mu):
    """summed Poisson deviance per neuron"""
    mu = np.maximum(mu, 1e-12); return 2 * (np.where(y > 0, y * np.log(np.maximum(y, 1e-12) / mu), 0.0) - (y - mu)).sum(0)


def fde(y, mu):
    return 1.0 - pois_dev(y, mu) / np.maximum(pois_dev(y, np.broadcast_to(y.mean(0), y.shape)), 1e-12)


def halves(trials, seed=7):
    """as make_halves in analysis/paper/setup_population.py: random, balanced within every (task x side) cell"""
    rng = np.random.default_rng(seed); A = np.zeros(len(trials), bool)
    for c in (1, 2):
        for k in (0, 1):
            idx = np.flatnonzero((trials.context.values == c) & (trials.choice.values == k)); rng.shuffle(idx); A[idx[: len(idx) // 2]] = True
    return A


def run_session(mouse, date, cols=None, verbose=True):
    from core.session_pipeline import open_glm_stacked_data, BASE_DATA_PATH
    tm = {}; t0 = time.time()
    data = open_glm_stacked_data(mouse, date, print_summary=False)
    X, Y, meta, info = data[0], data[1], data[2], data[4]
    zero_all = np.asarray(X, float).min(0)                               # z-value of a raw 0 in every column (over all stacked frames)
    keep = np.isin(meta['context'], (1, 2)); X, Y, meta = X[keep], Y[keep], {k: v[keep] for k, v in meta.items()}   # as GLM_uni._filter_contexts
    with open(os.path.join(BASE_DATA_PATH, mouse, date, 'GLM_uni_results', 'glm_uni_full.pkl'), 'rb') as f: R = pickle.load(f)
    tm['load'] = time.time() - t0
    W, w0 = np.asarray(R['weights'], float), np.asarray(R['w0'], float).ravel(); assert W.shape == (X.shape[1], Y.shape[1])
    if cols is None: cols = np.arange(Y.shape[1])
    cols = np.asarray(cols, int); ch = np.r_[np.arange(info['choice_spatial']['start'], info['choice_spatial']['end']), np.arange(info['turn_onset']['start'], info['turn_onset']['end'])]
    assert len(ch) == sum(BLOCKS); other = np.setdiff1d(np.arange(X.shape[1]), ch); side_cols = {0: np.r_[0:30, 60:64], 1: np.r_[30:60, 64:68]}   # positions inside ch
    ctx, choice, tid = meta['context'], meta['choice'], meta['trial_id']; use = np.isin(ctx, (1, 2)); assert set(np.unique(choice[use])) <= {0, 1}, np.unique(choice[use])
    Xc = np.asarray(X[:, ch], float); zero = zero_all[ch]
    Yg = np.asarray(Y[:, cols], float); off = w0[cols][None, :] + np.asarray(X[:, other], float) @ W[other][:, cols]; P = prior()
    trials = pd.DataFrame({'trial_id': tid[use], 'context': ctx[use], 'choice': choice[use]}).drop_duplicates('trial_id').reset_index(drop=True)
    A = halves(trials); in_A = np.isin(tid, trials.trial_id[A]) & use; in_B = np.isin(tid, trials.trial_id[~A]) & use
    train, test = np.asarray(R['combined_train_mask'], bool), np.asarray(R['combined_test_mask'], bool)
    assert len(train) == len(X), (len(train), len(X))
    sets = {'train': train, 'A': in_A, 'B': in_B}; fits, iters = {}, {}

    t0 = time.time(); fits['train_pooled'], iters['train_pooled'] = fit_kernels(Xc[train], Yg[train], off[train], P); tm['fit_train_pooled'] = time.time() - t0
    for name, m in sets.items():
        t0 = time.time()
        for c in (1, 2):
            mc = m & (ctx == c); fits[f'{name}_task{c}'], iters[f'{name}_task{c}'] = fit_kernels(Xc[mc], Yg[mc], off[mc], P)
        tm[f'fit_{name}_per_task'] = time.time() - t0

    # held-out prediction on the stored TEST trials: stored model, pooled refit, per-task refit
    t0 = time.time(); held = {}
    for c in (1, 2, 'both'):
        m = test & ((ctx == c) if c != 'both' else use); y = Yg[m]
        held[f'stored_{c}'] = fde(y, np.exp(off[m] + Xc[m] @ W[ch][:, cols])); held[f'pooled_{c}'] = fde(y, np.exp(off[m] + Xc[m] @ fits['train_pooled']))
        eta = off[m].copy()
        for cc in (1, 2):
            mm = (ctx[m] == cc); eta[mm] += Xc[m][mm] @ fits[f'train_task{cc}']
        held[f'pertask_{c}'] = fde(y, np.exp(eta))
    tm['held_out'] = time.time() - t0

    # the four numbers: mean log-rate change from a side's kernel on that side's trials of that task, over frames where the kernel is active
    def four(prefix, m):
        V = np.full((len(cols), 4), np.nan)
        for c in (1, 2):
            for k in (0, 1):
                D = Xc[m & (ctx == c) & (choice == k)][:, side_cols[k]] - zero[side_cols[k]]; D = D[D.sum(1) > 1e-9]
                if len(D): V[:, 2 * (c - 1) + k] = (D @ fits[f'{prefix}_task{c}'][side_cols[k]]).mean(0)
        return V
    four_n = {name: four(name, m) for name, m in sets.items()}
    n_trials = {name: [int(trials[np.isin(trials.trial_id, np.unique(tid[m & use])) & (trials.context == c) & (trials.choice == k)].shape[0]) for c in (1, 2) for k in (0, 1)] for name, m in sets.items()}
    sid = f'{mouse}_{date}'
    np.savez_compressed(OUT + sid + '.npz', sid=sid, cols=cols, stored=W[ch][:, cols], **{f'B_{k}': v for k, v in fits.items()}, **{f'four_{k}': v for k, v in four_n.items()},
                        **{f'fde_{k}': v for k, v in held.items()}, **{f'time_{k}': v for k, v in tm.items()}, **{f'iters_{k}': v for k, v in iters.items()},
                        **{f'ntrials_{k}': v for k, v in n_trials.items()}, n_frames=np.array([int(m.sum()) for m in sets.values()]))
    if verbose:
        print(f'{sid}: {len(cols)} choice neurons of {Y.shape[1]}; frames train {int(train.sum()):,} / half A {int(in_A.sum()):,}; trials per task x side in half A {n_trials["A"]}')
        print('   seconds: ' + ', '.join(f'{k} {v:.1f}' for k, v in tm.items()) + f'; total {sum(tm.values()):.1f}; Newton iterations {iters}')
        print('   held-out deviance explained, median over neurons: ' + ', '.join(f'{k} {np.median(v):.4f}' for k, v in held.items() if k.endswith('both')))
    return tm


if __name__ == '__main__':
    F = pd.read_csv(os.path.join(ROOT, 'analysis', 'notebooks', 'scratch_choice_clusters_cache', 'four_numbers.csv'))
    for s in sys.argv[1:]:
        mouse, date = s.split('/'); c = np.sort(F[(F.sid == f'{mouse}_{date}') & (F.half == 'all')].col.unique()); assert len(c), f'{s}: no choice neurons in the pilot table'
        run_session(mouse, date, c)
