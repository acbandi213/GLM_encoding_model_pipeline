"""Rotation surrogate for the cross-task generalization index (reviewer checks, Stage 4). ALL FIGURE CODE LIVES IN THE NOTEBOOK.

Per session: the choice / direction neurons' decision-window activity, z-scored within each task (so that units are on one scale), is
multiplied by one random orthogonal matrix Q, the same for both tasks. Pairwise distances, the two tasks' coding directions and their
alignment, and every population readout of all the neurons are preserved; which neuron is which is destroyed. The rotated "units" then go
through the paper's own code: `sandbox._index_job` (index on all trials and on both halves of every split), `sandbox.classify` (20 % tails
pooled over sessions) and `sandbox._three_job` (TD-only / random / TI-only, labels from one half, readout on the other).

kind = 'none'  Q = identity: the real neurons on the same (per-task z-scored) input -- the reference every surrogate is compared with
       'full'  Q Haar-distributed over all neurons
       'sub3'  a Haar rotation inside the 3-D subspace spanned by the two tasks' choice coding directions and the task axis, identity elsewhere
Jobs are self-contained (joblib workers do not see sandbox.init).
"""
import numpy as np, pandas as pd
from analysis.sandbox import sandbox as sb


def haar(n, rng):
    """Haar-distributed orthogonal n x n matrix (QR of a Gaussian matrix with the sign fix)."""
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.diag(r))


def rotated_entry(e, kind, r, six):
    g = np.asarray(e['group'], int); X = np.asarray(e['X'][:, g], float); y, ctx = e['y'], e['ctx']
    Z = sb.zctx(X, ctx)
    if kind == 'none':
        Xr = Z
    else:
        rng = np.random.default_rng([41, r, six, 0 if kind == 'full' else 1])
        if kind == 'full':
            Q = haar(len(g), rng)
        elif kind == 'sub3' and len(g) <= 3:                                  # too few units for a 3-D subspace: rotate them all
            Q = haar(len(g), rng)
        elif kind == 'sub3':
            cd = [Z[(ctx == c) & (y == 1)].mean(0) - Z[(ctx == c) & (y == 0)].mean(0) for c in (1, 2)]
            P = sb.zpool(X); task = P[ctx == 2].mean(0) - P[ctx == 1].mean(0)
            B = np.linalg.qr(np.column_stack(cd + [task]))[0]                     # orthonormal basis of the 3-D subspace
            Q = np.eye(len(g)) + B @ (haar(3, rng) - np.eye(3)) @ B.T
        else:
            raise ValueError(kind)
        Xr = Z @ Q
    return dict(X=Xr, y=y, ctx=ctx, group=np.arange(len(g)), stim=None, animal=e.get('animal'))


def job_labels(name, sid, e, six, kind, r, S, seeds):
    er = rotated_entry(e, kind, r, six); rows = []
    for seed in seeds:
        rows += sb._index_job(name, sid, seed, er, six, S)
    return pd.concat(rows, ignore_index=True)


def job_three(name, sid, e, six, kind, r, Ls, S):
    er = rotated_entry(e, kind, r, six); rows = []
    for seed in range(S['splits']):
        rows += sb._three_job(name, sid, seed, er, six, Ls[Ls.seed == seed], S)
    return rows


def run(kind, r, S, SESS_OF, SID_IX, parallel, three=True):
    """One rotation (or the identity) of every session: label table (classes cut over sessions) and, if three, the three-point table."""
    from joblib import delayed
    seeds = [-1] + list(range(S['splits'])) if three else [-1]
    L = pd.concat(parallel(delayed(job_labels)(n, s, SESS_OF[n][s], SID_IX[n][s], kind, r, S, seeds) for n in SESS_OF for s in SESS_OF[n]), ignore_index=True)
    L = sb.classify(L[np.isfinite(L.snCCGP)].copy(), S)
    if not three:
        return L, None
    out = parallel(delayed(job_three)(n, s, SESS_OF[n][s], SID_IX[n][s], kind, r, L[(L.dataset == n) & (L.sid == s)], S) for n in SESS_OF for s in SESS_OF[n])
    T = pd.DataFrame([x for xx in out for x in xx])
    return L, T.groupby(['dataset', 'sid', 'pop'], as_index=False)[['within_cd', 'across_cd']].mean()
