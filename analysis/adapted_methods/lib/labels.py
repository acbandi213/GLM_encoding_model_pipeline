"""The canonical label / decode split and the per-neuron label-half quantities, from the paper's own code.

    halves          make_halves of analysis/paper/setup_population.py (extracted by AST through nulls_labelfree.reuse),
                    seed 7, interleaved: A = label half, B = decode half
    session_labels  snCCGP, sn_within and TI / Int / TD of every group neuron on each half (pooled quartile rule per
                    species and half; Fig4_composition.ipynb: comp_labels, as stored on 2026-10-02 in the session
                    store's label tables), plus the signed label-half d' in each task and the tuning strength
                    (mean over the two tasks of |d'|)
    activity        label-half mean activity: mean of the four task x side cell means of the decode-window response
"""
from __future__ import annotations

import numpy as np

from analysis.adapted_methods.lib import paths as P
from analysis.nulls_labelfree import reuse


def ns():
    """Data-free namespace with the paper's helpers (make_halves, zctx, cd_decode, snccgp, ...)."""
    return reuse.function_namespace()


def halves(y, ctx, seed=P.SPLIT_SEED, mode=P.SPLIT_MODE):
    return ns()['make_halves'](np.asarray(y, int), np.asarray(ctx, int), seed=seed, mode=mode)


def session_labels(tag, sid, n_group):
    L = P.RSL.session_labels(tag, sid, P.SPLIT_MODE, P.SPLIT_SEED, n_group)
    a, b = L[P.LABEL_HALF], L[P.DECODE_HALF]
    return dict(snCCGP=a['snCCGP'], sn_within=a['sn_within'], cls=a['cls'].astype('<U4'), d1=a['d1'], d2=a['d2'],
                strength=a['strength'], snCCGP_dec=b['snCCGP'], sn_within_dec=b['sn_within'], cls_dec=b['cls'].astype('<U4'))


def activity(X, y, ctx, m):
    return np.mean([X[m & (ctx == c) & (y == k)].mean(0) for c in (1, 2) for k in (0, 1)], axis=0)
