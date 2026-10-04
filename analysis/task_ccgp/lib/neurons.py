"""Per-neuron quantities of Phase 4 (decode half; one value per group neuron and unit).

Mouse (correct trials; cells 0 = V-L, 1 = V-R, 2 = A-L, 3 = A-R):
    tuning_t = R_t - L_t, mean_t = (R_t + L_t) / 2
    baseline shift = (mean_V - mean_A) / pooled within-cell SD;  gain = |tuning_A| / |tuning_V|;  sign = sign(tuning_V * tuning_A)
FEF (cells c = 8 * (task - 1) + direction): r(theta) = b + a cos(theta - theta_pref) by least squares on the 8 direction
    means of each task (closed form on 8 equally spaced directions: b = mean, a e^{i theta_pref} = (2 / 8) sum r e^{i theta})
    baseline shift = (b_sac - b_pur) / pooled SD;  gain = a_pur / a_sac;  rotation = theta_pref,pur - theta_pref,sac
Single-neuron CCGP(task): the fixed-threshold rule of snCCGP (sn_ccgp._centroid_acc: threshold = midpoint of the two
    training means, sign from the means) with task as the label, trained on some cells and scored on others; balanced
    accuracy over the two tasks.
Task-sign consistency: mouse, sign(V - A) on turn-L equals sign(V - A) on turn-R; FEF, the fraction of the 28 direction
    pairs in which sign(sac - pur) agrees.
"""
from __future__ import annotations

import warnings

import numpy as np

from analysis.task_ccgp.lib.decode import SPLITS70

THETA = np.deg2rad(np.arange(8) * 45.0)


def _cells(X, cell, C):
    mu = np.stack([X[cell == c].mean(0) for c in range(C)])
    n = np.bincount(cell, minlength=C)
    ss = sum(((X[cell == c] - mu[c]) ** 2).sum(0) for c in range(C))
    return mu, np.sqrt(ss / max(int(n.sum()) - C, 1))


def mouse_components(X, cell):
    mu, sd = _cells(np.asarray(X, np.float64), cell, 4)
    t1, t2 = mu[1] - mu[0], mu[3] - mu[2]
    with np.errstate(divide='ignore', invalid='ignore'):
        return dict(base_shift=np.where(sd > 0, (.5 * (mu[0] + mu[1]) - .5 * (mu[2] + mu[3])) / sd, np.nan),
                    gain=np.abs(t2) / np.abs(t1), sign_agree=np.sign(t1 * t2), tuning_1=t1 / sd, tuning_2=t2 / sd,
                    task_sign_consistent=(np.sign(mu[0] - mu[2]) == np.sign(mu[1] - mu[3])).astype(float))


def fef_components(X, cell):
    mu, sd = _cells(np.asarray(X, np.float64), cell, 16)
    out = {}
    fit = {}
    for k, nm in ((0, 'sac'), (1, 'pur')):
        R = mu[8 * k:8 * k + 8]
        V = (R * np.exp(1j * THETA)[:, None]).sum(0) * 2 / 8
        b, a, th = R.mean(0), np.abs(V), np.angle(V)
        res = R - (b + a * np.cos(THETA[:, None] - th))
        tot = ((R - b) ** 2).sum(0)
        fit[nm] = (b, a, th)
        with np.errstate(divide='ignore', invalid='ignore'):
            out[f'cos_r2_{nm}'] = 1 - (res ** 2).sum(0) / tot
    (bs, as_, ts), (bp, ap, tp) = fit['sac'], fit['pur']
    d = mu[:8] - mu[8:]
    k = (d > 0).sum(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        out.update(base_shift=np.where(sd > 0, (bs - bp) / sd, np.nan), gain=ap / as_,
                   rotation=np.rad2deg(np.angle(np.exp(1j * (tp - ts)))), amp_sac=as_ / sd, amp_pur=ap / sd,
                   task_sign_consistent=(k * (k - 1) / 2 + (8 - k) * (7 - k) / 2) / 28.0)
    return out


def _thr_acc(mu0, mu1, X0, X1):
    """mu0, mu1 (R, G) training means of class 0 / 1; X0, X1 (R, k, G) test trials. Balanced accuracy (R, G)."""
    sgn = np.sign(mu1 - mu0); mid = .5 * (mu1 + mu0)
    p1 = (X1 - mid[:, None]) * sgn[:, None] > 0
    p0 = (X0 - mid[:, None]) * sgn[:, None] > 0
    return np.where(sgn != 0, .5 * (p1.mean(1) + (~p0).mean(1)), np.nan)


def sn_ccgp_task_mouse(Xb):
    """Xb (R, 4, m, G) -> (G,): threshold from V vs A on turn-L trials scored on turn-R trials, and the reverse."""
    mu = Xb.mean(2)
    a = [_thr_acc(mu[:, a0], mu[:, a1], Xb[:, b0], Xb[:, b1]) for (a0, a1), (b0, b1) in (((0, 2), (1, 3)), ((1, 3), (0, 2)))]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)                  # a silent neuron has no rule in any draw
        return np.nanmean(np.mean(a, axis=0), axis=0)


def sn_ccgp_task_fef(Xb):
    """Xb (R, 16, m, G) -> (G,): mean over the 70 direction splits (threshold from the 4 training directions)."""
    R, _, m, G = Xb.shape
    mu = Xb.mean(2); acc = []
    for S in SPLITS70:
        Sc = np.setdiff1d(np.arange(8), S)
        acc.append(_thr_acc(mu[:, S].mean(1), mu[:, 8 + S].mean(1), Xb[:, Sc].reshape(R, -1, G), Xb[:, 8 + Sc].reshape(R, -1, G)))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(np.mean(acc, axis=0), axis=0)
