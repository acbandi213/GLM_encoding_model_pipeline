"""Measured read-out and power for the stimulation contrasts (PLAN_phase4_2026-10-29.md).

Pure numpy; no writes. Measurement noise follows multitask_ti_td/q1.py and
ti_td_network_model/trialmatch.py:add_obs_noise (k × each unit's within-condition
SD); the within-task single-unit accuracy uses labels._within (the sn_ccgp
fast estimator), as the q1 calibration does.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .labels import _within

Z_ALPHA, Z_POWER = norm.ppf(0.975), norm.ppf(0.80)


def within_sd(X, codes):
    """K×N SD of X (K×B×N) around the mean of each condition cell (codes K×B), ddof = number of cells."""
    out = np.full((X.shape[0], X.shape[2]), np.nan)
    for k in range(X.shape[0]):
        cells = np.unique(codes[k])
        res = np.concatenate([X[k, codes[k] == c] - X[k, codes[k] == c].mean(0) for c in cells])
        dof = len(res) - len(cells)
        if dof > 0:
            out[k] = np.sqrt((res ** 2).sum(0) / dof)
    return out


def measure(X, sd, k, rng):
    """Add independent Gaussian measurement noise of SD k × sd (per unit) to every trial."""
    if not k:
        return X.copy()
    return X + k * np.nan_to_num(sd)[:, None, :] * rng.standard_normal(X.shape)


def mean_within_accuracy(X_by_task, y_by_task, sd_by_task, units, k, *, n_cell=50, reps=2, seed=0):
    """Mean within-task single-unit choice accuracy of the given units under noise k.

    ``units``: K×N boolean (the choice group). Each repetition subsamples up to
    ``n_cell`` trials per choice in each task (the mouse trial counts), adds noise
    and scores 5-fold centroid accuracy per unit.
    """
    vals = []
    for rep in range(reps):
        rng = np.random.default_rng([seed, rep])
        for task, X in X_by_task.items():
            y = y_by_task[task]
            Xm = measure(X, sd_by_task[task], k, rng)
            for net in range(X.shape[0]):
                idx = np.concatenate([rng.choice(np.flatnonzero(y[net] == v), min(n_cell, int((y[net] == v).sum())),
                                                 replace=False) for v in (0, 1) if (y[net] == v).any()])
                if not units[net].any() or len(np.unique(y[net, idx])) < 2:
                    continue
                acc = _within(Xm[net][np.ix_(idx, np.flatnonzero(units[net]))], y[net, idx].astype(int))
                vals.append(np.nanmean(acc))
    return float(np.mean(vals))


def calibrate_k(X_by_task, y_by_task, sd_by_task, units, *, target=0.600, lo=0.0, hi=24.0, iters=14, tol=0.002):
    """Bisection on k so the mean within-task accuracy of the choice units reaches ``target``."""
    m0 = mean_within_accuracy(X_by_task, y_by_task, sd_by_task, units, 0.0)
    if m0 <= target:
        return 0.0, m0
    mid, m = lo, m0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        m = mean_within_accuracy(X_by_task, y_by_task, sd_by_task, units, mid)
        if abs(m - target) < tol:
            break
        lo, hi = (mid, hi) if m > target else (lo, mid)
    return mid, m


def group_signal(Zs, mask):
    """K×B mean over the masked units (K×N) of normalised activity Zs (K×B×N); NaN where a group is empty."""
    n = mask.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.einsum('kbn,kn->kb', np.nan_to_num(Zs), mask.astype(float)) / np.where(n > 0, n, np.nan)[:, None]


def arm_effect(gA, gB, sideA, sideB):
    """Side-stratified difference between arms and the within-side variance of each arm.

    gA/gB: K×nA / K×nB trial signals; sideA/sideB: the stimulus side (0/1) of
    each trial. Returns K-vectors (mu, var_A, var_B).
    """
    K = gA.shape[0]
    mu, vA, vB = np.full(K, np.nan), np.full(K, np.nan), np.full(K, np.nan)
    sides = np.intersect1d(np.unique(sideA), np.unique(sideB))
    for k in range(K):
        if not np.isfinite(gA[k]).all() or not np.isfinite(gB[k]).all():
            continue
        d, ra, rb = [], [], []
        for s in sides:
            a, b = gA[k, sideA == s], gB[k, sideB == s]
            d.append(a.mean() - b.mean())
            ra.append(a - a.mean())
            rb.append(b - b.mean())
        mu[k] = np.mean(d)
        ra, rb = np.concatenate(ra), np.concatenate(rb)
        vA[k] = (ra ** 2).sum() / max(len(ra) - len(sides), 1)
        vB[k] = (rb ** 2).sum() / max(len(rb) - len(sides), 1)
    return mu, vA, vB


def n_required(mu, vA, vB):
    """Trials per arm (equal arms) for 80 % power, two-sided alpha 0.05."""
    with np.errstate(invalid='ignore', divide='ignore'):
        return (Z_ALPHA + Z_POWER) ** 2 * (vA + vB) / mu ** 2


def power_at(mu, vA, vB, n):
    """Power of the two-sided test with n trials per arm (normal approximation)."""
    se = np.sqrt((vA + vB) / n)
    with np.errstate(invalid='ignore', divide='ignore'):
        return norm.cdf(np.abs(mu) / se - Z_ALPHA) + norm.cdf(-np.abs(mu) / se - Z_ALPHA)


def n_two_proportions(p1, p2):
    """Trials per arm to detect p1 vs p2 with 80 % power, two-sided alpha 0.05."""
    pbar = (p1 + p2) / 2
    with np.errstate(invalid='ignore', divide='ignore'):
        return ((Z_ALPHA * np.sqrt(2 * pbar * (1 - pbar)) + Z_POWER * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
                / (p1 - p2) ** 2)
