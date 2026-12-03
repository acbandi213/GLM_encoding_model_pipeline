"""Mean-swap surrogates (Part A1) and the null models N1–N3.

For one session and one REPLACED task B (the other task A is kept exactly as recorded), every neuron's task-B trials
keep their residuals e_t = r_t − μ_B,y(t) and the midpoint m_B = (μ_B,L + μ_B,R) / 2; only the signal changes:

    r*_t = m_B ± Δ*_B / 2 + e_t,   Δ*_B = d′*_B · s_B          (+ for right / y = 1, − for left / y = 0)

s_B = pooled within-condition SD of task B. Written as an update, r*_t = r_t ± (Δ*_B − Δ_B) / 2, which is the same
thing algebraically and returns the recorded data exactly when d′*_B = d′_B (identity null). Trial counts, trial
alignment across neurons, noise, noise correlations and condition-independent offsets between tasks are kept.
Conditions are y (mouse: choice incl. error trials; FEF: hemifield) — Akhil's call, 2026-09-24.

Neurons with s_B = 0 (silent in task B) have no d′ and are left unchanged under every null.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm, rankdata

NULL_CODE = {'identity': 0, 'N1': 1, 'N2': 2, 'N3': 3, 'N3b': 4, 'N4': 5, 'identity_swap': 6, 'observed': 7}
SPECIES_CODE = {'mouse': 0, 'fef': 1}


def task_stats(X, y, m):
    """Per neuron, within the trials `m` of one task: d′ = (μ_R − μ_L) / s, s = pooled within-condition SD, μ_L, μ_R."""
    X = np.asarray(X, np.float64)
    X0, X1 = X[m & (y == 0)], X[m & (y == 1)]
    n0, n1 = len(X0), len(X1)
    mu0, mu1 = X0.mean(0), X1.mean(0)
    var = ((n0 - 1) * X0.var(0, ddof=1) + (n1 - 1) * X1.var(0, ddof=1)) / max(n0 + n1 - 2, 1)
    s = np.sqrt(var)
    with np.errstate(divide='ignore', invalid='ignore'):
        d = np.where(s > 0, (mu1 - mu0) / s, 0.0)
    return dict(d=d, s=s, mu0=mu0, mu1=mu1, n0=n0, n1=n1)


def mean_swap(X, y, ctx, replace_ctx, dstar):
    """Surrogate X (float32) with task `replace_ctx`'s signal set to d′* (per column); everything else untouched."""
    X64 = np.asarray(X, np.float64)
    m = ctx == replace_ctx
    st = task_stats(X64, y, m)
    ok = st['s'] > 0
    delta_obs = st['mu1'] - st['mu0']
    delta_star = np.where(ok, np.asarray(dstar, float) * st['s'], delta_obs)
    upd = (delta_star - delta_obs) / 2.0
    upd[np.asarray(dstar, float) == st['d']] = 0.0     # exact identity where d′* = d′ (no ±1e-16 that could break count ties)
    sgn = np.where(y[m] == 1, 1.0, -1.0)
    out = X64.copy()
    out[m] = X64[m] + sgn[:, None] * upd[None, :]
    return out.astype(np.float32)


# ═══ the nulls: d′*_B from d′_A (kept task) and d′_B (replaced task) ═══════════════════════════════════════════════════
def dstar_N1(dA, dB, g, rng=None):
    """N1 — uniform partial transfer: every neuron keeps its task-A tuning, scaled by one gain g per session."""
    return g * dA


def dstar_N2(dA, dB, param=None, rng=None):
    """N2 — sign kept, magnitude matched: task-A sign, the neuron's own observed task-B magnitude. No neuron reverses."""
    return np.where(dA >= 0, 1.0, -1.0) * np.abs(dB)


def dstar_N3(dA, dB, rho, rng):
    """N3 — random mixed selectivity (one unstructured population): Gaussian copula with correlation rho between
    task-A and task-B tuning; the task-B values are a permutation of the observed d′_B (marginal kept exactly)."""
    n = len(dA)
    zA = norm.ppf((rankdata(dA) - 0.5) / n)
    zB = rho * zA + np.sqrt(max(1.0 - rho ** 2, 0.0)) * rng.standard_normal(n)
    out = np.empty(n)
    out[np.argsort(zB, kind='stable')] = np.sort(dB)
    return out


DSTAR = {'N1': dstar_N1, 'N2': dstar_N2, 'N3': dstar_N3, 'N3b': dstar_N3,
         'identity_swap': lambda dA, dB, p=None, rng=None: dB}   # sanity check: the mean swap with the observed d′_B


def surrogate_session(e, null, param, rng, replace_ctx=2):
    """One surrogate of one session (reduced group columns). The kept task is the other context."""
    keep_ctx = 1 if replace_ctx == 2 else 2
    X, y, ctx = e['X'], e['y'], e['ctx']
    if null == 'identity':
        return dict(e)
    dA = task_stats(X, y, ctx == keep_ctx)['d']
    dB = task_stats(X, y, ctx == replace_ctx)['d']
    dstar = DSTAR[null](dA, dB, param, rng)
    out = dict(e)
    out['X'] = mean_swap(X, y, ctx, replace_ctx, dstar)
    return out


def rng_for(null, tag, k, sid_index, replace_ctx=2, extra=0):
    return np.random.default_rng([NULL_CODE[null], SPECIES_CODE[tag], int(replace_ctx), int(k), int(sid_index), int(extra)])
