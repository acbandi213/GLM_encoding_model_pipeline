"""Part A3 — FEF direction space ("flip geometry") and the rotation null N4.

For every FEF session the full trial table is rebuilt from the epoch files exactly as setup_population.py does it
(same probes, same column offsets, same validity mask), but keeping the 90° / 270° trials. The pipeline's hemifield
matrix must be a row subset of it (checked exactly), so the 8-direction tuning and the N4 surrogates line up with
everything else.

Tuning (movement window, −50…+50 ms counts, the decode window of the pipeline): mean count per direction in each task;
preferred direction (PD) = angle of the vector sum Σ r_d e^{iθ_d}; modulation = |Σ r_d e^{iθ_d}| / Σ r_d; PD CIs from
200 trial bootstraps within direction. Angles in screen coordinates, 0° = right.

N4: pursuit tuning := the neuron's own saccade tuning curve rotated by δ ~ von Mises(μ̂, κ̂) (fitted to the observed
ΔPD of reliably tuned direction neurons), rescaled to the neuron's pursuit first-harmonic amplitude and pursuit mean;
applied as a mean swap at the 8-direction level (pursuit residuals around each direction mean kept). The pipeline then
sees only the hemifield trials, as for real data.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy import optimize, special

from analysis.nulls_labelfree import reuse, engine

OUT = os.path.join(reuse.SCRATCH, 'fef_dirs')
THETA = np.deg2rad(np.arange(8) * 45.0)
RIGHT, LEFT = {7, 0, 1}, {3, 4, 5}


# ═══ rebuild the full trial table ════════════════════════════════════════════════════════════════════════════════════
def rebuild(ns_pop, save=True):
    """Per FEF session: X_full (valid trials incl. vertical, group units), ctx, dir8, pipe_rows (row indices of the
    pipeline's hemifield matrix inside X_full), unit table (probe, neuron_idx, depth, hemisphere). Checks equality."""
    CFG = ns_pop['CFG']; epoch_path = ns_pop['epoch_path']; COL = ns_pop['COL']
    S_CTX, P_CTX = int(CFG.CTX_SACCADE), int(CFG.CTX_PURSUIT)
    fdf = ns_pop['fdf']; out = {}
    real = engine.load_sessions('fef')
    for sess_, probes in fdf.groupby('session').probe.unique().items():
        mats, vis, ref, units = [], [], None, []
        for key in sorted(probes):
            z = np.load(epoch_path(key), allow_pickle=True)
            ctx = z['trial_context'].astype(int); ang = z['trial_movement_direction']; trunc = z['trial_truncated'].astype(bool)
            ident = (ctx, np.nan_to_num(ang), z['trial_block'], z['trial_trial'])
            if ref is None:
                ref, ang_ref, trunc_any = ident, ang, trunc.copy()
            else:
                trunc_any |= trunc
            counts = np.where(ctx[:, None] == S_CTX, z['counts_saccade'], z['counts_pursuit']).astype(float)
            mats.append(counts); vis.append(z['counts_visual'].astype(float))
            n = counts.shape[1]
            units.append(pd.DataFrame(dict(probe=key, neuron_idx=np.arange(n), depth_um=z['unit_depth_um'][:n],
                                           hemi=key.rsplit('_', 1)[1])))
        ctx = ref[0]
        dirs = np.where(np.isfinite(ang_ref), np.round(ang_ref / 45.0) % 8, -1).astype(int)
        hemi = np.full(len(ctx), -1); hemi[np.isin(dirs, list(RIGHT))] = 1; hemi[np.isin(dirs, list(LEFT))] = 0
        valid = (~trunc_any) & np.isfinite(ang_ref) & np.isin(ctx, [S_CTX, P_CTX])
        pipe = valid & (hemi >= 0)
        X = np.concatenate(mats, 1)
        U = pd.concat(units, ignore_index=True)
        e = real[sess_]
        grp = e['group_orig']
        Xf = X[valid][:, grp].astype(np.float32)
        pipe_rows = np.flatnonzero(pipe[valid])
        assert np.array_equal(Xf[pipe_rows], e['X']), f'{sess_}: rebuilt hemifield matrix != pipeline matrix'
        assert np.array_equal(hemi[pipe], e['y']) and np.array_equal(ctx[pipe], e['ctx'])
        Xv = np.concatenate(vis, 1)[valid][:, grp].astype(np.float32)      # visual epoch (+50…150 ms), saccade rows only
        out[sess_] = dict(X=Xf, Xvis=Xv, ctx=ctx[valid], dir8=dirs[valid], pipe_rows=pipe_rows,
                          units=U.iloc[grp].reset_index(drop=True), animal=e['animal'])
    if save:
        os.makedirs(OUT, exist_ok=True)
        pd.to_pickle(out, os.path.join(OUT, 'full_trials.pkl'))
    return out


def load_full():
    return pd.read_pickle(os.path.join(OUT, 'full_trials.pkl'))


# ═══ tuning ═════════════════════════════════════════════════════════════════════════════════════════════════════════
def dir_means(X, dir8, m):
    return np.stack([X[m & (dir8 == d)].mean(0) for d in range(8)])          # (8, units)


def vector_sum(R):
    """R (8, units) -> PD (rad, 0 = right), modulation |Σ r e^{iθ}| / Σ r, first-harmonic complex amplitude."""
    V = (R * np.exp(1j * THETA)[:, None]).sum(0)
    tot = np.clip(R.sum(0), 1e-12, None)
    return np.angle(V), np.abs(V) / tot, V


def tuning_table(full, n_boot=200, seed=0):
    rows = []
    for sid, f in full.items():
        rng = np.random.default_rng([91, len(sid), sum(map(ord, sid))])
        for task, c in (('sac', 1), ('pur', 2)):
            m = f['ctx'] == c
            R = dir_means(f['X'], f['dir8'], m)
            pd_, mod, V = vector_sum(R)
            # bootstrap trials within direction
            idx = [np.flatnonzero(m & (f['dir8'] == d)) for d in range(8)]
            boots = np.empty((n_boot, f['X'].shape[1]))
            for b in range(n_boot):
                Rb = np.stack([f['X'][rng.choice(ix, len(ix), replace=True)].mean(0) for ix in idx])
                boots[b] = vector_sum(Rb)[0]
            ci = np.rad2deg(np.abs(np.angle(np.exp(1j * (boots - pd_[None, :])))))
            half_width = np.percentile(ci, 95, axis=0)
            f[f'R_{task}'] = R
            for u in range(f['X'].shape[1]):
                rows.append(dict(sid=sid, col=u, task=task, pd=np.rad2deg(pd_[u]) % 360, mod=mod[u], pd_ci95=half_width[u],
                                 mean_rate=R[:, u].mean(), n_trials=int(m.sum())))
    T = pd.DataFrame(rows).pivot_table(index=['sid', 'col'], columns='task', values=['pd', 'mod', 'pd_ci95', 'mean_rate']).reset_index()
    T.columns = ['_'.join(c).strip('_') for c in T.columns]
    T['dpd'] = (T.pd_pur - T.pd_sac + 180) % 360 - 180                       # pursuit − saccade, (−180, 180]
    T['abs_cos_sac'] = np.abs(np.cos(np.deg2rad(T.pd_sac)))
    T['dist_vertical_sac'] = np.minimum(np.abs(((T.pd_sac - 90) + 180) % 360 - 180), np.abs(((T.pd_sac - 270) + 180) % 360 - 180))
    return T


# ═══ circular statistics (scipy only) ═══════════════════════════════════════════════════════════════════════════════
def vm_logpdf(x, mu, kappa):
    return kappa * np.cos(x - mu) - np.log(2 * np.pi * special.i0e(kappa)) - kappa


def fit_vm(x, mu_fixed=None):
    """ML von Mises; returns (mu, kappa, loglik)."""
    if mu_fixed is None:
        mu = np.angle(np.exp(1j * x).mean())
    else:
        mu = mu_fixed
    f = lambda lk: -vm_logpdf(x, mu, np.exp(lk)).sum()
    r = optimize.minimize_scalar(f, bounds=(-6, 6), method='bounded')
    return mu, float(np.exp(r.x)), -float(r.fun)


def fit_mix(x):
    """w·VM(0, κ1) + (1 − w)·VM(π, κ2); returns (w, κ1, κ2, loglik)."""
    def nll(p):
        w = special.expit(p[0]); k1, k2 = np.exp(p[1]), np.exp(p[2])
        l = np.logaddexp(np.log(w) + vm_logpdf(x, 0, k1), np.log1p(-w) + vm_logpdf(x, np.pi, k2))
        return -l.sum()
    best = None
    for w0 in (0.5, 0.8, 0.95):
        for k0 in (0.5, 2.0):
            r = optimize.minimize(nll, [special.logit(w0), np.log(k0), np.log(k0)], method='Nelder-Mead',
                                  options=dict(maxiter=4000, xatol=1e-6, fatol=1e-8))
            if best is None or r.fun < best.fun:
                best = r
    p = best.x
    return float(special.expit(p[0])), float(np.exp(p[1])), float(np.exp(p[2])), -float(best.fun)


def lrt_180(x, n_boot=500, seed=0):
    """Unimodal VM centred at 0 vs mixture with a component at 180°; parametric bootstrap under the unimodal fit."""
    _, k0, l0 = fit_vm(x, mu_fixed=0.0)
    w, k1, k2, l1 = fit_mix(x)
    lr = max(2 * (l1 - l0), 0.0)
    rng = np.random.default_rng(seed); boots = []
    for _ in range(n_boot):
        xb = rng.vonmises(0.0, k0, len(x))
        boots.append(max(2 * (fit_mix(xb)[3] - fit_vm(xb, 0.0)[2]), 0.0))
    return dict(n=len(x), kappa_uni=k0, w_0=w, kappa_0=k1, kappa_180=k2, LR=lr, p_boot=float((np.array(boots) >= lr).mean()))


def rayleigh(theta):
    """Rayleigh test for a unimodal concentration of `theta` (radians); Zar's approximation."""
    n = len(theta); Rn = np.abs(np.exp(1j * theta).sum()); z = Rn ** 2 / n
    p = np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - Rn ** 2)) - (1 + 2 * n))
    return dict(n=n, Rbar=Rn / n, z=z, p=float(min(max(p, 0), 1)))


# ═══ N4 ═════════════════════════════════════════════════════════════════════════════════════════════════════════════
def rotate_curve(R, delta):
    """Rotate 8-point tuning curves R (8, units) by delta (rad, per unit) with the exact Fourier shift."""
    C = np.fft.fft(R, axis=0)                           # C_k, k = 0..7
    k = np.fft.fftfreq(8, d=1 / 8)                      # 0,1,2,3,-4,-3,-2,-1
    shift = np.exp(-1j * np.outer(k, delta))
    shift[4] = np.cos(4 * delta)                        # Nyquist: keep real
    return np.real(np.fft.ifft(C * shift, axis=0))


def n4_session(f, delta):
    """Pursuit trials replaced: μ*_P(θ) = mean_P + a · (rot(μ_S, δ) − mean_S), a = |H1_P| / |H1_S|; residuals kept."""
    R_s, R_p = f['R_sac'], f['R_pur']
    rot = rotate_curve(R_s, delta)
    h1 = lambda R: np.abs((R * np.exp(-1j * THETA)[:, None]).sum(0))
    a = np.where(h1(R_s) > 1e-12, h1(R_p) / np.maximum(h1(R_s), 1e-12), 0.0)
    target = R_p.mean(0)[None, :] + a[None, :] * (rot - R_s.mean(0)[None, :])
    X = f['X'].astype(np.float64).copy()
    m = f['ctx'] == 2
    X[m] += (target - R_p)[f['dir8'][m]]
    return X[f['pipe_rows']].astype(np.float32)


# ═══ drivers ════════════════════════════════════════════════════════════════════════════════════════════════════════
_FULL = {}


def _full_with_tuning():
    if 'full' not in _FULL:
        full = load_full()
        for f in full.values():
            f['R_sac'] = dir_means(f['X'], f['dir8'], f['ctx'] == 1)
            f['R_pur'] = dir_means(f['X'], f['dir8'], f['ctx'] == 2)
            f['R_vis'] = dir_means(f['Xvis'], f['dir8'], f['ctx'] == 1)
        _FULL['full'] = full
    return _FULL['full']


def run_n4_task(k, mu, kappa):
    from analysis.nulls_labelfree import nulls as NL, surrogate as SG
    fs, fn = NL.task_files('N4', 'fef', k, 2)
    if os.path.exists(fs) and os.path.exists(fn):
        return 'cached'
    full = _full_with_tuning(); real = engine.load_sessions('fef'); order = list(real)
    sess = {}
    for sid, e in real.items():
        rng = SG.rng_for('N4', 'fef', k, order.index(sid), 2)
        delta = rng.vonmises(mu, kappa, e['X'].shape[1])
        s = dict(e); s['X'] = n4_session(full[sid], delta); sess[sid] = s
    S, N = NL.summarize('fef', sess)
    for df in (S, N):
        df['null'], df['k'], df['replace_ctx'] = 'N4', k, 2
    os.makedirs(os.path.dirname(fs), exist_ok=True)
    S.to_parquet(fs); N.to_parquet(fn)
    return 'done'


# ═══ A3 summaries ═══════════════════════════════════════════════════════════════════════════════════════════════════
RELIABLE_CI = 45.0     # a PD counts as reliable if its bootstrap 95 % half-width is <= 45° in BOTH tasks


def a3_summary(T, lab, n_boot=500):
    """Descriptives by class, the reversal-vs-crossing counts, the 180° mixture LRT and the axial Rayleigh test."""
    d = T.merge(lab[['sid', 'col', 'cls']], on=['sid', 'col'])
    d['reliable'] = (d.pd_ci95_sac <= RELIABLE_CI) & (d.pd_ci95_pur <= RELIABLE_CI)
    rows = []
    for subset, g0 in (('all', d), ('reliable', d[d.reliable])):
        for cls, g in g0.groupby('cls'):
            ad = g.dpd.abs()
            rows.append(dict(subset=subset, cls=cls, n=len(g), median_abs_dpd=ad.median(),
                             frac_abs_dpd_gt135=(ad > 135).mean(), frac_abs_dpd_gt90=(ad > 90).mean(),
                             frac_nearvert_small_rot=((g.dist_vertical_sac <= 30) & (ad < 90)).mean(),
                             frac_nearvert=(g.dist_vertical_sac <= 30).mean(), median_abs_cos_sac=g.abs_cos_sac.median(),
                             median_mod_sac=g.mod_sac.median(), median_mod_pur=g.mod_pur.median()))
    D = pd.DataFrame(rows)
    tests = []
    for label, g in (('all direction neurons (reliable PDs)', d[d.reliable]), ('TD (reliable PDs)', d[d.reliable & (d.cls == 'TD')]),
                     ('TI (reliable PDs)', d[d.reliable & (d.cls == 'TI')])):
        x = np.deg2rad(g.dpd.to_numpy())
        if len(x) < 10:
            continue
        L = lrt_180(x, n_boot=n_boot)
        R2, R1 = rayleigh(2 * x), rayleigh(x)
        tests.append(dict(set=label, n=len(x), **{f'lrt_{k}': v for k, v in L.items() if k != 'n'},
                          rayleigh_2dpd_Rbar=R2['Rbar'], rayleigh_2dpd_p=R2['p'], rayleigh_dpd_Rbar=R1['Rbar'], rayleigh_dpd_p=R1['p']))
    return d, D, pd.DataFrame(tests)


def n4_params(d):
    """von Mises (μ, κ) fitted to the observed ΔPD of reliably tuned direction neurons (all classes)."""
    x = np.deg2rad(d[d.reliable].dpd.to_numpy())
    mu, kappa, _ = fit_vm(x)
    return float(mu), float(kappa), len(x)
