"""
coupling.py
===========
Port of the mouse §2.2 functional-coupling readout to macaque FEF.

The question (unchanged from the mouse): does adding population-coupling
predictors help context-INVARIANT neurons more than context-DEPENDENT ones?

Pipeline per probe (population = one hemisphere):
  1. base GLM              -> per-context FDE, |CPI|                (NHPGLMRunner)
  2. base + coupling GLM   -> per-context coupling FDE
     coupling = add_coupling_predictor(exclude_col=None): top N population PCs
     x causal lag bases, as N group-lasso groups. Both fits share the SAME CV
     folds/seed so the per-neuron difference is matched.
  3. gain[i] = mean_task( FDE_coupling_task[i] - FDE_base_task[i] )   (mouse Fig-4)
  4. test: Pearson r(|CPI|, gain) among gated neurons; CI-vs-CD gap.

The mouse PPC value is r ~ -0.27 (CI neurons couple more -> negative slope).

TWO controls are built in because we know they matter here:
  * RATE. gain and |CPI| both derive from the rate-confounded per-task FDEs, so
    a negative slope can arise with zero coupling biology. `slope_report` gives
    the raw Pearson r AND the partial r controlling for log firing rate.
  * SEED. the RNN work showed this slope is noise-dominated across seeds, so
    `run_coupling` accepts a seed and the driver sweeps several.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import core.session_pipeline as sp                  # noqa: E402

from . import config as C                           # noqa: E402
from . import cpi as cpi_mod                        # noqa: E402


def _per_ctx_fde(results, n):
    """(fde_sac, fde_pur, fde_full) arrays from a fit results dict."""
    per = results['test_frac_dev_per_ctx']
    s = np.asarray(per.get(C.CTX_SACCADE, np.zeros(n)), float)
    p = np.asarray(per.get(C.CTX_PURSUIT, np.zeros(n)), float)
    f = np.asarray(results['test_frac_dev'], float)
    return s, p, f


def run_coupling(runner, probe, model_dir='GLM_coupling_results',
                 prefix='glm', n_pcs=None, n_lag_bases=None, lag_frames=None,
                 seed=0, verbose=True):
    """
    Fit base and base+coupling for one probe and return a per-neuron table.

    Both fits use the same `fit_glm_single_session` call with an identical
    `random_state=seed`, so their CV folds match and the per-neuron gain is a
    clean paired difference.

    Returns a DataFrame with, per unit:
        fde_base, fde_base_sac, fde_base_pur, sac_pur_cpi, abs_cpi,
        fde_coup, fde_coup_sac, fde_coup_pur,
        gain_sac, gain_pur, gain, n_spikes, rate_hz, responsive
    """
    n_pcs = C.COUPLING_N_PCS if n_pcs is None else n_pcs
    n_lag_bases = C.COUPLING_N_LAG_BASES if n_lag_bases is None else n_lag_bases
    lag_frames = C.COUPLING_LAG_FRAMES if lag_frames is None else lag_frames

    prep = runner.prepare(probe)
    X, Y, meta = prep['X'], prep['Y'], prep['metadata']
    pinfo, fgs = prep['predictor_info_split'], prep['feature_group_size']
    date = C.probe_date_key(runner.conv.sess_number,
                            runner.conv.probe_labels[probe])
    n = Y.shape[1]

    def _fit(Xf, fgs_f, pinfo_f, mp):
        # Vary BOTH the balancing draw and the train/test split by seed. base and
        # coupling share the same seed, so within a seed the gain is a matched
        # paired difference; across seeds it probes the fold-noise the RNN work
        # showed this slope is dominated by.
        _, res, _, _ = sp.fit_glm_single_session(
            Xf, Y, meta, fgs_f, pinfo_f,
            mouse_ID=runner.conv.monkey, date=date,
            model_dir=model_dir, model_prefix=f'{mp}_s{seed}',
            contexts=[C.CTX_SACCADE, C.CTX_PURSUIT],
            balance_key='trial_type', balance_levels=None,
            context_names=C.CONTEXT_LABEL,
            seed=42 + seed, split_random_state=seed)
        return res

    if verbose:
        print(f'  [coupling] base fit ({X.shape[1]} predictors, seed {seed}) ...')
    base = _fit(X, fgs, pinfo, f'{prefix}_base')
    s0, p0, f0 = _per_ctx_fde(base, n)

    # Coupling groups from the population itself (exclude_col=None: self-share is
    # ~1/n, negligible at these unit counts). predictor_info here is the raw,
    # pre-split dict that add_coupling_predictor expects.
    X_aug, pinfo_aug, _ = sp.add_coupling_predictor(
        X, Y, dict(prep['predictor_info']), n_pcs=n_pcs,
        n_lag_bases=n_lag_bases, lag_frames=lag_frames, exclude_col=None)
    pinfo_aug_split, fgs_aug = sp.prepare_features_for_glm(pinfo_aug)
    if verbose:
        print(f'  [coupling] +coupling fit ({X_aug.shape[1]} predictors, '
              f'{n_pcs} PCs x {n_lag_bases} lags) ...')
    coup = _fit(X_aug, fgs_aug, pinfo_aug_split, f'{prefix}_coup')
    s1, p1, f1 = _per_ctx_fde(coup, n)

    gain_sac = s1 - s0
    gain_pur = p1 - p0
    gain = 0.5 * (gain_sac + gain_pur)

    cls = cpi_mod.classify(f0, s0, p0)
    n_spikes = np.asarray(Y).sum(axis=0)
    rate_hz = Y.mean(axis=0) / (runner.conv.bin_ms / 1000.0)

    return pd.DataFrame({
        'unit_idx': np.arange(n),
        'fde_base': f0, 'fde_base_sac': s0, 'fde_base_pur': p0,
        'sac_pur_cpi': cls['sac_pur_cpi'].to_numpy(),
        'abs_cpi': cls['abs_cpi'].to_numpy(),
        'fde_coup': f1, 'fde_coup_sac': s1, 'fde_coup_pur': p1,
        'gain_sac': gain_sac, 'gain_pur': gain_pur, 'gain': gain,
        'n_spikes': n_spikes, 'rate_hz': rate_hz,
        'responsive': cls['responsive'].to_numpy(),
        'credible': cls['credible'].to_numpy(),
    })


def _partial_r(x, y, z):
    """Partial correlation of x,y controlling for z (residual-then-correlate)."""
    from scipy.stats import pearsonr
    x, y, z = map(lambda a: np.asarray(a, float), (x, y, z))
    Z = np.column_stack([np.ones_like(z), z])
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    r, p = pearsonr(rx, ry)
    return r, p


def slope_report(table, label=''):
    """
    The mouse test: is |CPI| anti-correlated with coupling gain among gated units?

    Prints raw Pearson r, the firing-rate-controlled partial r, and the CI-vs-CD
    group gap. Returns a dict of the statistics.
    """
    from scipy.stats import pearsonr, mannwhitneyu
    r = table[table['responsive']].copy()
    n = len(r)
    out = {'label': label, 'n_gated': n}
    print(f'{"=" * 64}\nCOUPLING x CPI  {label}\n{"=" * 64}')
    print(f'  gated units: {n}')
    if n < 6:
        print('  too few gated units for a slope.')
        return out

    rr, pp = pearsonr(r['abs_cpi'], r['gain'])
    out['r_raw'], out['p_raw'] = rr, pp
    print(f'  gain mean {r["gain"].mean():+.4f}  '
          f'(coupling helps on average {"yes" if r["gain"].mean() > 0 else "no"})')
    print(f'  Pearson r(|CPI|, gain)        : {rr:+.3f}  p={pp:.3g}   '
          f'(mouse PPC ~ -0.27)')

    # firing rate is the confound: control for log rate
    lr = np.log(r['rate_hz'].to_numpy() + 1e-9)
    rp, ppp = _partial_r(r['abs_cpi'], r['gain'], lr)
    out['r_partial_rate'], out['p_partial_rate'] = rp, ppp
    print(f'  partial r | log firing rate   : {rp:+.3f}  p={ppp:.3g}   '
          f'<- survives rate control?')

    ci = r['abs_cpi'] < C.INVARIANT_THRESH
    cd = r['abs_cpi'] >= C.COUPLING_CD_THRESH
    out['n_ci'], out['n_cd'] = int(ci.sum()), int(cd.sum())
    if ci.sum() >= 3 and cd.sum() >= 3:
        gci, gcd = r.loc[ci, 'gain'], r.loc[cd, 'gain']
        u, pu = mannwhitneyu(gci, gcd, alternative='two-sided')
        out['gain_ci'], out['gain_cd'] = gci.mean(), gcd.mean()
        out['gap_ci_cd'], out['p_gap'] = gci.mean() - gcd.mean(), pu
        print(f'  CI gain {gci.mean():+.4f} (n={ci.sum()})  vs  '
              f'CD gain {gcd.mean():+.4f} (n={cd.sum()})  '
              f'gap {gci.mean() - gcd.mean():+.4f}  MWU p={pu:.3g}')
    else:
        print(f'  CI/CD gap: too few (CI n={ci.sum()}, CD n={cd.sum()})')
    return out
