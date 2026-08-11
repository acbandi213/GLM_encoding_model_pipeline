"""
WP2 acceptance diagnosis — why did |r| < 0.10 in >= 28/32 probes fail?

The acceptance bound failed (15/32). PLAN says: "If the bound fails, the noise
correction is not doing its job; inspect the reliability floor before
interpreting anything." Three analyses separate the two candidate explanations
(a real residual rate dependence vs a bound that per-probe sampling noise makes
unattainable):

  1. NULL EXPECTATION. With each Monkey S probe's actual usable-unit n, simulate
     true r = 0 and count how many probes land inside |r| < 0.10. If the
     observed pass count matches the null's, the failure is the bound, not the
     estimator. Also: the per-probe n needed for an 87.5% pass PROBABILITY at
     true r = 0.
  2. RELIABILITY-FLOOR SWEEP (the inspection PLAN asks for). Recompute the
     pooled r(DGI_corrected, log rate) at floors 0.2/0.3/0.4/0.5. If the
     correction works, the residual relation shrinks as the floor rises.
  3. RAW vs CORRECTED. r(dgi_raw, log rate) vs r(dgi_corrected, log rate),
     pooled. The correction is doing its job exactly to the extent the raw
     relation is large and the corrected one is near zero.

Also: GATE A sensitivity to probes with tiny both-tuned n (median DGI on 2-5
units is noise), re-run restricted to probes with >= 10 both-tuned units.

    python scripts/wp2_acceptance_diagnosis.py
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fef import config as C  # noqa: E402

DGI_CSV = os.path.join(C.RESULTS_DIR, 'WP2', 'dgi_units.csv')
V1_CPI = os.path.join(os.path.dirname(C.RESULTS_DIR), 'model_results',
                      'all_sessions_cpi_units.csv')
OUT_JSON = os.path.join(ROOT, 'results', 'WP2_acceptance_diagnosis.json')

BOUND = 0.10
N_SIM = 20000


def fnum(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return np.nan


def main():
    rows = list(csv.DictReader(open(DGI_CSV)))
    for r in rows:
        for k in ('dgi_raw', 'dgi_corrected', 'reliability_sac',
                  'reliability_pur', 'rate_sac_hz', 'rate_pur_hz'):
            r[k] = fnum(r[k])
        r['_usable'] = r['usable'] == 'True'
        r['_qc'] = r['pass_qc'] == 'True'

    def log_mean_rate(r):
        m = 0.5 * (r['rate_sac_hz'] + r['rate_pur_hz'])
        return np.log10(m) if np.isfinite(m) and m > 0 else np.nan

    acc = [r for r in rows if r['_qc'] and r['_usable']
           and np.isfinite(r['dgi_corrected'])
           and np.isfinite(log_mean_rate(r))]
    accS = [r for r in acc if r['monkey'] == 'S']

    # per-probe n for Monkey S
    ns = {}
    for r in accS:
        ns[(r['session'], r['probe'])] = ns.get((r['session'], r['probe']), 0) + 1
    n_arr = np.array(sorted(ns.values()))
    print(f'Monkey S: {len(ns)} probes, usable&qc n per probe '
          f'min {n_arr.min()} median {int(np.median(n_arr))} max {n_arr.max()}')

    # ---- 1. null expectation under true r = 0 --------------------------------
    rng = np.random.default_rng(0)
    pass_counts = np.zeros(N_SIM, int)
    per_probe_pass_prob = {}
    for k, n in ns.items():
        # under true r=0, r*sqrt(n-2)/sqrt(1-r^2) ~ t(n-2)
        t = rng.standard_t(n - 2, size=N_SIM)
        r_sim = t / np.sqrt(n - 2 + t ** 2)
        inside = np.abs(r_sim) < BOUND
        pass_counts += inside
        per_probe_pass_prob[f'{k[0]}|{k[1]}'] = float(inside.mean())
    null_mean = float(pass_counts.mean())
    null_lo, null_hi = np.percentile(pass_counts, [2.5, 97.5])
    # n needed for a single probe to pass with prob 0.875 at true r=0:
    # P(|r|<0.1) = 0.875  =>  0.1*sqrt(n) ~= 1.534
    n_needed = int(np.ceil((stats.norm.ppf(1 - 0.125 / 2) / BOUND) ** 2))
    print(f'null (true r=0): expected pass {null_mean:.1f}/32 '
          f'[95% {int(null_lo)}-{int(null_hi)}]; observed 15. '
          f'n per probe needed for 87.5% pass prob: ~{n_needed}')

    # ---- 2. reliability-floor sweep -----------------------------------------
    sweep = {}
    for floor in (0.2, 0.3, 0.4, 0.5):
        sub = [r for r in accS if r['reliability_sac'] >= floor
               and r['reliability_pur'] >= floor]
        d = np.array([r['dgi_corrected'] for r in sub])
        lr = np.array([log_mean_rate(r) for r in sub])
        rr, pp = stats.pearsonr(d, lr)
        sweep[str(floor)] = {'n': len(sub), 'r': float(rr), 'p': float(pp)}
        print(f'floor {floor}: n={len(sub):5d}  r(DGI_corr, log rate) = {rr:+.4f}'
              f' (p={pp:.3g})')

    # ---- 3. raw vs corrected -------------------------------------------------
    d_raw = np.array([r['dgi_raw'] for r in accS])
    d_cor = np.array([r['dgi_corrected'] for r in accS])
    lr = np.array([log_mean_rate(r) for r in accS])
    r_raw, p_raw = stats.pearsonr(d_raw, lr)
    r_cor, p_cor = stats.pearsonr(d_cor, lr)
    print(f'raw DGI vs log rate:       r = {r_raw:+.4f} (p={p_raw:.3g})')
    print(f'corrected DGI vs log rate: r = {r_cor:+.4f} (p={p_cor:.3g})')

    # per-task rates too
    lrs = np.log10(np.maximum([r['rate_sac_hz'] for r in accS], 1e-6))
    lrp = np.log10(np.maximum([r['rate_pur_hz'] for r in accS], 1e-6))
    r_s = stats.pearsonr(d_cor, lrs)
    r_p = stats.pearsonr(d_cor, lrp)

    # ---- GATE A sensitivity: probes with >= 10 both-tuned units --------------
    sample = [r for r in rows if r['_qc'] and r['_usable'] and r['bin'] == 'both']
    pm = {}
    for r in sample:
        pm.setdefault((r['session'], r['probe']), []).append(r['dgi_corrected'])
    v1 = list(csv.DictReader(open(V1_CPI)))
    v1_med = {}
    for r in v1:
        if r['credible'] != 'True':
            continue
        k = (f"kendra_scrappy_{r['session']}", r['hemisphere'])
        v1_med.setdefault(k, []).append(fnum(r['abs_cpi']))
    ga = {}
    for min_n in (1, 10, 20):
        shared = sorted(k for k in set(pm) & set(v1_med) if len(pm[k]) >= min_n)
        x = np.array([np.median(pm[k]) for k in shared])
        y = np.array([np.median(v1_med[k]) for k in shared])
        if len(shared) >= 5:
            rho, p = stats.spearmanr(x, y)
        else:
            rho, p = np.nan, np.nan
        ga[f'min_both_{min_n}'] = {'n_probes': len(shared),
                                   'rho': float(rho), 'p': float(p)}
        print(f'GATE A, probes with >= {min_n:2d} both-tuned: n={len(shared):2d} '
              f'rho={rho:+.3f} (p={p:.3g})')

    out = {
        'null_expectation': {
            'expected_pass_of_32': null_mean,
            'ci95': [int(null_lo), int(null_hi)],
            'observed_pass': 15,
            'n_per_probe_needed_for_bound': n_needed,
            'max_observed_n': int(n_arr.max()),
            'per_probe_pass_prob': per_probe_pass_prob,
        },
        'reliability_floor_sweep': sweep,
        'raw_vs_corrected': {
            'r_raw': float(r_raw), 'p_raw': float(p_raw),
            'r_corrected': float(r_cor), 'p_corrected': float(p_cor),
            'r_corrected_vs_sac_rate': [float(r_s[0]), float(r_s[1])],
            'r_corrected_vs_pur_rate': [float(r_p[0]), float(r_p[1])],
        },
        'gate_a_sensitivity': ga,
    }
    with open(OUT_JSON, 'w') as fh:
        json.dump(out, fh, indent=2)
    print(f'wrote {OUT_JSON}')


if __name__ == '__main__':
    main()
