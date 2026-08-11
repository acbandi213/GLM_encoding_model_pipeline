"""
WP2 analysis — cuts, classes, gates, and the rate battery.

Consumes model_results_v2/WP2/dgi_units.csv (written by wp2_dgi.py). Produces:

  model_results_v2/WP2/dgi_classes.csv      per-unit CI/Int/CD labels, BOTH arms
  results/WP2_acceptance_rate_battery.csv   per-probe r(DGI_corrected, log rate)
  results/WP2_analysis_summary.json         every number the doc and figures use

Decisions implemented here (recorded in the THRESHOLDS.json changelog; the
honest timeline is stated there -- the quantile RULE and proportion targets
were registered 2026-08-04 before any FEF DGI existed, but the derived VALUES
were first printed by an exploration snippet minutes before this script ran, so
"decided in code before inspection" holds for the rule, not for this file):

  * The DGI SAMPLE is pass_qc & usable & bin=='both' (n=930). DGI is only
    defined on both-tuned units; the exclusivity axis is reported separately
    (THRESHOLDS -> two_kinds_of_dependence).
  * CUTS are derived on MONKEY S ONLY (the primary arm, PLAN A1) and applied
    unchanged to Monkey Y (a replication arm is evaluated against the primary's
    thresholds). Y-internal quantiles are reported as a sensitivity line only.
  * CI = high DGI (invariant), CD = low DGI. Primary arm targets the manuscript
    proportions CI/Int/CD = 26.4/59.8/13.8 => ci_thresh = q(0.736),
    cd_thresh = q(0.138). Secondary (v1-matched) 62.8/19.7/17.5 =>
    ci_thresh = q(0.372), cd_thresh = q(0.175).
  * ACCEPTANCE population is pass_qc & usable within probe, ALL bins — the
    equivalence bound needs n, and rate-immunity of the estimator is a property
    of the estimator, not of the both-tuned subset. The both-tuned-only variant
    is reported alongside. Criterion per PLAN A2: |r| < 0.10 in >= 28 of 32
    Monkey S probes; Y reported separately.
  * GATE B is evaluated on the DGI sample (primary), with an all-usable
    sensitivity variant.

    python scripts/wp2_analysis.py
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
OUT_CLASSES = os.path.join(C.RESULTS_DIR, 'WP2', 'dgi_classes.csv')
OUT_ACCEPT = os.path.join(ROOT, 'results', 'WP2_acceptance_rate_battery.csv')
OUT_JSON = os.path.join(ROOT, 'results', 'WP2_analysis_summary.json')

MIN_CLASS_PER_PROBE = 6      # registered with the primary cut: probes with
                             # < 6 CI or < 6 CD are excluded from per-probe
                             # class statistics and counted (S8)
ACCEPT_BOUND = 0.10          # |r| < 0.10, PLAN WP2 acceptance
ACCEPT_MIN_S = 28            # of 32 Monkey S probes, PLAN amendment A2
GATE_A_RHO = 0.6
GATE_A_PROP_PP = 10.0
GATE_B_ABS = 0.7             # THRESHOLDS.json dgi.gate_b_abs
GATE_B_FRAC = 0.85


def fnum(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return np.nan


def load_units():
    rows = list(csv.DictReader(open(DGI_CSV)))
    for r in rows:
        r['dgi_corrected'] = fnum(r['dgi_corrected'])
        r['dgi_raw'] = fnum(r['dgi_raw'])
        r['reliability_sac'] = fnum(r['reliability_sac'])
        r['reliability_pur'] = fnum(r['reliability_pur'])
        r['rate_sac_hz'] = fnum(r['rate_sac_hz'])
        r['rate_pur_hz'] = fnum(r['rate_pur_hz'])
        r['tuning_depth_ratio'] = fnum(r['tuning_depth_ratio'])
        r['tuning_depth_sac'] = fnum(r['tuning_depth_sac'])
        r['tuning_depth_pur'] = fnum(r['tuning_depth_pur'])
        r['pd_shift'] = fnum(r['pd_shift'])
        r['_usable'] = r['usable'] == 'True'
        r['_qc'] = r['pass_qc'] == 'True'
    return rows


def quantile_cuts(dgi_S):
    return {
        'primary': {                       # manuscript-matched 26.4/59.8/13.8
            'cd_thresh': float(np.quantile(dgi_S, 0.138)),
            'ci_thresh': float(np.quantile(dgi_S, 1.0 - 0.264)),
        },
        'secondary': {                     # v1-matched 62.8/19.7/17.5
            'cd_thresh': float(np.quantile(dgi_S, 0.175)),
            'ci_thresh': float(np.quantile(dgi_S, 1.0 - 0.628)),
        },
    }


def classify(d, cuts):
    if not np.isfinite(d):
        return ''
    if d >= cuts['ci_thresh']:
        return 'CI'
    if d <= cuts['cd_thresh']:
        return 'CD'
    return 'Int'


def probe_key(r):
    return (r['session'], r['probe'])


def per_probe_r(sample, rate_of):
    """Pearson r(DGI_corrected, log10 rate) within each probe."""
    out = {}
    keys = sorted(set(probe_key(r) for r in sample))
    for k in keys:
        sub = [r for r in sample if probe_key(r) == k]
        d = np.array([r['dgi_corrected'] for r in sub])
        rate = np.array([rate_of(r) for r in sub])
        ok = np.isfinite(d) & np.isfinite(rate)
        if ok.sum() < 5:
            out[k] = dict(n=int(ok.sum()), r=np.nan, rho=np.nan,
                          monkey=sub[0]['monkey'])
            continue
        r_, _ = stats.pearsonr(d[ok], rate[ok])
        rho, _ = stats.spearmanr(d[ok], rate[ok])
        out[k] = dict(n=int(ok.sum()), r=float(r_), rho=float(rho),
                      monkey=sub[0]['monkey'])
    return out


def loso(values, sessions, fn):
    """Leave-one-session-out sweep of fn over unit values (S1.2)."""
    values = np.asarray(values)
    sessions = np.asarray(sessions)
    out = []
    for s in np.unique(sessions):
        keep = sessions != s
        out.append(fn(values[keep]))
    return {'min': float(np.min(out)), 'max': float(np.max(out))}


def main():
    rows = load_units()
    sample = [r for r in rows if r['_qc'] and r['_usable'] and r['bin'] == 'both']
    S = [r for r in sample if r['monkey'] == 'S']
    Y = [r for r in sample if r['monkey'] == 'Y']
    dS = np.array([r['dgi_corrected'] for r in S])
    dY = np.array([r['dgi_corrected'] for r in Y])
    dAll = np.array([r['dgi_corrected'] for r in sample])
    print(f'DGI sample (pass_qc & usable & both-tuned): {len(sample)} '
          f'(S {len(S)}, Y {len(Y)})')

    # ---- cuts, derived on Monkey S ------------------------------------------
    cuts = quantile_cuts(dS)
    print('\ncuts (derived on Monkey S, n=%d):' % len(S))
    for arm, c in cuts.items():
        print(f"  {arm:9s} cd_thresh={c['cd_thresh']:+.4f}  "
              f"ci_thresh={c['ci_thresh']:+.4f}")

    # sensitivity: Y-internal quantiles (reported, never used for labels)
    cuts_Y_internal = quantile_cuts(dY) if len(dY) >= 20 else None

    # ---- per-unit labels, both arms -----------------------------------------
    os.makedirs(os.path.dirname(OUT_CLASSES), exist_ok=True)
    with open(OUT_CLASSES, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['session', 'monkey', 'probe', 'unit', 'dgi_corrected',
                    'class_primary', 'class_secondary'])
        for r in sample:
            w.writerow([r['session'], r['monkey'], r['probe'], r['unit'],
                        f"{r['dgi_corrected']:.4f}",
                        classify(r['dgi_corrected'], cuts['primary']),
                        classify(r['dgi_corrected'], cuts['secondary'])])
    print(f'wrote {OUT_CLASSES}')

    # achieved proportions per arm / monkey
    props = {}
    for arm in ('primary', 'secondary'):
        props[arm] = {}
        for name, grp in (('S', S), ('Y', Y), ('pooled', sample)):
            lab = [classify(r['dgi_corrected'], cuts[arm]) for r in grp]
            n = len(lab)
            props[arm][name] = {c: round(lab.count(c) / n, 4) if n else np.nan
                                for c in ('CI', 'Int', 'CD')}
            props[arm][name]['n'] = n

    # per-probe class counts + the registered exclusion rule
    probe_counts = {}
    for arm in ('primary', 'secondary'):
        pc = {}
        for r in sample:
            k = probe_key(r)
            lab = classify(r['dgi_corrected'], cuts[arm])
            pc.setdefault(k, {'CI': 0, 'Int': 0, 'CD': 0,
                              'monkey': r['monkey']})[lab] += 1
        excluded = [f'{k[0]}|{k[1]}' for k, v in pc.items()
                    if v['CI'] < MIN_CLASS_PER_PROBE
                    or v['CD'] < MIN_CLASS_PER_PROBE]
        surv = {k: v for k, v in pc.items()
                if f'{k[0]}|{k[1]}' not in set(excluded)}
        probe_counts[arm] = {
            'n_probes_with_any_unit': len(pc),
            'n_excluded_lt6': len(excluded),
            'excluded_probes': sorted(excluded),
            'excluded_by_monkey': {
                m: sum(1 for k, v in pc.items()
                       if v['monkey'] == m and f'{k[0]}|{k[1]}' in set(excluded))
                for m in ('S', 'Y')},
            'survivors_by_monkey': {
                m: sum(1 for v in surv.values() if v['monkey'] == m)
                for m in ('S', 'Y')},
        }

    # S8: probes that ran but contribute zero both-tuned units
    all_probes = set()
    for r in rows:
        if r['_qc']:
            all_probes.add((r['session'], r['probe'], r['monkey']))
    probes_with_sample = set(probe_key(r) for r in sample)
    zero_both = sorted(f'{s}|{p}' for (s, p, m) in all_probes
                       if (s, p) not in probes_with_sample)

    # ---- headline DGI stats, probe-level first (S2), hemis split (S3) -------
    def probe_medians(grp):
        med = {}
        for r in grp:
            med.setdefault(probe_key(r), []).append(r['dgi_corrected'])
        return {k: float(np.median(v)) for k, v in med.items()}

    pm_S, pm_Y = probe_medians(S), probe_medians(Y)
    hemi = {}
    for h in ('lFEF', 'rFEF'):
        v = [m for k, m in pm_S.items() if k[1] == h]
        hemi[h] = {'n_probes': len(v), 'mean': float(np.mean(v)),
                   'sem': float(np.std(v, ddof=1) / np.sqrt(len(v)))}

    # Monkey factor at PROBE level (S2: the probe is the unit of analysis; the
    # unit-level test is secondary and pseudo-replicated)
    mw_units = stats.mannwhitneyu(dS, dY, alternative='two-sided')
    mw_probes = stats.mannwhitneyu(list(pm_S.values()), list(pm_Y.values()),
                                   alternative='two-sided')

    # S1.3 interaction test: monkey x hemisphere on probe medians,
    # difference-in-differences with a session-permutation null
    def hemi_diff(pm):
        l = [v for k, v in pm.items() if k[1] == 'lFEF']
        r_ = [v for k, v in pm.items() if k[1] == 'rFEF']
        return np.mean(l) - np.mean(r_) if l and r_ else np.nan

    obs_inter = hemi_diff(pm_S) - hemi_diff(pm_Y)
    rng_p = np.random.default_rng(0)
    all_pm = {**pm_S, **pm_Y}
    sess_monkey = {}
    for r in sample:
        sess_monkey[r['session']] = r['monkey']
    sess_list = sorted(sess_monkey)
    n_S_sess = sum(1 for s in sess_list if sess_monkey[s] == 'S')
    null_inter = []
    for _ in range(5000):
        perm = rng_p.permutation(sess_list)
        fake_S = set(perm[:n_S_sess])
        pmA = {k: v for k, v in all_pm.items() if k[0] in fake_S}
        pmB = {k: v for k, v in all_pm.items() if k[0] not in fake_S}
        d_ = hemi_diff(pmA) - hemi_diff(pmB)
        if np.isfinite(d_):
            null_inter.append(d_)
    null_inter = np.array(null_inter)
    p_inter = float(np.mean(np.abs(null_inter) >= abs(obs_inter)))

    # LOSO on the Y replication-arm class proportions (S1.2: they are NOT
    # fixed by construction the way the S proportions are)
    y_sessions = sorted(set(r['session'] for r in Y))
    loso_y = {'CI': [], 'CD': []}
    for s in y_sessions:
        keep = [r for r in Y if r['session'] != s]
        if not keep:
            continue
        lab = [classify(r['dgi_corrected'], cuts['primary']) for r in keep]
        loso_y['CI'].append(lab.count('CI') / len(lab))
        loso_y['CD'].append(lab.count('CD') / len(lab))

    headline = {
        'probe_level_S': {'n_probes': len(pm_S),
                          'mean_of_medians': float(np.mean(list(pm_S.values()))),
                          'sem': float(np.std(list(pm_S.values()), ddof=1)
                                       / np.sqrt(len(pm_S)))},
        'probe_level_Y': {'n_probes': len(pm_Y),
                          'mean_of_medians': float(np.mean(list(pm_Y.values()))),
                          'sem': float(np.std(list(pm_Y.values()), ddof=1)
                                       / np.sqrt(len(pm_Y)))},
        'unit_level': {'median_S': float(np.median(dS)),
                       'median_Y': float(np.median(dY)),
                       'median_pooled': float(np.median(dAll))},
        'hemisphere_S': hemi,
        'monkey_effect_probe_level_mannwhitney': {
            'U': float(mw_probes.statistic), 'p': float(mw_probes.pvalue),
            '_note': 'PRIMARY per S2 (32 vs 11 probe medians)'},
        'monkey_effect_units_mannwhitney': {
            'U': float(mw_units.statistic), 'p': float(mw_units.pvalue),
            '_note': 'SECONDARY: unit-level, pseudo-replicated (881 vs 49)'},
        'monkey_x_hemisphere_interaction': {
            'diff_in_diff': float(obs_inter), 'p_permutation': p_inter,
            'n_perms': 5000},
        'loso_median_S': loso(dS, [r['session'] for r in S], np.median),
        'loso_frac_gt07_S': loso(dS, [r['session'] for r in S],
                                 lambda v: float((v > GATE_B_ABS).mean())),
        'loso_Y_proportions_primary': {
            'CI_range': [round(min(loso_y['CI']), 4), round(max(loso_y['CI']), 4)],
            'CD_range': [round(min(loso_y['CD']), 4), round(max(loso_y['CD']), 4)],
            '_note': 'Y class fractions under S cuts, dropping one Y session '
                     'at a time -- session-fragile at n=49'},
        'zero_both_tuned_probes': zero_both,
        'y_probe_medians_small_n_caveat': {
            'n_probes_lt6_units': sum(1 for k in pm_Y
                                      if sum(1 for r in Y if probe_key(r) == k) < 6),
            'n_singleton_probes': sum(1 for k in pm_Y
                                      if sum(1 for r in Y if probe_key(r) == k) == 1),
            '_note': 'Y probe-level mean rests on tiny per-probe samples; '
                     'quote the unit-level Y median alongside it'},
    }

    # ---- GATE B --------------------------------------------------------------
    usable_qc = [r for r in rows if r['_qc'] and r['_usable']
                 and np.isfinite(r['dgi_corrected'])]
    gate_b = {
        'threshold_abs': GATE_B_ABS, 'threshold_frac': GATE_B_FRAC,
        'frac_gt_thresh': {
            'dgi_sample_pooled': float((dAll > GATE_B_ABS).mean()),
            'dgi_sample_S': float((dS > GATE_B_ABS).mean()),
            'dgi_sample_Y': float((dY > GATE_B_ABS).mean()),
            'sensitivity_all_usable_qc': float(np.mean(
                [r['dgi_corrected'] > GATE_B_ABS for r in usable_qc])),
        },
    }
    gate_b['fires'] = bool(
        gate_b['frac_gt_thresh']['dgi_sample_S'] > GATE_B_FRAC)
    print(f"\nGATE B: frac(DGI>{GATE_B_ABS}) S={gate_b['frac_gt_thresh']['dgi_sample_S']:.3f} "
          f"pooled={gate_b['frac_gt_thresh']['dgi_sample_pooled']:.3f} "
          f"-> fires: {gate_b['fires']}")

    # ---- acceptance + S4 battery --------------------------------------------
    def log_mean_rate(r):
        m = 0.5 * (r['rate_sac_hz'] + r['rate_pur_hz'])
        return np.log10(m) if np.isfinite(m) and m > 0 else np.nan

    accept_sample = usable_qc
    pr = per_probe_r(accept_sample, log_mean_rate)
    pr_both = per_probe_r(sample, log_mean_rate)

    with open(OUT_ACCEPT, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['session', 'probe', 'monkey', 'n_usable_qc', 'r_pearson',
                    'rho_spearman', 'pass_bound', 'n_both_tuned',
                    'r_both_tuned'])
        for k in sorted(pr):
            v = pr[k]
            vb = pr_both.get(k, {'n': 0, 'r': np.nan})
            w.writerow([k[0], k[1], v['monkey'], v['n'],
                        f"{v['r']:.4f}", f"{v['rho']:.4f}",
                        bool(np.isfinite(v['r']) and abs(v['r']) < ACCEPT_BOUND),
                        vb['n'],
                        f"{vb['r']:.4f}" if np.isfinite(vb['r']) else ''])
    print(f'wrote {OUT_ACCEPT}')

    def count_pass(monkey):
        ks = [k for k, v in pr.items() if v['monkey'] == monkey]
        ok = [k for k in ks if np.isfinite(pr[k]['r'])
              and abs(pr[k]['r']) < ACCEPT_BOUND]
        return len(ok), len(ks)

    nS, totS = count_pass('S')
    nY, totY = count_pass('Y')

    # pooled + decile battery on the acceptance sample
    d_acc = np.array([r['dgi_corrected'] for r in accept_sample])
    lr_acc = np.array([log_mean_rate(r) for r in accept_sample])
    rel_s = np.array([r['reliability_sac'] for r in accept_sample])
    rel_p = np.array([r['reliability_pur'] for r in accept_sample])
    ok = np.isfinite(d_acc) & np.isfinite(lr_acc)
    r_pooled, p_pooled = stats.pearsonr(d_acc[ok], lr_acc[ok])

    # partial r controlling both reliabilities (is any residual rate relation
    # left after the noise correction's own inputs are held fixed?)
    Z = np.column_stack([rel_s[ok], rel_p[ok]])
    def resid(y):
        A = np.column_stack([np.ones(Z.shape[0]), Z])
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        return y - A @ beta
    r_partial, p_partial = stats.pearsonr(resid(d_acc[ok]), resid(lr_acc[ok]))

    qs = np.quantile(lr_acc[ok], np.linspace(0, 1, 11))
    dec_r, dec_mean = [], []
    di, li = d_acc[ok], lr_acc[ok]
    for i in range(10):
        m = (li >= qs[i]) & (li <= qs[i + 1] if i == 9 else li < qs[i + 1])
        dec_mean.append(float(np.mean(di[m])))
        dec_r.append(float(stats.pearsonr(di[m], li[m])[0])
                     if m.sum() >= 5 else np.nan)
    dec_r = np.array(dec_r)

    acceptance = {
        'bound': ACCEPT_BOUND,
        'criterion': f'|r| < {ACCEPT_BOUND} in >= {ACCEPT_MIN_S} of 32 Monkey S '
                     f'probes (PLAN A2 restatement of "45 of 52"); Y separate',
        'population': 'pass_qc & usable (all bins), within probe',
        'S_pass': nS, 'S_total': totS, 'passes': bool(nS >= ACCEPT_MIN_S),
        'Y_pass': nY, 'Y_total': totY,
        'per_probe_abs_r_median_S': float(np.median(
            [abs(v['r']) for v in pr.values()
             if v['monkey'] == 'S' and np.isfinite(v['r'])])),
        's4_battery': {
            'raw_pooled_r': float(r_pooled), 'raw_pooled_p': float(p_pooled),
            'partial_r_given_reliabilities': float(r_partial),
            'partial_p': float(p_partial),
            'decile_mean_dgi': dec_mean,
            'decile_within_r_mean': float(np.nanmean(dec_r)),
            'decile_within_r_sem': float(np.nanstd(dec_r, ddof=1)
                                         / np.sqrt(np.isfinite(dec_r).sum())),
        },
        'both_tuned_variant_S_pass': sum(
            1 for k, v in pr_both.items() if v['monkey'] == 'S'
            and np.isfinite(v['r']) and abs(v['r']) < ACCEPT_BOUND),
        'both_tuned_variant_S_total': sum(
            1 for v in pr_both.values() if v['monkey'] == 'S'),
    }
    print(f"\nACCEPTANCE: S {nS}/{totS} probes |r|<{ACCEPT_BOUND} "
          f"(need >={ACCEPT_MIN_S}) -> {'PASS' if acceptance['passes'] else 'FAIL'};"
          f" Y {nY}/{totY}. pooled r={r_pooled:+.4f}")

    # ---- GATE A (provisional) -----------------------------------------------
    v1 = list(csv.DictReader(open(V1_CPI)))
    for r in v1:
        r['abs_cpi'] = fnum(r['abs_cpi'])
    v1_sessions = sorted(set(r['session'] for r in v1))
    smap = {s: f'kendra_scrappy_{s}' for s in v1_sessions}

    v1_med, v1_lab = {}, {}
    for r in v1:
        if r['credible'] != 'True':
            continue
        k = (smap[r['session']], r['hemisphere'])
        v1_med.setdefault(k, []).append(r['abs_cpi'])
        if r['ci_cd_label'] in ('CI', 'Int', 'CD'):
            v1_lab.setdefault(k, []).append(r['ci_cd_label'])

    pm_all = probe_medians(sample)
    shared = sorted(set(v1_med) & set(pm_all))
    x = np.array([pm_all[k] for k in shared])          # DGI, high = invariant
    y = np.array([float(np.median(v1_med[k])) for k in shared])  # |CPI|, high = dependent
    rho, rho_p = stats.spearmanr(x, y)

    lab_all = [l for k in shared for l in v1_lab.get(k, [])]
    v1_ci = lab_all.count('CI') / len(lab_all)
    v1_cd = lab_all.count('CD') / len(lab_all)
    sub11 = [r for r in sample if r['session'] in set(smap.values())]
    ga_props = {}
    for arm in ('primary', 'secondary'):
        lab = [classify(r['dgi_corrected'], cuts[arm]) for r in sub11]
        ga_props[arm] = {'CI': lab.count('CI') / len(lab),
                         'CD': lab.count('CD') / len(lab)}

    gate_a = {
        'provisional': True,
        'binding_version': 'WP6 (re-run against new-export CPI)',
        'n_shared_probes': len(shared),
        'spearman_dgi_vs_abscpi': float(rho), 'p': float(rho_p),
        'sign_convention': 'agreement = NEGATIVE rho (high DGI = invariant, '
                           'high |CPI| = dependent); the registered bar '
                           f'"rank corr > {GATE_A_RHO}" is met if rho <= -{GATE_A_RHO}',
        'agrees_rank': bool(rho <= -GATE_A_RHO),
        'v1_proportions_11sess': {'CI': round(v1_ci, 4), 'CD': round(v1_cd, 4),
                                  'n_labelled': len(lab_all)},
        'dgi_proportions_11sess': {a: {k: round(v, 4) for k, v in p.items()}
                                   for a, p in ga_props.items()},
        'proportion_gap_pp_primary': {
            'CI': round(100 * abs(ga_props['primary']['CI'] - v1_ci), 1),
            'CD': round(100 * abs(ga_props['primary']['CD'] - v1_cd), 1)},
        'proportion_gap_pp_secondary': {
            'CI': round(100 * abs(ga_props['secondary']['CI'] - v1_ci), 1),
            'CD': round(100 * abs(ga_props['secondary']['CD'] - v1_cd), 1)},
    }
    within = (gate_a['proportion_gap_pp_secondary']['CI'] <= GATE_A_PROP_PP
              and gate_a['proportion_gap_pp_secondary']['CD'] <= GATE_A_PROP_PP)
    gate_a['agrees_overall'] = bool(gate_a['agrees_rank'] and within)

    # S1.2: leave-one-session-out on the GATE A rank correlation
    loso_rho = []
    for s in v1_sessions:
        keep = [k for k in shared if k[0] != smap[s]]
        xs = np.array([pm_all[k] for k in keep])
        ys = np.array([float(np.median(v1_med[k])) for k in keep])
        loso_rho.append(float(stats.spearmanr(xs, ys)[0]))
    gate_a['loso_rho_range'] = [round(min(loso_rho), 4), round(max(loso_rho), 4)]

    # transparency: the credible filter deletes most of v1's CD labels; the
    # no-filter accounting flips the CD proportion comparison entirely
    lab_resp = {}
    for r in v1:
        if r['ci_cd_label'] in ('CI', 'Int', 'CD'):
            k = (smap[r['session']], r['hemisphere'])
            lab_resp.setdefault(k, []).append(r['ci_cd_label'])
    lab_all_resp = [l for k in shared for l in lab_resp.get(k, [])]
    gate_a['v1_proportions_all_labelled_sensitivity'] = {
        'CI': round(lab_all_resp.count('CI') / len(lab_all_resp), 4),
        'CD': round(lab_all_resp.count('CD') / len(lab_all_resp), 4),
        'n': len(lab_all_resp),
        '_note': 'without the credible filter (which removes 78% of v1 CD '
                 'labels); under this accounting the CD gap is ~24 pp, so the '
                 'proportion criterion fails under EITHER accounting'}
    print(f"\nGATE A: rho(DGI, |CPI|) = {rho:+.3f} (p={rho_p:.3g}) over "
          f"{len(shared)} probes; agreement bar rho<=-0.6 -> "
          f"{'AGREE' if gate_a['agrees_rank'] else 'DISSOCIATE'}")

    # ---- exclusivity axis (A7): depth ratio by bin ---------------------------
    # A unit with depth_sac == 0 has a DIVERGENT ratio (stored NaN in the CSV):
    # the MOST pursuit-exclusive units there are. S8 requires counting them, and
    # np.median handles +inf correctly, so the primary median treats them as
    # +inf rather than dropping them (the mirror-image ratio==0 saccade-only
    # units were always included). finite-only kept as a secondary line.
    def ratio_of(r):
        if np.isfinite(r['tuning_depth_ratio']):
            return r['tuning_depth_ratio']
        if (r['tuning_depth_sac'] is not None
                and not (np.isfinite(r['tuning_depth_sac'])
                         and r['tuning_depth_sac'] > 0)
                and np.isfinite(r['tuning_depth_pur'])
                and r['tuning_depth_pur'] > 0):
            return np.inf
        return np.nan

    excl = {}
    for b in ('both', 'saccade_only', 'pursuit_only'):
        grp = [r for r in rows if r['_qc'] and r['bin'] == b]
        v = np.array([ratio_of(r) for r in grp])
        v = v[~np.isnan(v)]
        fin = v[np.isfinite(v)]
        n_div = int(np.isinf(v).sum())
        pm_ratio = {}
        for r in grp:
            x = ratio_of(r)
            if not np.isnan(x):
                pm_ratio.setdefault(probe_key(r), []).append(x)
        pmed = [float(np.median(vv)) for vv in pm_ratio.values() if len(vv) >= 5]
        by_monkey = {}
        for m in ('S', 'Y'):
            vm = np.array([ratio_of(r) for r in grp if r['monkey'] == m])
            vm = vm[~np.isnan(vm)]
            by_monkey[m] = {'n': len(vm),
                            'median': float(np.median(vm)) if len(vm) else np.nan}
        excl[b] = {
            'n': len(v), 'n_divergent_inf': n_div,
            'median_depth_ratio': float(np.median(v)),
            'median_finite_only': float(np.median(fin)) if len(fin) else np.nan,
            'iqr_finite': [float(np.quantile(fin, .25)),
                           float(np.quantile(fin, .75))] if len(fin) else None,
            'probe_level': {'n_probes_ge5': len(pmed),
                            'mean_of_medians': float(np.mean(pmed)) if pmed else np.nan,
                            'sem': float(np.std(pmed, ddof=1) / np.sqrt(len(pmed)))
                            if len(pmed) > 1 else np.nan},
            'by_monkey': by_monkey,
        }

    out = {
        'sample': {'n_pooled': len(sample), 'n_S': len(S), 'n_Y': len(Y),
                   'definition': 'pass_qc & usable & bin==both'},
        'cuts_derived_on': 'Monkey S both-tuned usable (n=%d)' % len(S),
        'cuts': cuts,
        'cuts_Y_internal_sensitivity': cuts_Y_internal,
        'achieved_proportions': props,
        'probe_class_counts': probe_counts,
        'headline': headline,
        'gate_b': gate_b,
        'acceptance': acceptance,
        'gate_a': gate_a,
        'exclusivity_axis': excl,
    }
    with open(OUT_JSON, 'w') as fh:
        json.dump(out, fh, indent=2)
    print(f'\nwrote {OUT_JSON}')


if __name__ == '__main__':
    main()
