"""
WP2 step 4 — the 3x3 visual/saccade/pursuit (VSP) generalization matrix.

Three direction-tuned responses per unit:

  V  visual epoch  [50, 150] ms after target onset, SACCADE trials
  S  saccade epoch [-50, +50] ms around saccade onset, saccade trials
  P  pursuit epoch [-50, +50] ms around pursuit onset, pursuit trials

Estimator routing (PLAN WP2 step 4 — this is the load-bearing detail):

  V-vs-S  dgi_between_epochs      SAME trials -> one shared within-direction
                                  split, cross term from opposite halves only.
                                  Independent splits would put the same trial in
                                  both halves and inflate the cross term TOWARD
                                  invariance.
  S-vs-P  dgi_with_noise_ceiling  disjoint trial sets
  V-vs-P  dgi_with_noise_ceiling  cross-task AND cross-epoch, disjoint trials

    python scripts/wp2_vsp.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fef import config as C                    # noqa: E402
from fef.readout import tuning as T            # noqa: E402

EPOCHDIR = os.path.join(C.RESULTS_DIR, 'epochs')
REL_CSV = os.path.join(C.RESULTS_DIR, 'WP1', 'task_relevance.csv')
OUT_CSV = os.path.join(C.RESULTS_DIR, 'WP2', 'vsp_units.csv')
OUT_JSON = os.path.join(ROOT, 'results', 'WP2_vsp_summary.json')

PAIRS = ('vs', 'sp', 'vp')


def summarize(all_rows):
    """Pooled + probe-level (S2) + hemisphere (S3) summaries."""
    def fnum(s):
        try:
            return float(s)
        except (TypeError, ValueError):
            return np.nan

    summary = {}
    for name in ('S', 'Y', 'pooled'):
        sub = [r for r in all_rows if str(r['pass_qc']) == 'True'
               and (name == 'pooled' or r['monkey'] == name)]

        def med(pair, col):
            v = np.array([fnum(r[col]) for r in sub
                          if str(r[f'{pair}_usable']) == 'True'])
            return (float(np.nanmedian(v)), int(np.isfinite(v).sum()))

        def probe_level(pair):
            pm = {}
            for r in sub:
                if str(r[f'{pair}_usable']) == 'True':
                    pm.setdefault((r['session'], r['probe']), []).append(
                        fnum(r[f'{pair}_dgi_corr']))
            med_ = {k: float(np.nanmedian(v)) for k, v in pm.items()
                    if np.isfinite(v).sum() >= 5}
            vals = list(med_.values())
            out = {'n_probes_ge5': len(vals),
                   'mean_of_medians': float(np.mean(vals)) if vals else np.nan,
                   'sem': float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
                   if len(vals) > 1 else np.nan}
            for h in ('lFEF', 'rFEF'):
                hv = [m for k, m in med_.items() if k[1] == h]
                out[h] = {'n': len(hv),
                          'mean': float(np.mean(hv)) if hv else np.nan}
            return out

        vs, n_vs = med('vs', 'vs_dgi_corr')
        sp, n_sp = med('sp', 'sp_dgi_corr')
        vp, n_vp = med('vp', 'vp_dgi_corr')
        rel_v, _ = med('vs', 'vs_rel_a')
        rel_s, _ = med('vs', 'vs_rel_b')
        rel_p, _ = med('sp', 'sp_rel_b')
        summary[name] = {
            'matrix_median_dgi_corr': {'VS': vs, 'SP': sp, 'VP': vp},
            'n_usable_qc': {'VS': n_vs, 'SP': n_sp, 'VP': n_vp},
            'diagonal_median_reliability': {'V': rel_v, 'S': rel_s, 'P': rel_p},
            'probe_level': {p: probe_level(p) for p in PAIRS},
            '_scope': 'unit-level medians are SECONDARY; probe_level is the '
                      'S2-compliant summary (probes with >=5 usable QC units)',
        }
    return summary


def main():
    with open(os.path.join(ROOT, 'THRESHOLDS.json')) as fh:
        TH = json.load(fh)['dgi']
    floor, n_splits = TH['reliability_floor'], TH['n_splits']

    if '--summary-only' in sys.argv:
        all_rows = list(csv.DictReader(open(OUT_CSV)))
        summary = summarize(all_rows)
        with open(OUT_JSON, 'w') as fh:
            json.dump(summary, fh, indent=2)
        print(f'wrote {OUT_JSON} (summary-only, from existing {OUT_CSV})')
        for name, s in summary.items():
            m = s['matrix_median_dgi_corr']
            pl = s['probe_level']
            print(f"{name:7s} unit-level VS {m['VS']:+.3f} SP {m['SP']:+.3f} "
                  f"VP {m['VP']:+.3f} | probe-level "
                  f"VS {pl['vs']['mean_of_medians']:+.3f}"
                  f"±{pl['vs']['sem']:.3f} "
                  f"SP {pl['sp']['mean_of_medians']:+.3f}"
                  f"±{pl['sp']['sem']:.3f} "
                  f"VP {pl['vp']['mean_of_medians']:+.3f}"
                  f"±{pl['vp']['sem']:.3f}")
        return

    rel = {}
    for r in csv.DictReader(open(REL_CSV)):
        rel[(r['session'], r['probe'], int(r['unit']))] = r

    files = sorted(glob.glob(os.path.join(EPOCHDIR, '*.npz')))
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    fields = ['session', 'monkey', 'probe', 'unit', 'bin', 'pass_qc']
    for p in PAIRS:
        fields += [f'{p}_dgi_raw', f'{p}_dgi_corr', f'{p}_rel_a', f'{p}_rel_b',
                   f'{p}_usable']

    all_rows = []
    with open(OUT_CSV, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for fi, f in enumerate(files, 1):
            d = np.load(f, allow_pickle=True)
            sess, probe, mk = str(d['sess_name']), str(d['probe']), str(d['monkey'])
            rng = np.random.default_rng(0)
            ctx = d['trial_context']
            kept = ~d['trial_truncated'].astype(bool)
            ang = d['trial_movement_direction']
            ok = kept & np.isfinite(ang)
            with np.errstate(invalid='ignore'):
                dirs = np.where(np.isfinite(ang),
                                np.round(ang / 45.0) % 8, -1).astype(int)
            sac = ok & (ctx == C.CTX_SACCADE)
            pur = ok & (ctx == C.CTX_PURSUIT)
            if sac.sum() < 16 or pur.sum() < 16:
                print(f'[{fi:2d}/{len(files)}] {sess} {probe}: too few trials, skipped')
                continue

            cv, cs, cp = d['counts_visual'], d['counts_saccade'], d['counts_pursuit']
            n_units = int(d['n_units'])

            res = {
                # V vs S: same (saccade) trials -> shared split
                'vs': T.dgi_between_epochs(cv, cs, dirs, sac,
                                           n_splits=n_splits,
                                           reliability_floor=floor, rng=rng),
                # S vs P: disjoint trials (the wp2_dgi.py quantity, recomputed
                # here so all three pairs come from one code path)
                'sp': T.dgi_with_noise_ceiling(
                    np.where(sac[:, None], cs, cp), dirs, sac, pur,
                    n_splits=n_splits, reliability_floor=floor, rng=rng),
                # V vs P: disjoint trials, cross-task and cross-epoch
                'vp': T.dgi_with_noise_ceiling(
                    np.where(sac[:, None], cv, cp), dirs, sac, pur,
                    n_splits=n_splits, reliability_floor=floor, rng=rng),
            }

            for j in range(n_units):
                rr = rel.get((sess, probe, j), {})
                row = dict(session=sess, monkey=mk, probe=probe, unit=j,
                           bin=rr.get('bin', ''), pass_qc=rr.get('pass_qc', ''))
                for p in PAIRS:
                    row[f'{p}_dgi_raw'] = round(float(res[p]['dgi_raw'][j]), 4)
                    row[f'{p}_dgi_corr'] = round(float(res[p]['dgi_corrected'][j]), 4)
                    row[f'{p}_rel_a'] = round(float(res[p]['reliability_a'][j]), 4)
                    row[f'{p}_rel_b'] = round(float(res[p]['reliability_b'][j]), 4)
                    row[f'{p}_usable'] = bool(res[p]['usable'][j])
                w.writerow(row)
                all_rows.append(row)
            n_us = {p: int((res[p]['usable']
                            & np.array([rel.get((sess, probe, j), {}).get('pass_qc')
                                        == 'True' for j in range(n_units)])).sum())
                    for p in PAIRS}
            print(f'[{fi:2d}/{len(files)}] {sess:22s} {probe:5s} usable&qc '
                  f"vs {n_us['vs']:4d}  sp {n_us['sp']:4d}  vp {n_us['vp']:4d}")

    # ---- summary matrix ------------------------------------------------------
    # Off-diagonals: median corrected DGI over pass_qc & pair-usable units,
    # plus the S2-compliant probe-level summary. Diagonal: median split-half
    # reliability of each epoch's tuning curve (V and S from the vs pair, P
    # from the sp pair).
    summary = summarize(all_rows)

    with open(OUT_JSON, 'w') as fh:
        json.dump(summary, fh, indent=2)
    print(f'\nwrote {OUT_CSV}\nwrote {OUT_JSON}')
    for name, s in summary.items():
        m = s['matrix_median_dgi_corr']
        print(f"{name:7s} VS {m['VS']:+.3f}  SP {m['SP']:+.3f}  VP {m['VP']:+.3f}"
              f"  (n {s['n_usable_qc']})")


if __name__ == '__main__':
    main()
