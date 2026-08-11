"""
WP2 — model-free direction generalization (DGI), all 48 probes.

THE QUESTION: does an FEF neuron encode movement direction the SAME WAY whether
the eye is making a memory-guided saccade or smoothly pursuing? DGI is the
correlation between the neuron's two direction-tuning curves, noise-corrected by
within-task split-half reliability. Being a correlation it is immune to the rate
and baseline differences between the tasks by construction -- which is the whole
reason v2 exists.

TWO AXES, not one (THRESHOLDS.json -> task_relevance.two_kinds_of_dependence):

  DGI                -- REMAPPING. Needs tuning in BOTH tasks, so it is computed
                        on the 930 both-tuned units and on no others.
  tuning_depth_ratio -- EXCLUSIVITY. Defined even when one task has no tuning,
                        so it covers the 2,547 units DGI structurally cannot see.

Reporting DGI alone would describe a quarter of the relevant population and be
biased toward invariance by construction.

    python scripts/wp2_dgi.py
"""

from __future__ import annotations

import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fef import config as C                    # noqa: E402
from fef.readout import tuning as T            # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EPOCHDIR = os.path.join(C.RESULTS_DIR, 'epochs')
REL_CSV = os.path.join(C.RESULTS_DIR, 'WP1', 'task_relevance.csv')
OUT_CSV = os.path.join(C.RESULTS_DIR, 'WP2', 'dgi_units.csv')
OUT_SUMMARY = os.path.join(ROOT, 'results', 'WP2_dgi_summary.csv')


def load_thresholds():
    with open(os.path.join(ROOT, 'THRESHOLDS.json')) as fh:
        return json.load(fh)['dgi']


def main():
    TH = load_thresholds()
    floor = TH['reliability_floor']
    n_splits = TH['n_splits']
    print(f'DGI: reliability_floor={floor}, n_splits={n_splits} '
          f'(THRESHOLDS.json, pre-registered)')

    rel = {}
    for r in csv.DictReader(open(REL_CSV)):
        rel[(r['session'], r['probe'], int(r['unit']))] = r
    print(f'loaded WP1 task-relevance for {len(rel):,} units\n')

    files = sorted(glob.glob(os.path.join(EPOCHDIR, '*.npz')))
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    fields = ['session', 'monkey', 'probe', 'unit', 'bin', 'pass_qc',
              'dgi_raw', 'dgi_corrected', 'reliability_sac', 'reliability_pur',
              'usable', 'pd_sac', 'pd_pur', 'pd_shift',
              'si_sac', 'si_pur', 'tuning_depth_sac', 'tuning_depth_pur',
              'tuning_depth_ratio', 'rate_sac_hz', 'rate_pur_hz', 'depth_um']
    summary = []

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
            # -1 sentinel for non-finite angles: casting NaN to int is
            # undefined behaviour and on ARM64 yields 0 -- an IN-RANGE
            # direction index. The masks exclude those trials anyway, but only
            # the sentinel makes a future unmasked reuse fail loudly instead
            # of silently polluting direction 0.
            with np.errstate(invalid='ignore'):
                dirs = np.where(np.isfinite(ang),
                                np.round(ang / 45.0) % 8, -1).astype(int)
            sac = ok & (ctx == C.CTX_SACCADE)
            pur = ok & (ctx == C.CTX_PURSUIT)
            if sac.sum() < 16 or pur.sum() < 16:
                print(f'[{fi:2d}/{len(files)}] {sess} {probe}: too few trials, skipped')
                continue

            # ONE movement-locked count array: the saccade epoch on saccade
            # trials, the pursuit epoch on pursuit trials. Both are [-50,+50] ms
            # around movement onset, so the two tuning curves are measured in
            # physically matched windows -- which is what makes the cross-task
            # correlation interpretable at all.
            counts = np.where(sac[:, None], d['counts_saccade'], d['counts_pursuit'])
            n_units = int(d['n_units'])

            res = T.dgi_with_noise_ceiling(counts, dirs, sac, pur,
                                           n_splits=n_splits,
                                           reliability_floor=floor, rng=rng)

            # full-data tuning curves for the descriptive quantities
            mu_s = np.stack([counts[sac & (dirs == k)].mean(0) for k in range(8)]).T
            mu_p = np.stack([counts[pur & (dirs == k)].mean(0) for k in range(8)]).T
            pd_s = T.preferred_direction(mu_s)
            pd_p = T.preferred_direction(mu_p)
            shift = T.pd_shift(mu_s, mu_p)
            si_s, si_p = T.selectivity_index(mu_s), T.selectivity_index(mu_p)
            td_s, td_p = T.tuning_depth(mu_s), T.tuning_depth(mu_p)
            # PLAN WP2 step 3: pass SACCADE FIRST -- the function returns
            # depth(b)/depth(a) and the quantity wanted is pursuit/saccade.
            tdr = T.tuning_depth_ratio(mu_s, mu_p)
            depths = d['unit_depth_um']

            for j in range(n_units):
                k = (sess, probe, j)
                rr = rel.get(k, {})
                w.writerow(dict(
                    session=sess, monkey=mk, probe=probe, unit=j,
                    bin=rr.get('bin', ''), pass_qc=rr.get('pass_qc', ''),
                    dgi_raw=round(float(res['dgi_raw'][j]), 4),
                    dgi_corrected=round(float(res['dgi_corrected'][j]), 4),
                    reliability_sac=round(float(res['reliability_a'][j]), 4),
                    reliability_pur=round(float(res['reliability_b'][j]), 4),
                    usable=bool(res['usable'][j]),
                    pd_sac=round(float(pd_s[j]), 1), pd_pur=round(float(pd_p[j]), 1),
                    pd_shift=round(float(shift[j]), 1),
                    si_sac=round(float(si_s[j]), 4), si_pur=round(float(si_p[j]), 4),
                    tuning_depth_sac=round(float(td_s[j]), 4),
                    tuning_depth_pur=round(float(td_p[j]), 4),
                    tuning_depth_ratio=round(float(tdr[j]), 4),
                    rate_sac_hz=rr.get('sac_rate_hz', ''),
                    rate_pur_hz=rr.get('pur_rate_hz', ''),
                    depth_um=round(float(depths[j]), 1) if j < len(depths) else ''))

            q = np.array([rel.get((sess, probe, j), {}).get('pass_qc') == 'True'
                          for j in range(n_units)])
            bins = np.array([rel.get((sess, probe, j), {}).get('bin', '')
                             for j in range(n_units)])
            both = (bins == 'both') & q
            us = res['usable'] & both
            summary.append(dict(
                session=sess, monkey=mk, probe=probe, n_units=n_units,
                n_both=int(both.sum()), n_usable=int(us.sum()),
                median_dgi=round(float(np.nanmedian(res['dgi_corrected'][us])), 4)
                if us.sum() else np.nan,
                median_rel_sac=round(float(np.nanmedian(res['reliability_a'][both])), 4)
                if both.sum() else np.nan,
                median_rel_pur=round(float(np.nanmedian(res['reliability_b'][both])), 4)
                if both.sum() else np.nan,
                sac_trials=int(sac.sum()), pur_trials=int(pur.sum())))
            s = summary[-1]
            print(f"[{fi:2d}/{len(files)}] {sess:22s} {probe:5s} "
                  f"both {s['n_both']:4d}  usable {s['n_usable']:4d}  "
                  f"median DGI {s['median_dgi'] if s['n_usable'] else float('nan'):+.3f}  "
                  f"rel {s['median_rel_sac']:.2f}/{s['median_rel_pur']:.2f}")

    with open(OUT_SUMMARY, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader(); w.writerows(summary)
    print(f"\nwrote {OUT_CSV}\nwrote {OUT_SUMMARY}")
    print(f"both-tuned {sum(s['n_both'] for s in summary):,}   "
          f"usable for DGI {sum(s['n_usable'] for s in summary):,}")


if __name__ == '__main__':
    main()
