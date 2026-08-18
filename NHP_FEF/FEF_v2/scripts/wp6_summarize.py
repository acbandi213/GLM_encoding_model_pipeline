"""
wp6_summarize.py
================
Summarize the GLM_base production run: one row per probe (S2: the probe is
the unit of analysis) with per-task FDE/R2 and the per-group lesion deltas,
plus two overview figures. Reads the fit pickles on the server; writes
results/WP6_base_summary.csv + figures/wp6/*.

    cd FEF_v2 && python scripts/wp6_summarize.py
"""

from __future__ import annotations

import csv
import os
import pickle
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                      # noqa: E402

_V2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _V2 not in sys.path:
    sys.path.insert(0, _V2)

from fef import config as C                              # noqa: E402

SAC, PUR = '#EC008C', '#27AAE1'
FITS = os.path.join(C.RESULTS_DIR, 'fits')
MODEL_DIR, PFX = 'GLM_base_results', 'glm_base'
RESP = 0.05          # spike-calibrated responsiveness cut (NOT the calcium 0.1)


def monkey_of(key):
    return 'Y' if key.startswith('Ya_') else 'S'


def main():
    keys = sorted(k for k in os.listdir(FITS)
                  if os.path.isdir(os.path.join(FITS, k, MODEL_DIR)))
    rows, lesions = [], {}
    for key in keys:
        d = os.path.join(FITS, key, MODEL_DIR)
        with open(os.path.join(d, f'{PFX}_full.pkl'), 'rb') as f:
            R = pickle.load(f)
        with open(os.path.join(d, f'{PFX}_lesion_all.pkl'), 'rb') as f:
            L = pickle.load(f)
        fde = R['test_frac_dev']
        fde_s = R['test_frac_dev_per_ctx'][C.CTX_SACCADE]
        fde_p = R['test_frac_dev_per_ctx'][C.CTX_PURSUIT]
        r2_s = R['test_trial_avg_r2_per_ctx'][C.CTX_SACCADE]
        r2_p = R['test_trial_avg_r2_per_ctx'][C.CTX_PURSUIT]
        row = dict(
            probe=key, monkey=monkey_of(key),
            hemi=key.rsplit('_', 1)[-1], n_units=len(fde),
            fde_median=np.median(fde),
            fde_sac_median=np.median(fde_s), fde_pur_median=np.median(fde_p),
            frac_resp=float((fde > RESP).mean()),
            frac_resp_sac=float((fde_s > RESP).mean()),
            frac_resp_pur=float((fde_p > RESP).mean()),
            r2_sac_median=np.median(r2_s), r2_pur_median=np.median(r2_p),
        )
        deltas = {g: float(np.median(L['delta_frac_dev'][g]))
                  for g in L['groups']}
        for g, v in deltas.items():
            row[f'dfde_{g}'] = v
            lesions.setdefault(g, {}).setdefault(row['monkey'], []).append(v)
        rows.append(row)

    fields = list(rows[0].keys())
    for r in rows:                       # Y rows lack `jump`
        for k in r:
            if k not in fields:
                fields.append(k)
    out_csv = os.path.join(_V2, 'results', 'WP6_base_summary.csv')
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.5g}' if isinstance(v, float) else v)
                        for k, v in r.items()})
    print(f'wrote {out_csv} ({len(rows)} probes)')

    fig_dir = os.path.join(_V2, 'figures', 'wp6')
    os.makedirs(fig_dir, exist_ok=True)

    # ---- fig 1: per-probe FDE, saccade vs pursuit --------------------------
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    for mk, marker in (('S', 'o'), ('Y', 's')):
        for hemi, fc in (('lFEF', None), ('rFEF', 'none')):
            sub = [r for r in rows if r['monkey'] == mk and r['hemi'] == hemi]
            ax.scatter([r['fde_sac_median'] for r in sub],
                       [r['fde_pur_median'] for r in sub],
                       s=55, marker=marker,
                       facecolors=fc or ('#444' if mk == 'S' else '#c47f2e'),
                       edgecolors=('#444' if mk == 'S' else '#c47f2e'),
                       linewidths=1.4,
                       label=f'{mk} {hemi}')
    lim = max(max(r['fde_sac_median'] for r in rows),
              max(r['fde_pur_median'] for r in rows)) * 1.12
    ax.plot([0, lim], [0, lim], color='0.8', lw=1, zorder=0)
    ax.set_xlabel('median held-out FDE, saccade', fontsize=10)
    ax.set_ylabel('median held-out FDE, pursuit', fontsize=10)
    ax.set_title('GLM_base per probe (48): task-wise fit quality\n'
                 '(points below the diagonal fit saccade better)', fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    for ext in ('png', 'svg'):
        fig.savefig(os.path.join(fig_dir, f'base_fde_per_probe.{ext}'),
                    dpi=150, bbox_inches='tight')
    plt.close(fig)

    # ---- fig 2: lesion profile (median dFDE per group, across probes) -----
    order = sorted(lesions,
                   key=lambda g: -np.mean(lesions[g].get('S', [np.nan])))
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    xs = np.arange(len(order))
    for off, (mk, colr) in enumerate((('S', '#444444'), ('Y', '#c47f2e'))):
        m = [np.mean(lesions[g][mk]) if mk in lesions[g] else np.nan
             for g in order]
        se = [np.std(lesions[g][mk]) / np.sqrt(len(lesions[g][mk]))
              if mk in lesions[g] else np.nan for g in order]
        n_mk = sum(1 for r in rows if r['monkey'] == mk)
        ax.errorbar(xs + (off - 0.5) * 0.18, m, yerr=se, fmt='o', ms=5,
                    color=colr, lw=1.4, capsize=2.5,
                    label=f'Monkey {mk} ({n_mk} probes)')
    ax.axhline(0, color='0.85', lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(order, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('unique contribution\nmedian ΔFDE (full − lesion)',
                  fontsize=9)
    ax.set_title('Leave-one-group-out lesion profile — mean ± SEM across '
                 'probes (32 S / 16 Y)', fontsize=10)
    ax.legend(fontsize=8.5, frameon=False)
    for ext in ('png', 'svg'):
        fig.savefig(os.path.join(fig_dir, f'base_lesion_profile.{ext}'),
                    dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote figures/wp6/base_fde_per_probe + base_lesion_profile')

    # ---- console headline ---------------------------------------------------
    for mk in ('S', 'Y'):
        sub = [r for r in rows if r['monkey'] == mk]
        print(f'Monkey {mk} ({len(sub)} probes): '
              f'median FDE sac {np.median([r["fde_sac_median"] for r in sub]):.3f} / '
              f'pur {np.median([r["fde_pur_median"] for r in sub]):.3f} | '
              f'resp>{RESP:.2f}: {np.mean([r["frac_resp"] for r in sub]):.1%}')


if __name__ == '__main__':
    main()
