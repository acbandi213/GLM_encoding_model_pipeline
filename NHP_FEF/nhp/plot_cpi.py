"""
plot_cpi.py
===========
Reproduce the mouse CPI figure (Noneman/mouse-PPC panel d) for the macaque FEF
saccade-vs-pursuit data:

  left  : histogram + KDE of CPI = (FDE_saccade - FDE_pursuit) / (sum) over
          responsive units, poles labelled "Pursuit pref." / "Saccade pref.",
          dashed line at 0. The neuron's own median is drawn too, because unlike
          the mouse (centred on 0) the FEF distribution carries a baseline
          saccade offset (see DESIGN_MATRIX / HANDOFF §6).
  right : CI vs CD as a percentage of responsive neurons, with n under each bar.

    cd NHP_FEF && python -m nhp.plot_cpi [results/scrappy/0136a_cpi_units.csv]
                     [--recenter]     # subtract the median (baseline-correct)

Reads the per-unit CPI table(s) produced by run_session. With no path it uses
the both-hemisphere aggregate if present, else the lFEF table.
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                      # noqa: E402
from scipy.stats import gaussian_kde       # noqa: E402

_NHP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _NHP not in sys.path:
    sys.path.insert(0, _NHP)

from nhp import config as C                           # noqa: E402
from nhp import cpi as cpi_mod                        # noqa: E402

BAR_DARK = '#4d4d4d'      # CI
BAR_LIGHT = '#b3b3b3'     # CD
POLE_PUR = '#3d8ec9'      # pursuit-pref (left), analogous to mouse "audio" blue
POLE_SAC = '#c73e6b'      # saccade-pref (right), analogous to mouse "visual" pink


def _default_table():
    agg = glob.glob(os.path.join(C.RESULTS_DIR, '*', '*_cpi_units.csv'))
    if agg:
        return sorted(agg)[0]
    one = glob.glob(os.path.join(C.RESULTS_DIR, '*', '*', 'cpi_units.csv'))
    if not one:
        raise SystemExit('No cpi_units.csv found under results/. Run the fit first.')
    return sorted(one)[0]


def make_figure(table, out=None, recenter=False, title=None):
    """Build the two-panel CPI figure. Returns the matplotlib Figure."""
    # Re-classify from the raw FDE columns so thresholds always match config,
    # regardless of when the table was written.
    cls = cpi_mod.classify(table['FDE_full'], table['FDE_saccade'],
                           table['FDE_pursuit'])
    r = cls[cls['responsive']].copy()
    n = len(r)
    cpi = r['sac_pur_cpi'].to_numpy()
    med = float(np.median(cpi))
    if recenter:
        cpi = cpi - med

    fig, (axh, axb) = plt.subplots(
        1, 2, figsize=(9.4, 3.5), gridspec_kw={'width_ratios': [2.4, 1]})

    # ── left: histogram + KDE ────────────────────────────────────────────────
    bins = np.linspace(-1, 1, 33)
    axh.hist(cpi, bins=bins, color='#9fb0b8', edgecolor='white', linewidth=0.4)
    if n > 5 and np.ptp(cpi) > 0:
        kde = gaussian_kde(cpi)
        xs = np.linspace(-1, 1, 400)
        binw = bins[1] - bins[0]
        axh.plot(xs, kde(xs) * n * binw, color='#333333', lw=2.0, zorder=5)
    axh.axvline(0, color='k', ls='--', lw=1.2, zorder=4)
    if not recenter:
        axh.axvline(med, color='#c73e6b', ls='-', lw=1.4, alpha=0.9, zorder=4)

    ymax = axh.get_ylim()[1]
    axh.text(-0.95, ymax * 0.9, 'Pursuit\npref.', color=POLE_PUR, fontsize=11,
             ha='left', va='top', fontweight='bold')
    axh.text(0.95, ymax * 0.9, 'Saccade\npref.', color=POLE_SAC, fontsize=11,
             ha='right', va='top', fontweight='bold')
    axh.set_xlabel('Context preference index\n'
                   '(FDE$_{saccade}$ − FDE$_{pursuit}$) / '
                   '(FDE$_{saccade}$ + FDE$_{pursuit}$)', fontsize=10)
    axh.set_ylabel('Neuron count', fontsize=11)
    axh.set_xlim(-1.05, 1.05)
    axh.spines[['top', 'right']].set_visible(False)

    # annotate the offset (the key FEF-vs-mouse difference)
    sub = (f'median {med:+.3f}' + ('  (recentered to 0)' if recenter else '')
           + f'   |CPI| {np.median(np.abs(cpi if recenter else r["sac_pur_cpi"])):.3f}'
           + f'   n={n}')
    axh.set_title(sub, fontsize=9.5, loc='left', color='#555555')

    # ── right: CI vs CD bars ─────────────────────────────────────────────────
    lab = r['ci_cd_label'].to_numpy()
    n_ci = int((lab == 'CI').sum())
    n_cd = int((lab == 'CD').sum())
    pct = [100 * n_ci / n, 100 * n_cd / n]
    axb.bar([0, 1], pct, color=[BAR_DARK, BAR_LIGHT], width=0.7)
    axb.set_xticks([0, 1])
    axb.set_xticklabels([f'CI\nn={n_ci}', f'CD\nn={n_cd}'], fontsize=10)
    axb.set_ylabel('% responsive neurons', fontsize=11)
    axb.spines[['top', 'right']].set_visible(False)
    for x, p in zip([0, 1], pct):
        axb.text(x, p + 0.5, f'{p:.0f}%', ha='center', fontsize=9, color='#555555')

    fig.suptitle(title or 'FEF saccade-vs-pursuit CPI', fontsize=12, y=1.02)
    fig.tight_layout()

    if out:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        for ext in ('png', 'svg'):
            fig.savefig(f'{out}.{ext}', dpi=150, bbox_inches='tight')
        print(f'wrote {out}.png / .svg')
        print(f'  responsive n={n} | signed CPI median {med:+.3f} '
              f'(mouse ~0.00) | |CPI| median '
              f'{np.median(r["abs_cpi"]):.3f} (mouse 0.226)')
        print(f'  CI {n_ci} ({pct[0]:.0f}%)  CD {n_cd} ({pct[1]:.0f}%)  '
              f'(mouse CI 62.5% / CD 17.6%)')
        if abs(med) > 0.05 and not recenter:
            print(f'  NOTE: distribution is offset {med:+.3f} from 0 (saccade '
                  f'baseline); pass --recenter for the baseline-corrected view.')
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('table', nargs='?', default=None)
    ap.add_argument('--recenter', action='store_true',
                    help='subtract the median signed CPI (baseline-correct)')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    path = a.table or _default_table()
    df = pd.read_csv(path)
    hemis = sorted(df['hemisphere'].unique()) if 'hemisphere' in df else ['?']
    print(f'CPI figure from {os.path.relpath(path, _NHP)} '
          f'({len(df)} units, {", ".join(hemis)})')
    out = a.out or os.path.join(_NHP, 'figures',
                                'cpi_distribution' + ('_recentered' if a.recenter else ''))
    make_figure(df, out=out, recenter=a.recenter,
                title=f'FEF saccade-vs-pursuit CPI  ({", ".join(hemis)})')


if __name__ == '__main__':
    main()
