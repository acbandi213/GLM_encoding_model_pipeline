"""
WP0 figures — the inventory, drawn.

Reads `results/WP0_session_survey.json` (no data access) and writes SVG + PNG to
`figures/WP0/`. Conventions follow notebooks/Figure_4_FEF_analysis_plots.ipynb:
one panel per claim, n stated, unit of analysis stated.

    python scripts/wp0_figures.py
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt      # noqa: E402
import numpy as np                   # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fef import config as C       # noqa: E402

FIGDIR = os.path.join(ROOT, 'figures', 'WP0')
SURVEY = os.path.join(C.RESULTS_DIR, 'WP0', 'WP0_session_survey.json')

S_COL, Y_COL = '#2b6cb0', '#c05621'
V1_UNITS_PER_PROBE = 402      # 0136a: (374 + 430)/2 on v1's export


def _save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    for ext in ('svg', 'png'):
        fig.savefig(os.path.join(FIGDIR, f'{name}.{ext}'), bbox_inches='tight',
                    dpi=150)
    plt.close(fig)
    print(f'  wrote figures/WP0/{name}.svg (+ .png)')


def load():
    with open(SURVEY) as fh:
        d = json.load(fh)
    return [r for r in d['sessions'] if not r.get('error')]


def fig_units(recs):
    """Units per probe — the compute driver, and the surprise of WP0."""
    rows = [(r['sess_name'], r['monkey'], q['label'], q['n_units'])
            for r in sorted(recs, key=lambda r: (r['monkey'], r['sess_name']))
            for q in r['probes']]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x = np.arange(len(rows))
    cols = [S_COL if m == 'scrappy' else Y_COL for _, m, _, _ in rows]
    ax.bar(x, [n for *_, n in rows], color=cols, width=0.78)
    ax.axhline(V1_UNITS_PER_PROBE, ls='--', lw=1.2, color='0.35')
    ax.text(len(rows) - 0.5, V1_UNITS_PER_PROBE + 25,
            f"v1 reference: {V1_UNITS_PER_PROBE} units/probe (0136a)",
            ha='right', va='bottom', fontsize=8, color='0.35')
    med = np.median([n for *_, n in rows])
    ax.axhline(med, ls=':', lw=1.2, color='k')
    ax.text(0.5, med + 25, f'v2 median {med:.0f}', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{s.replace("kendra_scrappy_", "").replace("Ya_", "")} {p}'
                        for s, _, p, _ in rows], rotation=90, fontsize=6)
    ax.set_ylabel('sorted units (pre-QC)')
    ax.set_title(f'Units per probe, all {len(rows)} probes — '
                 f'{sum(n for *_, n in rows):,} units total\n'
                 f'blue = Monkey S (scrappy), orange = Monkey Y (yakko). '
                 f'No per-unit QC exists in these files.', fontsize=9)
    ax.margins(x=0.005)
    _save(fig, 'WP0_units_per_probe')


def fig_trials(recs):
    """Correct trials per session per task — the Monkey Y viability problem."""
    recs = sorted(recs, key=lambda r: (r['monkey'], r['sess_name']))
    sac, pur, names, mk = [], [], [], []
    for r in recs:
        s = sum(v['n_correct'] for b, v in r['tasks'].items()
                if b.startswith('mdir'))
        p = sum(v['n_correct'] for b, v in r['tasks'].items()
                if b.startswith('purs'))
        sac.append(s), pur.append(p)
        names.append(r['sess_name'].replace('kendra_scrappy_', '')
                     .replace('Ya_', ''))
        mk.append(r['monkey'])
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(11, 4.0))
    ax.bar(x - 0.2, sac, 0.4, label='saccade (mdir)', color='#4a5568')
    ax.bar(x + 0.2, pur, 0.4, label='pursuit (purs)', color='#a0aec0')
    # 8 directions x 5 reps = the bare minimum for a per-direction tuning curve
    ax.axhline(8 * 5, ls='--', lw=1.2, color='#c53030')
    ax.text(len(names) - 0.5, 8 * 5 + 15, '8 dirs x 5 reps = 40',
            ha='right', fontsize=8, color='#c53030')
    for i, m in enumerate(mk):
        ax.get_xticklabels()
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=90, fontsize=7)
    for lbl, m in zip(ax.get_xticklabels(), mk):
        lbl.set_color(S_COL if m == 'scrappy' else Y_COL)
    ax.set_yscale('log')
    ax.set_ylabel('correct trials (log)')
    ax.legend(fontsize=8, loc='upper left')
    ax.set_title('Correct trials per session, pooled over repeated blocks.\n'
                 'Monkey Y (orange labels) is saccade-poor: 7 of 10 sessions '
                 'have <=200 correct saccade trials (<=25 per direction).',
                 fontsize=9)
    ax.margins(x=0.01)
    _save(fig, 'WP0_correct_trials')


def fig_protocol(recs):
    """Protocol heterogeneity: forward-step fraction and ramp speed."""
    recs = sorted(recs, key=lambda r: (r['monkey'], r['sess_name']))
    names, frac, mk, speeds = [], [], [], []
    for r in recs:
        cc = {}
        sp = set()
        for b, v in r['tasks'].items():
            if not b.startswith('purs'):
                continue
            for k, n in (v.get('condition_counts_all_trials', {}).get('jump')
                         or {}).items():
                cc[k] = cc.get(k, 0) + n
            sp |= set(float(k) for k in
                      (v.get('condition_counts_all_trials', {}).get('speed')
                       or {}))
        tot = sum(cc.values()) or 1
        frac.append(100.0 * cc.get('1.0', 0) / tot)
        speeds.append('/'.join(f'{s:g}' for s in sorted(sp)))
        names.append(r['sess_name'].replace('kendra_scrappy_', '')
                     .replace('Ya_', ''))
        mk.append(r['monkey'])
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.bar(x, frac, color=[S_COL if m == 'scrappy' else Y_COL for m in mk])
    ax.axhline(50, ls='--', lw=1, color='0.4')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{n}\n{s}' for n, s in zip(names, speeds)],
                       rotation=90, fontsize=6.5)
    ax.set_ylabel('forward-step trials (%)')
    ax.set_ylim(0, 60)
    ax.set_title('Pursuit step direction is NOT constant across the dataset.\n'
                 'Monkey S splits into two protocol eras (~50% then ~25% '
                 'forward); Monkey Y is backward-step ONLY (0%), which makes '
                 '`jump` / `step_direction` degenerate for Y.\n'
                 'Second line of each label = ramp speeds present (deg/s).',
                 fontsize=9)
    ax.margins(x=0.01)
    _save(fig, 'WP0_protocol_heterogeneity')


def main():
    recs = load()
    print(f'{len(recs)} sessions loaded')
    fig_units(recs)
    fig_trials(recs)
    fig_protocol(recs)


if __name__ == '__main__':
    main()
