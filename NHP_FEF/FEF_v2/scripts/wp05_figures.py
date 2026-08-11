"""
WP0.5 figures — what QC removes, and what the truncation costs.

Reads the per-unit QC table from the server and the truncation CSV from the
repo; writes SVG + PNG to figures/WP0.5/.

    python scripts/wp05_figures.py
"""

from __future__ import annotations

import csv
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt      # noqa: E402
import numpy as np                   # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fef import config as C          # noqa: E402

FIGDIR = os.path.join(ROOT, 'figures', 'WP0.5')
QC = os.path.join(C.RESULTS_DIR, 'WP0.5', 'unit_qc.csv')
TRUNC = os.path.join(ROOT, 'results', 'WP0.5_recording_truncation.csv')
PASS_C, FAIL_C = '#2f855a', '#c53030'


def _save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    for ext in ('svg', 'png'):
        fig.savefig(os.path.join(FIGDIR, f'{name}.{ext}'), bbox_inches='tight',
                    dpi=150)
    plt.close(fig)
    print(f'  wrote figures/WP0.5/{name}.svg (+ .png)')


def load_qc():
    rows = list(csv.DictReader(open(QC)))
    def col(k, f=float):
        out = []
        for r in rows:
            v = r[k]
            out.append(np.nan if v in ('', 'nan') else f(v))
        return np.array(out)
    d = dict(rate=col('firing_rate_hz'), isi=col('isi_violations_ratio'),
             amp=col('amplitude_cutoff'), ptw=col('peak_trough_ms'),
             depth=col('depth_um'))
    d['pass'] = np.array([r['pass_qc'] == 'True' for r in rows])
    d['monkey'] = np.array([r['monkey'] for r in rows])
    d['probe'] = np.array([f"{r['session']}|{r['probe']}" for r in rows])
    return d


def fig_rate_effect(d):
    """
    THE panel that matters: QC is not rate-neutral.

    Be precise about the direction — it is NOT monotonic. Survival by band:
    <0.1 Hz 0% (removed by construction), 0.1-1 Hz 50%, 1-5 Hz 27%,
    5-15 Hz 29%, >15 Hz 30%. So the 0.1-1 Hz band survives roughly twice as
    well as everything above it, which shifts the surviving population DOWN in
    rate (pass median 1.41 Hz vs fail 2.15 Hz) without being a simple
    "removes fast units" story.
    """
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    r = d['rate'].copy()
    r[r <= 0] = np.nan
    lr = np.log10(r)
    bins = np.linspace(np.nanpercentile(lr, 0.2), np.nanpercentile(lr, 99.8), 60)
    ax[0].hist(lr[d['pass']], bins=bins, alpha=0.75, color=PASS_C,
               label=f'pass QC (n={int(d["pass"].sum()):,})')
    ax[0].hist(lr[~d['pass']], bins=bins, alpha=0.65, color=FAIL_C,
               label=f'fail QC (n={int((~d["pass"]).sum()):,})')
    ax[0].axvline(np.log10(0.1), ls='--', color='k', lw=1)
    ax[0].text(np.log10(0.1), ax[0].get_ylim()[1] * 0.95, ' 0.1 Hz cut',
               fontsize=7, va='top')
    ax[0].set_xlabel('log10 firing rate (Hz)')
    ax[0].set_ylabel('units')
    ax[0].legend(fontsize=7)
    ax[0].set_title(f'median rate: pass {np.nanmedian(r[d["pass"]]):.2f} Hz vs '
                    f'fail {np.nanmedian(r[~d["pass"]]):.2f} Hz', fontsize=9)

    ax[1].scatter(lr, np.clip(d['isi'], 0, 2), s=2, alpha=0.15,
                  c=np.where(d['pass'], PASS_C, FAIL_C))
    ax[1].axhline(0.10, ls='--', color='k', lw=1)
    ax[1].text(lr[np.isfinite(lr)].min(), 0.13, ' isi_violations_ratio = 0.10',
               fontsize=7)
    ax[1].axhline(0.5, ls=':', color='0.4', lw=1)
    ax[1].text(lr[np.isfinite(lr)].min(), 0.53,
               ' 0.5 = Poisson, i.e. no refractory period at all', fontsize=7,
               color='0.4')
    ax[1].set_xlabel('log10 firing rate (Hz)')
    ax[1].set_ylabel('ISI violations ratio (clipped at 2)')
    ax[1].set_title('the ISI cut does 93% of the rejecting\n'
                    '(63.3% of all units, vs 7.3% rate and 2.5% amplitude)',
                    fontsize=9)
    fig.suptitle('QC is NOT rate-neutral: the 0.1-1 Hz band survives at 50%, '
                 'every band above 1 Hz at ~27-30%, and <0.1 Hz is removed by '
                 'construction —\nso the surviving population shifts DOWN in '
                 'rate (median 1.41 vs 2.15 Hz). Rate is the confound that '
                 'dissolved v1 Fig-4d, so this enters every downstream control.',
                 fontsize=9, y=1.10)
    _save(fig, 'WP05_qc_rate_effect')


def fig_yield(d):
    """Per-probe yield, and the waveform split WP12 needs."""
    probes = sorted(set(d['probe']))
    frac = [100.0 * d['pass'][d['probe'] == p].mean() for p in probes]
    mk = [d['monkey'][d['probe'] == p][0] for p in probes]
    order = np.argsort(frac)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8),
                           gridspec_kw={'width_ratios': [2, 1]})
    x = np.arange(len(probes))
    ax[0].bar(x, np.array(frac)[order],
              color=['#2b6cb0' if mk[i] == 'S' else '#c05621' for i in order])
    ax[0].axhline(100 - 67, ls='--', color='k', lw=1.2)
    ax[0].text(0.4, 100 - 67 + 2, "paper's 33% kept (all 5 criteria)", fontsize=7.5)
    ax[0].set_xticks([])
    ax[0].set_xlabel(f'{len(probes)} probes, sorted by yield')
    ax[0].set_ylabel('% units passing QC')
    ax[0].set_title('Per-probe QC yield (blue = Monkey S, orange = Monkey Y)',
                    fontsize=9)

    w = d['ptw'][np.isfinite(d['ptw'])]
    ax[1].hist(w, bins=60, color='0.35')
    ax[1].set_xlabel('peak-trough width (ms)')
    ax[1].set_ylabel('units')
    ax[1].set_title('Waveform width — the narrow/broad\nsplit WP12 needs',
                    fontsize=9)
    _save(fig, 'WP05_qc_yield')


def fig_truncation():
    rows = list(csv.DictReader(open(TRUNC)))
    pct = np.array([float(r['pct_pur_lost']) for r in rows])
    lab = [f"{r['sess'].replace('kendra_scrappy_','').replace('Ya_','')} {r['probe']}"
           for r in rows]
    order = np.argsort(-pct)
    keep = order[:20]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.bar(np.arange(len(keep)), pct[keep],
           color=['#c53030' if pct[i] > 0 else '0.7' for i in keep])
    ax.set_xticks(np.arange(len(keep)))
    ax.set_xticklabels([lab[i] for i in keep], rotation=90, fontsize=7)
    ax.set_ylabel('% correct pursuit trials\nwith zero spikes')
    ax.set_title('Recording truncation (Noneman Methods 129-131) is PER PROBE.\n'
                 '14 of 48 probes lose correct trials; 8.3% of all correct '
                 'pursuit trials vs 0.2% of saccade, because pursuit runs '
                 'second.\nThis is the cause of v1\'s "dead recording tail". '
                 'Top 20 probes shown.', fontsize=9)
    _save(fig, 'WP05_recording_truncation')


def main():
    d = load_qc()
    print(f'{len(d["rate"]):,} units')
    fig_rate_effect(d)
    fig_yield(d)
    fig_truncation()


if __name__ == '__main__':
    main()
