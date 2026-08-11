"""
WP0.5 — per-unit quality control, computed ourselves.

The released files carry NO per-unit quality metrics (`protocol.quality_metrics`
stores only the metric names and two settings). But the Noneman manuscript states
all five criteria it applied (Methods lines 167-177), and three of them are
computable from what IS released:

  1. firing_rate           >= 0.1 Hz    <- spike_times + duration       COMPUTABLE
  2. amplitude_cutoff      <= 0.1       <- per-spike `amplitudes`       COMPUTABLE
  3. isi_violations_ratio  <= 0.10      <- per-cluster spike times      COMPUTABLE
  4. nn_hit_rate           >= 0.2       <- needs per-spike PC features  ABSENT
  5. l_ratio               <= 5         <- needs per-spike PC features  ABSENT

(4) and (5) are the ISOLATION metrics, and they matter here more than anywhere
else: cross-contamination between two nearby units manufactures precisely the
correlation the WP8-WP11 coupling analysis measures. We cannot compute them, so
two proxies are REPORTED (never gated on): max off-diagonal template similarity,
and distance to the nearest other unit.

Thresholds are read from THRESHOLDS.json, where they were registered BEFORE any
value here was computed (STANDING_RULES S1.1). Nothing in this file chooses a
threshold.

Also emitted, because WP1 step 3 and WP12 need them and the same read pass gets
them for free: unit depth, and waveform peak-trough width from `sorting.templates`.

    python scripts/wp05_unit_qc.py [--sessions NAME ...]
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time
import traceback

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fef import config as C            # noqa: E402
from fef.io import open_session        # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_CSV = os.path.join(C.RESULTS_DIR, 'WP0.5', 'unit_qc.csv')
OUT_SUMMARY = os.path.join(ROOT, 'results', 'WP0.5_unit_qc_summary.csv')

FS = 30000.0          # sorting.spike_times is in SAMPLES at 30 kHz (verified WP0.5)


def load_thresholds():
    with open(os.path.join(ROOT, 'THRESHOLDS.json')) as fh:
        t = json.load(fh)['unit_qc']
    c = t['criteria']
    return {
        'min_rate_hz': c['firing_rate_hz']['value'],
        'max_amp_cutoff': c['amplitude_cutoff']['value'],
        'max_isi_ratio': c['isi_violations_ratio']['value'],
        'isi_threshold_s': c['isi_violations_ratio']['isi_threshold_ms'] / 1e3,
        'min_isi_s': c['isi_violations_ratio']['min_isi_ms'] / 1e3,
        'sim_flag': t['isolation_proxies']['max_template_similarity']['flag_above'],
        'dist_flag': t['isolation_proxies']['nearest_unit_distance_um']['flag_below'],
    }


def sorting_field(m, field, probe):
    """`sorting.<field>` for one probe, tolerating both storage layouts.

    Two-probe sessions store a (1, 2) cell of object references. The four
    SINGLE-probe Monkey Y sessions store the array plainly, because MATLAB does
    not wrap a scalar cell — dereferencing that raises TypeError. This is the
    same guard `matio.unit_depths()` still needs (see WP0 Result 4).
    """
    d = m._S['sorting'][field]
    if d.dtype == object:
        return np.asarray(m._deref(d[0, probe]))
    if probe != 0:
        raise IndexError(f'sorting.{field} is single-probe but probe={probe}')
    return np.asarray(d)


def isi_violations_ratio(times_s, duration_s, isi_threshold_s, min_isi_s):
    """
    Hill et al. (2011) ratio, as implemented in SpikeInterface.

        violation_time = 2 * n_spikes * (isi_threshold - min_isi)
        ratio = (n_violations / violation_time) / (n_spikes / duration)

    Returns NaN for units with <2 spikes, where the quantity is undefined.
    """
    n = times_s.size
    if n < 2 or duration_s <= 0:
        return np.nan
    isis = np.diff(times_s)
    n_viol = int(np.count_nonzero(isis < isi_threshold_s))
    violation_time = 2.0 * n * (isi_threshold_s - min_isi_s)
    if violation_time <= 0:
        return np.nan
    total_rate = n / duration_s
    if total_rate <= 0:
        return np.nan
    return float((n_viol / violation_time) / total_rate)


def amplitude_cutoff(amps, n_bins=500, smoothing=3.0):
    """
    Estimated fraction of spikes missed by the detection threshold.

    Allen Institute / SpikeInterface method: smooth the amplitude histogram,
    find its peak, walk down the high side to the bin whose density is closest
    to the first bin's, and integrate everything beyond it — that tail mirrors
    the part of the distribution cut off at the low end. Capped at 0.5, which is
    the method's own saturation point (the correct reading of 0.5 is "at least
    half the spikes are missing", not an exact fraction).
    """
    amps = amps[np.isfinite(amps)]
    if amps.size < 10:
        return np.nan
    h, b = np.histogram(amps, bins=n_bins, density=True)
    h = gaussian_filter1d(h, smoothing)
    peak = int(np.argmax(h))
    if peak == 0:
        return 0.0          # peak at the lowest bin -> no visible truncation
    g = int(np.argmin(np.abs(h[peak:] - h[0]))) + peak
    bin_w = float(np.mean(np.diff(b)))
    return float(min(np.sum(h[g:]) * bin_w, 0.5))


def qc_probe(m, probe, TH):
    """Per-unit QC table for one probe."""
    st = sorting_field(m, 'spike_times', probe).ravel() / FS      # seconds
    cl = sorting_field(m, 'spike_clusters', probe).ravel()
    am = sorting_field(m, 'amplitudes', probe).ravel()
    pos = sorting_field(m, 'spike_positions', probe)
    depth = pos[1, :] if pos.shape[0] == 2 else pos[:, 1]

    # Duration: the probe's OWN recording, i.e. its last spike. The behavioural
    # session runs longer on truncated probes and using that span would deflate
    # every firing rate by the truncated fraction — exactly the units the rate
    # criterion is meant to judge.
    duration = float(st[-1] - st[0]) if st.size > 1 else 0.0

    uniq = np.unique(cl)
    order = np.argsort(cl, kind='stable')
    cl_s, st_s, am_s, dp_s = cl[order], st[order], am[order], depth[order]
    edges = np.searchsorted(cl_s, uniq, side='left')
    ends = np.searchsorted(cl_s, uniq, side='right')

    # isolation proxies
    try:
        sim = sorting_field(m, 'similar_templates', probe)
        np.fill_diagonal(sim, np.nan)
        max_sim = np.nanmax(sim, axis=1)
    except Exception:
        max_sim = np.full(uniq.size, np.nan)
    try:
        tmpl = sorting_field(m, 'templates', probe)      # (n_ch, n_samp, n_units)
    except Exception:
        tmpl = None

    med_depth = np.array([np.median(dp_s[a:b]) for a, b in zip(edges, ends)])
    # nearest OTHER unit along the probe
    nd = np.full(uniq.size, np.nan)
    for i, d0 in enumerate(med_depth):
        o = np.abs(med_depth - d0)
        o[i] = np.inf
        nd[i] = float(np.min(o)) if o.size > 1 else np.nan

    rows = []
    for i, (u, a, b) in enumerate(zip(uniq, edges, ends)):
        t = st_s[a:b]
        n = int(b - a)
        rate = n / duration if duration > 0 else np.nan
        isi_r = isi_violations_ratio(t, duration, TH['isi_threshold_s'],
                                     TH['min_isi_s'])
        amp_c = amplitude_cutoff(am_s[a:b])

        ptw = np.nan
        if tmpl is not None and i < tmpl.shape[2]:
            w = tmpl[:, :, i]
            pk_ch = int(np.argmax(np.ptp(w, axis=1)))
            wf = w[pk_ch]
            trough = int(np.argmin(wf))
            peak_after = trough + int(np.argmax(wf[trough:])) if trough < wf.size - 1 else trough
            ptw = (peak_after - trough) / FS * 1e3          # ms

        pass_rate = bool(rate >= TH['min_rate_hz'])
        pass_amp = bool(np.isfinite(amp_c) and amp_c <= TH['max_amp_cutoff'])
        pass_isi = bool(np.isfinite(isi_r) and isi_r <= TH['max_isi_ratio'])
        rows.append(dict(
            unit=int(u), n_spikes=n, duration_s=round(duration, 1),
            firing_rate_hz=rate, isi_violations_ratio=isi_r,
            amplitude_cutoff=amp_c,
            depth_um=float(med_depth[i]),
            peak_trough_ms=float(ptw),
            max_template_similarity=float(max_sim[i]) if i < max_sim.size else np.nan,
            nearest_unit_um=float(nd[i]),
            pass_rate=pass_rate, pass_amp_cutoff=pass_amp, pass_isi=pass_isi,
            pass_qc=bool(pass_rate and pass_amp and pass_isi),
            flag_similar=bool(np.isfinite(max_sim[i]) and max_sim[i] > TH['sim_flag'])
            if i < max_sim.size else False,
            flag_close=bool(np.isfinite(nd[i]) and nd[i] < TH['dist_flag']),
        ))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sessions', nargs='*', default=None)
    args = ap.parse_args()
    TH = load_thresholds()
    print('thresholds (from THRESHOLDS.json, pre-registered):')
    for k, v in TH.items():
        print(f'   {k} = {v}')

    paths = sorted(glob.glob(os.path.join(C.SESSIONS_DIR, C.SESSION_GLOB)))
    if args.sessions:
        paths = [p for p in paths
                 if any(s in os.path.basename(p) for s in args.sessions)]

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    os.makedirs(os.path.dirname(OUT_SUMMARY), exist_ok=True)
    fields = ['session', 'monkey', 'probe', 'unit', 'n_spikes', 'duration_s',
              'firing_rate_hz', 'isi_violations_ratio', 'amplitude_cutoff',
              'depth_um', 'peak_trough_ms', 'max_template_similarity',
              'nearest_unit_um', 'pass_rate', 'pass_amp_cutoff', 'pass_isi',
              'pass_qc', 'flag_similar', 'flag_close']
    summary, failures = [], []

    with open(OUT_CSV, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for k, path in enumerate(paths, 1):
            name = os.path.basename(path)
            t0 = time.time()
            try:
                with open_session(path) as m:
                    mk = 'S' if m.monkey == 'scrappy' else 'Y'
                    for pi, lab in enumerate(m.probe_labels):
                        rows = qc_probe(m, pi, TH)
                        for r in rows:
                            r.update(session=m.sess_name, monkey=mk, probe=lab)
                            w.writerow(r)
                        n = len(rows)
                        npass = sum(r['pass_qc'] for r in rows)
                        fr = [r for r in rows if not r['pass_rate']]
                        fa = [r for r in rows if not r['pass_amp_cutoff']]
                        fi = [r for r in rows if not r['pass_isi']]
                        summary.append(dict(
                            session=m.sess_name, monkey=mk, probe=lab,
                            n_units=n, n_pass=npass,
                            pct_pass=round(100.0 * npass / max(n, 1), 1),
                            fail_rate=len(fr), fail_amp=len(fa), fail_isi=len(fi),
                            duration_s=rows[0]['duration_s'] if rows else 0,
                            n_flag_similar=sum(r['flag_similar'] for r in rows),
                            n_flag_close=sum(r['flag_close'] for r in rows)))
                        print(f'[{k:2d}/{len(paths)}] {m.sess_name:22s} {lab:5s} '
                              f'{npass:5d}/{n:<5d} pass ({100*npass/max(n,1):5.1f}%)  '
                              f'fail: rate {len(fr):4d} amp {len(fa):4d} '
                              f'isi {len(fi):4d}   ({time.time()-t0:.0f}s)')
            except Exception as exc:                             # noqa: BLE001
                failures.append(f'{name}: {type(exc).__name__}: {exc}')
                print(f'[{k:2d}/{len(paths)}] {name} FAILED {exc}')
                traceback.print_exc()

    with open(OUT_SUMMARY, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    tot = sum(s['n_units'] for s in summary)
    keep = sum(s['n_pass'] for s in summary)
    print(f'\n-- WP0.5 QC ------------------------------------------------')
    print(f'units  : {tot:,} -> {keep:,} pass  '
          f'({100*keep/max(tot,1):.1f}% kept, {100-100*keep/max(tot,1):.1f}% rejected)')
    print(f"  paper's own rejection rate, all 5 criteria: 67% (35,190 -> 11,411)")
    for mk in ('S', 'Y'):
        s = [x for x in summary if x['monkey'] == mk]
        if s:
            t_, k_ = sum(x['n_units'] for x in s), sum(x['n_pass'] for x in s)
            print(f'  monkey {mk}: {t_:,} -> {k_:,} ({100*k_/max(t_,1):.1f}% kept) '
                  f'over {len(s)} probes')
    print(f'failures: {len(failures)}')
    for f in failures:
        print('  ' + f)
    print(f'wrote {OUT_CSV}\nwrote {OUT_SUMMARY}')


if __name__ == '__main__':
    main()
