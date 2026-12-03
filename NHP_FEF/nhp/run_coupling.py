"""
Run the functional-coupling readout on a session and test the |CPI|-vs-gain
slope — the mouse §2.2 analysis ported to FEF.

    cd NHP_FEF && python -m nhp.run_coupling <file.mat> [--probes 0 1]
                     [--seeds 0] [--bin-ms 25]

One seed first is the intended workflow: if the raw slope is ~0 or dies under
rate control, multi-seed is moot; if it is a clear negative, sweep more seeds.
Per-neuron tables are written to results/<monkey>/<probe>/coupling_s<seed>.csv
and a pooled slope summary is printed.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

_NHP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _NHP not in sys.path:
    sys.path.insert(0, _NHP)

from nhp import config as C                              # noqa: E402
from nhp import coupling as cp                           # noqa: E402
from nhp.train import NHPGLMRunner, use_nhp_results_dir  # noqa: E402


def run_coupling_session(mat=None, probes=None, seeds=(0,), bin_ms=25.0,
                         skip_existing=False, runner=None, report=True,
                         verbose=True):
    """
    Fit the coupling readout for one session over ``probes`` × ``seeds``.

    Writes one ``coupling_s{seed}.csv`` per probe directory and a session-level
    ``{sess}_coupling.csv`` master; returns the master DataFrame.

    Parameters
    ----------
    mat : str or None       session .mat path (required when `runner` is None).
    runner : NHPGLMRunner or None
        Reuse an already-open runner (shares one HDF5 load across pipeline
        stages); left open for the caller. If None, one is built and closed here.
    skip_existing : bool    reuse an existing ``coupling_s{seed}.csv`` for a
                            (probe, seed) instead of refitting — resume support.
    report : bool           print per-(probe,seed) and pooled slope reports.
    """
    own_runner = runner is None
    if own_runner:
        use_nhp_results_dir()
        mat_path = mat if os.path.isabs(mat) else os.path.join(_NHP, mat)
        runner = NHPGLMRunner(mat_path, bin_ms=bin_ms, verbose=verbose)
    # Read identifiers up front: the master-table write runs AFTER the HDF5 file
    # is closed in the finally block, so runner.conv is unusable there.
    monkey, sess_number = runner.conv.monkey, runner.conv.sess_number
    if probes is None:
        probes = list(range(len(runner.conv.probe_labels)))

    all_rows = []
    try:
        for p in probes:
            hemi = runner.conv.probe_labels[p]
            date = C.probe_date_key(sess_number, hemi)
            for seed in seeds:
                dest = os.path.join(C.RESULTS_DIR, monkey, date,
                                    f'coupling_s{seed}.csv')
                if skip_existing and os.path.exists(dest):
                    print(f'  [skip] {hemi} seed {seed} (exists) -> {dest}')
                    all_rows.append(pd.read_csv(dest))
                    continue
                print(f'\n{"=" * 70}\nPROBE {p} ({hemi})  seed {seed}\n{"=" * 70}')
                tbl = cp.run_coupling(runner, p, seed=seed, verbose=verbose)
                tbl.insert(0, 'hemisphere', hemi)
                tbl.insert(0, 'seed', seed)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                tbl.to_csv(dest, index=False)
                print(f'  -> {dest}')
                if report:
                    cp.slope_report(tbl, label=f'{hemi} seed {seed}')
                all_rows.append(tbl)
    finally:
        if own_runner:
            runner.close()

    master = pd.concat(all_rows, ignore_index=True)
    dest = os.path.join(C.RESULTS_DIR, monkey, f'{sess_number}_coupling.csv')
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    master.to_csv(dest, index=False)
    print(f'\nmaster -> {dest}  ({len(master)} rows)')

    if report:
        # Pooled across probes, per seed, then the multi-seed slope distribution.
        print(f'\n{"#" * 70}\nPOOLED (both probes)\n{"#" * 70}')
        slopes_raw, slopes_partial = [], []
        for seed in seeds:
            s = cp.slope_report(master[master['seed'] == seed],
                                label=f'both probes, seed {seed}')
            if 'r_raw' in s:
                slopes_raw.append(s['r_raw'])
                slopes_partial.append(s['r_partial_rate'])
        if len(slopes_raw) > 1:
            print(f'\nMULTI-SEED slope distribution (n={len(slopes_raw)} seeds):')
            print(f'  raw     r: mean {np.mean(slopes_raw):+.3f}  '
                  f'sd {np.std(slopes_raw):.3f}  range [{min(slopes_raw):+.3f},'
                  f'{max(slopes_raw):+.3f}]')
            print(f'  partial r: mean {np.mean(slopes_partial):+.3f}  '
                  f'sd {np.std(slopes_partial):.3f}')
            print('  (mouse PPC ~ -0.27; sign-stable across seeds => real)')
    return master


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('mat')
    ap.add_argument('--probes', type=int, nargs='+', default=None)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--bin-ms', type=float, default=25.0)
    ap.add_argument('--skip-existing', action='store_true')
    a = ap.parse_args(argv)
    run_coupling_session(a.mat, probes=a.probes, seeds=a.seeds, bin_ms=a.bin_ms,
                         skip_existing=a.skip_existing)


if __name__ == '__main__':
    main()
