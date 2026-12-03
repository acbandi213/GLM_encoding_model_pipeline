"""
run_session.py
==============
Run one session .mat end to end: convert -> GLM -> saccade-vs-pursuit CPI table.

    python -m nhp.run_session <session.mat> [--probe 0] [--bin-ms 10]

Each probe is fit as its own population (the paper treats one probe as one
recording, and the deferred v2 coupling is within-probe), so results land in
    results/{monkey}/{sess}_{probe_label}/
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import pandas as pd

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from nhp import config as C            # noqa: E402
from nhp import cpi                    # noqa: E402
from nhp.train import NHPGLMRunner     # noqa: E402


def run_session(mat_path=None, probes=None, bin_ms=None, win_pre=None, win_post=None,
                model_dir='GLM_cpi_results', model_prefix='glm_cpi',
                verbose=True, runner=None):
    """
    Run every requested probe of one session; return the concatenated table.

    Pass an already-open `runner` (an ``NHPGLMRunner``) to reuse a single HDF5
    load across pipeline stages; it is then left open for the caller to close.
    Otherwise a runner is built from `mat_path` and closed here.
    """
    own_runner = runner is None
    if own_runner:
        runner = NHPGLMRunner(mat_path, bin_ms=bin_ms, win_pre=win_pre,
                              win_post=win_post, verbose=verbose)
    # Read the identifiers up front: they come from the open HDF5 file, and the
    # aggregate path below runs AFTER the file has been closed.
    monkey, sess_number = runner.conv.monkey, runner.conv.sess_number
    try:
        if probes is None:
            probes = list(range(len(runner.conv.probe_labels)))
        tables = []
        for p in probes:
            t0 = time.time()
            print(f'\n{"=" * 70}\nPROBE {p} ({runner.conv.probe_labels[p]})\n{"=" * 70}')
            table, _, _ = runner.run_probe(p, model_dir=model_dir,
                                           model_prefix=model_prefix)
            print(f'  probe {p} done in {(time.time() - t0) / 60:.1f} min')
            tables.append(table)
    finally:
        if own_runner:
            runner.close()

    out = pd.concat(tables, ignore_index=True)
    dest = os.path.join(C.RESULTS_DIR, monkey, f'{sess_number}_cpi_units.csv')
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    out.to_csv(dest, index=False)
    print(f'\n✓ session table ({len(out)} units) -> {dest}')
    _summarise(out)

    # Reproduce the mouse CPI figure (panel d) for saccade-vs-pursuit. Wrapped so
    # a plotting failure never loses the fitted tables above.
    try:
        from nhp import plot_cpi
        fig_out = os.path.join(_HERE, 'figures', f'cpi_distribution_{sess_number}')
        hemis = ', '.join(sorted(out['hemisphere'].unique()))
        plot_cpi.make_figure(out, out=fig_out,
                             title=f'FEF saccade-vs-pursuit CPI  ({sess_number}: {hemis})')
    except Exception as e:                              # noqa: BLE001
        print(f'  (CPI figure skipped: {e})')
    return out


def _summarise(t, label=''):
    """CI/Int/CD breakdown vs the mouse PPC reference, with the artifact guard."""
    cpi.summarise(t, label)
    if not t['responsive'].any():
        # An absolute FDE cut tuned on smoothed calcium can select nothing on
        # raw spike counts; show the percentile-matched cut so the comparison
        # is informative rather than empty.
        cpi.suggest_threshold(t['FDE_full'].to_numpy())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mat_path')
    ap.add_argument('--probe', type=int, default=None,
                    help='probe index; omit to run all probes')
    ap.add_argument('--bin-ms', type=float, default=None)
    ap.add_argument('--win-pre', type=float, default=None)
    ap.add_argument('--win-post', type=float, default=None)
    ap.add_argument('--model-dir', default='GLM_cpi_results')
    ap.add_argument('--model-prefix', default='glm_cpi')
    a = ap.parse_args(argv)
    run_session(a.mat_path,
                probes=None if a.probe is None else [a.probe],
                bin_ms=a.bin_ms, win_pre=a.win_pre, win_post=a.win_post,
                model_dir=a.model_dir, model_prefix=a.model_prefix)


if __name__ == '__main__':
    main()
