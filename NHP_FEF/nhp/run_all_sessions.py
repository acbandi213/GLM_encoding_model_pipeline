"""
run_all_sessions.py
===================
Batch every session in SESSIONS_DIR, per probe, and aggregate to one master
unit table keyed by session + hemisphere.

    python -m nhp.run_all_sessions [--sessions-dir DIR] [--bin-ms 10]

Sessions with a single probe are handled gracefully. A session that fails is
reported and skipped rather than aborting the batch.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time
import traceback

import pandas as pd

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from nhp import config as C              # noqa: E402
from nhp.run_session import run_session, _summarise   # noqa: E402


def find_sessions(sessions_dir=None):
    d = C.SESSIONS_DIR if sessions_dir is None else sessions_dir
    return sorted(glob.glob(os.path.join(d, C.SESSION_GLOB)))


def run_all(sessions_dir=None, bin_ms=None, probes=None, verbose=True):
    files = find_sessions(sessions_dir)
    if not files:
        raise FileNotFoundError(
            f'No sessions matching {C.SESSION_GLOB} in '
            f'{sessions_dir or C.SESSIONS_DIR}')
    print(f'Found {len(files)} session(s):')
    for f in files:
        print('  ', os.path.basename(f))

    tables, failed = [], []
    for f in files:
        t0 = time.time()
        try:
            tables.append(run_session(f, probes=probes, bin_ms=bin_ms,
                                      verbose=verbose))
            print(f'  [OK] {os.path.basename(f)} in {(time.time()-t0)/60:.1f} min')
        except Exception:
            print(f'\n  [FAILED] {os.path.basename(f)}')
            traceback.print_exc()
            failed.append(os.path.basename(f))

    if not tables:
        raise RuntimeError('No sessions succeeded.')

    master = pd.concat(tables, ignore_index=True)
    dest = os.path.join(C.RESULTS_DIR, 'all_sessions_cpi_units.csv')
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    master.to_csv(dest, index=False)

    print(f'\n{"=" * 70}')
    print(f'{len(tables)}/{len(files)} sessions succeeded'
          + (f'  (failed: {failed})' if failed else ''))
    print(f'master table: {len(master)} units -> {dest}')
    for (sess, hemi), g in master.groupby(['session', 'hemisphere']):
        r = g[g['responsive']]
        print(f'  {sess} {hemi}: {len(g):4d} units, {len(r):4d} responsive, '
              f'|CPI| median {r["abs_cpi"].median():.3f}' if len(r)
              else f'  {sess} {hemi}: {len(g):4d} units, 0 responsive')
    _summarise(master)
    return master


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sessions-dir', default=None)
    ap.add_argument('--bin-ms', type=float, default=None)
    ap.add_argument('--probe', type=int, default=None,
                    help='restrict to one probe index (default: all)')
    a = ap.parse_args(argv)
    run_all(a.sessions_dir, bin_ms=a.bin_ms,
            probes=None if a.probe is None else [a.probe])


if __name__ == '__main__':
    main()
