"""Phase 2 — build the shared cache once: ~/scratch/adapted_methods/cache/<species>_<session>.npz.

    python -m analysis.adapted_methods.run_cache [--species mouse fef] [--sessions SID ...] [--overwrite] [--jobs 8]

Mouse sessions are read from the whole-trial files on the server (gunzip + unpickle, up to ~4 GB RAM each); FEF sessions
from the raw spike files (HDF5). Both are I/O bound, so the default is 8 workers. Each builder checks itself against the
pipeline's matrices (FEF: exact equality, the run aborts on a mismatch; mouse: correlation of the rebuilt decode-window
response, written to results/cache_build.csv).
"""
from __future__ import annotations

import argparse
import time

from analysis.adapted_methods.lib import paths as P                         # first: pins BLAS threads, sets the store
import pandas as pd                                                         # noqa: E402
from joblib import Parallel, delayed                                        # noqa: E402

from analysis.adapted_methods.lib import cache_fef, cache_mouse             # noqa: E402


def _job(tag, sid, overwrite):
    try:
        r = (cache_mouse if tag == 'mouse' else cache_fef).build(sid, overwrite=overwrite)
        return dict(tag=tag, **r)
    except Exception as exc:                                                # noqa: BLE001
        return dict(tag=tag, sid=sid, error=f'{type(exc).__name__}: {exc}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--species', nargs='*', default=['fef', 'mouse'])
    ap.add_argument('--sessions', nargs='*', default=None)
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    jobs = [(t, s) for t in a.species for s in P.RSD.sessions(t) if a.sessions is None or s in a.sessions]
    t0 = time.time()
    out = Parallel(n_jobs=min(a.jobs, len(jobs)), backend='loky', verbose=5)(delayed(_job)(t, s, a.overwrite) for t, s in jobs)
    T = pd.DataFrame(out)
    built = T[~T.get('skipped', False).fillna(False).astype(bool)] if 'skipped' in T else T
    f = P.results('cache_build.csv')
    if len(built):
        old = pd.read_csv(f) if __import__('os').path.exists(f) else pd.DataFrame()
        if len(old):
            old = old[~old.set_index(['tag', 'sid']).index.isin(built.set_index(['tag', 'sid']).index)]
        pd.concat([old, built], ignore_index=True).to_csv(f, index=False)
    print(T.drop(columns=[c for c in ('skipped',) if c in T]).to_string(index=False))
    print(f'\n{len(jobs)} sessions, wall {time.time() - t0:.0f} s; errors: {int(T.error.notna().sum()) if "error" in T else 0}')


if __name__ == '__main__':
    main()
