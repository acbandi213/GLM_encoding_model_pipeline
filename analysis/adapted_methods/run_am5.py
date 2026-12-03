"""AM5 — does choice selectivity appear earlier in TD neurons than in TI neurons inside one task?

    python -m analysis.adapted_methods.run_am5 [--smoke] [--overwrite] [--jobs N] [--stage compute|stats|plots|all]

Reads only the shared cache. Checkpoint per session in ~/scratch/adapted_methods/am5/; tables in results/am5/;
figures in figures/key/ (am5_*.png).
"""
import os
import sys

if '--smoke' in sys.argv:
    os.environ['AM_SMOKE'] = '1'

import argparse                                                           # noqa: E402
import time                                                               # noqa: E402

from analysis.adapted_methods.lib import paths as P                       # noqa: E402  (first: pins BLAS threads)
from analysis.adapted_methods.lib import am5 as A                         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true'); ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--jobs', type=int, default=P.N_JOBS)
    ap.add_argument('--stage', choices=('compute', 'stats', 'plots', 'all'), default='all')
    a = ap.parse_args()
    if a.stage in ('compute', 'all'):
        t0 = time.time(); out = A.compute(a.jobs, a.overwrite)
        sec = [o[0]['seconds'] for o in out]
        print(f'compute: {len(out)} sessions in {time.time() - t0:.0f} s (per session: median {sorted(sec)[len(sec) // 2]:.1f} s, max {max(sec):.1f} s)')
    if a.stage in ('stats', 'all'):
        T = A.stats()
        import pandas as pd
        pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 90)
        print(T[['id', 'primary', 'species', 'n', 'mean_a', 'mean_b', 'effect', 'ci_lo', 'ci_hi', 'p', 'frac_sessions']].to_string(index=False))
    if a.stage in ('plots', 'all'):
        from analysis.adapted_methods.lib import plots_am5 as PL
        for k, v in PL.make().items():
            print('figure', k, v)


if __name__ == '__main__':
    main()
