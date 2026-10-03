"""Phase 1 gate: reproduce the Fig. 4 three-point numbers on the laptop store, one session at a time.

    python -m analysis.ti_td_profile.run_gate
"""
from __future__ import annotations

import json
import os
import time

from analysis.ti_td_profile.lib import paths as P, gate
from analysis.reuse_separation.lib import data as RSD, gate as RSG

if __name__ == '__main__':
    t0 = time.time()
    R = gate.run()
    C, V, T = R['compare'], R['validation'], R['timings']
    print('\n── reproduction (audited vs the notebook code vs the session engine) ──')
    print(C.round(4).to_string(index=False))
    print('\n── decoder validation (batched rule vs cd_decode, identical balanced trials) ──')
    print(V.round(5).to_string(index=False))
    ok = bool(C.pass_paper_draws.all()) and T['rowcheck']['n_unmatched'] == 0 and T['rowcheck']['max_abs_diff'] < 1e-9 \
        and bool((V.max_abs_diff_across < 1e-9).all()) and bool((V.within_diff.abs() <= 0.005).all())
    print(f'\nrow check (engine with the notebook draws vs the notebook rows): {T["rowcheck"]}')
    print(f'50-draw path outside +-{RSG.TOL}: ' + ('none' if C.pass_50_draws.all() else '; '.join(
        f'{r.species} {r.quantity} {r.new_path_50_draws:.4f} vs {r.audited}' for r in C[~C.pass_50_draws].itertuples())))
    print(f'\nGATE {"PASSED" if ok else "FAILED"}   ({time.time() - t0:.0f} s; RSS {P.rss_gb():.2f} GB)')
    with open(os.path.join(P.RESULTS, 'gate_summary.json'), 'w') as fh:
        json.dump(dict(passed=ok, timings=T, tolerance=RSG.TOL, wall_s=round(time.time() - t0, 1),
                       source_hash=RSD.meta()['source_hash']), fh, indent=1)
