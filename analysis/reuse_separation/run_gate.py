"""Phase 1 gate: reproduce the Fig. 4 three-point numbers with the code paths used by Q1-Q5.

    python -m analysis.reuse_separation.run_gate
"""
from __future__ import annotations

import json
import os
import time

from analysis.reuse_separation.lib import data, gate, paths as P

if __name__ == '__main__':
    t0 = time.time()
    if not os.path.exists(os.path.join(data.SESS_DIR, 'order.json')):
        data.build_store()
    R = gate.run()
    print('\n── reproduction (audited vs the notebook code vs this analysis\' code path) ──')
    print(R['compare'].round(4).to_string(index=False))
    print('\n── decoder validation (batched rule vs cd_decode, identical balanced trials) ──')
    print(R['validation'].round(5).to_string(index=False))
    C = R['compare']
    ok = bool(C.pass_paper_draws.all()) and R['timings']['rowcheck']['n_unmatched'] == 0 and R['timings']['rowcheck']['max_abs_diff'] < 1e-9 \
        and bool((R['validation'].max_abs_diff_across < 1e-9).all()) and bool((R['validation'].within_diff.abs() <= 0.005).all())
    print(f'\nrow check (new path with the notebook draws vs the notebook rows): {R["timings"]["rowcheck"]}')
    print(f'50-draw path outside +-{gate.TOL}: ' + ('none' if C.pass_50_draws.all() else '; '.join(
        f'{r.species} {r.quantity} {r.new_path_50_draws:.4f} vs {r.audited}' for r in C[~C.pass_50_draws].itertuples())))
    print(f'\nGATE {"PASSED" if ok else "FAILED"}   ({time.time() - t0:.0f} s; timings {R["timings"]})')
    with open(os.path.join(P.RESULTS, 'gate_summary.json'), 'w') as fh:
        json.dump(dict(passed=ok, timings=R['timings'], tolerance=gate.TOL, n_draws=P.N_DRAWS,
                       source_hash=data.meta()['source_hash']), fh, indent=1)
