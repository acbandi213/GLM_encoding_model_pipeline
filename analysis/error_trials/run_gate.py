"""Phase 1 gate on the local store (same code path as analysis/ti_td_profile/run_gate.py; tables written here).
    python -m analysis.error_trials.run_gate"""
from __future__ import annotations

import json
import os
import time

from analysis.error_trials.lib import paths as P
from analysis.ti_td_profile.lib import gate, paths as TP

if __name__ == '__main__':
    t0 = time.time(); os.makedirs(P.RESULTS, exist_ok=True)
    TP.RESULTS = P.RESULTS
    R = gate.run(); C = R['compare']; C = C[C.species == 'mouse']
    print(C.round(4).to_string(index=False))
    ok = bool(C.pass_paper_draws.all() and C.pass_50_draws.all()) and R['timings']['rowcheck']['max_abs_diff'] < 1e-9
    print(f'GATE {"PASSED" if ok else "FAILED"} ({time.time() - t0:.0f} s; RSS {P.rss_gb():.2f} GB)')
    json.dump(dict(passed=ok, wall_s=round(time.time() - t0, 1)), open(os.path.join(P.RESULTS, 'gate_summary.json'), 'w'))
