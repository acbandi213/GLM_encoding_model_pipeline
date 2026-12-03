"""
Bin-size sweep: is 10 ms simply too fine for a Poisson spike GLM here?

At 10 ms, ~95% of bins are empty (mean rate 5.1 Hz => 0.051 spikes/bin), so the
Poisson deviance a model can explain is intrinsically small and FDE is pushed
toward 0 regardless of how good the design is. Coarser bins raise the counts per
bin and should raise FDE — at the cost of temporal resolution.

This is the lever to pull if the v1.1 design fix alone does not lift enough units
above the per-task FDE floor. It is a DIFFERENT question from the design fix, so
it is measured separately, on the same trials and units, with the v1.1 design
held fixed.

    cd NHP_FEF && python tests/bin_size_sweep.py [--bins 10 25 50] [--units 25]
"""

import argparse
import glob
import os
import sys
import time

import numpy as np

_NHP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _NHP)

from nhp import config as C                       # noqa: E402
from nhp import cpi                               # noqa: E402
from nhp.convert import NHPSessionConverter       # noqa: E402
from nhp.predictors import NHPPredictorBuilder    # noqa: E402
from nhp.train import use_nhp_results_dir         # noqa: E402
import core.session_pipeline as sp                # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bins', type=float, nargs='+', default=[10, 25, 50])
    ap.add_argument('--units', type=int, default=25)
    ap.add_argument('--trial-step', type=int, default=3)
    ap.add_argument('--probe', type=int, default=0)
    a = ap.parse_args()

    use_nhp_results_dir()
    mat = glob.glob(os.path.join(_NHP, 'kendra_scrappy_0136a*.mat'))[0]
    rows = []

    for bin_ms in a.bins:
        t0 = time.time()
        cv = NHPSessionConverter(mat, bin_ms=bin_ms, verbose=False)
        full = cv.build(a.probe)
        keys = sorted(full)[::a.trial_step]
        glm = {i: full[k] for i, k in enumerate(keys)}

        dm, _, pinfo = NHPPredictorBuilder(bin_ms=bin_ms, verbose=False).build(glm)
        X, Y, meta, _ = sp.stack_design_matrices(glm, dm, pinfo, neural_metric='spikes')
        pinfo_s, fgs = sp.prepare_features_for_glm(pinfo)

        order = np.argsort(-Y.sum(axis=0))[:a.units]
        frac_zero = float((Y[:, order] == 0).mean())
        per_bin = float(Y[:, order].mean())
        print(f'--- bin {bin_ms:.0f} ms: X {X.shape}, {cv.n_bins} bins/trial, '
              f'{frac_zero * 100:.1f}% empty bins, {per_bin:.3f} spikes/bin ---')

        _, res, _, _ = sp.fit_glm_single_session(
            X, Y[:, order], meta, fgs, pinfo_s,
            mouse_ID=cv.monkey, date=f'SWEEP_{int(bin_ms)}ms',
            model_dir='SWEEP_results', model_prefix=f'sweep{int(bin_ms)}',
            contexts=[C.CTX_SACCADE, C.CTX_PURSUIT],
            balance_key='trial_type', balance_levels=None,
            context_names=C.CONTEXT_LABEL)

        s, p, _ = cpi.cpi_from_results(res)
        f = np.asarray(res['test_frac_dev'], float)
        cls = cpi.classify(f, s, p)
        rows.append(dict(bin_ms=bin_ms, n_bins=cv.n_bins, frac_zero=frac_zero,
                         per_bin=per_bin, fde_full=np.median(f),
                         fde_sac=np.median(s), fde_pur=np.median(p),
                         n_credible=int(cls['credible'].sum()),
                         n_gate=int(cls['responsive'].sum())))
        cv.close()
        print(f'    ({(time.time() - t0) / 60:.1f} min)\n')

    print('=' * 78)
    print(f'BIN-SIZE SWEEP — same trials/units, v1.1 design, n={a.units} units')
    print('=' * 78)
    print(f'{"bin":>5} {"bins":>5} {"empty%":>7} {"spk/bin":>8} {"FDE_full":>9} '
          f'{"FDE_sac":>8} {"FDE_pur":>8} {"credible":>9} {"gated":>6}')
    for r in rows:
        print(f'{r["bin_ms"]:5.0f} {r["n_bins"]:5d} {100 * r["frac_zero"]:6.1f}% '
              f'{r["per_bin"]:8.3f} {r["fde_full"]:9.4f} {r["fde_sac"]:8.4f} '
              f'{r["fde_pur"]:8.4f} {r["n_credible"]:6d}/{a.units} '
              f'{r["n_gate"]:3d}/{a.units}')
    best = max(rows, key=lambda r: r['n_credible'])
    print(f'\nMost units with per-task signal in BOTH tasks: {best["bin_ms"]:.0f} ms '
          f'({best["n_credible"]}/{a.units})')


if __name__ == '__main__':
    main()
