"""
A/B test: does the sustained + signed-velocity design recover pursuit FDE?

v1  (INCLUDE_SUSTAINED=False, INCLUDE_SIGNED_VELOCITY=False) is the design that
produced FDE_pursuit median 0.000 on the full 0136a_lFEF fit.
v1.1 adds a long sustained basis (x direction) covering the pursuit ramp, plus
signed eye velocity vx/vy.

Both are fit on the SAME trial and unit subset so the comparison is paired.

    cd NHP_FEF && python tests/ab_pursuit_design.py [--units 30] [--trial-step 3]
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
from nhp.convert import NHPSessionConverter       # noqa: E402
from nhp.predictors import NHPPredictorBuilder    # noqa: E402
from nhp.train import use_nhp_results_dir         # noqa: E402
import core.session_pipeline as sp                # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--units', type=int, default=30)
    ap.add_argument('--trial-step', type=int, default=3)
    ap.add_argument('--probe', type=int, default=0)
    a = ap.parse_args()

    use_nhp_results_dir()
    mat = glob.glob(os.path.join(_NHP, 'kendra_scrappy_0136a*.mat'))[0]
    cv = NHPSessionConverter(mat, verbose=False)
    full = cv.build(a.probe)
    keys = sorted(full)[::a.trial_step]
    glm = {i: full[k] for i, k in enumerate(keys)}
    ctx = np.array([t['context'] for t in glm.values()])
    print(f'subset: {len(glm)} trials '
          f'({(ctx == C.CTX_SACCADE).sum()} sacc / {(ctx == C.CTX_PURSUIT).sum()} purs), '
          f'{a.units} units\n')

    # Pick the units once, from the v1 stacking, so both arms fit the SAME units.
    dm0, _, pinfo0 = NHPPredictorBuilder(verbose=False, include_sustained=False,
                                         include_signed_velocity=False).build(glm)
    _, Y0, meta, _ = sp.stack_design_matrices(glm, dm0, pinfo0, neural_metric='spikes')
    order = np.argsort(-Y0.sum(axis=0))[:a.units]

    results = {}
    for tag, kw in [('v1', dict(include_sustained=False, include_signed_velocity=False)),
                    ('v1.1', dict())]:
        t0 = time.time()
        dm, _, pinfo = NHPPredictorBuilder(verbose=False, **kw).build(glm)
        X, Y, meta, _ = sp.stack_design_matrices(glm, dm, pinfo, neural_metric='spikes')
        pinfo_s, fgs = sp.prepare_features_for_glm(pinfo)
        print(f'--- {tag}: X {X.shape} ---')
        _, res, _, _ = sp.fit_glm_single_session(
            X, Y[:, order], meta, fgs, pinfo_s,
            mouse_ID=cv.monkey, date=f'AB_{tag}',
            model_dir='AB_results', model_prefix=f'ab_{tag}',
            contexts=[C.CTX_SACCADE, C.CTX_PURSUIT],
            balance_key='trial_type', balance_levels=None,
            context_names=C.CONTEXT_LABEL)
        results[tag] = res
        print(f'    ({(time.time() - t0) / 60:.1f} min)\n')

    print('=' * 68)
    print('A/B RESULT — same trials, same units')
    print('=' * 68)
    print(f'{"":6s} {"FDE_full":>10s} {"FDE_sacc":>10s} {"FDE_purs":>10s} '
          f'{"purs>0.02":>10s} {"|CPI|~1":>9s}')
    for tag in ['v1', 'v1.1']:
        r = results[tag]
        f = np.asarray(r['test_frac_dev'], float)
        s = np.asarray(r['test_frac_dev_per_ctx'][C.CTX_SACCADE], float)
        p = np.asarray(r['test_frac_dev_per_ctx'][C.CTX_PURSUIT], float)
        cpi = (s - p) / (s + p + 1e-8)
        print(f'{tag:6s} {np.median(f):10.4f} {np.median(s):10.4f} {np.median(p):10.4f} '
              f'{int((p > 0.02).sum()):>7d}/{len(p)} {int((np.abs(cpi) > 0.99).sum()):>6d}/{len(p)}')

    p0 = np.asarray(results['v1']['test_frac_dev_per_ctx'][C.CTX_PURSUIT], float)
    p1 = np.asarray(results['v1.1']['test_frac_dev_per_ctx'][C.CTX_PURSUIT], float)
    better = int((p1 > p0 + 1e-6).sum())
    print(f'\npursuit FDE improved for {better}/{len(p0)} units '
          f'(median {np.median(p0):.4f} -> {np.median(p1):.4f})')
    print('VERDICT:', 'design fix RECOVERS pursuit' if np.median(p1) > max(np.median(p0), 0.005)
          else 'design fix does NOT recover pursuit — cause is elsewhere')
    cv.close()


if __name__ == '__main__':
    main()
