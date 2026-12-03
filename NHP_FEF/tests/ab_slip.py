"""
Ablation: does a pursuit sensory-drive group earn its place, given it is
collinear with eye velocity?

Three designs, same trials/units, held-out FDE split by task:
  eye_only       eye_velocity, no target/slip
  eye+slip       eye_velocity + retinal_slip        (slip = target - eye)
  eye+target     eye_velocity + target_velocity

{eye, target, slip} span the same space (any two give the third), so eye+slip
and eye+target have the same LINEAR span; they differ only in collinearity and,
under the group lasso, in which basis expresses a slip- vs target-tuned neuron
cheaply. The question is purely empirical: does EITHER lift FDE_pursuit over
eye_only? If not, drop the group (parsimony); if one does, keep that one.

    cd NHP_FEF && python tests/ab_slip.py [--units 40] [--trial-step 2]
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

ARMS = [
    ('eye_only',   dict(include_retinal_slip=False, include_target_velocity=False)),
    ('eye+slip',   dict(include_retinal_slip=True,  include_target_velocity=False)),
    ('eye+target', dict(include_retinal_slip=False, include_target_velocity=True)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--units', type=int, default=40)
    ap.add_argument('--trial-step', type=int, default=2)
    ap.add_argument('--bin-ms', type=float, default=25.0)
    ap.add_argument('--probe', type=int, default=0)
    a = ap.parse_args()

    use_nhp_results_dir()
    mat = glob.glob(os.path.join(_NHP, 'kendra_scrappy_0136a*.mat'))[0]
    cv = NHPSessionConverter(mat, bin_ms=a.bin_ms, verbose=False)
    full = cv.build(a.probe)
    keys = sorted(full)[::a.trial_step]
    glm = {i: full[k] for i, k in enumerate(keys)}
    ctx = np.array([t['context'] for t in glm.values()])
    print(f'subset: {len(glm)} trials ({(ctx == 1).sum()} sac / {(ctx == 2).sum()} pur), '
          f'{a.units} units, {a.bin_ms:.0f} ms bins\n')

    dm0, _, p0 = NHPPredictorBuilder(bin_ms=a.bin_ms, verbose=False, **ARMS[0][1]).build(glm)
    _, Y0, _, _ = sp.stack_design_matrices(glm, dm0, p0, neural_metric='spikes')
    order = np.argsort(-Y0.sum(axis=0))[:a.units]

    out = {}
    for tag, kw in ARMS:
        t0 = time.time()
        dm, _, pinfo = NHPPredictorBuilder(bin_ms=a.bin_ms, verbose=False, **kw).build(glm)
        X, Y, meta, _ = sp.stack_design_matrices(glm, dm, pinfo, neural_metric='spikes')
        ps, fgs = sp.prepare_features_for_glm(pinfo)
        _, res, _, _ = sp.fit_glm_single_session(
            X, Y[:, order], meta, fgs, ps,
            mouse_ID=cv.monkey, date=f'ABslip_{tag}',
            model_dir='ABslip_results', model_prefix=f'abslip_{tag}',
            contexts=[C.CTX_SACCADE, C.CTX_PURSUIT],
            balance_key='trial_type', balance_levels=None,
            context_names=C.CONTEXT_LABEL)
        out[tag] = res
        print(f'  {tag:11s} {X.shape[1]:3d} cols  ({(time.time() - t0) / 60:.1f} min)')

    print('\n' + '=' * 60)
    print('ABLATION — does a sensory-drive group lift FDE_pursuit?')
    print('=' * 60)
    print(f'{"arm":11s} {"FDE_pur":>9} {"FDE_sac":>9} {"pur>.02":>8}')
    base = None
    for tag, _ in ARMS:
        r = out[tag]
        s, p, _ = cpi.cpi_from_results(r)
        row = f'{tag:11s} {np.median(p):9.4f} {np.median(s):9.4f} {int((p > 0.02).sum()):6d}/{len(p)}'
        if tag == 'eye_only':
            base = np.median(p)
        else:
            row += f'   dFDE_pur {np.median(p) - base:+.4f}'
        print(row)

    # per-unit: does slip/target help the units it should (real pursuit cells)?
    _, p_eye, _ = cpi.cpi_from_results(out['eye_only'])
    for tag in ['eye+slip', 'eye+target']:
        _, p_x, _ = cpi.cpi_from_results(out[tag])
        better = int((p_x > p_eye + 1e-4).sum())
        print(f'\n{tag}: pursuit FDE improved for {better}/{len(p_eye)} units '
              f'(median {base:.4f} -> {np.median(p_x):.4f})')
    print('\nVERDICT: keep a sensory-drive group only if it clearly lifts FDE_pursuit; '
          'else drop for parsimony.')
    cv.close()


if __name__ == '__main__':
    main()
