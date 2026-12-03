"""
A/B: do catch-up saccade kernels + lagged eye kinematics close the
saccade-vs-pursuit fit asymmetry?

The asymmetry is what makes CPI uninterpretable. At 25 ms with the v1.1 design
the model fits saccade 2.2x better than pursuit among gated units, and the
apparent CPI tracks that ratio rather than any property of the neurons.

Two structural gaps were identified:
  1. ~4.3 catch-up saccades per pursuit trial had NO predictor (100% of trials).
  2. Eye kinematics entered instantaneously, with no temporal basis, so activity
     could not lead or lag the eye signal.

Arms (same trials, same units, 25 ms bins):
  v1.1  neither
  v1.2  both

The headline number is FDE_sac / FDE_pur — closer to 1.0 is better, regardless
of whether the absolute FDEs rise.

    cd NHP_FEF && python tests/ab_catchup_lags.py [--units 30] [--trial-step 3]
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
    ('v1.1', dict(include_catchup=False, include_eye_lags=False)),
    ('v1.2', dict(include_catchup=True, include_eye_lags=True)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--units', type=int, default=30)
    ap.add_argument('--trial-step', type=int, default=3)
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
    ncu = np.array([len(t['events']['catchup_saccades']) for t in glm.values()])
    print(f'subset: {len(glm)} trials ({(ctx == 1).sum()} sacc / {(ctx == 2).sum()} purs), '
          f'{a.units} units, {a.bin_ms:.0f} ms bins')
    print(f'catch-up saccades/trial: saccade {ncu[ctx == 1].mean():.2f} | '
          f'pursuit {ncu[ctx == 2].mean():.2f}\n')

    dm0, _, pinfo0 = NHPPredictorBuilder(bin_ms=a.bin_ms, verbose=False,
                                         **ARMS[0][1]).build(glm)
    _, Y0, _, _ = sp.stack_design_matrices(glm, dm0, pinfo0, neural_metric='spikes')
    order = np.argsort(-Y0.sum(axis=0))[:a.units]

    out = {}
    for tag, kw in ARMS:
        t0 = time.time()
        dm, _, pinfo = NHPPredictorBuilder(bin_ms=a.bin_ms, verbose=False, **kw).build(glm)
        X, Y, meta, _ = sp.stack_design_matrices(glm, dm, pinfo, neural_metric='spikes')
        pinfo_s, fgs = sp.prepare_features_for_glm(pinfo)
        print(f'--- {tag}: X {X.shape} ---')
        _, res, _, _ = sp.fit_glm_single_session(
            X, Y[:, order], meta, fgs, pinfo_s,
            mouse_ID=cv.monkey, date=f'ABCU_{tag}',
            model_dir='ABCU_results', model_prefix=f'abcu_{tag}',
            contexts=[C.CTX_SACCADE, C.CTX_PURSUIT],
            balance_key='trial_type', balance_levels=None,
            context_names=C.CONTEXT_LABEL)
        out[tag] = res
        print(f'    ({(time.time() - t0) / 60:.1f} min)\n')

    print('=' * 74)
    print('A/B — catch-up saccades + eye lags (same trials, same units)')
    print('=' * 74)
    print(f'{"":6} {"FDE_full":>9} {"FDE_sac":>9} {"FDE_pur":>9} {"sac/pur":>8} '
          f'{"both>.02":>9} {"gated":>6}')
    for tag, _ in ARMS:
        r = out[tag]
        s, p, _ = cpi.cpi_from_results(r)
        f = np.asarray(r['test_frac_dev'], float)
        cls = cpi.classify(f, s, p)
        ratio = (np.median(s) / np.median(p)) if np.median(p) > 0 else np.inf
        print(f'{tag:6} {np.median(f):9.4f} {np.median(s):9.4f} {np.median(p):9.4f} '
              f'{ratio:8.2f} {int(cls["credible"].sum()):6d}/{a.units} '
              f'{int(cls["responsive"].sum()):3d}/{a.units}')

    s0, p0, _ = cpi.cpi_from_results(out['v1.1'])
    s1, p1, _ = cpi.cpi_from_results(out['v1.2'])
    print(f'\npursuit FDE improved for {int((p1 > p0 + 1e-6).sum())}/{a.units} units')
    print(f'saccade FDE improved for {int((s1 > s0 + 1e-6).sum())}/{a.units} units')
    r0 = np.median(s0) / np.median(p0) if np.median(p0) > 0 else np.inf
    r1 = np.median(s1) / np.median(p1) if np.median(p1) > 0 else np.inf
    print(f'\nASYMMETRY  {r0:.2f}x -> {r1:.2f}x   '
          f'({"CLOSED" if r1 < r0 else "NOT closed"})')
    cv.close()


if __name__ == '__main__':
    main()
