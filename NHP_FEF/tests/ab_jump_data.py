"""
Ablation: does INCLUDING the forward-step pursuit trials improve the pursuit
fit?

Distinct from `ab_predictors.py`, which holds the data fixed and varies the
design. Here the DESIGN is fixed and the DATA changes: `PURSUIT_JUMP_KEEP = -1`
keeps backward steps only (the paper's protocol, ~340 usable pursuit trials on
0136a after the dead-trial gate) while `None` keeps both (~677).

The handoff's standing conclusion was that pursuit is shot-noise-limited rather
than predictor-limited. If that is right, doubling the pursuit trials should
lift held-out FDE_pursuit by reducing estimation noise — and it is the largest
data lever available, since half the correct pursuit trials were being discarded.

Three arms:
  bwd_only        jump=-1 only, base design            (the previous pipeline)
  both            jump=+-1, base design                (data change alone)
  both+design     jump=+-1, step_direction + jump      (data change + the
                                                        predictors it requires)

The third arm matters because pooling both step directions without
`step_direction` leaves the target-locked direction columns fitting stimuli on
opposite sides of the fovea — so the data change and those two groups are one
package, not three independent choices.

Test sets necessarily differ between arms (each uses all the data it has), which
is the honest comparison for "does more data help"; per-unit win rates are
reported alongside the medians for that reason.

    cd NHP_FEF && python tests/ab_jump_data.py [--units 50] [--session 0136a]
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
    ('bwd_only',    -1,   dict()),
    ('both',        None, dict()),
    ('both+design', None, dict(include_step_direction=True, include_jump=True)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--units', type=int, default=50)
    ap.add_argument('--trial-step', type=int, default=1)
    ap.add_argument('--bin-ms', type=float, default=40.0)
    ap.add_argument('--probe', type=int, default=0)
    ap.add_argument('--session', default='0136a')
    a = ap.parse_args()

    use_nhp_results_dir()
    mat = sorted(glob.glob(os.path.join(C.SESSIONS_DIR, f'*{a.session}*.mat')))[0]

    orig_keep = C.PURSUIT_JUMP_KEEP
    out, shapes = {}, {}
    order = None
    try:
        for tag, keep, kw in ARMS:
            C.PURSUIT_JUMP_KEEP = keep
            cv = NHPSessionConverter(mat, bin_ms=a.bin_ms, verbose=False)
            full = cv.build(a.probe)
            keys = sorted(full)[::a.trial_step]
            glm = {i: full[k] for i, k in enumerate(keys)}
            ctx = np.array([t['context'] for t in glm.values()])
            n_sac = int((ctx == C.CTX_SACCADE).sum())
            n_pur = int((ctx == C.CTX_PURSUIT).sum())

            t0 = time.time()
            dm, _, pinfo = NHPPredictorBuilder(bin_ms=a.bin_ms, verbose=False,
                                               **kw).build(glm)
            X, Y, meta, _ = sp.stack_design_matrices(glm, dm, pinfo,
                                                     neural_metric='spikes')
            # Rank units once, on the first arm, so all arms score the SAME units.
            if order is None:
                order = np.argsort(-Y.sum(axis=0))[:a.units]
            ps, fgs = sp.prepare_features_for_glm(pinfo)
            _, res, _, _ = sp.fit_glm_single_session(
                X, Y[:, order], meta, fgs, ps,
                mouse_ID=cv.monkey, date=f'ABjump_{tag}',
                model_dir='ABjump_results', model_prefix=f'abjump_{tag}',
                contexts=[C.CTX_SACCADE, C.CTX_PURSUIT],
                balance_key='trial_type', balance_levels=None,
                context_names=C.CONTEXT_LABEL,
                # MUST match nhp/train.py, which fits production with
                # equalize_contexts=True. With it OFF the two tasks contribute
                # however many trials they happen to have, so simply ADDING
                # pursuit trials makes the pooled fit pursuit-dominated and
                # inflates FDE_pursuit while deflating FDE_saccade — an artifact
                # that would masquerade as exactly the result this test is
                # looking for. Measured on 0136a lFEF: unequalised, this
                # ablation reported FDE_pur +0.0183 and sac/pur 1.26 -> 0.81.
                equalize_contexts=True)
            out[tag] = res
            shapes[tag] = (n_sac, n_pur, X.shape[1])
            cv.close()
            print(f'  {tag:12s} {n_sac:4d} sac / {n_pur:4d} pur, '
                  f'{X.shape[1]:3d} cols  ({(time.time() - t0) / 60:.1f} min)')
    finally:
        C.PURSUIT_JUMP_KEEP = orig_keep

    print('\n' + '=' * 74)
    print(f'DOES INCLUDING FORWARD-STEP PURSUIT TRIALS HELP?  '
          f'({a.session} probe {a.probe})')
    print('=' * 74)
    print(f'{"arm":12s} {"n_pur":>6} {"FDE_pur":>9} {"dFDE_pur":>10} '
          f'{"FDE_sac":>9} {"sac/pur":>8}')
    base_p = None
    for tag, _, _ in ARMS:
        s, p, _ = cpi.cpi_from_results(out[tag])
        ms, mp = np.median(s), np.median(p)
        if base_p is None:
            base_p, d = mp, ''
        else:
            d = f'{mp - base_p:+10.4f}'
        print(f'{tag:12s} {shapes[tag][1]:6d} {mp:9.4f} {d:>10} {ms:9.4f} '
              f'{ms / mp if mp > 0 else np.nan:8.2f}')

    _, p0, _ = cpi.cpi_from_results(out['bwd_only'])
    for tag in ('both', 'both+design'):
        _, p, _ = cpi.cpi_from_results(out[tag])
        print(f'\n{tag}: pursuit FDE improved for '
              f'{int((p > p0 + 1e-4).sum())}/{len(p0)} units '
              f'(median {np.median(p0):.4f} -> {np.median(p):.4f})')


if __name__ == '__main__':
    main()
