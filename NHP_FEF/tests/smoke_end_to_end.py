"""
End-to-end smoke test: convert -> GLM -> CPI -> unit table, on a reduced problem.

Exercises exactly the production code path (`NHPGLMRunner.prepare` /`.fit` /
`.unit_table`) but on a trial and neuron subset so it finishes in minutes rather
than hours. Its job is to prove the wiring is correct — the CPI *values* it
produces are not scientifically meaningful at this size.

    cd NHP_FEF && python tests/smoke_end_to_end.py [--units 20] [--trial-step 4]
"""

import argparse
import glob
import os
import sys
import time

import numpy as np

_NHP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _NHP)

from nhp import config as C            # noqa: E402
from nhp.train import NHPGLMRunner     # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--units', type=int, default=20)
    ap.add_argument('--trial-step', type=int, default=4)
    ap.add_argument('--probe', type=int, default=0)
    a = ap.parse_args()

    # Server first, then a local copy — the sessions live on the lab server now.
    hits = (sorted(glob.glob(os.path.join(C.SESSIONS_DIR, 'kendra_scrappy_0136a*.mat')))
            + sorted(glob.glob(os.path.join(_NHP, 'kendra_scrappy_0136a*.mat'))))
    if not hits:
        raise SystemExit(f'kendra_scrappy_0136a .mat not found in '
                         f'{C.SESSIONS_DIR} or {_NHP}')
    mat = hits[0]
    t0 = time.time()
    r = NHPGLMRunner(mat, verbose=True)

    # Subsample trials, preserving both contexts and all 8 directions.
    glm_full = r.conv.build(a.probe)
    keys = sorted(glm_full)[::a.trial_step]
    glm = {i: glm_full[k] for i, k in enumerate(keys)}
    ctx = np.array([t['context'] for t in glm.values()])
    print(f'\nSMOKE subset: {len(glm)} trials '
          f'({(ctx == C.CTX_SACCADE).sum()} sacc / {(ctx == C.CTX_PURSUIT).sum()} purs), '
          f'{a.units} units')

    dm, names, pinfo = r.builder.build(glm)
    import core.session_pipeline as sp
    X, Y, meta, _ = sp.stack_design_matrices(glm, dm, pinfo, neural_metric='spikes')
    pinfo_split, fgs = sp.prepare_features_for_glm(pinfo)

    # Keep the most active units so the Poisson fit has signal to work with.
    order = np.argsort(-Y.sum(axis=0))[:a.units]
    prep = dict(glm=glm, X=X, Y=Y[:, order], metadata=meta,
                predictor_info=pinfo, predictor_info_split=pinfo_split,
                feature_group_size=fgs, probe=a.probe)
    print(f'X {X.shape} | Y {prep["Y"].shape}')

    _, results, date = r.fit(prep, model_dir='SMOKE_results', model_prefix='smoke')

    fde_s, fde_p, cpi = r.compute_cpi(results)
    fde_full = np.asarray(results['test_frac_dev'], float)
    print('\n' + '=' * 62)
    print('SMOKE RESULT (wiring check only — not a scientific result)')
    print('=' * 62)
    print(f'  units fit          : {len(fde_full)}')
    print(f'  FDE_full   median  : {np.median(fde_full):.4f}')
    print(f'  FDE_saccade median : {np.median(fde_s):.4f}')
    print(f'  FDE_pursuit median : {np.median(fde_p):.4f}')
    print(f'  |CPI|      median  : {np.median(np.abs(cpi)):.4f}')
    print(f'  CPI range          : [{cpi.min():.3f}, {cpi.max():.3f}]')

    assert len(fde_full) == a.units
    assert C.CTX_SACCADE in results['test_frac_dev_per_ctx'], 'saccade FDE missing'
    assert C.CTX_PURSUIT in results['test_frac_dev_per_ctx'], 'pursuit FDE missing'
    assert np.all(np.isfinite(cpi)), 'non-finite CPI'
    assert np.all(np.abs(cpi) <= 1.0 + 1e-9), 'CPI outside [-1, 1]'

    # `order` says which units of the probe were actually fit; without it
    # unit_table would attach the first N units' depths/ids to the wrong rows.
    table = r.unit_table(prep, results, date, unit_index=order)
    print(f'\n  unit table: {table.shape[0]} rows x {table.shape[1]} cols')
    print('  columns:', list(table.columns))
    assert len(table) == a.units
    for c in ['FDE_full', 'FDE_saccade', 'FDE_pursuit', 'sac_pur_cpi',
              'ci_cd_label', 'hemisphere', 'unit_id', 'depth_um']:
        assert c in table.columns, f'missing column {c}'
    print(table[['unit_id', 'depth_um', 'n_spikes', 'FDE_full', 'FDE_saccade',
                 'FDE_pursuit', 'sac_pur_cpi', 'ci_cd_label']].head(10).to_string(index=False))

    r.close()
    print(f'\n✓ END-TO-END SMOKE PASSED in {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
