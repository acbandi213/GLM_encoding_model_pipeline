"""
wp4_demo_fit.py
===============
ILLUSTRATION FIT for the GLM schematic figure — 12 hand-picked 0136a lFEF
units (from WP2's dgi_units.csv: high-rate, tuned, spanning CI-like to
remap-like), fit with the production balancing kwargs on the v2 design.

NOT a production fit and never to be quoted as one: spikes are read for ONLY
the 12 selected units (a full-probe read is ~10^6 SMB dereferences), so the
population-rate artifact gates cannot run and the trial set is the full
correct-trial set. Balancing itself IS production
(`assert_production_balancing` passes). The output exists to draw
`figures/wp4/glm_schematic.*` — observed vs predicted activity with per-task
FDE — nothing else. WP6 is the production fit.

Writes {RESULTS_DIR}/WP4/demo_0136a_lFEF/glm_demo_full.pkl (fit results) and
demo_traces.npz (what the schematic needs).

    cd FEF_v2 && python scripts/wp4_demo_fit.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')

_V2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REPO = os.path.dirname(os.path.dirname(_V2))
for p in (_V2, _REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

import core.session_pipeline as sp                       # noqa: E402

from fef import config as C                              # noqa: E402
from fef.design.predictors import FEFPredictorBuilder    # noqa: E402
from fef.fit.invariants import (PRODUCTION_FIT_KWARGS,   # noqa: E402
                                assert_production_balancing)
from fef.io import NHPSessionConverter                   # noqa: E402
from fef.io.convert import _bin_spikes, _scalar_col      # noqa: E402
from fef.io.matio import _is_empty_cell                  # noqa: E402

SESSION, PROBE = '0136a', 0
#: From WP2 dgi_units.csv (usable, >5 Hz both tasks, deepest saccade tuning):
#: CI-like 20/51/191/207/250/266/341, remap-like 157/170, intermediate
#: 174/175/235.
UNITS = [20, 51, 157, 170, 174, 175, 191, 207, 235, 250, 266, 341]


def fill_selected_spikes(cv, glm, probe, units):
    """Bin real spikes for `units` only, replacing the all-zero arrays from a
    skip_spikes conversion. Derefs len(units) cells per trial instead of the
    probe's full unit count."""
    tables = {}
    for k in sorted(glm):
        tr = glm[k]
        block, src = tr['block'], tr['src_trial']
        if block not in tables:
            tbl = cv.mat.read_table(block)
            targ = ('TARG_ON' if block.startswith(C.SACCADE_BLOCK_PREFIX)
                    else 'PURSUIT_TARG_ON')
            tables[block] = (tbl, _scalar_col(tbl, targ,
                                              cv.mat.n_trials(block)))
        tbl, t_on = tables[block]
        t0 = t_on[src] + cv.win_pre
        refs = np.asarray(tbl[f'spiketimes_{probe + 1}'][src]).ravel()
        nb = int(tr['events']['trial_length'])
        counts = np.zeros((nb, len(units)), dtype=np.int32)
        for j, u in enumerate(units):
            try:
                d = cv.mat._deref(refs[u])
                s = (np.empty(0) if _is_empty_cell(d)
                     else np.asarray(d, float).ravel())
            except (KeyError, ValueError):
                s = np.empty(0)
            counts[:, j] = _bin_spikes(s, t0, nb, cv.bin_ms)
        tr['neural'] = {'spikes': counts}
    return glm


def main():
    out_dir = os.path.join(C.RESULTS_DIR, 'WP4', f'demo_{SESSION}_lFEF')
    os.makedirs(out_dir, exist_ok=True)

    path = os.path.join(C.SESSIONS_DIR,
                        f'kendra_scrappy_{SESSION}_g0-{C.EXPORT_HASH}.mat')
    cv = NHPSessionConverter(path, verbose=False)
    print('converting (design pass, no spikes)…')
    glm = cv.build(PROBE, skip_spikes=True)
    print(f'filling spikes for {len(UNITS)} selected units…')
    fill_selected_spikes(cv, glm, PROBE, UNITS)

    builder = FEFPredictorBuilder(verbose=False)
    dms, names, pinfo = builder.build(glm, monkey='S')
    X, Y, meta, _ = sp.stack_design_matrices(glm, dms, pinfo,
                                             neural_metric='spikes')
    if not np.allclose(Y, np.round(Y)) or Y.min() < 0:
        raise ValueError('Y is not raw spike counts')
    pinfo_split, fgs = sp.prepare_features_for_glm(pinfo)
    assert int(fgs.sum()) == X.shape[1]

    fit_kwargs = dict(PRODUCTION_FIT_KWARGS,
                      context_names={C.CTX_SACCADE: 'saccade',
                                     C.CTX_PURSUIT: 'pursuit'})
    assert_production_balancing(fit_kwargs, where='wp4_demo_fit')

    sp.BASE_DATA_PATH = C.RESULTS_DIR
    model_cv, res, _, _ = sp.fit_glm_single_session(
        X, Y, meta, fgs, pinfo, 'WP4', f'demo_{SESSION}_lFEF',
        model_dir='.', model_prefix='glm_demo', **fit_kwargs)

    # ---- traces for the schematic: observed + predicted on held-out trials --
    pred = sp.make_prediction(X, model_cv.selected_w,
                              model_cv.selected_w0.flatten(),
                              activation='exp')
    keys = sorted(glm)
    trial_rows = {}
    row = 0
    for k in keys:
        nb = int(glm[k]['events']['trial_length'])
        trial_rows[k] = (row, row + nb)
        row += nb

    per_ctx_test_trials = {}
    for ctx, mask in res['test_masks'].items():
        tid = np.unique(meta['trial_id'][mask])
        per_ctx_test_trials[int(ctx)] = tid

    np.savez(
        os.path.join(out_dir, 'demo_traces.npz'),
        units=np.array(UNITS),
        pred=pred.astype(np.float32), Y=Y.astype(np.int16),
        trial_id=meta['trial_id'], context=meta['context'],
        fde_sac=res['test_frac_dev_per_ctx'][C.CTX_SACCADE],
        fde_pur=res['test_frac_dev_per_ctx'][C.CTX_PURSUIT],
        r2_sac=res['test_trial_avg_r2_per_ctx'][C.CTX_SACCADE],
        r2_pur=res['test_trial_avg_r2_per_ctx'][C.CTX_PURSUIT],
        test_trials_sac=per_ctx_test_trials[C.CTX_SACCADE],
        test_trials_pur=per_ctx_test_trials[C.CTX_PURSUIT],
        angles=np.array([glm[k]['angle'] for k in keys]),
        contexts_trial=np.array([glm[k]['context'] for k in keys]),
        target_on=np.array([glm[k]['events']['target_on'] for k in keys]),
        move_onset=np.array([glm[k]['events']['move_onset'] for k in keys]),
        reward=np.array([glm[k]['events']['reward'] for k in keys]),
        bin_ms=cv.bin_ms,
    )
    print('\nper-unit held-out FDE (saccade / pursuit):')
    for j, u in enumerate(UNITS):
        print(f'  unit {u:4d}: {res["test_frac_dev_per_ctx"][1][j]:.3f} / '
              f'{res["test_frac_dev_per_ctx"][2][j]:.3f}   '
              f'R2 {res["test_trial_avg_r2_per_ctx"][1][j]:.2f} / '
              f'{res["test_trial_avg_r2_per_ctx"][2][j]:.2f}')
    print(f'\nwrote {out_dir}/demo_traces.npz')
    cv.close()


if __name__ == '__main__':
    main()
