"""
test_phase1_regression.py
=========================
Regression test for the Phase 1 block-coupling readout (§1.1 of the Phase 2 plan).

Locks the backbone(CI)/periphery(CD) double dissociation on the shipped
`results/RNN/latent_v1_rec` GLM pkls so any future refactor of GLMReadout or the
imported pipeline that changes these numbers fails loudly. No retraining and no
GLM re-fitting — reads the committed pkls only.

Run:  python RNN_modeling/tests/test_phase1_regression.py
      (or  pytest RNN_modeling/tests/test_phase1_regression.py)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RNN_ROOT = os.path.abspath(os.path.join(HERE, os.pardir))
GLM_ROOT = os.path.abspath(os.path.join(RNN_ROOT, os.pardir))
for p in (RNN_ROOT, GLM_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from readout.glm_readout import GLMReadout, ReadoutConfig  # noqa: E402

RESULTS = os.path.join(RNN_ROOT, 'results')

# Expected values verified by hand from the saved pkls (Phase 2 prompt §1.1).
EXPECTED = {
    'n_responsive': 45,
    'n_ci': 16,
    'n_cd': 8,
    'mean_gain_ci_on_ci': 0.209,
    'mean_gain_cd_on_ci': 0.039,
    'mean_gain_ci_on_cd': 0.089,
    'mean_gain_cd_on_cd': 0.434,
    'corr_abscpi_gain_ci': -0.202,
    'corr_abscpi_gain_cd': 0.838,
}
ATOL = 0.005          # gains / correlations
COUNT_KEYS = {'n_responsive', 'n_ci', 'n_cd'}


def test_block_coupling_regression():
    rd = GLMReadout(RESULTS, mouse_ID='RNN', date='latent_v1_rec',
                    config=ReadoutConfig())
    bc = rd.block_coupling(verbose=False)

    failures = []
    for key, exp in EXPECTED.items():
        got = bc[key]
        if key in COUNT_KEYS:
            ok = int(got) == int(exp)
        else:
            ok = abs(float(got) - float(exp)) < ATOL
        status = 'OK' if ok else 'FAIL'
        print(f'  {key:22s} expected={exp:+.3f}  got={float(got):+.3f}  [{status}]')
        if not ok:
            failures.append((key, exp, got))

    # The RAW (self-inclusive) metric shows a ~5x diagonal dominance. This is a
    # SELF-PREDICTION ARTIFACT (audit-confirmed), locked here only to detect drift
    # in the naive pipeline — NOT the scientific result (see the LOO test below).
    assert bc['diag_ratio_ci'] > 3.0, f"raw CI-net/CD-net ratio on CI units: {bc['diag_ratio_ci']}"
    assert bc['diag_ratio_cd'] > 3.0, f"raw CD-net/CI-net ratio on CD units: {bc['diag_ratio_cd']}"
    assert bc['corr_abscpi_gain_cd'] > 0.5, "raw |CPI| scales CD-network gain positively"
    assert bc['corr_abscpi_gain_ci'] < 0.0, "raw |CPI| scales CI-network gain negatively"

    assert not failures, f"Block-coupling (raw) regression drift: {failures}"
    print('\nPASS — raw (leaky) block-coupling reproduced.')


def test_block_coupling_loo_collapses_dissociation():
    """
    The leakage-corrected (leave-target-out) block coupling must show the apparent
    double dissociation LARGELY COLLAPSE at this single dense (L1=0) recurrence
    level: the CI 'backbone' arm disappears and only a weak CD 'periphery' arm
    survives. Locks the QUALITATIVE correction (robust to small refit drift), not
    exact magnitudes. Runs 24 single-unit refits (cached by skip_existing).
    """
    rd = GLMReadout(RESULTS, mouse_ID='RNN', date='latent_v1_rec',
                    config=ReadoutConfig())
    bl = rd.block_coupling_loo(skip_existing=True, verbose=False)
    print(f'  LOO: CI-on-CI={bl["mean_gain_ci_on_ci"]:.3f} CD-on-CI={bl["mean_gain_cd_on_ci"]:.3f} '
          f'CI-on-CD={bl["mean_gain_ci_on_cd"]:.3f} CD-on-CD={bl["mean_gain_cd_on_cd"]:.3f}')
    print(f'  LOO ratios: CI={bl["diag_ratio_ci"]:.2f}x CD={bl["diag_ratio_cd"]:.2f}x  '
          f'corr(|CPI|,CI-net)={bl["corr_abscpi_gain_ci"]:+.2f} '
          f'corr(|CPI|,CD-net)={bl["corr_abscpi_gain_cd"]:+.2f}')
    # CI backbone arm collapses (was 5.4x): corrected ratio well below 1.5.
    assert bl['diag_ratio_ci'] < 1.5, f"CI backbone arm should collapse, got {bl['diag_ratio_ci']}"
    # CD periphery arm survives but is weak (was 4.9x): now modest.
    assert bl['diag_ratio_cd'] < 2.5, f"CD periphery arm should be weak, got {bl['diag_ratio_cd']}"
    # The opposite-sign correlation asymmetry disappears (both become positive-ish).
    assert bl['corr_abscpi_gain_ci'] > 0.0, "corrected CI-net |CPI| corr should no longer be negative"
    print('PASS — leakage-corrected block coupling collapses the artifact.')


if __name__ == '__main__':
    test_block_coupling_regression()
    test_block_coupling_loo_collapses_dissociation()
