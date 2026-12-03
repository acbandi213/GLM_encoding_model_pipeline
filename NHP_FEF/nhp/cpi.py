"""
cpi.py
======
Saccade-vs-pursuit CPI: computation, responsiveness filtering, the artifact
guard, and the side-by-side comparison against the mouse PPC distribution.

    CPI = (FDE_saccade - FDE_pursuit) / (FDE_saccade + FDE_pursuit)

Identical in form to the mouse `vis_aud_ci` (analysis/cpi_reliability.py); the
only thing that changed is which held-out trials each FDE is computed on.

The artifact guard is the important part
----------------------------------------
`fit_glm_single_session` clips every per-context FDE at 0
(`np.maximum(fd_ctx, 0.0)`), and CPI is a RATIO of the two. That breaks at BOTH
ends, and the two failures push in opposite directions:

* ONE task clipped ->  CPI = (f - 0) / (f + 0) = +-1  *regardless of how small f
  is*. A unit with FDE_saccade = 0.004, FDE_pursuit = 0 scores |CPI| = 1.0 —
  maximally "task-specific" — on essentially no explained deviance. Inflates CD.

* BOTH clipped -> CPI = 0 / (0 + EPS) = 0, which reads as "context-invariant".
  Inflates CI. This is the more dangerous of the two, because such units can
  still clear an `FDE_full` gate: the pooled metric is scored against the grand
  mean across both tasks, so a pure between-task rate difference explains it
  while nothing is explained WITHIN either task. A maximally task-DEPENDENT unit
  is then filed as context-INVARIANT (see `classify`).

Neither is evidence about task-specific coding; both are properties of the
ratio. The default gate (`gate_mode='either'`) keeps a unit if it clears
`RESP_THRESHOLD` in EITHER task: this admits the one-task edge cells (real CD)
while still ruling out the false-CI case above, since a pure between-task rate
difference clears neither per-task FDE. The `credible` / `cd_credible` flags
(real signal in BOTH tasks) are always reported so one-task edge CD can be told
apart from both-task CD. Always quote the guarded counts. See `classify`.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import config as C

EPS = 1e-8

# Mouse PPC reference (visual-vs-audio CPI), from
# analysis/split_coupling_neurons.csv restricted to is_responsive (fde_base > 0.1):
#   25,406 / 62,519 neurons responsive; |CPI| median 0.226
MOUSE_REFERENCE = {
    'n_total': 62519, 'n_responsive': 25406, 'abs_cpi_median': 0.226,
    'CI': 0.625, 'Int': 0.199, 'CD': 0.176,
}
MOUSE_TABLE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    'analysis', 'split_coupling_neurons.csv')


def compute_cpi(fde_saccade, fde_pursuit):
    """CPI from the two per-task held-out fractional deviances."""
    s = np.asarray(fde_saccade, float)
    p = np.asarray(fde_pursuit, float)
    return (s - p) / (s + p + EPS)


def cpi_from_results(results):
    """(fde_saccade, fde_pursuit, cpi) from a saved fit results dict."""
    per_ctx = results['test_frac_dev_per_ctx']
    n = len(results['test_frac_dev'])
    s = np.asarray(per_ctx.get(C.CTX_SACCADE, np.zeros(n)), float)
    p = np.asarray(per_ctx.get(C.CTX_PURSUIT, np.zeros(n)), float)
    return s, p, compute_cpi(s, p)


def classify(fde_full, fde_saccade, fde_pursuit,
             resp_threshold=None, ci_thresh=None, cd_thresh=None,
             min_task_fde=None, require_task_signal=True, gate_mode=None):
    """
    Label units CI / Int / CD and flag ratio-edge artifacts.

    THE RESPONSIVENESS GATE  (`gate_mode`, default from config = 'either')
    ---------------------------------------------------------------------
    'either' — a unit is responsive if EITHER per-task FDE > `resp_threshold`.
        This keeps the context-DEPENDENT / edge population: units well modelled
        in one task and silent in the other (|CPI| -> 1). Because saccade and
        pursuit share ONE predictor budget, a unit fit in one task but not the
        other has proven its structure is modellable — so the failure in the
        other task is genuine context-dependence, not a missing regressor. Those
        units are the analogue of the mouse's CD cells and belong in the sample.
        This is also robust to the pooled-gate pathology below: requiring one
        task to individually clear `resp_threshold` rules out units that clear
        only on a between-task rate difference.

    'full' — legacy pooled gate: `FDE_full > resp_threshold`, optionally AND
        real per-task signal in BOTH tasks (`require_task_signal`, both FDEs
        above `min_task_fde`). Why the both-tasks refinement existed: `FDE_full`
        and the per-task FDEs use DIFFERENT nulls (pooled grand mean vs each
        task's own mean), so a unit whose only property is a saccade-vs-pursuit
        rate difference clears `FDE_full > 0.1` while explaining nothing within
        either task —

            FDE_full = 0.16,  FDE_saccade = 0.0,  FDE_pursuit = 0.0
            -> CPI = 0 / (0 + EPS) = 0  ->  labelled 'CI'

        i.e. a maximally task-DEPENDENT unit lands in the context-INVARIANT
        bucket. The 'either' gate sidesteps this without discarding edge cells.

    The `credible` / `cd_credible` flags are always computed (both per-task FDEs
    above `min_task_fde`) so downstream can still separate both-task CD from
    one-task edge CD, whichever gate is used. Always report those alongside.

    Returns a DataFrame with one row per unit:
        FDE_full, FDE_saccade, FDE_pursuit, sac_pur_cpi, abs_cpi,
        responsive, ci_cd_label, cpi_edge_artifact, credible, cd_credible
    """
    resp_threshold = C.RESP_THRESHOLD if resp_threshold is None else resp_threshold
    ci_thresh = C.CI_THRESH if ci_thresh is None else ci_thresh
    cd_thresh = C.CD_THRESH if cd_thresh is None else cd_thresh
    min_task_fde = C.MIN_TASK_FDE if min_task_fde is None else min_task_fde
    gate_mode = C.GATE_MODE if gate_mode is None else gate_mode

    fde_full = np.asarray(fde_full, float)
    s = np.asarray(fde_saccade, float)
    p = np.asarray(fde_pursuit, float)
    cpi = compute_cpi(s, p)
    a = np.abs(cpi)

    # Label-agnostic: CPI is uninterpretable whenever either task lacks signal,
    # which afflicts the CI bucket (both ~0 -> CPI 0) just as much as CD.
    credible = (s > min_task_fde) & (p > min_task_fde)
    edge = (s <= 1e-6) | (p <= 1e-6)

    if gate_mode == 'either':
        # responsive if well modelled in AT LEAST ONE context.
        resp = np.maximum(s, p) > resp_threshold
    elif gate_mode == 'full':
        resp = fde_full > resp_threshold
        if require_task_signal:
            resp = resp & credible
    else:
        raise ValueError(f"gate_mode must be 'either' or 'full', got {gate_mode!r}")

    label = np.where(~resp, 'unresponsive',
                     np.where(a < ci_thresh, 'CI',
                              np.where(a >= cd_thresh, 'CD', 'Int')))

    return pd.DataFrame({
        'FDE_full': fde_full, 'FDE_saccade': s, 'FDE_pursuit': p,
        'sac_pur_cpi': cpi, 'abs_cpi': a, 'responsive': resp,
        'ci_cd_label': label, 'cpi_edge_artifact': edge,
        'credible': credible,
        'cd_credible': (label == 'CD') & credible,
    })


def summarise(table, label='', resp_threshold=None, min_task_fde=None):
    """
    Print the CI/Int/CD breakdown with the artifact guard applied.

    `resp_threshold` / `min_task_fde` are for the printed header only — pass the
    same values given to `classify` so the report states the gate that was
    actually used rather than the module defaults.
    """
    thr = C.RESP_THRESHOLD if resp_threshold is None else resp_threshold
    min_task_fde = C.MIN_TASK_FDE if min_task_fde is None else min_task_fde
    r = table[table['responsive']]
    n = len(r)
    n_pooled = int((table['FDE_full'] > thr).sum())
    n_either = int((table[['FDE_saccade', 'FDE_pursuit']].max(axis=1) > thr).sum())
    has_cred = 'credible' in table.columns

    n_cred = int(table['credible'].sum()) if has_cred else None
    print(f'{"=" * 66}\nCPI SUMMARY {label}\n{"=" * 66}')
    print(f'  units                     : {len(table)}')
    print(f'  gate mode                 : {C.GATE_MODE!r}')
    print(f'  EITHER per-task FDE > {thr:<4.3g} : {n_either}')
    print(f'  FDE_full > {thr:<6.4g}         : {n_pooled}')
    if has_cred:
        print(f'  both per-task FDE > {min_task_fde:<6.4g}  : {n_cred}')
    print(f'  PASSING THE GATE          : {n}   <- CPI is read on these')
    if n == 0:
        print('\n  NO UNITS PASS THE GATE.')
        if has_cred and n_pooled > 0:
            print(f'  {n_pooled} units clear FDE_full but NONE have per-task signal in')
            print('  both tasks, so no CPI here is interpretable. FDE_full can be')
            print('  driven purely by a between-task rate difference (different')
            print('  null), which is why the per-task requirement exists.')
        print('  Also note FDE_full > 0.1 is inherited from the mouse analysis,')
        print('  where Y was scaled+smoothed deconvolved calcium. Raw spike counts')
        print('  at 10 ms are far sparser, so Poisson FDE is systematically')
        print('  lower; see `suggest_threshold`.')
        return
    print(f'  |CPI| median              : {r["abs_cpi"].median():.3f}   '
          f'(mouse PPC: {MOUSE_REFERENCE["abs_cpi_median"]:.3f})')
    print(f'  FDE_saccade median        : {r["FDE_saccade"].median():.4f}')
    print(f'  FDE_pursuit median        : {r["FDE_pursuit"].median():.4f}')
    print(f'\n  {"class":6s} {"FEF n":>7s} {"FEF %":>7s} {"mouse %":>8s}')
    for k in ['CI', 'Int', 'CD']:
        c = int((r['ci_cd_label'] == k).sum())
        print(f'  {k:6s} {c:7d} {100 * c / n:6.1f}% {100 * MOUSE_REFERENCE[k]:7.1f}%')

    n_edge = int(r['cpi_edge_artifact'].sum())
    print('\n  ARTIFACT GUARD')
    print(f'    units whose CPI rests on a per-task FDE at ~0: {n_edge}/{n}')
    if has_cred:
        print(f'    units with real signal in BOTH tasks         : '
              f'{int(r["credible"].sum())}/{n}')
    if n_edge:
        print('    |CPI| saturates at +-1 when one task is clipped to 0, and')
        print('    collapses to 0 (-> "CI") when BOTH are. Neither is evidence')
        print('    about task-specific coding.')


def suggest_threshold(fde_full, mouse_responsive_frac=None):
    """
    Percentile-matched responsiveness threshold.

    The mouse `FDE_full > 0.1` cut was calibrated on scaled + Gaussian-smoothed
    deconvolved calcium. Raw 10 ms spike counts are ~95% zeros, so Poisson
    deviance is much harder to explain and the same absolute cut can select
    almost nothing — which would make the CPI comparison vacuous rather than
    negative. Matching the *fraction* of units called responsive keeps the two
    distributions comparable; report both.
    """
    frac = (MOUSE_REFERENCE['n_responsive'] / MOUSE_REFERENCE['n_total']
            if mouse_responsive_frac is None else mouse_responsive_frac)
    fde_full = np.asarray(fde_full, float)
    thr = float(np.quantile(fde_full, 1.0 - frac))
    print(f'Mouse called {100 * frac:.1f}% of neurons responsive (FDE > '
          f'{C.RESP_THRESHOLD}).')
    print(f'Matching that fraction here implies FDE_full > {thr:.4f} '
          f'({int((fde_full > thr).sum())} units).')
    return thr


def load_mouse_reference(path=None):
    """
    Load the mouse PPC |CPI| distribution for the side-by-side comparison.

    Returns the responsive-only DataFrame, or None if the table is absent.
    """
    p = MOUSE_TABLE if path is None else path
    if not os.path.exists(p):
        print(f'mouse reference table not found at {p}; using summary constants')
        return None
    d = pd.read_csv(p, usecols=['mouse_ID', 'date', 'neuron_idx',
                                'is_responsive', 'vis_aud_ci', 'fde_base',
                                'abs_cpi'])
    return d[d['is_responsive']].copy()
