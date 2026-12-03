"""
train.py
========
`NHPGLMRunner` — fit the pooled Poisson GLM per probe and read out the
saccade-vs-pursuit CPI, reusing the mouse pipeline unchanged.

The two integration tricks, in one place:

1. `NHPPredictorBuilder` returns the same (design_matrices, names,
   predictor_info) contract as the mouse `generate_predictors`, so
   `stack_design_matrices -> prepare_features_for_glm -> fit_glm_single_session`
   are reused verbatim.

2. Saccade trials carry context=1 and pursuit trials context=2, so the
   pipeline's per-context held-out deviance lands in
   `results['test_frac_dev_per_ctx'][1]` and `[2]`, and the existing CPI formula
   (`vis_aud_ci` in cpi_reliability / get_ci_cd_masks) *is* the saccade-vs-pursuit
   CPI. It is reported here as `sac_pur_cpi`.

Scaling note
------------
The mouse path multiplies Y by `Y_SCALE` (10) and Gaussian-smooths it
(`Y_SMOOTH_SIGMA` = 5 frames) — both calcium-specific corrections applied
*inside* `open_glm_stacked_data`. This runner goes straight from
`stack_design_matrices` (which returns raw Y) into the fit and never calls
`open_glm_stacked_data`, so neither transform is applied and the Poisson GLM
sees raw binned spike counts. No monkey-patching of the module constants is
needed; the relevant assertion is checked in `_check_raw_counts`.
"""

from __future__ import annotations

import os
import sys

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import core.session_pipeline as sp   # noqa: E402

from . import config as C            # noqa: E402
from . import cpi as cpi_mod         # noqa: E402
from .convert import NHPSessionConverter   # noqa: E402
from .predictors import NHPPredictorBuilder   # noqa: E402


def use_nhp_results_dir(path=None):
    """
    Point the pipeline's save/load root at the NHP results directory.

    `BASE_DATA_PATH` is read as a module global at call time inside
    `fit_glm_single_session` / `run_lesion_models`, so rebinding it here
    redirects all NHP output without touching the mouse data volume (which is
    an external drive and is typically not even mounted).
    """
    target = C.RESULTS_DIR if path is None else path
    os.makedirs(target, exist_ok=True)
    sp.BASE_DATA_PATH = target
    return target


def _check_raw_counts(Y):
    """Guard that Y really is raw spike counts (no x10 scaling, no smoothing)."""
    finite = Y[np.isfinite(Y)]
    if finite.size == 0:
        raise ValueError('Y is empty or all-NaN')
    if not np.allclose(finite, np.round(finite)):
        raise ValueError(
            'Y is not integer-valued — the calcium scaling/smoothing path has '
            'been applied. The NHP path must fit raw binned spike counts.')
    if finite.min() < 0:
        raise ValueError('Y has negative counts')


class NHPGLMRunner:
    """
    Convert -> build predictors -> fit -> CPI, for one session.

    Parameters
    ----------
    mat_path : str   path to the session .mat
    results_dir : str or None   overrides config.RESULTS_DIR
    """

    def __init__(self, mat_path, results_dir=None, bin_ms=None,
                 win_pre=None, win_post=None, verbose=True):
        self.mat_path = str(mat_path)
        self.verbose = verbose
        self.results_dir = use_nhp_results_dir(results_dir)
        self.conv = NHPSessionConverter(self.mat_path, bin_ms=bin_ms,
                                        win_pre=win_pre, win_post=win_post,
                                        verbose=verbose)
        self.builder = NHPPredictorBuilder(bin_ms=bin_ms, verbose=verbose)

    def close(self):
        self.conv.close()

    # -- staging -------------------------------------------------------------
    def prepare(self, probe):
        """Convert + build + stack. Returns a dict of everything the fit needs."""
        glm = self.conv.build(probe)
        dm, names, pinfo = self.builder.build(glm)

        X, Y, metadata, group_indices = sp.stack_design_matrices(
            glm, dm, pinfo, neural_metric='spikes')
        _check_raw_counts(Y)

        pinfo_split, fgs = sp.prepare_features_for_glm(pinfo)
        if int(np.sum(fgs)) != X.shape[1]:
            raise ValueError(
                f'feature_group_size sums to {int(np.sum(fgs))} but X has '
                f'{X.shape[1]} columns — group-lasso layout is inconsistent.')

        if self.verbose:
            rate = Y.mean() / (self.conv.bin_ms / 1000.0)
            print(f'  X {X.shape} | Y {Y.shape} (raw counts, mean {rate:.2f} Hz)')

        return dict(glm=glm, X=X, Y=Y, metadata=metadata,
                    predictor_names=names, predictor_info=pinfo,
                    predictor_info_split=pinfo_split, feature_group_size=fgs,
                    probe=probe)

    # -- fitting --------------------------------------------------------------
    def fit(self, prep, model_dir='GLM_cpi_results', model_prefix='glm_cpi',
            neuron_subset=None):
        """
        Fit the pooled GLM for one probe.

        neuron_subset : slice/array or None — restrict to a subset of units
                        (used for timing benchmarks; None fits all units).
        """
        probe = prep['probe']
        date = C.probe_date_key(self.conv.sess_number,
                                self.conv.probe_labels[probe])
        Y = prep['Y'] if neuron_subset is None else prep['Y'][:, neuron_subset]

        model_cv, results, _, _ = sp.fit_glm_single_session(
            prep['X'], Y, prep['metadata'],
            prep['feature_group_size'], prep['predictor_info_split'],
            mouse_ID=self.conv.monkey, date=date,
            model_dir=model_dir, model_prefix=model_prefix,
            contexts=[C.CTX_SACCADE, C.CTX_PURSUIT],
            # 8-way direction balancing within each task. The default
            # balance_key='choice' would collapse to two hemifield levels,
            # discarding ~25% of saccade trials and unbalancing direction.
            balance_key='trial_type', balance_levels=None,
            # Equal saccade/pursuit trial counts in training (global per-direction
            # min across both tasks), so the pooled fit favours neither task when
            # FDE is compared across them for CPI. Measured to not change FDE on
            # 0136a (the gate already rate-matched the tasks), but it makes the
            # training set cleanly symmetric.
            equalize_contexts=True,
            context_names=C.CONTEXT_LABEL,
        )
        return model_cv, results, date

    # -- CPI readout -----------------------------------------------------------
    @staticmethod
    def compute_cpi(results):
        """
        Saccade-vs-pursuit CPI from the per-context held-out deviance.

        CPI = (FDE_saccade - FDE_pursuit) / (FDE_saccade + FDE_pursuit)

        Identical in form to the mouse `vis_aud_ci`; +1 = purely saccade-explained,
        -1 = purely pursuit-explained, 0 = equally explained in both tasks
        (context-invariant / abstract oculomotor code).

        Delegates to nhp.cpi so there is a single implementation.
        """
        return cpi_mod.cpi_from_results(results)

    def unit_table(self, prep, results, date, unit_index=None):
        """
        One row per unit: identity, depth, FDE per task, CPI, tuning.

        unit_index : array or None
            Positions of the fitted units within the probe's full unit list.
            None means the fit used every unit in order (the production path).
            Pass it whenever `Y` was subset, otherwise depths, cluster ids and
            tuning would be read off the wrong units.
        """
        import pandas as pd

        probe = prep['probe']
        fde_sac, fde_pur, cpi = self.compute_cpi(results)
        fde_full = np.asarray(results['test_frac_dev'], float)
        n_units = len(fde_full)

        depths, clusters = self.conv.mat.unit_depths(probe)
        if unit_index is None:
            if n_units != len(clusters):
                raise ValueError(
                    f'fit returned {n_units} units but the probe has '
                    f'{len(clusters)}; pass unit_index when subsetting Y.')
            unit_index = np.arange(n_units)
        unit_index = np.asarray(unit_index, int)
        depths = depths[unit_index]
        clusters = clusters[unit_index].astype(int)

        n_spikes = np.asarray(prep['Y']).sum(axis=0)
        pref_s, si_s = self.conv.direction_tuning(prep['glm'], context=C.CTX_SACCADE)
        pref_p, si_p = self.conv.direction_tuning(prep['glm'], context=C.CTX_PURSUIT)
        pref_s, si_s = pref_s[unit_index], si_s[unit_index]
        pref_p, si_p = pref_p[unit_index], si_p[unit_index]

        cls = cpi_mod.classify(fde_full, fde_sac, fde_pur)
        abs_cpi = cls['abs_cpi'].to_numpy()
        resp = cls['responsive'].to_numpy()
        label = cls['ci_cd_label'].to_numpy()

        return pd.DataFrame({
            'session': self.conv.sess_name,
            'monkey': self.conv.monkey,
            'hemisphere': self.conv.probe_labels[probe],
            'probe': probe,
            'unit_id': clusters,
            'depth_um': depths,
            'probe_depth_mm': self.conv.mat.probe_depths[probe],
            'n_spikes': n_spikes,
            'FDE_full': fde_full,
            'FDE_saccade': fde_sac,
            'FDE_pursuit': fde_pur,
            'sac_pur_cpi': cpi,
            'abs_cpi': abs_cpi,
            'responsive': resp,
            'ci_cd_label': label,
            'PD_sac': pref_s, 'SI_sac': si_s,
            'PD_pur': pref_p, 'SI_pur': si_p,
            # Both per-task FDEs are clipped at 0 by the pipeline, so CPI
            # saturates at +-1 whenever one task is clipped. Flag those rows:
            # a |CPI| = 1 with one FDE at ~0 is an edge effect, not evidence of
            # task-specific coding (validation gate 3 in notebook 02).
            'cpi_edge_artifact': cls['cpi_edge_artifact'].to_numpy(),
            # label-agnostic: the CI bucket is corrupted by both-FDE-zero units
            # just as the CD bucket is by one-FDE-zero units.
            'credible': cls['credible'].to_numpy(),
            'cd_credible': cls['cd_credible'].to_numpy(),
        })

    # -- one-call driver -------------------------------------------------------
    def run_probe(self, probe, model_dir='GLM_cpi_results',
                  model_prefix='glm_cpi', save=True):
        prep = self.prepare(probe)
        model_cv, results, date = self.fit(prep, model_dir, model_prefix)
        table = self.unit_table(prep, results, date)
        if save:
            out = os.path.join(self.results_dir, self.conv.monkey, date)
            os.makedirs(out, exist_ok=True)
            path = os.path.join(out, 'cpi_units.csv')
            table.to_csv(path, index=False)
            if self.verbose:
                print(f'  ✓ unit table -> {path}')
        return table, results, prep
