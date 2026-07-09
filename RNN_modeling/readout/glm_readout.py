"""
glm_readout.py
==============
GLMReadout — wrap the EXISTING GLM_encoding_model pipeline (imported, not forked)
to read a trained RNN's units the same way the real PPC data are read.

Mirrors the real pipeline's TWO-MODEL structure:
  * no-coupling model  (like GLM_uni)          -> per-unit / per-context FDE ->
                                                  CPI -> CI/CD masks (get_ci_cd_masks)
  * coupling model     (like GLM_uni_coupling) -> FDE with network_pc predictors
Coupling gain = FDE(coupling) - FDE(no-coupling), the unique contribution of the
population-PC coupling predictors (a nested-model ΔFDE — same quantity the
network_pc lesion groups estimate, but 2 fits instead of ~14).

Both models use the identical preprocessing real data get: save_glm_data ->
open_glm_stacked_data applies Y_SCALE (x10) + Gaussian smoothing (sigma=5), then
contexts are filtered to [1,2] and the Poisson group-lasso GLM is fit (3-fold CV).

BASE_DATA_PATH is a module global in core.session_pipeline read at call time, so
we monkeypatch it to RNN_modeling/results/ with a fake mouse_ID='RNN'.
"""

import os
import sys
from dataclasses import dataclass
from typing import Optional, Dict

import numpy as np

_GLM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _GLM_ROOT not in sys.path:
    sys.path.insert(0, _GLM_ROOT)

import core.session_pipeline as sp                # noqa: E402  (BASE_DATA_PATH patched below)
from core.session_pipeline import (               # noqa: E402
    generate_predictors, stack_design_matrices, save_glm_data,
    open_glm_stacked_data, add_coupling_predictor,
    get_ci_cd_masks, prepare_features_for_glm, fit_glm_single_session,
    run_lesion_models,
)


@dataclass
class ReadoutConfig:
    contexts: tuple = (1, 2)
    n_pcs: int = 5
    n_lag_bases: int = 4
    lag_frames: int = 8
    resp_threshold: float = 0.1       # FDE_full > this = responsive
    invariant_thresh: float = 0.1     # |CPI| < this = CI
    cd_thresh: float = 0.8            # |CPI| >= this = CD
    # Model identities (mirror the real pipeline's two models)
    base_dir: str = 'GLM_uni_results'
    base_prefix: str = 'GLM_uni'
    cpl_dir: str = 'GLM_uni_coupling_results'
    cpl_prefix: str = 'glm_uni_cpl'


class GLMReadout:
    def __init__(self, base_data_path: str, mouse_ID: str = 'RNN',
                 date: str = 'default', config: Optional[ReadoutConfig] = None):
        self.base_data_path = os.path.abspath(base_data_path)
        self.mouse_ID = mouse_ID
        self.date = date
        self.cfg = config if config is not None else ReadoutConfig()
        sp.BASE_DATA_PATH = self.base_data_path     # point the whole pipeline here
        os.makedirs(os.path.join(self.base_data_path, mouse_ID, date), exist_ok=True)

    # ------------------------------------------------------------------
    def _filter_contexts(self, X, Y, metadata):
        mask = np.isin(metadata['context'], list(self.cfg.contexts))
        return X[mask], Y[mask], {k: v[mask] for k, v in metadata.items()}

    def build_stacked(self, glm_data_dict: Dict, print_summary: bool = False):
        """generate_predictors -> stack_design_matrices -> save_glm_data."""
        dms, names, pinfo = generate_predictors(glm_data_dict, include_velocity=False)
        X, Y, metadata, groups = stack_design_matrices(
            glm_data_dict, dms, pinfo, neural_metric='deconv', print_summary=print_summary)
        save_glm_data(X, Y, dms, names, pinfo, metadata, groups, self.mouse_ID, self.date)

    def _load_filtered(self, verbose=False):
        """open_glm_stacked_data (Y_SCALE + smoothing) then restrict to unisensory."""
        X, Y, metadata, _, pinfo, _ = open_glm_stacked_data(
            self.mouse_ID, self.date, print_summary=verbose)
        return self._filter_contexts(X, Y, metadata) + (pinfo,)

    def _fit(self, X, Y, metadata, pinfo, model_dir, model_prefix):
        pinfo_split, fgs = prepare_features_for_glm(pinfo)
        model_cv, all_results, _, _ = fit_glm_single_session(
            X, Y, metadata, fgs, pinfo_split, self.mouse_ID, self.date,
            model_dir=model_dir, model_prefix=model_prefix, contexts=list(self.cfg.contexts))
        del model_cv
        return all_results, pinfo_split

    # ------------------------------------------------------------------
    def fit(self, glm_data_dict: Optional[Dict] = None, run_subpop: bool = True,
            run_lesion: bool = False, verbose: bool = False) -> Dict:
        """
        Full single-network readout.

        run_subpop : also fit CI-network and CD-network coupling (Experiment 2).
        run_lesion : additionally run the canonical per-group run_lesion_models on
                     the coupling model (slow; exact network_pc lesion deltas).
        """
        cfg = self.cfg
        if glm_data_dict is None:
            glm_data_dict = sp.extract_data(self.mouse_ID, self.date)

        # 0) stacked X/Y with identical preprocessing --------------------------
        self.build_stacked(glm_data_dict, print_summary=verbose)
        X_base, Y, metadata, pinfo_base = self._load_filtered(verbose=verbose)

        # 1) no-coupling model (CI/CD labelling model, like GLM_uni) -----------
        base_res, _ = self._fit(X_base, Y, metadata, dict(pinfo_base),
                                 cfg.base_dir, cfg.base_prefix)

        # 2) coupling model (like GLM_uni_coupling) ----------------------------
        X_cpl, pinfo_cpl, pca = add_coupling_predictor(
            X_base, Y, dict(pinfo_base), n_pcs=cfg.n_pcs,
            n_lag_bases=cfg.n_lag_bases, lag_frames=cfg.lag_frames)
        cpl_res, pinfo_cpl_split = self._fit(
            X_cpl, Y, metadata, pinfo_cpl, cfg.cpl_dir, cfg.cpl_prefix)

        # 3) CI/CD masks + CPI from the no-coupling model ----------------------
        ci_mask, cd_mask, cpi, ci_cd_stats = get_ci_cd_masks(
            self.mouse_ID, self.date,
            source_model_dir=cfg.base_dir, source_prefix=cfg.base_prefix,
            resp_threshold=cfg.resp_threshold,
            invariant_thresh=cfg.invariant_thresh, cd_thresh=cfg.cd_thresh)

        results = self._assemble(base_res, cpl_res, ci_mask, cd_mask, cpi, ci_cd_stats)
        results['pca_var'] = pca.explained_variance_ratio_

        # 4) optional canonical per-group lesion (exact network_pc deltas) -----
        if run_lesion:
            lesion = run_lesion_models(
                X_cpl, Y, metadata, cpl_res, pinfo_cpl_split,
                mouse_ID=self.mouse_ID, date=self.date, skip_existing=False,
                model_dir=cfg.cpl_dir, model_prefix=cfg.cpl_prefix)
            pc_groups = [g for g in lesion['groups'] if g.startswith('network_pc')]
            results['coupling_gain_lesion'] = np.sum(
                [np.maximum(lesion['delta_frac_dev'][g], 0.0) for g in pc_groups], axis=0)

        # 5) optional CI-network vs CD-network coupling (Experiment 2) ---------
        if run_subpop and ci_mask.sum() > 0 and cd_mask.sum() > 0:
            results['subpop'] = self._run_subpop(
                X_base, Y, metadata, pinfo_base, ci_mask, cd_mask, base_res)
        else:
            results['subpop'] = None
            if run_subpop:
                print('  [Subpop] skipped — need >=1 CI and >=1 CD unit.')
        return results

    # ------------------------------------------------------------------
    def _assemble(self, base_res, cpl_res, ci_mask, cd_mask, cpi, ci_cd_stats):
        fde_base = base_res['test_frac_dev']
        fde_cpl  = cpl_res['test_frac_dev']
        ctx_base = base_res['test_frac_dev_per_ctx']
        fde_vis  = ctx_base.get(1, np.zeros_like(fde_base))
        fde_aud  = ctx_base.get(2, np.zeros_like(fde_base))

        # Coupling gain = nested ΔFDE (coupling model - no-coupling model), clipped >=0
        coupling_gain = np.maximum(fde_cpl - fde_base, 0.0)
        responsive = fde_base > self.cfg.resp_threshold
        return {
            'fde_full': fde_base,               # labelling (no-coupling) FDE
            'fde_coupling': fde_cpl,
            'fde_visual': fde_vis,
            'fde_audio': fde_aud,
            'cpi': cpi,
            'abs_cpi': np.abs(cpi),
            'responsive': responsive,
            'ci_mask': ci_mask,
            'cd_mask': cd_mask,
            'ci_cd_stats': ci_cd_stats,
            'coupling_gain': coupling_gain,
            'n_units': len(fde_base),
        }

    # ------------------------------------------------------------------
    def _run_subpop(self, X_base, Y, metadata, pinfo_base, ci_mask, cd_mask, base_res):
        """
        CI-network vs CD-network coupling: fit base + coupling-from-CI-units and
        base + coupling-from-CD-units separately (add_coupling_predictor on the
        sub-population's Y), and report each unit's nested ΔFDE relative to the
        no-coupling base. High CD-network gain on CD units / CI-network gain on CI
        units is the backbone(CI)+periphery(CD) motif.
        """
        cfg = self.cfg
        fde_base = base_res['test_frac_dev']

        def subpop_gain(mask, tag):
            n_sub = int(mask.sum())
            n_pcs = min(cfg.n_pcs, n_sub)       # PCA needs n_components <= n_units
            if n_pcs < 1:
                return np.zeros_like(fde_base)
            Xs, pinfo_s, _ = add_coupling_predictor(
                X_base, Y[:, mask], dict(pinfo_base), n_pcs=n_pcs,
                n_lag_bases=cfg.n_lag_bases, lag_frames=cfg.lag_frames)
            res, _ = self._fit(Xs, Y, metadata, pinfo_s,
                               cfg.cpl_dir + f'_{tag}', cfg.cpl_prefix + f'_{tag}')
            return np.maximum(res['test_frac_dev'] - fde_base, 0.0)

        ci_gain = subpop_gain(ci_mask, 'ci')
        cd_gain = subpop_gain(cd_mask, 'cd')
        return {'ci_coupling_gain': ci_gain, 'cd_coupling_gain': cd_gain}
