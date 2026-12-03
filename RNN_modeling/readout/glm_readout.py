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
import pickle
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
    run_lesion_models, subpop_coupling_gain_loo,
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
    # Audio predictor temporal support onset (cm). Real data: 50 (audio plays past
    # a corridor point). RNN: 0 — audio & visual evidence are simultaneous, so the
    # audio stimulus predictor must get the SAME frame-0 support as visual, else
    # early audio activity is unreadable and no audio-preferring (CPI<0) units appear.
    audio_start_position: float = 0.0
    # Include velocity × position predictors. Off for the enriched/latent models; ON for the
    # behavioral model, whose whole premise is that the network's self-generated MOVEMENT
    # (injected into y_velocity/x_velocity by export_behav) must be modeled so CI movement-
    # encoders are well-fit and movement can be regressed out (the A2 falsification test).
    include_velocity: bool = False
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
        dms, names, pinfo = generate_predictors(
            glm_data_dict, include_velocity=self.cfg.include_velocity,
            audio_start_position=self.cfg.audio_start_position)
        X, Y, metadata, groups = stack_design_matrices(
            glm_data_dict, dms, pinfo, neural_metric='deconv', print_summary=print_summary)
        save_glm_data(X, Y, dms, names, pinfo, metadata, groups, self.mouse_ID, self.date)

    def _load_filtered(self, verbose=False):
        """open_glm_stacked_data (Y_SCALE + smoothing) then restrict to unisensory."""
        X, Y, metadata, _, pinfo, _ = open_glm_stacked_data(
            self.mouse_ID, self.date, print_summary=verbose)
        return self._filter_contexts(X, Y, metadata) + (pinfo,)

    def _fit(self, X, Y, metadata, pinfo, model_dir, model_prefix, contexts=None):
        pinfo_split, fgs = prepare_features_for_glm(pinfo)
        ctx = list(self.cfg.contexts) if contexts is None else list(contexts)
        model_cv, all_results, _, _ = fit_glm_single_session(
            X, Y, metadata, fgs, pinfo_split, self.mouse_ID, self.date,
            model_dir=model_dir, model_prefix=model_prefix, contexts=ctx)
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

    # ==================================================================
    # Phase 1 — analysis hardening (no retraining). Each method below is
    # reusable at every sweep point and reads the pkls a prior fit() saved.
    # ==================================================================
    def _model_pkl_path(self, model_dir, model_prefix):
        return os.path.join(self.base_data_path, self.mouse_ID, self.date,
                            model_dir, f'{model_prefix}_full.pkl')

    def _load_model_res(self, model_dir, model_prefix):
        path = self._model_pkl_path(model_dir, model_prefix)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f'Saved model not found: {path}\n'
                f'Run fit(run_subpop=True) for this network first.')
        with open(path, 'rb') as f:
            return pickle.load(f)

    # ------------------------------------------------------------------
    # §1.1 Backbone/periphery block-coupling double dissociation (Fig 4h–l)
    # ------------------------------------------------------------------
    def block_coupling(self, ci_tag: str = 'ci', cd_tag: str = 'cd',
                       verbose: bool = True) -> Dict:
        """
        First-class backbone(CI)/periphery(CD) block-coupling test.

        Reads the three models a `fit(run_subpop=True)` saved:
          * no-coupling base            (labelling model, GLM_uni)
          * CI-network coupling model   (coupling PCs from CI units only)
          * CD-network coupling model   (coupling PCs from CD units only)
        and asks whether CI units are predicted better by *other CI* units and
        CD units by *other CD* units — the double dissociation that mirrors the
        real Fig 4 (sign + rough 5x ratio), reproducible as a regression test on
        results/RNN/latent_v1_rec.

        Returns per-unit CI-net / CD-net gains, the 2x2 block matrix of mean
        per-class gains (+SEM), and the two |CPI|-scaling correlations.

        WARNING — SELF-PREDICTION LEAKAGE (use `block_coupling_loo` for the real
        result): the subpopulation coupling PCs are fit on Y[:, class_mask],
        which INCLUDES the target unit itself, and the lag-0 basis carries the
        target's instantaneous activity. So the DIAGONAL cells (CI-net→CI,
        CD-net→CD) are inflated by units predicting themselves (a CD unit is 1/8
        of the CD PCA), while the OFF-diagonal cells are clean. This alone
        manufactures the ~5x "double dissociation" and the ±sign |CPI|
        correlations. Verified: excluding the target collapses CI-net→CI
        0.209→0.032 and CD-net→CD 0.434→0.121. This method is kept only to
        reproduce the naive (leaky) pkl-based numbers as a regression check; the
        scientific result is `block_coupling_loo`.

        NOTE (magnitude caveat, separate from the leakage): model coupling gains
        are also inflated vs data because recurrent noise is the only shared
        pathway — coupling is DIRECTIONAL evidence, not a quantitative anchor.
        """
        cfg = self.cfg
        base = self._load_model_res(cfg.base_dir, cfg.base_prefix)
        ci_net = self._load_model_res(cfg.cpl_dir + f'_{ci_tag}',
                                      cfg.cpl_prefix + f'_{ci_tag}')
        cd_net = self._load_model_res(cfg.cpl_dir + f'_{cd_tag}',
                                      cfg.cpl_prefix + f'_{cd_tag}')

        fde = np.asarray(base['test_frac_dev'], float)
        ci_mask, cd_mask, cpi, ci_cd_stats = get_ci_cd_masks(
            self.mouse_ID, self.date,
            source_model_dir=cfg.base_dir, source_prefix=cfg.base_prefix,
            resp_threshold=cfg.resp_threshold,
            invariant_thresh=cfg.invariant_thresh, cd_thresh=cfg.cd_thresh)

        # Nested ΔFDE of each subpopulation-coupling model vs the no-coupling base.
        # Unclipped here so the block matrix / correlations match the raw
        # regression numbers; clip only where a non-negative gain is needed.
        gain_ci = np.asarray(ci_net['test_frac_dev'], float) - fde   # CI-network gain
        gain_cd = np.asarray(cd_net['test_frac_dev'], float) - fde   # CD-network gain
        resp = fde > cfg.resp_threshold
        abs_cpi = np.abs(cpi)

        def _mean(a, m):
            return float(np.mean(a[m])) if m.any() else float('nan')

        def _sem(a, m):
            n = int(m.sum())
            return float(np.std(a[m], ddof=1) / np.sqrt(n)) if n > 1 else float('nan')

        def _corr(x, y):
            if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
                return float('nan')
            return float(np.corrcoef(x, y)[0, 1])

        # rows = target unit class, cols = source network
        block = np.array([[_mean(gain_ci, ci_mask), _mean(gain_cd, ci_mask)],
                          [_mean(gain_ci, cd_mask), _mean(gain_cd, cd_mask)]])
        block_sem = np.array([[_sem(gain_ci, ci_mask), _sem(gain_cd, ci_mask)],
                              [_sem(gain_ci, cd_mask), _sem(gain_cd, cd_mask)]])

        out = {
            'gain_ci': gain_ci, 'gain_cd': gain_cd,
            'ci_mask': ci_mask, 'cd_mask': cd_mask,
            'cpi': cpi, 'abs_cpi': abs_cpi, 'responsive': resp,
            'block_matrix': block, 'block_matrix_sem': block_sem,
            'block_rows': ['CI units', 'CD units'],
            'block_cols': ['CI-network', 'CD-network'],
            'mean_gain_ci_on_ci': block[0, 0], 'mean_gain_cd_on_ci': block[0, 1],
            'mean_gain_ci_on_cd': block[1, 0], 'mean_gain_cd_on_cd': block[1, 1],
            'corr_abscpi_gain_ci': _corr(abs_cpi[resp], gain_ci[resp]),
            'corr_abscpi_gain_cd': _corr(abs_cpi[resp], gain_cd[resp]),
            'n_ci': int(ci_mask.sum()), 'n_cd': int(cd_mask.sum()),
            'n_responsive': int(resp.sum()),
            'ci_cd_stats': ci_cd_stats,
        }
        out['diag_ratio_ci'] = (out['mean_gain_ci_on_ci'] / out['mean_gain_cd_on_ci']
                                if out['mean_gain_cd_on_ci'] > 0 else float('inf'))
        out['diag_ratio_cd'] = (out['mean_gain_cd_on_cd'] / out['mean_gain_ci_on_cd']
                                if out['mean_gain_ci_on_cd'] > 0 else float('inf'))
        if verbose:
            print('  [block-coupling] backbone/periphery double dissociation')
            print(f'    CI units (n={out["n_ci"]}): CI-net gain={block[0,0]:.3f}  '
                  f'CD-net gain={block[0,1]:.3f}  (ratio {out["diag_ratio_ci"]:.1f}x)')
            print(f'    CD units (n={out["n_cd"]}): CI-net gain={block[1,0]:.3f}  '
                  f'CD-net gain={block[1,1]:.3f}  (ratio {out["diag_ratio_cd"]:.1f}x)')
            print(f'    corr(|CPI|, CI-net gain)={out["corr_abscpi_gain_ci"]:+.3f}  '
                  f'corr(|CPI|, CD-net gain)={out["corr_abscpi_gain_cd"]:+.3f}')
        return out

    # ------------------------------------------------------------------
    # §1.1 (corrected) Leave-target-out block coupling — removes the
    # self-prediction leakage that inflates block_coupling()'s diagonal.
    # ------------------------------------------------------------------
    def _loo_diagonal_gain(self, class_mask, X_base, Y, metadata, pinfo_base,
                           base_fde, tag, skip_existing):
        """
        Per-target leave-one-out coupling gain for the units IN `class_mask`,
        delegating to the shared pipeline helper `subpop_coupling_gain_loo` (one
        source of truth for the RNN readout and the real-data model): for each
        target u, the class's coupling PCs are fit on Y[:, class_mask] with u
        EXCLUDED, then u is fit alone. Only the diagonal (target's own class)
        needs this; off-diagonal cells are already leakage-free.
        """
        cfg = self.cfg
        return subpop_coupling_gain_loo(
            X_base, Y, metadata, dict(pinfo_base),
            source_mask=class_mask, target_indices=np.where(class_mask)[0],
            base_fde=base_fde, mouse_ID=self.mouse_ID, date=self.date,
            model_dir=f'{cfg.cpl_dir}_{tag}_loo', model_prefix=f'{cfg.cpl_prefix}_{tag}_loo',
            n_pcs=cfg.n_pcs, n_lag_bases=cfg.n_lag_bases, lag_frames=cfg.lag_frames,
            contexts=tuple(cfg.contexts), skip_existing=skip_existing)

    def block_coupling_loo(self, ci_tag: str = 'ci', cd_tag: str = 'cd',
                           skip_existing: bool = True, verbose: bool = True) -> Dict:
        """
        Leakage-corrected backbone/periphery block coupling. Same 2x2 structure
        as `block_coupling`, but each DIAGONAL cell is recomputed leave-one-out
        (target excluded from its own class's coupling PCA) via per-unit refits;
        OFF-diagonal cells reuse the shared subpop pkls (already leakage-free,
        since the target is not in the other class). This is the trustworthy
        §1.1 result and what the sweep should use.

        Requires the shared subpop models from fit(run_subpop=True). For the
        recurrent net (16 CI + 8 CD) this is 24 fast single-unit refits.
        """
        cfg = self.cfg
        X_base, Y, metadata, pinfo_base = self._load_filtered(verbose=False)
        base = self._load_model_res(cfg.base_dir, cfg.base_prefix)
        fde_base = np.asarray(base['test_frac_dev'], float)
        ci_mask, cd_mask, cpi, ci_cd_stats = get_ci_cd_masks(
            self.mouse_ID, self.date,
            source_model_dir=cfg.base_dir, source_prefix=cfg.base_prefix,
            resp_threshold=cfg.resp_threshold,
            invariant_thresh=cfg.invariant_thresh, cd_thresh=cfg.cd_thresh)
        resp = fde_base > cfg.resp_threshold
        abs_cpi = np.abs(cpi)

        # Off-diagonal (clean) from the shared subpop coupling models.
        ci_net = self._load_model_res(cfg.cpl_dir + f'_{ci_tag}', cfg.cpl_prefix + f'_{ci_tag}')
        cd_net = self._load_model_res(cfg.cpl_dir + f'_{cd_tag}', cfg.cpl_prefix + f'_{cd_tag}')
        gain_ci = np.asarray(ci_net['test_frac_dev'], float) - fde_base   # CI-net gain (shared PCA)
        gain_cd = np.asarray(cd_net['test_frac_dev'], float) - fde_base   # CD-net gain (shared PCA)

        # Diagonal (leave-one-out): overwrite the leaky within-class gains.
        if ci_mask.sum() > 1:
            loo_ci = self._loo_diagonal_gain(ci_mask, X_base, Y, metadata,
                                             pinfo_base, fde_base, ci_tag, skip_existing)
            gain_ci = np.where(ci_mask, loo_ci, gain_ci)
        if cd_mask.sum() > 1:
            loo_cd = self._loo_diagonal_gain(cd_mask, X_base, Y, metadata,
                                             pinfo_base, fde_base, cd_tag, skip_existing)
            gain_cd = np.where(cd_mask, loo_cd, gain_cd)

        def _mean(a, m):
            return float(np.mean(a[m])) if m.any() else float('nan')

        def _sem(a, m):
            n = int(m.sum())
            return float(np.std(a[m], ddof=1) / np.sqrt(n)) if n > 1 else float('nan')

        def _corr(x, y):
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
                return float('nan')
            return float(np.corrcoef(x[ok], y[ok])[0, 1])

        block = np.array([[_mean(gain_ci, ci_mask), _mean(gain_cd, ci_mask)],
                          [_mean(gain_ci, cd_mask), _mean(gain_cd, cd_mask)]])
        block_sem = np.array([[_sem(gain_ci, ci_mask), _sem(gain_cd, ci_mask)],
                              [_sem(gain_ci, cd_mask), _sem(gain_cd, cd_mask)]])
        out = {
            'gain_ci': gain_ci, 'gain_cd': gain_cd,
            'ci_mask': ci_mask, 'cd_mask': cd_mask,
            'cpi': cpi, 'abs_cpi': abs_cpi, 'responsive': resp,
            'block_matrix': block, 'block_matrix_sem': block_sem,
            'block_rows': ['CI units', 'CD units'],
            'block_cols': ['CI-network', 'CD-network'],
            'mean_gain_ci_on_ci': block[0, 0], 'mean_gain_cd_on_ci': block[0, 1],
            'mean_gain_ci_on_cd': block[1, 0], 'mean_gain_cd_on_cd': block[1, 1],
            'corr_abscpi_gain_ci': _corr(abs_cpi[resp], gain_ci[resp]),
            'corr_abscpi_gain_cd': _corr(abs_cpi[resp], gain_cd[resp]),
            'n_ci': int(ci_mask.sum()), 'n_cd': int(cd_mask.sum()),
            'n_responsive': int(resp.sum()), 'ci_cd_stats': ci_cd_stats,
            'leave_target_out': True,
        }
        out['diag_ratio_ci'] = (out['mean_gain_ci_on_ci'] / out['mean_gain_cd_on_ci']
                                if out['mean_gain_cd_on_ci'] > 0 else float('inf'))
        out['diag_ratio_cd'] = (out['mean_gain_cd_on_cd'] / out['mean_gain_ci_on_cd']
                                if out['mean_gain_ci_on_cd'] > 0 else float('inf'))
        if verbose:
            print('  [block-coupling LOO] leakage-corrected (target excluded from own-class PCA)')
            print(f'    CI units (n={out["n_ci"]}): CI-net gain={block[0,0]:.3f}  '
                  f'CD-net gain={block[0,1]:.3f}  (ratio {out["diag_ratio_ci"]:.2f}x)')
            print(f'    CD units (n={out["n_cd"]}): CI-net gain={block[1,0]:.3f}  '
                  f'CD-net gain={block[1,1]:.3f}  (ratio {out["diag_ratio_cd"]:.2f}x)')
            print(f'    corr(|CPI|, CI-net gain)={out["corr_abscpi_gain_ci"]:+.3f}  '
                  f'corr(|CPI|, CD-net gain)={out["corr_abscpi_gain_cd"]:+.3f}')
        return out

    def global_coupling_loo(self, targets: str = 'responsive',
                            skip_existing: bool = True, verbose: bool = True) -> Dict:
        """
        GLOBAL coupling gain (a unit's coupling to the WHOLE population) with the
        target neuron EXCLUDED from the population PCA — leave-one-out.

        Tests the CI-backbone result: is coupling to the full population higher for
        CI (low |CPI|) than CD (high |CPI|) units, i.e. is the coupling-gain-vs-|CPI|
        slope NEGATIVE, as in the real PPC data (r≈−0.27)? The naive shared-PCA gain
        lets a tight, correlated CD cluster dominate the top PCs and over-predict
        ITSELF (even at 1/n it can load heavily on a PC), inflating CD coupling and
        flipping the sign. Excluding the target removes that self-prediction.

        Per-target fits (over `targets`: 'responsive' or 'cicd') are cached.
        """
        cfg = self.cfg
        X_base, Y, metadata, pinfo_base = self._load_filtered()
        base = self._load_model_res(cfg.base_dir, cfg.base_prefix)
        fde_base = np.asarray(base['test_frac_dev'], float)
        ci_mask, cd_mask, cpi, _ = get_ci_cd_masks(
            self.mouse_ID, self.date,
            source_model_dir=cfg.base_dir, source_prefix=cfg.base_prefix,
            resp_threshold=cfg.resp_threshold,
            invariant_thresh=cfg.invariant_thresh, cd_thresh=cfg.cd_thresh)
        resp = fde_base > cfg.resp_threshold
        source = np.ones(Y.shape[1], dtype=bool)          # whole population
        tgt = np.where(resp if targets == 'responsive' else (ci_mask | cd_mask))[0]

        gain = subpop_coupling_gain_loo(
            X_base, Y, metadata, dict(pinfo_base),
            source_mask=source, target_indices=tgt, base_fde=fde_base,
            mouse_ID=self.mouse_ID, date=self.date,
            model_dir='GLM_uni_coupling_loo', model_prefix='glm_uni_cpl_loo',
            n_pcs=cfg.n_pcs, n_lag_bases=cfg.n_lag_bases, lag_frames=cfg.lag_frames,
            contexts=tuple(cfg.contexts), skip_existing=skip_existing)

        def _m(m):
            v = gain[m]; v = v[np.isfinite(v)]
            return float(v.mean()) if len(v) else float('nan')
        ci_g, cd_g = _m(ci_mask), _m(cd_mask)
        ok = np.isfinite(gain) & resp
        ac, g = np.abs(cpi)[ok], gain[ok]
        corr = float(np.corrcoef(ac, g)[0, 1]) if len(ac) > 2 and np.std(ac) > 0 else float('nan')
        out = {
            'gain': gain, 'ci_mask': ci_mask, 'cd_mask': cd_mask, 'cpi': cpi,
            'responsive': resp, 'ci_mean_gain': ci_g, 'cd_mean_gain': cd_g,
            'ci_gt_cd': ci_g > cd_g, 'corr_gain_abscpi': corr,
        }
        if verbose:
            print('  [global coupling LOO] target excluded from population PCA')
            print(f'    CI units: mean global gain={ci_g:.3f}   CD units: {cd_g:.3f}   '
                  f'-> CI {">" if ci_g > cd_g else "<="} CD')
            print(f'    corr(gain, |CPI|)={corr:+.3f}  (real data ≈ -0.27; negative = CI backbone)')
        return out

    # ------------------------------------------------------------------
    # §1.2 Validate the nested coupling gain against the canonical lesion
    # ------------------------------------------------------------------
    def validate_coupling_lesion(self, skip_existing: bool = True,
                                 verbose: bool = False) -> Dict:
        """
        Compare the fast nested coupling gain (FDE_coupling − FDE_base) against
        the canonical per-group `network_pc` lesion from `run_lesion_models`
        (full model minus each PC group, refit; summed over the network_pc
        groups). Reports Pearson correlation + Bland–Altman agreement over
        responsive units.

        Rebuilds the coupling design matrix from the saved stacked data and the
        saved coupling model — no retraining, no re-export.
        """
        cfg = self.cfg
        X_base, Y, metadata, pinfo_base = self._load_filtered(verbose=verbose)
        base = self._load_model_res(cfg.base_dir, cfg.base_prefix)
        cpl = self._load_model_res(cfg.cpl_dir, cfg.cpl_prefix)
        fde_base = np.asarray(base['test_frac_dev'], float)
        fde_cpl = np.asarray(cpl['test_frac_dev'], float)
        nested_gain = np.maximum(fde_cpl - fde_base, 0.0)

        # Rebuild X_cpl exactly as fit() did (PCA on Y is deterministic).
        X_cpl, pinfo_cpl, _ = add_coupling_predictor(
            X_base, Y, dict(pinfo_base), n_pcs=cfg.n_pcs,
            n_lag_bases=cfg.n_lag_bases, lag_frames=cfg.lag_frames)
        pinfo_cpl_split, _ = prepare_features_for_glm(pinfo_cpl)

        lesion = run_lesion_models(
            X_cpl, Y, metadata, cpl, pinfo_cpl_split,
            mouse_ID=self.mouse_ID, date=self.date, skip_existing=skip_existing,
            model_dir=cfg.cpl_dir, model_prefix=cfg.cpl_prefix)
        pc_groups = [g for g in lesion['groups'] if g.startswith('network_pc')]
        lesion_gain = np.sum(
            [np.maximum(lesion['delta_frac_dev'][g], 0.0) for g in pc_groups], axis=0)

        resp = fde_base > cfg.resp_threshold
        x, y = nested_gain[resp], lesion_gain[resp]
        corr = float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and np.std(x) > 0 else float('nan')
        diff = x - y
        ba_mean = float(np.mean(diff))
        ba_sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else float('nan')

        # Partial correlation controlling for the shared full-coupling FDE term
        # (both nested and canonical contain fde_cpl by construction, so the raw
        # r overstates independence — Phase 1 audit §1.2). Reports the residual
        # agreement after that shared term is regressed out.
        c = fde_cpl[resp]
        def _r(a, b):
            return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else 0.0
        r_nl, r_nc, r_lc = _r(x, y), _r(x, c), _r(y, c)
        denom = np.sqrt(max(1e-12, (1 - r_nc ** 2) * (1 - r_lc ** 2)))
        partial_corr = float((r_nl - r_nc * r_lc) / denom)

        out = {
            'nested_gain': nested_gain, 'lesion_gain': lesion_gain,
            'responsive': resp, 'corr': corr, 'partial_corr': partial_corr,
            'ba_mean_diff': ba_mean, 'ba_sd_diff': ba_sd,
            'ba_loa': (ba_mean - 1.96 * ba_sd, ba_mean + 1.96 * ba_sd),
            'pc_groups': pc_groups,
        }
        if verbose:
            print(f'  [lesion-validate] corr(nested, canonical)={corr:.3f} '
                  f'(partial, ctrl FDE_cpl={partial_corr:.3f})  '
                  f'mean diff (nested−lesion)={ba_mean:+.3f} ± {ba_sd:.3f}')
        return out

    # ------------------------------------------------------------------
    # §1.3 Weak-form vs strong-form (remapping) CD — per-context GLM fits
    # ------------------------------------------------------------------
    def weak_vs_strong_cd(self, verbose: bool = False) -> Dict:
        """
        Distinguish weak-form CD ("silent in the non-preferred context") from
        strong-form / remapping CD ("responsive in BOTH contexts, different
        tuning"). The joint model's per-context FDE cannot tell these apart, so
        fit a separate GLM on each context's trials and read each unit's FDE in
        its NON-preferred context.

          * weak-form CD   : FDE(non-preferred fit) <= resp_threshold
          * strong-form CD : FDE(non-preferred fit)  > resp_threshold

        Also returns the joint (FDE_visual, FDE_audio) per-context FDE for the
        standing CD ratio-artifact guard scatter (flag CD units whose
        non-preferred-context FDE ≈ 0).
        """
        cfg = self.cfg
        X, Y, metadata, pinfo = self._load_filtered(verbose=verbose)

        # Per-context single-context GLM fits (own weights per context).
        ctx_dir = {1: ('GLM_uni_ctx_visual', 'glm_uni_ctx_visual'),
                   2: ('GLM_uni_ctx_audio', 'glm_uni_ctx_audio')}
        fde_ctx = {}
        cv_ctx = {}                                    # 3-fold CV FDE (robustness cross-check)
        for ctx in cfg.contexts:
            mdir, mpre = ctx_dir.get(ctx, (f'GLM_uni_ctx{ctx}', f'glm_uni_ctx{ctx}'))
            res, _ = self._fit(X, Y, metadata, dict(pinfo), mdir, mpre, contexts=[ctx])
            fde_ctx[ctx] = np.asarray(res['test_frac_dev'], float)
            cv_ctx[ctx] = np.asarray(res.get('cv_frac_dev', res['test_frac_dev']), float)

        # CI/CD labelling from the joint no-coupling base (same as everywhere).
        base = self._load_model_res(cfg.base_dir, cfg.base_prefix)
        fde_base = np.asarray(base['test_frac_dev'], float)
        ctx_joint = base['test_frac_dev_per_ctx']
        fde_vis_joint = np.asarray(ctx_joint.get(1, np.zeros_like(fde_base)), float)
        fde_aud_joint = np.asarray(ctx_joint.get(2, np.zeros_like(fde_base)), float)
        _, cd_mask, cpi, _ = get_ci_cd_masks(
            self.mouse_ID, self.date,
            source_model_dir=cfg.base_dir, source_prefix=cfg.base_prefix,
            resp_threshold=cfg.resp_threshold,
            invariant_thresh=cfg.invariant_thresh, cd_thresh=cfg.cd_thresh)

        thr = cfg.resp_threshold
        n_units = len(fde_base)
        pref_ctx = np.where(cpi >= 0, 1, 2)               # visual if CPI>=0 else audio
        nonpref_ctx = np.where(cpi >= 0, 2, 1)
        fde_pref = np.array([fde_ctx[pref_ctx[i]][i] for i in range(n_units)])
        fde_nonpref = np.array([fde_ctx[nonpref_ctx[i]][i] for i in range(n_units)])
        cv_nonpref = np.array([cv_ctx[nonpref_ctx[i]][i] for i in range(n_units)])

        strong_mask = cd_mask & (fde_nonpref > thr)
        weak_mask = cd_mask & (fde_nonpref <= thr)
        # A strong-form call is "robust" only if the independent 3-fold CV FDE
        # also clears threshold (audit §1.3: unit 62 has test FDE 0.14 but CV 0.10
        # — a threshold/estimator-marginal n=1 call). Kept as a candidate flag.
        strong_robust_mask = strong_mask & (cv_nonpref > thr)
        # ratio-artifact flag: CD unit whose joint non-preferred FDE is ~0
        nonpref_joint = np.where(cpi >= 0, fde_aud_joint, fde_vis_joint)
        artifact_flag = cd_mask & (nonpref_joint < 0.01)

        out = {
            'fde_ctx_fit': fde_ctx,                 # {1: visual-only fit, 2: audio-only fit}
            'cv_ctx_fit': cv_ctx,
            'fde_pref_fit': fde_pref, 'fde_nonpref_fit': fde_nonpref,
            'cv_nonpref_fit': cv_nonpref,
            'fde_visual_joint': fde_vis_joint, 'fde_audio_joint': fde_aud_joint,
            'cd_mask': cd_mask, 'cpi': cpi,
            'strong_cd_mask': strong_mask, 'weak_cd_mask': weak_mask,
            'strong_robust_cd_mask': strong_robust_mask,
            'artifact_flag': artifact_flag,
            'n_cd': int(cd_mask.sum()),
            'n_strong_cd': int(strong_mask.sum()),
            'n_strong_robust_cd': int(strong_robust_mask.sum()),
            'n_weak_cd': int(weak_mask.sum()),
            'n_artifact': int(artifact_flag.sum()),
        }
        if verbose:
            print(f'  [weak/strong CD] CD={out["n_cd"]}  '
                  f'strong-form(candidate remapping)={out["n_strong_cd"]} '
                  f'(CV-robust {out["n_strong_robust_cd"]})  '
                  f'weak-form(silent)={out["n_weak_cd"]}  '
                  f'ratio-artifact flags={out["n_artifact"]}')
        return out

    # ------------------------------------------------------------------
    # §1.4 Dimensionality metrics of the hidden activity (Kong prediction)
    # ------------------------------------------------------------------
    @staticmethod
    def dimensionality(activity: np.ndarray) -> Dict:
        """
        Participation ratio and k90 of an activity matrix.

        activity : (n_frames, n_units) exported hidden activity.

        participation_ratio = (Σλ)² / Σλ²   (λ = covariance eigenvalues);
        k90 = # PCs to reach 90% cumulative variance. Both are invariant to a
        global scale, so raw or Y_SCALE'd activity give the same answer. Kong's
        prediction: sparser / lower-recurrence networks → higher-D manifolds.
        """
        A = np.asarray(activity, float)
        A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)   # eigvalsh raises on NaN
        A = A - A.mean(axis=0, keepdims=True)
        cov = np.cov(A, rowvar=False)
        eig = np.linalg.eigvalsh(cov)
        eig = np.clip(eig, 0.0, None)[::-1]
        total = float(eig.sum())
        if total <= 0:
            return {'participation_ratio': float('nan'), 'k90': 0,
                    'k90_fraction': float('nan'), 'n_units': int(len(eig))}
        pr = float(total ** 2 / np.sum(eig ** 2))
        cum = np.cumsum(eig) / total
        k90 = int(np.searchsorted(cum, 0.90) + 1)
        return {'participation_ratio': pr, 'k90': k90,
                'k90_fraction': k90 / len(eig), 'n_units': int(len(eig))}

    def hidden_dimensionality(self, responsive_only: bool = False,
                              verbose: bool = False) -> Dict:
        """
        Participation ratio + k90 of this network's exported hidden activity,
        computed on the SMOOTHED activity the GLM actually analyzes (open_glm_
        stacked_data applies Y_SCALE + Gaussian σ=5, identical to real data).
        Smoothing suppresses the per-unit Poisson observation noise so the metric
        reflects the population manifold, not the readout's shot noise. Kong's
        prediction: sparser / lower-recurrence networks → higher-D manifolds.

        CAVEAT (from the Phase 1 audit): the recurrent<feedforward magnitude gap
        is de-noising-specific — on the RAW deconv both nets sit near ~62 (Poisson
        shot noise inflates PR). Report this on the smoothed signal only, and
        `responsive_only=True` corroborates the direction on FDE>0.1 units.

        responsive_only : restrict to units with base-model FDE > resp_threshold
                          (a fairer population than all 128 incl. dead units).
        """
        X, Y, metadata, _, _, _ = open_glm_stacked_data(
            self.mouse_ID, self.date, print_summary=False)
        if responsive_only:
            base = self._load_model_res(self.cfg.base_dir, self.cfg.base_prefix)
            resp = np.asarray(base['test_frac_dev'], float) > self.cfg.resp_threshold
            Y = Y[:, resp]
        dim = self.dimensionality(Y)
        if verbose:
            tag = 'responsive-only' if responsive_only else 'all units'
            print(f'  [dimensionality {tag}] PR={dim["participation_ratio"]:.2f}  '
                  f'k90={dim["k90"]}/{dim["n_units"]}')
        return dim
