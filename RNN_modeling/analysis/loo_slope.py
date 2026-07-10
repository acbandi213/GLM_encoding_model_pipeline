"""
loo_slope.py
============
Compute the leakage-corrected LOO coupling-vs-|CPI| slope (global_coupling_loo) on an
ALREADY-FIT readout directory (reuses the base + coupling pkls a prior fit() saved, so
no re-export/re-train). Also reports the fast naive slope from the saved coupling pkl.

    python RNN_modeling/analysis/loo_slope.py rd_enriched_g1.2_s1_cgp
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
import torch  # noqa: E402
torch.set_num_threads(6)
from readout.glm_readout import GLMReadout, ReadoutConfig  # noqa: E402

RESULTS = os.path.join(RNN_ROOT, "results")


def main():
    date = sys.argv[1] if len(sys.argv) > 1 else "rd_enriched_g1.2_s1_cgp"
    rd = GLMReadout(RESULTS, mouse_ID="RNN", date=date, config=ReadoutConfig())

    # naive slope from the saved base + coupling pkls
    base = rd._load_model_res(rd.cfg.base_dir, rd.cfg.base_prefix)
    cpl = rd._load_model_res(rd.cfg.cpl_dir, rd.cfg.cpl_prefix)
    from core.session_pipeline import get_ci_cd_masks
    fde_base = np.asarray(base["test_frac_dev"], float)
    fde_cpl = np.asarray(cpl["test_frac_dev"], float)
    naive_gain = np.maximum(fde_cpl - fde_base, 0.0)
    ci_mask, cd_mask, cpi, _ = get_ci_cd_masks(
        rd.mouse_ID, date, source_model_dir=rd.cfg.base_dir, source_prefix=rd.cfg.base_prefix,
        resp_threshold=rd.cfg.resp_threshold, invariant_thresh=rd.cfg.invariant_thresh,
        cd_thresh=rd.cfg.cd_thresh)
    resp = fde_base > rd.cfg.resp_threshold
    ok = resp & np.isfinite(cpi)
    slope_naive = float(np.corrcoef(np.abs(cpi)[ok], naive_gain[ok])[0, 1])
    print(f"[{date}] responsive={int(resp.sum())} CI={int(ci_mask.sum())} CD={int(cd_mask.sum())} "
          f"(visualCD={int(((cpi>=0.8)&resp).sum())} audioCD={int(((cpi<=-0.8)&resp).sum())})")
    print(f"  BASE FDE  CI={fde_base[ci_mask].mean():.3f}  CD={fde_base[cd_mask].mean():.3f}")
    print(f"  NAIVE slope(gain,|CPI|)={slope_naive:+.3f}  "
          f"CIgain={naive_gain[ci_mask].mean():.3f} CDgain={naive_gain[cd_mask].mean():.3f}")

    print("  computing LOO global coupling (target excluded from population PCA)...")
    loo = rd.global_coupling_loo(targets="responsive", skip_existing=True, verbose=True)
    print(f"\nRESULT [{date}]: naive slope={slope_naive:+.3f}  "
          f"LOO slope={loo['corr_gain_abscpi']:+.3f}  "
          f"(CI {loo['ci_mean_gain']:.3f} {'>' if loo['ci_gt_cd'] else '<='} CD {loo['cd_mean_gain']:.3f})")


if __name__ == "__main__":
    main()
