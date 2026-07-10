"""
test_couplings.py
=================
The full backbone/periphery coupling test, leave-one-out (target never in its own
coupling PCA), for one exported net. Reports the reference-dependence prediction:

  * GLOBAL coupling (to the whole population):  CI > CD   (the CI "backbone")
  * WITHIN-MODULE coupling (to own class):      CD > CI   (the CD "periphery")

Requires the net's base + coupling + CI/CD subpop pkls (i.e. a readout fit with
run_subpop=True). Global uses per-target leave-one-out fits (~n_responsive fits).

    python RNN_modeling/analysis/test_couplings.py --date latent_v1_rec
"""
import argparse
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

RESULTS = os.path.join(RNN_ROOT, "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="latent_v1_rec")
    ap.add_argument("--no-skip", action="store_true")
    args = ap.parse_args()
    rd = GLMReadout(RESULTS, mouse_ID="RNN", date=args.date, config=ReadoutConfig())
    skip = not args.no_skip

    print("=" * 66)
    print(f"COUPLING TESTS (leave-one-out) — {args.date}")
    print("=" * 66)

    print("\n[1] GLOBAL coupling — coupling to the WHOLE population (backbone test)")
    g = rd.global_coupling_loo(targets="responsive", skip_existing=skip, verbose=True)

    print("\n[2] WITHIN-MODULE coupling — CI-network vs CD-network (periphery test)")
    b = rd.block_coupling_loo(skip_existing=skip, verbose=True)

    ci_ci = b["mean_gain_ci_on_ci"]; cd_cd = b["mean_gain_cd_on_cd"]
    print("\n" + "=" * 66)
    print("REFERENCE-DEPENDENCE SUMMARY (leave-one-out)")
    print("=" * 66)
    print(f"  GLOBAL       : CI={g['ci_mean_gain']:.3f}  CD={g['cd_mean_gain']:.3f}  "
          f"-> CI {'>' if g['ci_gt_cd'] else '<='} CD   "
          f"[{'BACKBONE holds' if g['ci_gt_cd'] else 'backbone does NOT hold'}]")
    print(f"  WITHIN-MODULE: CI-self={ci_ci:.3f}  CD-self={cd_cd:.3f}  "
          f"-> CD {'>' if cd_cd > ci_ci else '<='} CI   "
          f"[{'PERIPHERY holds' if cd_cd > ci_ci else 'periphery does NOT hold'}]")
    print(f"  corr(global gain, |CPI|) = {g['corr_gain_abscpi']:+.3f}   (real data ≈ -0.27)")
    ref_dep = g['ci_gt_cd'] and (cd_cd > ci_ci)
    print(f"\n  Reference-dependence (global CI>CD AND within-module CD>CI): "
          f"{'YES — matches the real data' if ref_dep else 'partial / no'}")

    import pickle
    outdir = os.path.join(RESULTS, "RNN", args.date)
    with open(os.path.join(outdir, "coupling_tests_loo.pkl"), "wb") as f:
        pickle.dump({"global": g, "block": b}, f)
    print(f"\n  saved coupling_tests_loo.pkl")


if __name__ == "__main__":
    main()
