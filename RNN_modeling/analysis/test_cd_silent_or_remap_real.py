"""
test_cd_silent_or_remap_real.py
===============================
DO REAL CD NEURONS FALL SILENT IN THEIR NON-PREFERRED CONTEXT, OR STAY ACTIVE AND REMAP?

WHY THIS MATTERS (and why it is a RESULT, not a diagnostic)
-----------------------------------------------------------
A CD neuron is defined by the encoding model as "captured in only one context" — FDE = 0 in the
non-preferred context. FDE = 0 is agnostic about the cause. TWO mechanisms produce it:
  SILENCING : the neuron stops firing in its non-preferred context.
  REMAPPING : the neuron keeps firing but encodes something the task model does not capture
              (paper Fig 2d: real CD neurons REVERSE their choice preference across contexts).

The RNN settles which one is compatible with the coupling data. We built CD as SILENCED, and across
~20 configurations that ALWAYS produced CD<-CD 0.12-0.29 and CD coupling ABOVE CI — because silencing
synchronises every CD unit of a context preference into one context-locked mode that dominates the
population PCs. When we switched the model to REMAPPING (cd_remap), CI coupling rose monotonically
(0.015 -> 0.036 -> 0.084) onto the real 0.087.

REAL DATA SAYS: CI couples MORE than CD (0.087 vs 0.063; slope -0.27).
=> If real CD neurons were SILENCED, the coupling asymmetry should be INVERTED. It is not.
=> THE MODEL THEREFORE PREDICTS: real CD neurons stay ACTIVE in their non-preferred context.

This script tests that prediction directly on the imaging data — a claim the modelling ENABLES and
the encoding model alone cannot make (FDE=0 cannot distinguish silent from unexplained).

READ
----
  activity ratio (non-preferred / preferred) ~ 1.0  -> REMAPPING  (model's prediction CONFIRMED)
  activity ratio << 1 (say < 0.5)                   -> SILENCING  (prediction REFUTED; then the
                                                       coupling asymmetry needs another explanation)
Control: CI neurons should show ratio ~1 by construction (they are context-invariant).

Reads only already-computed pkls. Never writes to the real data directory.

Usage: python RNN_modeling/analysis/test_cd_silent_or_remap_real.py [--max-sessions N]
"""
import argparse
import os
import pickle

import numpy as np

BASE = "/Volumes/Akhil Data/Akhil/ProcessedData"
RESP, CI_T, CD_T = 0.1, 0.1, 0.8


def load(md, date):
    d = os.path.join(md, date)
    pb = os.path.join(d, "GLM_uni_results", "GLM_uni_full.pkl")
    ps = os.path.join(d, "glm_data_stacked.pkl")
    if not (os.path.exists(pb) and os.path.exists(ps)):
        return None
    with open(pb, "rb") as f:
        base = pickle.load(f)
    with open(ps, "rb") as f:
        st = pickle.load(f)
    if not isinstance(st, dict):
        return None
    Y = st.get("Y")
    meta = st.get("metadata")
    if Y is None or meta is None:
        return None
    fde = np.asarray(base["test_frac_dev"], float)
    ctxs = base.get("test_frac_dev_per_ctx", {})
    if 1 not in ctxs or 2 not in ctxs or Y.shape[1] != len(fde):
        return None
    fv, fa = np.asarray(ctxs[1], float), np.asarray(ctxs[2], float)
    cpi = (fv - fa) / (fv + fa + 1e-8)

    # per-frame context label
    ctx = None
    if hasattr(meta, "columns") and "context" in getattr(meta, "columns", []):
        ctx = np.asarray(meta["context"])
    elif isinstance(meta, dict) and "context" in meta:
        ctx = np.asarray(meta["context"])
    if ctx is None or len(ctx) != Y.shape[0]:
        return None
    return Y, ctx, fde, cpi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-sessions", type=int, default=None)
    a = ap.parse_args()

    rows, R_cd, R_ci = [], [], []
    for mouse in sorted(os.listdir(BASE)):
        md = os.path.join(BASE, mouse)
        if not os.path.isdir(md):
            continue
        for date in sorted(os.listdir(md)):
            if a.max_sessions and len(rows) >= a.max_sessions:
                break
            try:
                got = load(md, date)
            except Exception as e:
                print(f"  skip {mouse}/{date}: {type(e).__name__}")
                continue
            if got is None:
                continue
            Y, ctx, fde, cpi = got
            vis, aud = ctx == 1, ctx == 2
            if vis.sum() < 100 or aud.sum() < 100:
                continue
            mv, ma = Y[vis].mean(0), Y[aud].mean(0)          # mean activity per neuron per context
            resp = fde > RESP
            acpi = np.abs(cpi)
            cd = resp & (acpi >= CD_T)
            ci = resp & (acpi < CI_T)
            if cd.sum() < 10:
                continue
            # for each CD neuron: preferred = the context with the HIGHER per-context FDE (cpi sign)
            pref_vis = cpi > 0
            pref = np.where(pref_vis, mv, ma)                # activity in the PREFERRED context
            nonpref = np.where(pref_vis, ma, mv)             # activity in the NON-preferred context
            ok = cd & (pref > 1e-9)
            r_cd = (nonpref[ok] / pref[ok])
            # CI control: same ratio using the cpi sign (arbitrary for CI, ~1 expected)
            okc = ci & (np.where(pref_vis, mv, ma) > 1e-9)
            r_ci = (np.where(pref_vis, ma, mv)[okc] / np.where(pref_vis, mv, ma)[okc])
            R_cd.append(r_cd); R_ci.append(r_ci)
            rows.append((mouse, date, int(ok.sum()), float(np.median(r_cd)), float(np.median(r_ci))))
            print(f"  {mouse:10s} {date}  nCD={int(ok.sum()):4d}  median CD ratio={np.median(r_cd):.3f}"
                  f"   (CI control {np.median(r_ci):.3f})")

    if not rows:
        raise SystemExit("no usable sessions (need glm_data_stacked.pkl with Y + metadata.context)")

    Rcd = np.concatenate(R_cd); Rci = np.concatenate(R_ci)
    Rcd = Rcd[np.isfinite(Rcd)]; Rci = Rci[np.isfinite(Rci)]
    print("\n" + "=" * 76)
    print(f"POOLED — {len(rows)} sessions | CD neurons n={len(Rcd):,} | CI control n={len(Rci):,}")
    print("=" * 76)
    print(f"  CD  activity ratio (non-preferred / preferred):  median={np.median(Rcd):.3f}   "
          f"mean={Rcd.mean():.3f}")
    print(f"  CI  activity ratio (control, expect ~1):         median={np.median(Rci):.3f}   "
          f"mean={Rci.mean():.3f}")
    print(f"  fraction of CD neurons with ratio > 0.5 (clearly still active): {(Rcd > 0.5).mean():.3f}")
    print(f"  fraction of CD neurons with ratio < 0.2 (near-silent):          {(Rcd < 0.2).mean():.3f}")

    m = float(np.median(Rcd))
    print("\n  VERDICT:")
    if m > 0.7:
        print(f"    median {m:.2f} ~ 1  ==> REAL CD NEURONS STAY ACTIVE IN THEIR NON-PREFERRED CONTEXT.")
        print("    They REMAP, they do not fall silent. The model's silencing gate was the wrong object,")
        print("    and the coupling asymmetry (CI>CD) is EVIDENCE FOR REMAPPING in the data.")
    elif m < 0.5:
        print(f"    median {m:.2f} << 1 ==> REAL CD NEURONS DO GO QUIET (silencing-like).")
        print("    Then the model's silencing gate was RIGHT and the CD>CI coupling it produces needs")
        print("    another explanation. The remap story is REFUTED.")
    else:
        print(f"    median {m:.2f} — INTERMEDIATE. Partial suppression; neither pure remap nor pure silence.")
        print("    A graded cd_remap (~0.5) would be the faithful setting.")


if __name__ == "__main__":
    main()
