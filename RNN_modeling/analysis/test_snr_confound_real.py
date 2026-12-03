"""
test_snr_confound_real.py
=========================
Is the paper's headline coupling result (corr(coupling_gain, |CPI|) = -0.27) partly an SNR artifact?

THE CONCERN
-----------
CPI = (fde_vis - fde_aud)/(fde_vis + fde_aud + 1e-8)  [core/session_pipeline.py:625] has FIT QUALITY
in the DENOMINATOR, so a dim/badly-fit ROI gets a noise-dominated ratio pinned near |CPI|=1.
Coupling gain = FDE(behaviour+PCs) - FDE(behaviour) is ALSO estimated from the same Y. A bright ROI
has better Poisson SNR, so BOTH its FDE and its gain estimate higher. That chain alone
(bright -> high gain, bright -> low |CPI|) manufactures a NEGATIVE corr(gain,|CPI|) with zero biology.

Rate-matching cannot settle this, because rate is computed from the SAME deconvolved Y used to fit
both quantities — the estimation noise is shared. THE CLEAN TEST partials out a per-ROI SNR proxy
taken from the IMAGING PIPELINE (suite2p), which never enters the GLM:
    - mean raw fluorescence F        (brightness)
    - npix                            (ROI size)
    - skew                            (suite2p's own activity/quality measure)
    - iscell classifier probability   (ROI quality)
These are independent of the GLM fit, so partialling them breaks the shared-estimation confound.

PRE-REGISTERED READ (from the multi-lens panel, 2026-07-14):
    partial corr(gain, |CPI| | ROI SNR)  <= -0.15   -> the effect is REAL (biology survives)
                                         >  -0.08   -> >=1/3 artifact; re-specify the model's target
    (raw pooled value is -0.226; rate-matching alone already moves it to -0.149)

ALSO CHECKS THE DECILE-10 RED FLAG: the CI-CD gain gap is reportedly flat across SNR deciles 1-9 and
collapses in decile 10 (the HIGHEST-SNR bin) — where an estimation artifact should be WEAKEST and real
biology STRONGEST. That was dismissed on a small n; here we pool the top 3 deciles to give it real n.

Reads only already-fitted pkls + suite2p outputs. NEVER writes to the real data directory.

Usage:  python RNN_modeling/analysis/test_snr_confound_real.py [--max-sessions N]
"""
import argparse
import os
import pickle

import numpy as np

BASE = "/Volumes/Akhil Data/Akhil/ProcessedData"
RESP_THRESH, CI_THRESH, CD_THRESH = 0.1, 0.1, 0.8


def partial_corr(x, y, Z):
    """corr(x,y | Z) — residualize both on [1, Z] and correlate the residuals."""
    A = np.column_stack([np.ones(len(x))] + [Z[:, j] for j in range(Z.shape[1])])
    rx = x - A @ np.linalg.lstsq(A, x, rcond=None)[0]
    ry = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def load_session(md, date):
    """Return per-responsive-neuron (|CPI|, gain, snr_features) or None."""
    d = os.path.join(md, date)
    pb = os.path.join(d, "GLM_uni_results", "GLM_uni_full.pkl")
    pcdir = os.path.join(d, "GLM_uni_coupling_results")
    s2p = os.path.join(d, "suite2p", "plane0")
    if not (os.path.exists(pb) and os.path.isdir(pcdir) and os.path.isdir(s2p)):
        return None
    cand = [f for f in os.listdir(pcdir) if f.endswith("_full.pkl")]
    if not cand:
        return None
    with open(pb, "rb") as f:
        base = pickle.load(f)
    with open(os.path.join(pcdir, cand[0]), "rb") as f:
        cpl = pickle.load(f)
    fb = np.asarray(base["test_frac_dev"], float)
    fc = np.asarray(cpl["test_frac_dev"], float)
    ctx = base.get("test_frac_dev_per_ctx", {})
    if len(fb) != len(fc) or 1 not in ctx or 2 not in ctx:
        return None
    fv, fa = np.asarray(ctx[1], float), np.asarray(ctx[2], float)
    abscpi = np.abs((fv - fa) / (fv + fa + 1e-8))
    gain = fc - fb

    # --- suite2p ROI features (INDEPENDENT of the GLM fit) ---
    iscell = np.load(os.path.join(s2p, "iscell.npy"))
    sel = iscell[:, 0].astype(bool)
    if sel.sum() != len(fb):
        return None                                    # mapping not 1:1 -> skip, do not guess
    stat = np.load(os.path.join(s2p, "stat.npy"), allow_pickle=True)[sel]
    F = np.load(os.path.join(s2p, "F.npy"), mmap_mode="r")
    meanF = np.asarray(F[sel].mean(axis=1), float)     # brightness
    npix = np.array([float(s["npix"]) for s in stat])
    skew = np.array([float(s.get("skew", np.nan)) for s in stat])
    prob = iscell[sel, 1].astype(float)                # classifier probability

    resp = fb > RESP_THRESH
    if resp.sum() < 30:
        return None
    Z = np.column_stack([meanF, npix, skew, prob])[resp]
    ok = np.isfinite(Z).all(1) & np.isfinite(gain[resp]) & np.isfinite(abscpi[resp])
    if ok.sum() < 30:
        return None
    return abscpi[resp][ok], gain[resp][ok], Z[ok], fb[resp][ok]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-sessions", type=int, default=None)
    a = ap.parse_args()

    X, G, ZZ, FD, per = [], [], [], [], []
    for mouse in sorted(os.listdir(BASE)):
        md = os.path.join(BASE, mouse)
        if not os.path.isdir(md):
            continue
        for date in sorted(os.listdir(md)):
            if a.max_sessions and len(per) >= a.max_sessions:
                break
            try:
                got = load_session(md, date)
            except Exception as e:
                print(f"  skip {mouse}/{date}: {type(e).__name__}")
                continue
            if got is None:
                continue
            x, g, Z, fd = got
            raw = float(np.corrcoef(x, g)[0, 1])
            pc = partial_corr(x, g, Z)
            per.append((mouse, date, len(x), raw, pc))
            X.append(x); G.append(g); ZZ.append(Z); FD.append(fd)
            print(f"  {mouse:10s} {date} n={len(x):5d}  raw={raw:+.3f}  partial={pc:+.3f}")

    if not per:
        raise SystemExit("no sessions with base+coupling+suite2p — check paths")

    X = np.concatenate(X); G = np.concatenate(G); Z = np.vstack(ZZ); FD = np.concatenate(FD)
    raw = float(np.corrcoef(X, G)[0, 1])
    pc = partial_corr(X, G, Z)
    pr = np.array([p[3] for p in per]); pp = np.array([p[4] for p in per])

    print("\n" + "=" * 74)
    print(f"POOLED REAL DATA — {len(per)} sessions, n = {len(X):,} responsive neurons")
    print("=" * 74)
    print(f"  raw      corr(gain, |CPI|)                    = {raw:+.4f}   (paper: -0.27)")
    print(f"  PARTIAL  corr(gain, |CPI| | suite2p ROI SNR)  = {pc:+.4f}   <-- THE TEST")
    print(f"  removed by ROI-SNR: {100*(1-pc/raw):.0f}%")
    print(f"\n  per-session: raw mean={pr.mean():+.3f}  partial mean={pp.mean():+.3f}  "
          f"partial<0 in {(pp<0).mean():.0%} of sessions")
    print("\n  PRE-REGISTERED VERDICT:")
    if pc <= -0.15:
        print(f"    partial {pc:+.3f} <= -0.15  ==> EFFECT IS REAL. Biology survives the SNR control.")
        print("    The model's target stands; keep chasing a negative slope.")
    elif pc > -0.08:
        print(f"    partial {pc:+.3f} >  -0.08  ==> >=1/3 ARTIFACT. Re-specify the model's target")
        print("    to the residual effect; do not tune the network to reproduce -0.27.")
    else:
        print(f"    partial {pc:+.3f} in (-0.15,-0.08]  ==> INTERMEDIATE. Effect is real but")
        print("    materially inflated by SNR; target the partialled value, not -0.27.")

    # --- how each SNR proxy alone relates to the two axes (is the confound chain real?) ---
    names = ["meanF", "npix", "skew", "iscell_prob"]
    print("\n=== is the confound chain present? (bright -> high gain AND low |CPI|) ===")
    for j, nm in enumerate(names):
        print(f"  corr({nm:11s}, gain) = {np.corrcoef(Z[:,j],G)[0,1]:+.3f}   "
              f"corr({nm:11s}, |CPI|) = {np.corrcoef(Z[:,j],X)[0,1]:+.3f}")

    # --- the decile-10 red flag, with real n (pool the top 3 deciles) ---
    print("\n=== the CI-CD gain gap across brightness deciles (the decile-10 red flag) ===")
    b = Z[:, 0]                                    # meanF = brightness
    ci, cd = X < CI_THRESH, X >= CD_THRESH
    print(f"{'decile':>7s} {'nCI':>6s} {'nCD':>6s} {'CI gain':>9s} {'CD gain':>9s} {'gap':>9s}")
    for i in range(10):
        lo, hi = np.quantile(b, i/10), np.quantile(b, (i+1)/10)
        s = (b >= lo) & (b <= hi)
        if (s & ci).sum() < 5 or (s & cd).sum() < 5:
            continue
        gci, gcd = G[s & ci].mean(), G[s & cd].mean()
        print(f"{i+1:7d} {int((s&ci).sum()):6d} {int((s&cd).sum()):6d} {gci:9.4f} {gcd:9.4f} {gci-gcd:+9.4f}")
    top = b >= np.quantile(b, 0.7)                 # top 3 deciles pooled -> real n
    gci, gcd = G[top & ci].mean(), G[top & cd].mean()
    print(f"\n  TOP-3 DECILES POOLED (nCI={int((top&ci).sum())}, nCD={int((top&cd).sum())}): "
          f"CI {gci:.4f} vs CD {gcd:.4f}  gap {gci-gcd:+.4f}")
    print("  (If the gap VANISHES in the brightest neurons — where an SNR artifact should be WEAKEST")
    print("   and real biology STRONGEST — the headline effect is substantially an SNR artifact.)")


if __name__ == "__main__":
    main()
