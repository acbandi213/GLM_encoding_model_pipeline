"""
diagnose_fde_confound.py
========================
Why the N=256 two-axis model still gives a POSITIVE coupling slope (+0.527, want -0.27) even
though its CD population is correctly fragmented across encoding types.

The diagnosis, in one line: **coupling gain tracks LEFTOVER RESIDUAL (1 - FDE)**, and the RNN's
CI backbone is fit ~2x too well (FDE 0.477) compared to the real data (0.265), so the backbone
has no residual left to couple while CD units do -> CD couples more -> slope flips positive.

Two mechanisms, separated here:
  (1) A MEASUREMENT CONFOUND, present in BOTH model and data:
      CPI = (fde_vis - fde_aud)/(fde_vis + fde_aud + 1e-8)   [core/session_pipeline.py:625]
      is a ratio with fit quality in the DENOMINATOR -> badly-fit units get a noise-dominated
      ratio pinned near +/-1 = spuriously "CD". Those same units have more residual -> higher
      coupling gain. So low FDE inflates BOTH axes of the gate -> spurious POSITIVE slope.
      REAL data: corr(fde_v+fde_a,|CPI|) = -0.40 ... and the real data STILL yields -0.27.
      So the confound alone is NOT what separates model from data.
  (2) THE ACTUAL DISCRIMINATOR: the CI backbone's FDE.
      RNN CD units are fit like real CD units (0.191 vs 0.196) -- it is the CI units that differ
      (0.477 vs 0.265). Target: drive CI FDE down to ~0.265 (real CD/CI FDE ratio 0.74), i.e. the
      backbone needs MORE shared UNMODELED variance (that is what `ci_shared_noise` injects).

Usage
-----
  python RNN_modeling/analysis/diagnose_fde_confound.py \
      --date rd_enc_N256_s1_a9791279_cs0.7_cg0.15 [--no-real] [--no-loo]

Reads only ALREADY-FITTED pkls (RNN + real). Never refits, never writes to the real data dir.
"""
import argparse
import os
import pickle
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RNN_ROOT = os.path.abspath(os.path.join(HERE, os.pardir))
GLM_ROOT = os.path.abspath(os.path.join(RNN_ROOT, os.pardir))
for p in (RNN_ROOT, GLM_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

RESULTS = os.path.join(RNN_ROOT, "results")
REAL_BASE = "/Volumes/Akhil Data/Akhil/ProcessedData"
RESP_THRESH, CI_THRESH, CD_THRESH = 0.1, 0.1, 0.8


# ---------------------------------------------------------------- loading
def _cpi_from(res):
    """(fde_total, |CPI|, fde_vis+fde_aud) from a fitted GLM_uni_full.pkl payload."""
    fde = np.asarray(res["test_frac_dev"], float)
    ctx = res.get("test_frac_dev_per_ctx", {})
    if 1 not in ctx or 2 not in ctx:
        return None
    fv = np.asarray(ctx[1], float)
    fa = np.asarray(ctx[2], float)
    cpi = (fv - fa) / (fv + fa + 1e-8)          # session_pipeline.py:625
    return fde, np.abs(cpi), fv + fa


def load_rnn(date):
    p = os.path.join(RESULTS, "RNN", date, "GLM_uni_results", "GLM_uni_full.pkl")
    with open(p, "rb") as f:
        return _cpi_from(pickle.load(f))


def load_real(base=REAL_BASE, verbose=True):
    """Pool every fitted real session. Returns (fde, |CPI|, denom, n_sessions, per_session_corr)."""
    if not os.path.isdir(base):
        return None
    F, X, D, per = [], [], [], []
    for mouse in sorted(os.listdir(base)):
        md = os.path.join(base, mouse)
        if not os.path.isdir(md):
            continue
        for date in sorted(os.listdir(md)):
            p = os.path.join(md, date, "GLM_uni_results", "GLM_uni_full.pkl")
            if not os.path.exists(p):
                continue
            try:
                with open(p, "rb") as f:
                    got = _cpi_from(pickle.load(f))
                if got is None:
                    continue
                fde, ax, dn = got
                r = fde > RESP_THRESH
                if r.sum() < 10:
                    continue
                F.append(fde[r]); X.append(ax[r]); D.append(dn[r])
                per.append(float(np.corrcoef(dn[r], ax[r])[0, 1]))
            except Exception as e:                       # unreadable/partial session
                if verbose:
                    print(f"  skip {mouse}/{date}: {e}")
    if not F:
        return None
    return np.concatenate(F), np.concatenate(X), np.concatenate(D), len(per), np.array(per)


# ---------------------------------------------------------------- stats
def summarize(fde, abscpi, denom, label, already_resp=False):
    r = np.ones(len(fde), bool) if already_resp else (fde > RESP_THRESH)
    f, x, d = fde[r], abscpi[r], denom[r]
    ci, cd = x < CI_THRESH, x >= CD_THRESH
    q1, q4 = d <= np.quantile(d, 0.25), d >= np.quantile(d, 0.75)
    return dict(
        label=label, n_resp=int(r.sum()), frac_resp=float(r.mean()),
        frac_ci=float(ci.mean()), frac_cd=float(cd.mean()),
        fde_ci=float(f[ci].mean()) if ci.any() else np.nan,
        fde_cd=float(f[cd].mean()) if cd.any() else np.nan,
        ratio=float(f[cd].mean() / f[ci].mean()) if (ci.any() and cd.any()) else np.nan,
        corr_fde_cpi=float(np.corrcoef(d, x)[0, 1]),
        worst_fracCD=float((x[q1] >= CD_THRESH).mean()),
        best_fracCD=float((x[q4] >= CD_THRESH).mean()),
        _f=f, _x=x, _d=d,
    )


def partial_corr(x, y, z):
    """corr(x,y | z), residualizing both on [1, z]."""
    Z = np.column_stack([np.ones_like(z), z])
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1])


# ---------------------------------------------------------------- figure
def make_figure(rnn, real, gain=None, out=None):
    n = 4 if gain is not None else 3
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.1))

    # panel 1: |CPI| vs fit quality — the confound, both datasets
    ax = axes[0]
    if real is not None:
        ax.scatter(real["_d"], real["_x"], s=1, alpha=0.06, color="#888", rasterized=True,
                   label=f"real (n={real['n_resp']:,})")
    ax.scatter(rnn["_d"], rnn["_x"], s=26, alpha=0.75, color="#d62728",
               edgecolor="k", linewidth=0.3, label=f"RNN (n={rnn['n_resp']})")
    ax.axhline(CD_THRESH, ls="--", c="k", lw=1)
    ax.text(0.98, CD_THRESH + 0.02, "CD threshold", ha="right", fontsize=8)
    ax.set_xlabel("fit quality  (fde_vis + fde_aud)")
    ax.set_ylabel("|CPI|")
    ttl = f"|CPI| is fit-quality driven\nRNN r={rnn['corr_fde_cpi']:+.2f}"
    if real is not None:
        ttl += f"   real r={real['corr_fde_cpi']:+.2f}"
    ax.set_title(ttl, fontsize=10)
    ax.set_xlim(0, min(2.0, np.percentile(rnn["_d"], 99)))
    ax.legend(fontsize=8, loc="upper right")

    # panel 2: fraction labelled CD by fit-quality quartile
    ax = axes[1]
    w = 0.38
    xs = np.arange(4)
    def byq(s):
        out_ = []
        for i in range(4):
            lo, hi = np.quantile(s["_d"], i / 4), np.quantile(s["_d"], (i + 1) / 4)
            m = (s["_d"] >= lo) & (s["_d"] <= hi)
            out_.append((s["_x"][m] >= CD_THRESH).mean())
        return out_
    if real is not None:
        ax.bar(xs - w / 2, byq(real), w, color="#888", label="real")
    ax.bar(xs + w / 2, byq(rnn), w, color="#d62728", label="RNN")
    ax.set_xticks(xs); ax.set_xticklabels(["worst", "2nd", "3rd", "best"])
    ax.set_xlabel("fit-quality quartile"); ax.set_ylabel("fraction labelled CD")
    ax.set_title("The RNN's CD label ≈ 'badly-fit unit'\n(85% of worst quartile)", fontsize=10)
    ax.legend(fontsize=8)

    # panel 3: mean FDE of CI vs CD units — THE discriminator
    ax = axes[2]
    xs = np.arange(2)
    if real is not None:
        ax.bar(xs - w / 2, [real["fde_ci"], real["fde_cd"]], w, color="#888", label="real")
    ax.bar(xs + w / 2, [rnn["fde_ci"], rnn["fde_cd"]], w, color="#d62728", label="RNN")
    ax.set_xticks(xs); ax.set_xticklabels(["CI units", "CD units"])
    ax.set_ylabel("mean FDE")
    ax.set_title("THE ANOMALY: the CI backbone is fit ~2× too well\n"
                 f"CI {rnn['fde_ci']:.3f} vs real {real['fde_ci'] if real else float('nan'):.3f} "
                 f"| CD matches", fontsize=10)
    ax.legend(fontsize=8)
    if real is not None:
        ax.annotate("", xy=(0.19, real["fde_ci"]), xytext=(0.19, rnn["fde_ci"]),
                    arrowprops=dict(arrowstyle="<->", color="b", lw=1.5))
        ax.text(0.24, (real["fde_ci"] + rnn["fde_ci"]) / 2, "target\n↓", color="b", fontsize=8)

    # panel 4: slope vs fit-quality restriction
    if gain is not None:
        ax = axes[3]
        qs, ss, ns = [], [], []
        for q in (0.0, 0.25, 0.5, 0.75):
            m = rnn["_d"] >= np.quantile(rnn["_d"], q)
            if m.sum() > 8:
                qs.append(f"top {int((1-q)*100)}%")
                ss.append(np.corrcoef(rnn["_x"][m], gain[m])[0, 1])
                ns.append(int(m.sum()))
        ax.bar(range(len(ss)), ss, color=["#d62728" if v > 0 else "#2ca02c" for v in ss])
        ax.axhline(0, c="k", lw=1)
        ax.axhline(-0.27, ls="--", c="g", lw=1.2)
        ax.text(len(ss) - 0.5, -0.25, "data −0.27", ha="right", color="g", fontsize=8)
        ax.set_xticks(range(len(ss)))
        ax.set_xticklabels([f"{a}\nn={b}" for a, b in zip(qs, ns)], fontsize=8)
        ax.set_ylabel("corr(coupling gain, |CPI|)")
        ax.set_title("Slope decays as the confound predicts\n(restricting to well-fit units)", fontsize=10)

    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=140, bbox_inches="tight")
        print(f"\nfigure -> {out}")
    return fig


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="rd_enc_N256_s1_a9791279_cs0.7_cg0.15")
    ap.add_argument("--no-real", action="store_true", help="skip the real-data comparison")
    ap.add_argument("--no-loo", action="store_true", help="skip the cached-LOO gain panel")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    got = load_rnn(a.date)
    if got is None:
        raise SystemExit(f"no per-context FDE in {a.date}")
    rnn = summarize(*got, label=f"RNN {a.date}")

    real = None
    if not a.no_real:
        r = load_real()
        if r is None:
            print(f"[real data not available at {REAL_BASE} — skipping comparison]")
        else:
            F, X, D, nses, per = r
            real = summarize(F, X, D, label=f"REAL pooled ({nses} sessions)", already_resp=True)
            real["n_sessions"] = nses
            real["per_session_corr"] = per

    gain = None
    if not a.no_loo:
        try:
            import torch
            torch.set_num_threads(4)
            from readout.glm_readout import GLMReadout, ReadoutConfig
            rd = GLMReadout(RESULTS, mouse_ID="RNN", date=a.date,
                            config=ReadoutConfig(include_velocity=True))
            loo = rd.global_coupling_loo(targets="responsive", skip_existing=True, verbose=False)
            g = loo["gain"]
            fde = got[0]
            gain = g[fde > RESP_THRESH]
            if not np.isfinite(gain).all():
                gain = None
        except Exception as e:
            print(f"[LOO gain unavailable ({e}) — skipping that panel]")

    hdr = f"{'quantity':34s} {'REAL':>12s} {'RNN':>12s}"
    print("\n" + hdr); print("-" * len(hdr))
    for k, nm, f in [("n_resp", "responsive units", "d"), ("frac_resp", "fraction responsive", ".3f"),
                     ("frac_ci", "CI fraction", ".3f"), ("frac_cd", "CD fraction", ".3f"),
                     ("fde_ci", "mean FDE of CI units", ".3f"), ("fde_cd", "mean FDE of CD units", ".3f"),
                     ("ratio", "FDE ratio CD/CI", ".3f"),
                     ("corr_fde_cpi", "corr(fitquality,|CPI|)", "+.3f"),
                     ("worst_fracCD", "worst quartile -> frac CD", ".3f"),
                     ("best_fracCD", "best quartile  -> frac CD", ".3f")]:
        rv = format(real[k], f) if real else "n/a"
        print(f"{nm:34s} {rv:>12s} {format(rnn[k], f):>12s}")

    if gain is not None:
        X, D = rnn["_x"], rnn["_d"]
        print(f"\ncorr(gain,|CPI|)                    = {np.corrcoef(X, gain)[0,1]:+.4f}   (data -0.27)")
        print(f"corr(fit quality, gain)             = {np.corrcoef(D, gain)[0,1]:+.4f}")
        print(f"partial corr(gain,|CPI| | quality)  = {partial_corr(X, gain, D):+.4f}"
              "   (does NOT collapse -> confound is a large driver, not the whole story)")

    if real is not None:
        print(f"\nreal per-session corr(fitquality,|CPI|): mean={real['per_session_corr'].mean():+.3f} "
              f"across {real['n_sessions']} sessions [{real['per_session_corr'].min():+.3f}, "
              f"{real['per_session_corr'].max():+.3f}]")
        print("\n=> The confound exists in the REAL data too, yet the real slope is -0.27.")
        print("   The discriminator is the CI backbone's FDE: "
              f"RNN {rnn['fde_ci']:.3f} vs real {real['fde_ci']:.3f} (CD matches: "
              f"{rnn['fde_cd']:.3f} vs {real['fde_cd']:.3f}).")
        print(f"   TARGET: drive CI FDE -> ~{real['fde_ci']:.3f} (CD/CI ratio {real['ratio']:.2f}, "
              f"CD fraction {real['frac_cd']:.3f}).")

    out = a.out or os.path.join(RNN_ROOT, "report", f"fig_fde_confound_{a.date}.png")
    make_figure(rnn, real, gain=gain, out=out)


if __name__ == "__main__":
    main()
