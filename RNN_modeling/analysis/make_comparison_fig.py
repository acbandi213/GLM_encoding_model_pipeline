"""
make_comparison_fig.py
======================
Headline figure for this round: leakage-corrected (LOO) coupling gain vs |CPI| for
the pf2.0 baseline (weak, U-shaped, slope ~-0.085) vs the pf4.0 + activity-penalty
model (monotone decline, slope ~-0.31, matching data r=-0.27). Reads the per-target
LOO pkls both readouts already wrote — no refitting.

    python RNN_modeling/analysis/make_comparison_fig.py
"""
import os
import sys
import pickle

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
import core.session_pipeline as sp  # noqa: E402
sp.BASE_DATA_PATH = os.path.abspath(os.path.join(RNN_ROOT, "results"))
from core.session_pipeline import get_ci_cd_masks  # noqa: E402

RES = os.path.join(RNN_ROOT, "results", "RNN")


def load_loo(date, loo_dir="GLM_uni_coupling_loo", loo_prefix="glm_uni_cpl_loo"):
    base = pickle.load(open(os.path.join(RES, date, "GLM_uni_results", "GLM_uni_full.pkl"), "rb"))
    fde = np.asarray(base["test_frac_dev"], float)
    ci, cd, cpi, _ = get_ci_cd_masks("RNN", date, source_model_dir="GLM_uni_results",
                                     source_prefix="GLM_uni", resp_threshold=0.1,
                                     invariant_thresh=0.1, cd_thresh=0.8)
    resp = fde > 0.1
    gains = np.full(len(fde), np.nan)
    d = os.path.join(RES, date, loo_dir)
    for t in np.where(resp)[0]:
        p = os.path.join(d, f"{loo_prefix}_u{t}_full.pkl")
        if os.path.exists(p):
            gains[t] = float(np.asarray(pickle.load(open(p, "rb"))["test_frac_dev"])[0]) - fde[t]
    return dict(fde=fde, cpi=cpi, ci=ci, cd=cd, resp=resp, gain=gains)


def panel(ax, D, title, color):
    ac = np.abs(D["cpi"]); ok = D["resp"] & np.isfinite(D["gain"])
    x, y = ac[ok], D["gain"][ok]
    r = float(np.corrcoef(x, y)[0, 1])
    b, a0 = np.polyfit(x, y, 1)
    bins = np.linspace(0, 1, 11); bc = 0.5 * (bins[:-1] + bins[1:]); idx = np.digitize(x, bins) - 1
    bm = np.array([y[idx == k].mean() if (idx == k).any() else np.nan for k in range(10)])
    bs = np.array([y[idx == k].std() / max(1, np.sqrt((idx == k).sum())) if (idx == k).any() else np.nan
                   for k in range(10)])
    ax.scatter(x, y, s=20, c="0.65", alpha=0.5, edgecolor="none", zorder=1)
    m = ~np.isnan(bm)
    ax.fill_between(bc[m], (bm - bs)[m], (bm + bs)[m], color=color, alpha=0.18, zorder=2)
    ax.plot(bc[m], bm[m], "-o", color=color, lw=2.5, ms=6, zorder=3)
    xs = np.linspace(0, 1, 20); ax.plot(xs, a0 + b * xs, "--", color="#333", lw=1.8, zorder=4)
    ax.text(0.96, 0.94, f"r = {r:+.2f}", transform=ax.transAxes, ha="right", va="top",
            fontsize=16, color=color, fontweight="bold")
    ax.set_title(title, fontsize=11.5)
    ax.set_xlabel("|CPI|   (0 = context-invariant, 1 = context-dependent)", fontsize=10.5)
    ax.set_xlim(0, 1); ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False)
    return r


def main():
    base = load_loo("rd_enriched_g1.2_s1_cgp")
    win = load_loo("rd_enr_g1.2_pf4.0_la0.1_s1")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    rb = panel(axes[0], base, "Baseline (place-field gain 2, no penalty)\nCD bump ≈ CI backbone → weak slope", "#c0392b")
    rw = panel(axes[1], win, "Strengthened (place-field gain 4 + activity penalty)\nCI backbone rises above CD → slope matches data", "#2f57c9")
    axes[0].set_ylabel("coupling gain  ΔFDE (coupling − base), LOO", fontsize=10.5)
    fig.suptitle("Leakage-corrected coupling vs context preference — real-data target r = −0.27",
                 fontsize=12.5, y=1.02)
    plt.tight_layout()
    out = os.path.join(RNN_ROOT, "report", "fig_coupling_slope_before_after.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"baseline r={rb:+.3f}  winner r={rw:+.3f}  -> {out}")


if __name__ == "__main__":
    main()
