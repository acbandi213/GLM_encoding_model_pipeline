"""
make_seed_fig.py
================
Per-seed leakage-corrected coupling slope, strengthened config vs baseline, from
report/seed_loo.csv. Shows the seed spread (the point of the multi-seed run) with
mean +/- SEM and the data target r = -0.27.

    python RNN_modeling/analysis/make_seed_fig.py
"""
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RNN_ROOT = os.path.abspath(os.path.join(HERE, os.pardir))
REPORT = os.path.join(RNN_ROOT, "report")
SEED_LOO = os.path.join(REPORT, "seed_loo.csv")
OUT = os.path.join(REPORT, "fig_seed_slopes.png")

WIN = "pf4.0_la0.1"
BASE = "pf2.0_la0.0"
BASE_SEED1 = ("rd_enriched_g1.2_s1_cgp", -0.085)   # shipped baseline (own tag, add if not in csv)


def load(key):
    out = {}
    if os.path.exists(SEED_LOO):
        with open(SEED_LOO) as f:
            for r in csv.DictReader(f):
                if key in r.get("tag", "") and r.get("slope_loo") not in ("", None):
                    out[r["seed"]] = float(r["slope_loo"])
    return out


def main():
    win = load("_" + WIN + "_s")
    base = load("_" + BASE + "_s")
    base_vals = list(base.values())
    # fall back to the shipped baseline net only if we have <3 driver-tagged baseline seeds
    if len(base_vals) < 3 and BASE_SEED1[1] not in base_vals:
        base_vals = [BASE_SEED1[1]] + base_vals
    win_vals = list(win.values())

    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    groups = [("baseline\n(pf 2, no penalty)", base_vals, "#c0392b", 0),
              ("strengthened\n(pf 4 + penalty)", win_vals, "#2f57c9", 1)]
    for label, vals, color, x in groups:
        v = np.array(vals, float); v = v[np.isfinite(v)]
        if len(v) == 0:
            continue
        jit = (np.arange(len(v)) - (len(v) - 1) / 2) * 0.045
        ax.scatter(np.full(len(v), x) + jit, v, s=60, color=color, alpha=0.6, edgecolor="white", zorder=3)
        m = v.mean(); sem = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0
        ax.plot([x - 0.18, x + 0.18], [m, m], color=color, lw=3, zorder=4)
        if sem > 0:
            ax.add_patch(plt.Rectangle((x - 0.18, m - sem), 0.36, 2 * sem, color=color, alpha=0.15, zorder=2))
        ax.text(x + 0.24, m, f"mean {m:+.2f}\n(n={len(v)})", ha="left", va="center",
                fontsize=10.5, color=color, fontweight="bold")

    ax.axhline(0, color="0.6", lw=1, ls="-")
    ax.axhline(-0.27, color="0.25", lw=1.6, ls="--")
    ax.text(1.78, -0.27, "data\n−0.27", ha="left", va="center", fontsize=10, color="0.25")
    ax.set_xticks([0, 1]); ax.set_xticklabels([g[0] for g in groups], fontsize=11)
    ax.set_ylabel("coupling slope  r(ΔFDE, |CPI|)  (LOO)", fontsize=11)
    ax.set_xlim(-0.5, 2.05)
    ax.set_title("Per-seed coupling slope — both configs swing wildly, distributions overlap", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(OUT, dpi=150, bbox_inches="tight")
    print(f"wrote {OUT}  (winner n={len(win_vals)}, baseline n={len(base_vals)})")


if __name__ == "__main__":
    main()
