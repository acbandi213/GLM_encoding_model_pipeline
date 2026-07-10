"""
make_paired_fig.py
=================
Paired (same random-init) comparison of the leakage-corrected coupling slope:
baseline (place-field gain 2, no penalty) vs strengthened (gain 4 + activity penalty),
for matched seeds. Because seed S sets the SAME initial weights + task RNG in both, the
per-seed pair isolates the lever effect from the (large) seed-init variance. Slopegraph
+ paired-diff stats. Reads report/seed_loo.csv.

    python RNN_modeling/analysis/make_paired_fig.py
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
OUT = os.path.join(REPORT, "fig_paired_slopes.png")

WIN = "pf4.0_la0.1"
BASE = "pf2.0_la0.0"


def load(key):
    out = {}
    with open(SEED_LOO) as f:
        for r in csv.DictReader(f):
            if key in r.get("tag", "") and r.get("slope_loo") not in ("", None) and r["seed"].isdigit():
                out[int(r["seed"])] = float(r["slope_loo"])
    return out


def paired_stats(base, win):
    seeds = sorted(set(base) & set(win))
    d = np.array([win[s] - base[s] for s in seeds], float)
    m = float(d.mean()); sd = float(d.std(ddof=1)) if len(d) > 1 else 0.0
    sem = sd / np.sqrt(len(d)) if len(d) > 1 else 0.0
    t = m / sem if sem > 0 else float("nan")
    return seeds, d, m, sem, t


def main():
    base = load("_" + BASE + "_s")
    win = load("_" + WIN + "_s")
    seeds, d, m, sem, t = paired_stats(base, win)

    fig, ax = plt.subplots(figsize=(6.8, 5))
    cmap = plt.get_cmap("viridis")
    for i, s in enumerate(seeds):
        c = cmap(i / max(1, len(seeds) - 1))
        ax.plot([0, 1], [base[s], win[s]], "-o", color=c, lw=1.8, ms=7, alpha=0.85, zorder=3)
        ax.text(-0.03, base[s], f"s{s}", ha="right", va="center", fontsize=9, color=c)
    # group means
    bm = np.mean([base[s] for s in seeds]); wm = np.mean([win[s] for s in seeds])
    ax.plot([0, 1], [bm, wm], "-", color="0.15", lw=3.2, zorder=4)
    ax.scatter([0, 1], [bm, wm], color="0.15", s=90, zorder=5)
    ax.axhline(0, color="0.6", lw=1)
    ax.axhline(-0.27, color="#c0392b", lw=1.5, ls="--")
    ax.text(1.02, -0.27, "data −0.27", ha="left", va="center", fontsize=10, color="#c0392b")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["baseline\n(pf 2, no penalty)", "strengthened\n(pf 4 + penalty)"], fontsize=11)
    ax.set_ylabel("coupling slope  r(ΔFDE, |CPI|)  (LOO)", fontsize=11)
    ax.set_xlim(-0.18, 1.35)
    n_help = int((d < 0).sum())
    sig = f"paired Δ = {m:+.3f} ± {sem:.3f}  (t={t:.1f}, n={len(seeds)}, not sig.)"
    ax.set_title(f"Same-init pairs: levers help {n_help}/{len(seeds)} seeds, but the spread swamps the shift\n{sig}",
                 fontsize=11.5)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(OUT, dpi=150, bbox_inches="tight")
    print(f"wrote {OUT}")
    print(f"  pairs (seed: base -> win): " + ", ".join(f"{s}:{base[s]:+.2f}->{win[s]:+.2f}" for s in seeds))
    print(f"  paired diff = {m:+.3f} ± {sem:.3f}  t={t:.2f}  n={len(seeds)}")


if __name__ == "__main__":
    main()
