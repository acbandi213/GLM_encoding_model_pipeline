"""
phase0_rebaseline.py
====================
E2 Phase 0 — re-baseline: settle the target quantity (0a), formalize the null (0b),
answer the N question (0c). Reads existing report/*.csv only; trains nothing, fits nothing.

    python RNN_modeling/analysis/phase0_rebaseline.py            # numbers + figures
    python RNN_modeling/analysis/phase0_rebaseline.py --no-figs  # numbers only

Writes report/fig_phase0_*.png and prints every number quoted in
report/results_2026-07-16_phase0_rebaseline.html.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RNN_ROOT = os.path.abspath(os.path.join(HERE, os.pardir))
REPORT = os.path.join(RNN_ROOT, "report")

# Real-data targets, re-derived from the mounted ProcessedData on 2026-07-16.
# ROUTE A (global, GLM_uni_coupling minus GLM_uni base, cell 43): what every
# *_loo column in every CSV actually measures.
REAL_A_CI, REAL_A_CD, REAL_SLOPE = 0.0942, 0.0371, -0.2681
# ROUTE B (GLM_all_ctx_cpl_subpop, shared-design, session-level): Fig 4j/k.
# NOT leave-one-out; carries the self-prediction leakage its own docstring warns about.
REAL_B_CI, REAL_B_CD = 0.0869, 0.0627
REAL_RESP_FRAC_39 = 0.4151  # paper's 39-session set (25,114/60,495)


# The 2026-07-16/17 multi-seed run: the encoding model's FIRST replication.
# One train hash per seed (cd_remap is export-only, so both arms share checkpoints).
ENC_MULTISEED = "b83c143a|55453187|adccbfde|39d71c3e|bf37eb77|7b73bb9f"


def load():
    d = pd.read_csv(os.path.join(REPORT, "seed_loo.csv"))
    d["fam"] = d["tag"].str.split("_").str[0]
    d["cfg"] = d["tag"].str.replace(r"_s\d+$", "", regex=True)
    d["diff"] = d["ci_gain_loo"] - d["cd_gain_loo"]
    return d


def load_multiseed():
    """The encoding baseline-vs-remap arms from the 2026-07-16/17 batch."""
    d = pd.read_csv(os.path.join(REPORT, "seed_loo.csv"))
    d = d[d.tag.str.startswith("enc_N256") & d.tag.str.contains(ENC_MULTISEED)].copy()
    # _rm0.5 is a leftover single-seed run from the historical sweep — not part of either arm.
    d["arm"] = np.where(d.tag.str.contains("_rm1.0"), "remap",
                        np.where(d.tag.str.contains("_rm"), "DROP", "baseline"))
    d = d[d.arm != "DROP"].copy()
    d["seed"] = d.tag.str.extract(r"_s(\d+)_").astype(int)
    d["diff"] = d.ci_gain_loo - d.cd_gain_loo
    return d.sort_values(["arm", "seed"])


def report_multiseed(d):
    print("\n" + "=" * 78)
    print("THE ENCODING MODEL'S FIRST MULTI-SEED RUN (N=256, route A)")
    print("=" * 78)
    for arm, g in d.groupby("arm"):
        print(f"\n--- {arm} (n={len(g)}) ---")
        print(g[["seed", "n_resp", "n_ci", "n_cd", "slope_loo",
                 "ci_gain_loo", "cd_gain_loo"]].to_string(index=False))
        for c in ["slope_loo", "ci_gain_loo", "cd_gain_loo"]:
            x = g[c].values
            print(f"  {c:12s} mean {x.mean():+.4f}  SD {x.std(ddof=1):.4f}  "
                  f"SEM {x.std(ddof=1)/np.sqrt(len(x)):.4f}")

    k, n = int((d.ci_gain_loo > d.cd_gain_loo).sum()), len(d)
    print(f"\nGATE 1: CI > CD in {k}/{n} runs (sign test p={stats.binomtest(k,n,0.5).pvalue:.5f}); "
          f"slope < 0 in {int((d.slope_loo<0).sum())}/{n}")

    piv = d.pivot_table(index="seed", columns="arm",
                        values=["ci_gain_loo", "cd_gain_loo", "slope_loo"]).dropna()
    print(f"\ncd_remap PAIRED on identical checkpoints (seeds {list(piv.index)}, n={len(piv)}):")
    for q in ["ci_gain_loo", "cd_gain_loo", "slope_loo"]:
        b, r = piv[(q, "baseline")].values, piv[(q, "remap")].values
        t, p = stats.ttest_rel(r, b)
        print(f"  {q:12s} {b.mean():+.4f} -> {r.mean():+.4f}  delta {(r-b).mean():+.4f}  "
              f"{int(((r-b)>0).sum())}/{len(b)} up  t={t:+.3f} p={p:.4f}")

    for q, assumed in [("slope_loo", 0.1298), ("ci_gain_loo", 0.0542)]:
        ss = sum(((g[q] - g[q].mean()) ** 2).sum() for _, g in d.groupby("arm"))
        print(f"  measured within-arm {q} SD = {np.sqrt(ss/(len(d)-2)):.4f}  "
              f"(Phase-0 assumed {assumed} from the enriched family)")

    print("\nDISTANCE TO TARGET (route A):")
    for arm, g in d.groupby("arm"):
        s = g.slope_loo
        sem = s.std(ddof=1) / np.sqrt(len(s))
        print(f"  {arm:9s} slope {s.mean():+.4f}+/-{sem:.4f} -> {REAL_SLOPE} is "
              f"{abs(s.mean()-REAL_SLOPE)/sem:.1f} SEM away | "
              f"CI {g.ci_gain_loo.mean():+.4f} (want {REAL_A_CI}) "
              f"CD {g.cd_gain_loo.mean():+.4f} (want {REAL_A_CD})")


def within_config_sd(d, col, min_seeds=2):
    """df-weighted pooled within-config SD = the honest seed-noise null."""
    ss, df = 0.0, 0
    for _, g in d.groupby("cfg"):
        if len(g) >= min_seeds:
            ss += ((g[col] - g[col].mean()) ** 2).sum()
            df += len(g) - 1
    return np.sqrt(ss / df), df


def seeds_needed(sd, delta, paired=True, alpha=0.05, power=0.80):
    """Exact noncentral-t search. paired=True -> one-sample; else per-arm two-sample."""
    for n in range(2, 4001):
        if paired:
            dfree, nc = n - 1, abs(delta) / sd * np.sqrt(n)
        else:
            dfree, nc = 2 * n - 2, abs(delta) / sd * np.sqrt(n / 2.0)
        crit = stats.t.ppf(1 - alpha / 2, dfree)
        if (1 - stats.nct.cdf(crit, dfree, nc)) + stats.nct.cdf(-crit, dfree, nc) >= power:
            return n
    return None


def report(d):
    out = {}
    print("=" * 78)
    print("0b — THE PROMPT'S AUDIT OF seed_loo.csv: reproduce it exactly")
    print("=" * 78)
    for c in ["slope_loo", "ci_gain_loo", "cd_gain_loo"]:
        x = d[c]
        print(f"  {c:12s} n={len(x)} mean={x.mean():+.4f} median={x.median():+.4f} "
              f"sd={x.std():.4f} range=[{x.min():+.4f},{x.max():+.4f}]")
    print(f"  frac slope negative = {(d.slope_loo < 0).mean():.4f}   "
          f"(prompt claims 26%)")
    print(f"  n_resp range = {d.n_resp.min()}-{d.n_resp.max()}   "
          f"(prompt claims 60-69 — REFUTED)")
    print(f"  n_resp of the FIRST SIX ROWS = {sorted(d.n_resp.head(6))}  "
          f"<- that is where '60-69' came from")

    print()
    print("=" * 78)
    print("0b — THE MIXTURE: seed_loo.csv is NOT '39 runs, enriched model'")
    print("=" * 78)
    print(f"{'family':8s} {'n':>3s} {'cfgs':>5s} {'slope':>8s} {'ci_gain':>8s} "
          f"{'cd_gain':>8s} {'ci-cd':>8s} {'CI>CD':>7s} {'p':>8s}")
    for fam, g in d.groupby("fam"):
        p = stats.ttest_1samp(g["diff"], 0).pvalue if len(g) > 1 else np.nan
        print(f"{fam:8s} {len(g):3d} {g.cfg.nunique():5d} {g.slope_loo.mean():+8.4f} "
              f"{g.ci_gain_loo.mean():8.4f} {g.cd_gain_loo.mean():8.4f} "
              f"{g['diff'].mean():+8.4f} {(g['diff']>0).sum():4d}/{len(g):<2d} {p:8.4f}")
    p_pool = stats.ttest_1samp(d["diff"], 0).pvalue
    print(f"{'POOLED':8s} {len(d):3d} {d.cfg.nunique():5d} {d.slope_loo.mean():+8.4f} "
          f"{d.ci_gain_loo.mean():8.4f} {d.cd_gain_loo.mean():8.4f} "
          f"{d['diff'].mean():+8.4f} {(d['diff']>0).sum():4d}/{len(d):<2d} {p_pool:8.4f}")
    print("  ^ SIMPSON'S PARADOX: enr(+) and enc(-) are each significant and cancel to ~0.")
    out["p_pool"] = p_pool

    print()
    print("=" * 78)
    print("0b — THE NULL: pooled SD is across-CONFIG, not seed noise")
    print("=" * 78)
    for col in ["slope_loo", "ci_gain_loo", "cd_gain_loo", "diff"]:
        pooled = d[col].std()
        wsd, df = within_config_sd(d, col)
        print(f"  {col:12s} pooled-all-39 SD {pooled:.4f} | within-config SD {wsd:.4f} "
              f"(df={df}) | overstated {pooled/wsd:.2f}x  ({(pooled/wsd)**2:.2f}x in n)")
        out[f"wsd_{col}"] = wsd

    sd_slope, df_slope = within_config_sd(d, "slope_loo")
    lo = sd_slope * np.sqrt(df_slope / stats.chi2.ppf(0.975, df_slope))
    hi = sd_slope * np.sqrt(df_slope / stats.chi2.ppf(0.025, df_slope))
    print(f"  95% CI on the within-config slope SD (df={df_slope}): [{lo:.4f}, {hi:.4f}]")

    print()
    print("=" * 78)
    print("0b — POWER: seeds needed (exact noncentral-t, alpha=.05, power=.80)")
    print("=" * 78)
    print(f"  using within-config slope SD = {sd_slope:.4f}")
    for label, delta in [("detect true slope -0.27 vs 0", 0.27),
                         ("detect true slope -0.10 vs 0", 0.10),
                         ("detect true slope -0.05 vs 0", 0.05)]:
        n1 = seeds_needed(sd_slope, delta, paired=True)
        n2 = seeds_needed(sd_slope, delta, paired=False)
        print(f"  {label:32s} -> {n1:3d} seeds (one-sample) | {n2:3d} per arm (two-sample)")
    sd_diff, _ = within_config_sd(d, "diff")
    print(f"  using within-config gain-diff SD = {sd_diff:.4f}")
    for label, delta in [("route-A gain gap (0.094-0.037)", REAL_A_CI - REAL_A_CD),
                         ("route-B gain gap (0.087-0.063)", REAL_B_CI - REAL_B_CD)]:
        n1 = seeds_needed(sd_diff, delta, paired=True)
        print(f"  {label:32s} -> {n1:3d} seeds (one-sample)")

    print()
    print("=" * 78)
    print("0b — THE ONLY NEGATIVE-MEAN CONFIG (best-of-3, post hoc)")
    print("=" * 78)
    g = d[d.cfg == "enr_g1.2_pf4.0_la0.1"]
    x = g.slope_loo.values
    n = len(x)
    sem = x.std(ddof=1) / np.sqrt(n)
    ci = stats.t.interval(0.95, n - 1, loc=x.mean(), scale=sem)
    print(f"  enr_g1.2_pf4.0_la0.1  n={n}  slope mean {x.mean():+.4f}  SD {x.std(ddof=1):.4f}")
    print(f"    95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}]")
    print(f"    vs 0     : t={stats.ttest_1samp(x,0).statistic:+.3f} p={stats.ttest_1samp(x,0).pvalue:.4f}")
    print(f"    vs -0.27 : t={stats.ttest_1samp(x,-0.27).statistic:+.3f} p={stats.ttest_1samp(x,-0.27).pvalue:.4f}")
    print("    => the interval contains BOTH 0 and -0.27: a null result in both directions.")
    dd = g["diff"].values
    p_raw = stats.ttest_1samp(dd, 0).pvalue
    print(f"    gain gap {dd.mean():+.4f}  p_raw={p_raw:.4f}  p_Bonferroni_x3={min(1,p_raw*3):.4f}")
    out["enr_ci"] = ci
    return out


def figures(d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C_CI, C_CD, C_REAL = "#3c6ce8", "#c0392b", "#1a7a3a"

    # ---- Fig 1: the Simpson's paradox --------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax = axes[0]
    fams = ["enr", "enc", "ppc"]
    xs = np.arange(len(fams) + 1)
    ci_m = [d[d.fam == f].ci_gain_loo.mean() for f in fams] + [d.ci_gain_loo.mean()]
    cd_m = [d[d.fam == f].cd_gain_loo.mean() for f in fams] + [d.cd_gain_loo.mean()]
    ax.bar(xs - 0.19, ci_m, 0.38, label="CI gain", color=C_CI)
    ax.bar(xs + 0.19, cd_m, 0.38, label="CD gain", color=C_CD)
    for i, f in enumerate(fams + ["POOLED"]):
        g = d if f == "POOLED" else d[d.fam == f]
        p = stats.ttest_1samp(g["diff"], 0).pvalue
        sig = "p<.001" if p < .001 else f"p={p:.3f}"
        ax.text(i, max(ci_m[i], cd_m[i]) + .022, sig, ha="center", fontsize=8,
                color="#333" if p > .05 else C_REAL, fontweight="bold" if p < .05 else "normal")
    ax.set_xticks(xs)
    ax.set_xticklabels(["enriched\n(n=18)", "encoding\n(n=16)", "ppc\n(n=4)", "POOLED\n(n=39)"])
    ax.set_ylabel("mean LOO coupling gain")
    ax.set_title("Pooling cancels two opposite real effects", fontsize=10.5)
    ax.legend(fontsize=8, frameon=False)
    ax.axvline(2.5, color="#999", ls=":", lw=1)
    ax.set_ylim(0, 0.56)

    ax = axes[1]
    for f, c, mk in [("enr", C_CI, "o"), ("enc", C_CD, "s"), ("ppc", "#e8961c", "^")]:
        g = d[d.fam == f]
        ax.scatter(g.cd_gain_loo, g.ci_gain_loo, c=c, marker=mk, s=34, alpha=.8,
                   label=f"{f} ({(g['diff']>0).sum()}/{len(g)} CI>CD)", zorder=3)
    lim = [-0.08, 0.62]
    ax.plot(lim, lim, "k--", lw=1, zorder=1)
    ax.scatter([REAL_A_CD], [REAL_A_CI], marker="*", s=280, c=C_REAL, zorder=5,
               label=f"REAL route A ({REAL_A_CI:.3f}/{REAL_A_CD:.3f})", edgecolors="k", linewidths=.6)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("CD coupling gain"); ax.set_ylabel("CI coupling gain")
    ax.set_title("Above the line = CI>CD (the paper's finding)", fontsize=10.5)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT, "fig_phase0_simpson.png"), dpi=145)
    plt.close(fig)

    # ---- Fig 2: the null + power -------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax = axes[0]
    cols = ["slope_loo", "ci_gain_loo", "cd_gain_loo", "diff"]
    pooled = [d[c].std() for c in cols]
    within = [within_config_sd(d, c)[0] for c in cols]
    xs = np.arange(len(cols))
    ax.bar(xs - 0.19, pooled, 0.38, label="pooled across all 39 rows\n(= across-CONFIG)", color="#c0392b")
    ax.bar(xs + 0.19, within, 0.38, label="within-config across-seed\n(= the honest seed null)", color=C_REAL)
    for i in range(len(cols)):
        ax.text(i, max(pooled[i], within[i]) + .006, f"{pooled[i]/within[i]:.2f}x", ha="center", fontsize=8.5)
    ax.set_xticks(xs); ax.set_xticklabels(["slope", "CI gain", "CD gain", "CI−CD"])
    ax.set_ylabel("standard deviation")
    ax.set_title("The prompt's null is inflated by config variance", fontsize=10.5)
    ax.legend(fontsize=7.5, frameon=False)

    ax = axes[1]
    sd_slope, _ = within_config_sd(d, "slope_loo")
    sd_pool = d.slope_loo.std()
    deltas = np.linspace(0.04, 0.30, 40)
    for sd, c, lbl in [(sd_slope, C_REAL, f"honest null (SD={sd_slope:.3f})"),
                       (sd_pool, "#c0392b", f"prompt's pooled SD ({sd_pool:.3f})")]:
        ns = [seeds_needed(sd, dd, paired=True) for dd in deltas]
        ax.plot(deltas, ns, color=c, lw=2, label=lbl)
    ax.axvline(0.27, color="k", ls="--", lw=1.2)
    ax.text(0.268, 60, "target −0.27", rotation=90, va="top", ha="right", fontsize=8)
    ax.axvline(0.10, color="#888", ls=":", lw=1.2)
    ax.text(0.104, 60, "partial win −0.10", rotation=90, va="top", fontsize=8)
    n27 = seeds_needed(sd_slope, 0.27, paired=True)
    ax.scatter([0.27], [n27], c=C_REAL, s=70, zorder=5)
    ax.annotate(f"{n27} seeds", (0.27, n27), xytext=(0.225, 14), fontsize=9,
                color=C_REAL, fontweight="bold")
    ax.set_yscale("log"); ax.set_ylim(2, 120)
    ax.set_xlabel("true slope effect size |Δ|"); ax.set_ylabel("seeds needed (power=.80)")
    ax.set_title(f"Detecting −0.27 costs {n27} seeds, not 30", fontsize=10.5)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT, "fig_phase0_null_power.png"), dpi=145)
    plt.close(fig)

    # ---- Fig 3: route A vs route B -----------------------------------------
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    labels = ["real ROUTE A\n(global — what\nwe measure)",
              "real ROUTE B\n(Fig 4j/k — what\nwe tuned to)",
              "model: enc\nnuisance\nba0c5e29", "model: enc\nremap 1.0"]
    ci_v = [REAL_A_CI, REAL_B_CI, 0.0485, 0.0840]
    cd_v = [REAL_A_CD, REAL_B_CD, 0.0611, 0.1470]
    xs = np.arange(len(labels))
    b1 = ax.bar(xs - 0.19, ci_v, 0.38, label="CI gain", color=C_CI)
    b2 = ax.bar(xs + 0.19, cd_v, 0.38, label="CD gain", color=C_CD)
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + .004,
                f"{b.get_height():.3f}", ha="center", fontsize=8)
    for i, (c, dv) in enumerate(zip(ci_v, cd_v)):
        ax.text(i, -0.018, f"CI/CD = {c/dv:.2f}x", ha="center", fontsize=8.5,
                color=C_REAL if c > dv else "#c0392b", fontweight="bold")
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("coupling gain")
    ax.set_ylim(-0.03, 0.175)
    ax.axhline(0, color="#333", lw=.8)
    ax.set_title(f"Route A demands a {REAL_A_CI/REAL_A_CD:.2f}x CI>CD ratio; "
                 f"the project believed it needed {REAL_B_CI/REAL_B_CD:.2f}x", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT, "fig_phase0_routes.png"), dpi=145)
    plt.close(fig)

    # ---- Fig 4: the only negative-mean config ------------------------------
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    order = ["enr_g1.2_pf4.0_la0.1", "enr_g1.2_pf2.0_la0.0", "enr_g1.2_pf2.0_la0.0_N256"]
    for i, cfg in enumerate(order):
        g = d[d.cfg == cfg]
        x = g.slope_loo.values
        n = len(x)
        sem = x.std(ddof=1) / np.sqrt(n)
        lo, hi = stats.t.interval(0.95, n - 1, loc=x.mean(), scale=sem)
        ax.scatter(x, np.full(n, i) + np.random.RandomState(0).uniform(-.07, .07, n),
                   c="#999", s=26, zorder=2)
        ax.plot([lo, hi], [i, i], color="#1a1a1a", lw=2.4, zorder=3)
        ax.scatter([x.mean()], [i], c=C_CI, s=95, zorder=4, edgecolors="k", linewidths=.6)
        ax.text(hi + .02, i, f"mean {x.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]",
                va="center", fontsize=8.5)
    ax.axvline(0, color="#333", lw=1)
    ax.axvline(REAL_SLOPE, color=C_REAL, lw=1.6, ls="--")
    ax.text(REAL_SLOPE - .01, 2.42, "real −0.27", color=C_REAL, ha="right", fontsize=9, fontweight="bold")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([c.replace("enr_g1.2_", "") + f"\n(N={'256' if 'N256' in c else '128'}, 6 seeds)"
                        for c in order], fontsize=8.5)
    ax.set_xlabel("LOO coupling–|CPI| slope")
    ax.set_xlim(-0.55, 1.30)
    ax.set_ylim(-0.5, 2.6)
    ax.set_title("pf4.0_la0.1's interval contains BOTH 0 and −0.27 — uninformative, not a win",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT, "fig_phase0_enriched_ci.png"), dpi=145)
    plt.close(fig)
    print("\nwrote report/fig_phase0_{simpson,null_power,routes,enriched_ci}.png")


def figure_multiseed(d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats as st

    C_CI, C_CD, C_REAL = "#3c6ce8", "#c0392b", "#1a7a3a"
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))

    # -- panel 1: every run sits below the diagonal ------------------------
    ax = axes[0]
    for arm, c, mk in [("baseline", "#666", "o"), ("remap", C_CI, "s")]:
        g = d[d.arm == arm]
        ax.scatter(g.cd_gain_loo, g.ci_gain_loo, c=c, marker=mk, s=52, alpha=.85,
                   label=f"{arm} (n={len(g)})", zorder=3, edgecolors="k", linewidths=.4)
    lim = [-0.07, 0.20]
    ax.plot(lim, lim, "k--", lw=1, zorder=1)
    ax.scatter([REAL_A_CD], [REAL_A_CI], marker="*", s=300, c=C_REAL, zorder=5,
               edgecolors="k", linewidths=.6, label="REAL (route A)")
    ax.fill_between(lim, lim, [0.22, 0.22], color=C_REAL, alpha=.06, zorder=0)
    ax.text(0.005, 0.175, "CI > CD\n(the paper)", fontsize=8, color=C_REAL, fontweight="bold")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("CD coupling gain"); ax.set_ylabel("CI coupling gain")
    ax.set_title(f"0/{len(d)} runs reach CI > CD", fontsize=10.5)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")

    # -- panel 2: the paired cd_remap test ---------------------------------
    ax = axes[1]
    piv = d.pivot_table(index="seed", columns="arm",
                        values=["ci_gain_loo", "cd_gain_loo"]).dropna()
    for i, (q, c, lbl) in enumerate([("ci_gain_loo", C_CI, "CI gain"),
                                     ("cd_gain_loo", C_CD, "CD gain")]):
        b, r = piv[(q, "baseline")].values, piv[(q, "remap")].values
        xs = np.array([0, 1]) + i * 2.4
        for j in range(len(b)):
            ax.plot(xs, [b[j], r[j]], color=c, alpha=.45, lw=1.2, marker="o", ms=4)
        ax.plot(xs, [b.mean(), r.mean()], color=c, lw=3, marker="o", ms=9,
                label=lbl, zorder=5)
        t, p = st.ttest_rel(r, b)
        ax.text(xs.mean(), -0.098, f"Δ{(r-b).mean():+.3f}  p={p:.3f}", ha="center",
                fontsize=8.5, color=c, fontweight="bold")
    ax.set_ylim(-0.115, 0.205)
    ax.set_xlim(-0.55, 4.0)
    ax.axhline(REAL_A_CI, color=C_REAL, ls="--", lw=1.3)
    ax.text(-0.5, REAL_A_CI + .005, f"real CI {REAL_A_CI}", fontsize=7.5, color=C_REAL)
    ax.axhline(REAL_A_CD, color=C_REAL, ls=":", lw=1.3)
    ax.text(-0.5, REAL_A_CD + .005, f"real CD {REAL_A_CD}", fontsize=7.5, color=C_REAL)
    ax.set_xticks([0, 1, 2.4, 3.4])
    ax.set_xticklabels(["base", "remap", "base", "remap"], fontsize=8.5)
    ax.set_ylabel("coupling gain")
    ax.set_title("cd_remap moves CI (5/5 paired) — but CD too", fontsize=10.5)
    ax.legend(fontsize=8, frameon=False, loc="upper left")

    # -- panel 3: the slope vs the target ----------------------------------
    ax = axes[2]
    for i, arm in enumerate(["baseline", "remap"]):
        g = d[d.arm == arm]
        s = g.slope_loo.values
        sem = s.std(ddof=1) / np.sqrt(len(s))
        lo, hi = st.t.interval(0.95, len(s) - 1, loc=s.mean(), scale=sem)
        ax.scatter(s, np.full(len(s), i) + np.random.RandomState(1).uniform(-.06, .06, len(s)),
                   c="#999", s=30, zorder=2)
        ax.plot([lo, hi], [i, i], color="#1a1a1a", lw=2.6, zorder=3)
        ax.scatter([s.mean()], [i], c=C_CI, s=100, zorder=4, edgecolors="k", linewidths=.6)
        ax.text(hi + .02, i, f"{s.mean():+.3f}\n[{lo:+.3f},{hi:+.3f}]", va="center", fontsize=8)
    ax.axvline(0, color="#333", lw=1)
    ax.axvline(REAL_SLOPE, color=C_REAL, lw=1.8, ls="--")
    ax.text(REAL_SLOPE - .015, 1.42, f"real {REAL_SLOPE}", color=C_REAL, ha="right",
            fontsize=9, fontweight="bold", rotation=90, va="top")
    ax.set_yticks([0, 1])
    ax.set_yticklabels([f"{a}\n(n={int((d.arm==a).sum())})" for a in ["baseline", "remap"]],
                       fontsize=9)
    ax.set_xlim(-0.40, 0.78); ax.set_ylim(-0.5, 1.5)
    ax.set_xlabel("LOO coupling–|CPI| slope")
    ax.set_title("The target is ~16 SEM away", fontsize=10.5)

    fig.tight_layout()
    fig.savefig(os.path.join(REPORT, "fig_phase0_multiseed.png"), dpi=145)
    plt.close(fig)
    print("wrote report/fig_phase0_multiseed.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-figs", action="store_true")
    a = ap.parse_args()
    d = load()
    report(d)
    ms = load_multiseed()
    if len(ms):
        report_multiseed(ms)
    if not a.no_figs:
        figures(d)
        if len(ms):
            figure_multiseed(ms)
