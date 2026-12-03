"""
make_paper_style_figs.py
========================
Reproduce, for the two-population RNN, the paper's two headline panels in the SAME style:
  (1) CI/CD quantification — CPI distribution (hist + KDE) + CI/CD composition bar.
  (2) coupling-vs-|CPI| slope — ΔFDE (coupling − base) vs |CPI|, binned mean + linear fit + r.

Usage:
  python analysis/make_paper_style_figs.py <readout_date> [--cicd] [--slope]
  # e.g. --readout rd_twopop_N256_ci0.6_s1_42fcba08_cs0.7
The CI/CD panel needs only the base readout; the slope panel needs the cached global-LOO fits.
"""
import argparse, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

HERE = os.path.dirname(os.path.abspath(__file__))
RNN_ROOT = os.path.abspath(os.path.join(HERE, os.pardir))
GLM_ROOT = os.path.abspath(os.path.join(RNN_ROOT, os.pardir))
for p in (RNN_ROOT, GLM_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)
from readout.glm_readout import GLMReadout, ReadoutConfig   # noqa: E402

RESULTS = os.path.join(RNN_ROOT, "results")
REPORT = os.path.join(RNN_ROOT, "report")

# paper-matched aesthetic
GRAY_BAR = "#b6b6b6"; DARK = "#3a3a3a"; AUDIO = "#4da6d9"; VISUAL = "#e0409f"
CI_COL = "#3a3a3a"; CD_COL = "#a9a9a9"; FIT = "#e8613c"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.linewidth": 1.6,
                     "xtick.major.width": 1.6, "ytick.major.width": 1.6,
                     "xtick.labelsize": 12, "ytick.labelsize": 12})


def _load(date, include_velocity=True):
    rd = GLMReadout(RESULTS, mouse_ID="RNN", date=date,
                    config=ReadoutConfig(include_velocity=include_velocity, audio_start_position=0.0))
    return rd


def cicd_fig(date, tag=""):
    from core.session_pipeline import get_ci_cd_masks
    rd = _load(date)
    base = rd._load_model_res(rd.cfg.base_dir, rd.cfg.base_prefix)
    fde = np.asarray(base["test_frac_dev"], float)
    ci, cd, cpi, _ = get_ci_cd_masks(rd.mouse_ID, date,
                                     source_model_dir=rd.cfg.base_dir, source_prefix=rd.cfg.base_prefix,
                                     resp_threshold=rd.cfg.resp_threshold,
                                     invariant_thresh=rd.cfg.invariant_thresh, cd_thresh=rd.cfg.cd_thresh)
    resp = fde > rd.cfg.resp_threshold
    cpi_r = cpi[resp]
    n_ci, n_cd, n_resp = int(ci.sum()), int(cd.sum()), int(resp.sum())

    fig, (axh, axb) = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw={"width_ratios": [2.3, 1]})

    # --- CPI histogram + KDE ---
    bins = np.linspace(-1, 1, 21)
    axh.hist(cpi_r, bins=bins, color=GRAY_BAR, edgecolor="white", linewidth=0.6)
    if len(cpi_r) > 2 and np.std(cpi_r) > 0:
        xs = np.linspace(-1, 1, 300)
        kde = gaussian_kde(cpi_r, bw_method=0.25)(xs)
        kde = kde / kde.max() * axh.get_ylim()[1] * 0.92          # scale KDE to the axis
        axh.plot(xs, kde, color=DARK, lw=2.6)
    axh.axvline(0, color="0.25", ls="--", lw=1.6)
    axh.text(-0.92, axh.get_ylim()[1] * 0.86, "Audio\npref.", color=AUDIO, fontsize=14, fontweight="bold", ha="left")
    axh.text(0.92, axh.get_ylim()[1] * 0.86, "Visual\npref.", color=VISUAL, fontsize=14, fontweight="bold", ha="right")
    axh.set_xlabel("Context preference index\n(Visual − Audio) / (Visual + Audio)", fontsize=13)
    axh.set_ylabel("Neuron count", fontsize=13)
    axh.set_xlim(-1, 1); axh.set_ylim(bottom=0); axh.spines[["top", "right"]].set_visible(False)

    # --- CI/CD composition (% of responsive), matching the paper ---
    pct = [100 * n_ci / max(n_resp, 1), 100 * n_cd / max(n_resp, 1)]
    axb.bar([0, 1], pct, color=[CI_COL, CD_COL], width=0.68, edgecolor="none")
    axb.set_xticks([0, 1])
    axb.set_xticklabels([f"CI\nn={n_ci}", f"CD\nn={n_cd}"], fontsize=13)
    axb.set_ylabel("% responsive neurons", fontsize=13)
    axb.set_ylim(0, max(pct) * 1.18); axb.spines[["top", "right"]].set_visible(False)

    fig.suptitle(f"Model (two-population RNN{', ' + tag if tag else ''})  ·  {n_resp} responsive units",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    out = os.path.join(REPORT, f"fig_model_cicd_{date}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"CI/CD: n_resp={n_resp} CI={n_ci} ({pct[0]:.0f}%) CD={n_cd} ({pct[1]:.0f}%) -> {out}")
    return out


def slope_fig(date, tag=""):
    """ΔFDE (LOO coupling gain) vs |CPI| — binned mean + linear fit + r, paper style."""
    rd = _load(date)
    loo = rd.global_coupling_loo(targets="responsive", skip_existing=True, verbose=False)
    gain = loo["gain"]; cpi = loo["cpi"]; resp = loo["responsive"]
    ok = resp & np.isfinite(gain) & np.isfinite(cpi)
    x = np.abs(cpi[ok]); y = gain[ok]
    r = float(np.corrcoef(x, y)[0, 1])
    b, a = np.polyfit(x, y, 1)

    # binned mean + SEM
    bins = np.linspace(0, 1, 11); bc = 0.5 * (bins[:-1] + bins[1:]); idx = np.digitize(x, bins) - 1
    bm = np.array([y[idx == k].mean() if (idx == k).any() else np.nan for k in range(10)])
    bs = np.array([y[idx == k].std(ddof=1) / np.sqrt(max((idx == k).sum(), 1)) if (idx == k).sum() > 1 else np.nan
                   for k in range(10)])

    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    m = ~np.isnan(bm)
    ax.fill_between(bc[m], (bm - bs)[m], (bm + bs)[m], color="0.75", alpha=0.6, lw=0)
    ax.plot(bc[m], bm[m], "-o", color=DARK, lw=2.6, ms=9)
    xs = np.linspace(0, 1, 20); ax.plot(xs, a + b * xs, "--", color=FIT, lw=2.4)
    ax.text(0.97, 0.95, f"r = {r:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=16)
    ax.set_xlabel("|CPI|   (0 = invariant, 1 = dependent)", fontsize=13)
    ax.set_ylabel("ΔFDE (coupling − base)", fontsize=13)
    ax.set_title("Relationship between coupling &\ncontext preference  (model)", fontsize=13)
    ax.set_xlim(0, 1); ax.set_ylim(bottom=0); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = os.path.join(REPORT, f"fig_model_slope_{date}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"SLOPE: r={r:.3f} CI_mean={loo['ci_mean_gain']:.3f} CD_mean={loo['cd_mean_gain']:.3f} -> {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("readout")
    ap.add_argument("--tag", default="")
    ap.add_argument("--cicd", action="store_true")
    ap.add_argument("--slope", action="store_true")
    a = ap.parse_args()
    if not (a.cicd or a.slope):
        a.cicd = a.slope = True
    if a.cicd:
        cicd_fig(a.readout, a.tag)
    if a.slope:
        slope_fig(a.readout, a.tag)
