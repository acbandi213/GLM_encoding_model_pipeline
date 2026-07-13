"""
run_enriched_seeds.py
=====================
Workhorse driver for the §2.2 enriched coupling model. Trains (or loads) one net for
a given (seed, lever) config, exports the balanced battery, runs the GLM readout, and
reports the coupling-vs-|CPI| structure BOTH ways:

  * fast NAIVE slope   — full-population shared-PCA coupling gain (self-inclusive;
                         cheap, a directional proxy used while tuning levers).
  * LOO slope          — global_coupling_loo, target EXCLUDED from the population PCA
                         (the leakage-corrected, scientifically-honest number that the
                         headline quotes; ~45 single-unit refits, slow). Gated by --loo.

Levers for strengthening the (biological, negative) slope toward the data's r≈−0.27:
  --place_field_gain   stronger context-gated place input -> extreme-|CPI| units become
                       place cells active in ONE context and silent in the other.
  --lambda_act         metabolic activity penalty -> discourages a tonic belief DC
                       offset held across both contexts (the source of the |CPI|≈1 bump).

Each config writes one row to report/enriched_seed_metrics.csv and (optionally) a plot.

    python RNN_modeling/analysis/run_enriched_seeds.py --seed 1 --loo          # baseline
    python RNN_modeling/analysis/run_enriched_seeds.py --seed 1 --place_field_gain 3.5 --lambda_act 2e-4 --loo
    for s in 1 2 3 4 5; do python RNN_modeling/analysis/run_enriched_seeds.py --seed $s --place_field_gain 3.5 --lambda_act 2e-4 --loo; done
"""
import argparse
import csv
import os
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
import torch  # noqa: E402
torch.set_num_threads(6)
from rnn.task_enriched import EnrichedCrossModalTask, EnrichedTaskConfig  # noqa: E402
from rnn.train_enriched import EnrichedTrainer, EnrichedTrainConfig       # noqa: E402
from rnn.model import RecurrentNetwork, ModelConfig                       # noqa: E402
from readout.export_enriched import EnrichedRNNSessionExporter            # noqa: E402
from readout.export import ExportConfig                                   # noqa: E402
from readout.export_latent import balance_trials                         # noqa: E402
from readout.glm_readout import GLMReadout, ReadoutConfig                 # noqa: E402

RESULTS = os.path.join(RNN_ROOT, "results")
CKPT = os.path.join(RESULTS, "checkpoints")
CSV_PATH = os.path.join(RNN_ROOT, "report", "enriched_seed_metrics.csv")
EXPORT_BLOCK = (25, 40)


def make_model_tag(a):
    """Train-determining params only — used for the checkpoint. Backward
    compatible: n_units=128, lambda_l1=0 reproduce the original tag exactly, so
    existing 128-unit checkpoints still resolve."""
    t = f"enr_g{a.g}_pf{a.place_field_gain}_la{a.lambda_act}"
    if a.n_units != 128:
        t += f"_N{a.n_units}"
    if a.lambda_l1 != 0.0:
        t += f"_l1{a.lambda_l1}"
    t += f"_s{a.seed}"
    if not a.recurrent:
        t += "_ff"
    return t.replace(" ", "")


def make_tag(a):
    """Readout tag = model tag + export-seed suffix. Re-exporting the SAME trained
    net under a different export RNG (--export_seed) isolates readout/Poisson noise
    from trained-solution variance (variance decomposition, Step A2)."""
    t = make_model_tag(a)
    if getattr(a, "export_seed", 0):
        t += f"_x{a.export_seed}"
    return t.replace(" ", "")


def get_model(a, tc, model_tag):
    """Return (model, steady_acc). steady_acc is the trial>=10 (steady-state)
    behavioral accuracy — nan for a loaded checkpoint we didn't just train."""
    ckpath = os.path.join(CKPT, f"{model_tag}.pt")
    if os.path.exists(ckpath):
        ck = EnrichedTrainer.load_checkpoint(ckpath)
        model = RecurrentNetwork(ModelConfig(**ck["model_config"]))
        model.load_state_dict(ck["model_state"]); model.eval()
        print(f"loaded {model_tag}")
        return model, ck.get("steady_acc", float("nan"))
    model = RecurrentNetwork(ModelConfig(
        n_units=a.n_units, n_inputs=tc.n_inputs, recurrent=bool(a.recurrent),
        aux_position=True, g=a.g, recurrent_noise=0.10, seed=a.seed))
    tr = EnrichedTrainer(model, EnrichedCrossModalTask(tc, seed=a.seed),
                         EnrichedTrainConfig(n_iterations=a.iters, seed=a.seed,
                                             lambda_act=a.lambda_act, lambda_l1=a.lambda_l1))
    print(f"=== training {model_tag} (N={a.n_units}, n_inputs={tc.n_inputs}, "
          f"recurrent={bool(a.recurrent)}, pf_gain={tc.place_field_gain}, "
          f"lambda_act={a.lambda_act}, lambda_l1={a.lambda_l1}) ===")
    tr.train(verbose=True)
    steady = tr.evaluate(n_trials=120).get("acc_steady", float("nan"))
    print(f"  steady-state accuracy = {steady:.3f}")
    tr.save_checkpoint(ckpath, extra={"steady_acc": steady})
    return model, steady


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--g", type=float, default=1.2)
    ap.add_argument("--n_units", type=int, default=128, help="hidden units N (Step A: scale to 256/512)")
    ap.add_argument("--lambda_l1", type=float, default=0.0, help="L1 penalty on W_rec (Kong recurrence knob)")
    ap.add_argument("--iters", type=int, default=1200)
    ap.add_argument("--recurrent", type=int, default=1)
    ap.add_argument("--place_field_gain", type=float, default=2.0)
    ap.add_argument("--lambda_act", type=float, default=0.0)
    ap.add_argument("--export_seed", type=int, default=0,
                    help="offset all export RNGs to re-export the SAME net (variance decomposition, A2)")
    ap.add_argument("--n_streams", type=int, default=24, help="export streams for the balanced battery")
    ap.add_argument("--loo", action="store_true", help="also compute leakage-corrected LOO slope")
    ap.add_argument("--gate", action="store_true",
                    help="also compute weak/strong CD split + PR/k90 dimensionality (Step A gate metrics)")
    ap.add_argument("--plot", action="store_true", help="write the coupling-vs-|CPI| figure")
    a = ap.parse_args()

    tc = EnrichedTaskConfig(place_field_gain=a.place_field_gain)
    model_tag = make_model_tag(a)
    tag = make_tag(a)
    model, steady_acc = get_model(a, tc, model_tag)

    # export balanced battery. --export_seed offsets every export RNG so the SAME
    # trained net can be re-exported under independent readout/Poisson noise (A2);
    # xs=0 reproduces the original export exactly.
    xs = a.export_seed
    task_x = EnrichedCrossModalTask(
        EnrichedTaskConfig(**{**tc.__dict__, "block_len_range": EXPORT_BLOCK}), seed=101 + xs)
    exp = EnrichedRNNSessionExporter(model, task_x, ExportConfig(
        target_deconv_mean=0.08, observation_noise="poisson", rollout_noise=True, seed=7 + xs))
    gdd = exp.build_glm_data_dict(n_streams=a.n_streams, n_trials=48, rng_seed=2 + xs,
                                  obs_rng=np.random.default_rng(3 + xs))
    gdd_b, per_cell, _ = balance_trials(gdd, keys=("context", "choice", "outcome"),
                                        rng=np.random.default_rng(0 + xs))
    print(f"balanced battery: {per_cell}/cell x8 = {len(gdd_b)} trials")

    rd = GLMReadout(RESULTS, mouse_ID="RNN", date=f"rd_{tag}", config=ReadoutConfig())
    r = rd.fit(glm_data_dict=gdd_b, run_subpop=False, verbose=False)
    resp = r["responsive"]; cpi = r["cpi"]; abscpi = np.abs(cpi)
    gain = r["coupling_gain"]; fde = r["fde_full"]
    ci = resp & (abscpi < 0.1); cd = resp & (abscpi >= 0.8)
    vis_cd = int(((cpi >= 0.8) & resp).sum()); aud_cd = int(((cpi <= -0.8) & resp).sum())

    ok = resp & np.isfinite(abscpi) & np.isfinite(gain)
    slope_naive = float(np.corrcoef(abscpi[ok], gain[ok])[0, 1]) if ok.sum() > 3 else float("nan")
    fde_ci = float(fde[ci].mean()) if ci.any() else float("nan")
    fde_cd = float(fde[cd].mean()) if cd.any() else float("nan")
    cig_naive = float(gain[ci].mean()) if ci.any() else float("nan")
    cdg_naive = float(gain[cd].mean()) if cd.any() else float("nan")

    print(f"\n{tag}: responsive={int(resp.sum())} CI={int(ci.sum())} CD={int(cd.sum())} "
          f"(visualCD={vis_cd} audioCD={aud_cd})")
    print(f"  BASE-model FDE:  CI={fde_ci:.3f}  CD={fde_cd:.3f}  (want comparable)")
    print(f"  NAIVE slope(gain,|CPI|)={slope_naive:+.3f}  CIgain={cig_naive:.3f} CDgain={cdg_naive:.3f}")

    slope_loo = float("nan"); ci_loo = float("nan"); cd_loo = float("nan"); gain_loo = None
    if a.loo:
        print("  computing LOO global coupling (target excluded from population PCA)...")
        loo = rd.global_coupling_loo(targets="responsive", skip_existing=True, verbose=True)
        gain_loo = loo["gain"]; ci_loo = loo["ci_mean_gain"]; cd_loo = loo["cd_mean_gain"]
        slope_loo = loo["corr_gain_abscpi"]

    # Step A gate metrics: weak/strong-form CD split + hidden-manifold dimensionality.
    n_weak = n_strong = n_strong_robust = ""
    pr_all = k90_all = pr_resp = k90_resp = ""
    if a.gate:
        print("  [gate] weak/strong-form CD split (per-context GLM fits)...")
        ws = rd.weak_vs_strong_cd(verbose=True)
        n_weak, n_strong, n_strong_robust = ws["n_weak_cd"], ws["n_strong_cd"], ws["n_strong_robust_cd"]
        print("  [gate] hidden-manifold dimensionality (PR / k90, smoothed activity)...")
        d_all = rd.hidden_dimensionality(responsive_only=False, verbose=True)
        d_resp = rd.hidden_dimensionality(responsive_only=True, verbose=True)
        pr_all, k90_all = round(d_all["participation_ratio"], 3), d_all["k90"]
        pr_resp, k90_resp = round(d_resp["participation_ratio"], 3), d_resp["k90"]

    # append metrics row
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    resp_frac = round(int(resp.sum()) / a.n_units, 4)
    row = dict(tag=tag, seed=a.seed, g=a.g, n_units=a.n_units, lambda_l1=a.lambda_l1,
               place_field_gain=a.place_field_gain, lambda_act=a.lambda_act,
               export_seed=a.export_seed, recurrent=a.recurrent, steady_acc=round(steady_acc, 3),
               responsive=int(resp.sum()), responsive_frac=resp_frac,
               ci=int(ci.sum()), cd=int(cd.sum()), visual_cd=vis_cd, audio_cd=aud_cd,
               weak_cd=n_weak, strong_cd=n_strong, strong_robust_cd=n_strong_robust,
               fde_ci=round(fde_ci, 4), fde_cd=round(fde_cd, 4),
               slope_naive=round(slope_naive, 4),
               ci_gain_naive=round(cig_naive, 4), cd_gain_naive=round(cdg_naive, 4),
               slope_loo=round(slope_loo, 4) if slope_loo == slope_loo else "",
               ci_gain_loo=round(ci_loo, 4) if ci_loo == ci_loo else "",
               cd_gain_loo=round(cd_loo, 4) if cd_loo == cd_loo else "",
               pr_all=pr_all, k90_all=k90_all, pr_resp=pr_resp, k90_resp=k90_resp,
               per_cell=per_cell)
    write_header = not os.path.exists(CSV_PATH)
    # keep a stable header across appends
    fields = list(row.keys())
    existing = []
    if not write_header:
        with open(CSV_PATH) as f:
            existing = list(csv.DictReader(f))
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for e in existing:
            w.writerow({k: e.get(k, "") for k in fields})
        w.writerow(row)
    print(f"  -> appended metrics to {CSV_PATH}")

    if a.plot:
        y = gain_loo if (a.loo and gain_loo is not None) else gain
        which = "LOO" if (a.loo and gain_loo is not None) else "naive"
        okp = resp & np.isfinite(abscpi) & np.isfinite(y)
        x = abscpi[okp]; yy = y[okp]
        b, aa = np.polyfit(x, yy, 1)
        rr = float(np.corrcoef(x, yy)[0, 1])
        bins = np.linspace(0, 1, 11); bc = 0.5 * (bins[:-1] + bins[1:]); idx = np.digitize(x, bins) - 1
        bm = np.array([yy[idx == k].mean() if (idx == k).any() else np.nan for k in range(10)])
        fig, ax = plt.subplots(figsize=(6.4, 5))
        ax.scatter(x, yy, s=22, c="0.6", alpha=0.5, edgecolor="none")
        m = ~np.isnan(bm); ax.plot(bc[m], bm[m], "-o", color="0.15", lw=2.5, ms=7)
        xs = np.linspace(0, 1, 20); ax.plot(xs, aa + b * xs, "--", color="#e8613c", lw=2)
        ax.text(0.97, 0.95, f"r = {rr:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=17)
        ax.set_xlabel("|CPI|  (0=invariant, 1=dependent)", fontsize=12)
        ax.set_ylabel("ΔFDE (coupling − base)", fontsize=12)
        ax.set_title(f"Enriched model: coupling vs context preference\n({tag}, {which} gain)", fontsize=11)
        ax.set_xlim(0, 1); ax.set_ylim(bottom=0); ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout(); out = os.path.join(RNN_ROOT, "report", f"fig_coupling_{tag}_{which}.png")
        plt.savefig(out, dpi=140); print(f"  wrote {out}")


if __name__ == "__main__":
    main()
