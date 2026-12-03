"""
run_ppc_seeds.py
================
Phase-4 driver for the PPC-native network (the built-in coupling-heterogeneity
prior, `rnn/model_ppc.PPCRecurrentNetwork`). Same enriched two-segment task,
trainer, balanced export, and GLM readout as `run_enriched_seeds.py` — the ONLY
change is the model: each unit carries a fixed per-unit coupling scale h_i
(lognormal) that scales its recurrent in/out connectivity.

Per (seed, config) it: trains (or loads) -> balanced export -> GLM readout ->
coupling-vs-|CPI| slope (naive + optional LOO) -> and the M4.1 ALIGNMENT
diagnostic: does the built-in coupling scale h align with the CI/CD axis?
  * corr(h, |CPI|)         < 0 wanted  (high-h hubs are context-INVARIANT)
  * corr(h, coupling_gain) > 0 wanted  (high-h hubs read as high coupling)
  * slope corr(gain,|CPI|) < 0 wanted  (the headline: CI more coupled than CD)

    # rung 1 (prior + task only), one seed, with LOO + alignment:
    python RNN_modeling/analysis/run_ppc_seeds.py --seed 1 --loo
    # coupling-HOMOGENEOUS control (all h=1):
    python RNN_modeling/analysis/run_ppc_seeds.py --seed 1 --coupling_mode homogeneous --loo
    # smoke test (tiny, fast — NOT a scientific result):
    python RNN_modeling/analysis/run_ppc_seeds.py --seed 1 --n_units 64 --iters 120 --n_streams 12 --smoke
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
from rnn.task_enriched import (EnrichedCrossModalTask, EnrichedTaskConfig,   # noqa: E402
                               IDX_PREVCH, IDX_PREVRW, IDX_CUE_VIS, IDX_CUE_AUD)
from rnn.train_enriched import EnrichedTrainer, EnrichedTrainConfig          # noqa: E402
from rnn.model_ppc import PPCRecurrentNetwork, PPCModelConfig                # noqa: E402
from readout.export_enriched import EnrichedRNNSessionExporter              # noqa: E402
from readout.export import ExportConfig                                      # noqa: E402
from readout.export_latent import balance_trials                            # noqa: E402
from readout.glm_readout import GLMReadout, ReadoutConfig                    # noqa: E402

RESULTS = os.path.join(RNN_ROOT, "results")
CKPT = os.path.join(RESULTS, "checkpoints")
CSV_PATH = os.path.join(RNN_ROOT, "report", "ppc_seed_metrics.csv")
EXPORT_BLOCK = (25, 40)
# context/belief input channels routed to the periphery under ladder rung 2
CONTEXT_CHANNELS = (IDX_PREVCH, IDX_PREVRW, IDX_CUE_VIS, IDX_CUE_AUD)


def make_model_tag(a):
    """Train-determining params -> checkpoint name. Every param that changes the
    TRAINED net must appear here or a stale checkpoint is silently reloaded."""
    cs = "" if a.coupling_mode == "homogeneous" else f"_cs{a.coupling_sigma}"  # cs is inert when h==1
    t = f"ppc_g{a.g}_pf{a.place_field_gain}_la{a.lambda_act}_cm{a.coupling_mode}{cs}"
    if a.n_units != 256:
        t += f"_N{a.n_units}"
    if a.lambda_l1 != 0.0:
        t += f"_l1{a.lambda_l1}"
    if a.route_context:
        t += f"_route{a.route_strength}"      # route_strength IS train-determining (scales W_in cols)
    if not a.context_gated:
        t += "_nocg"                           # context-gating off (input-geometry control)
    if a.iters != 1200:
        t += f"_it{a.iters}"
    t += f"_s{a.seed}"
    if not a.recurrent:
        t += "_ff"
    if a.no_train:
        t += "_notrain"                        # frozen random-init baseline
    return t.replace(" ", "")


def make_tag(a):
    """Readout tag = model tag + export params. n_streams sizes the exported battery,
    so it MUST be in the tag or a re-export with more streams reuses stale LOO pkls."""
    t = make_model_tag(a)
    if a.n_streams != 24:
        t += f"_ns{a.n_streams}"
    if getattr(a, "export_seed", 0):
        t += f"_x{a.export_seed}"
    return t.replace(" ", "")


def get_model(a, tc, model_tag):
    ckpath = os.path.join(CKPT, f"{model_tag}.pt")
    if os.path.exists(ckpath):
        ck = EnrichedTrainer.load_checkpoint(ckpath)
        model = PPCRecurrentNetwork(PPCModelConfig(**ck["model_config"]))
        model.load_state_dict(ck["model_state"]); model.eval()
        print(f"loaded {model_tag}")
        return model, ck.get("steady_acc", float("nan"))
    mcfg = PPCModelConfig(
        n_units=a.n_units, n_inputs=tc.n_inputs, recurrent=bool(a.recurrent),
        aux_position=True, g=a.g, recurrent_noise=0.10, seed=a.seed,
        coupling_mode=a.coupling_mode, coupling_sigma=a.coupling_sigma,
        route_context_to_periphery=bool(a.route_context),
        context_input_channels=CONTEXT_CHANNELS if a.route_context else (),
        context_route_strength=a.route_strength)
    model = PPCRecurrentNetwork(mcfg)
    print(f"=== building {model_tag} (N={a.n_units}, n_inputs={tc.n_inputs}, "
          f"recurrent={bool(a.recurrent)}, coupling_mode={a.coupling_mode}, "
          f"coupling_sigma={a.coupling_sigma}, route_context={bool(a.route_context)}, "
          f"context_gated={bool(a.context_gated)}, pf_gain={tc.place_field_gain}, "
          f"lambda_act={a.lambda_act}, no_train={bool(a.no_train)}) ===")
    print(f"    effective spectral radius(W_eff hollow) at init = {model.spectral_radius():.3f} "
          f"(target g={a.g}); h in [{model.h.min():.2f}, {model.h.max():.2f}]")
    tr = EnrichedTrainer(model, EnrichedCrossModalTask(tc, seed=a.seed),
                         EnrichedTrainConfig(n_iterations=a.iters, seed=a.seed,
                                             lambda_act=a.lambda_act, lambda_l1=a.lambda_l1))
    if a.no_train:
        # frozen random-init baseline (earned-vs-built-in control): export/readout the
        # UNtrained net (h active, W_rec NOT zeroed). M4.1 passes only if the trained
        # net's corr(h,|CPI|) / LOO slope is significantly beyond this baseline.
        print("  [--no_train] skipping training — frozen random-init baseline")
        tr.save_checkpoint(ckpath, extra={"steady_acc": float("nan")})
        return model, float("nan")
    tr.train(verbose=True)
    steady = tr.evaluate(n_trials=120).get("acc_steady", float("nan"))
    print(f"  steady-state accuracy = {steady:.3f}")
    tr.save_checkpoint(ckpath, extra={"steady_acc": steady})
    return model, steady


def _corr(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return float("nan")
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--g", type=float, default=1.2)
    ap.add_argument("--n_units", type=int, default=256)
    ap.add_argument("--lambda_l1", type=float, default=0.0)
    ap.add_argument("--iters", type=int, default=1200)
    ap.add_argument("--recurrent", type=int, default=1)
    ap.add_argument("--place_field_gain", type=float, default=2.0)
    ap.add_argument("--lambda_act", type=float, default=0.0)
    ap.add_argument("--coupling_mode", type=str, default="inout",
                    choices=["inout", "homogeneous"], help="'homogeneous' = coupling control net")
    ap.add_argument("--coupling_sigma", type=float, default=0.60, help="lognormal sigma of h_i")
    ap.add_argument("--route_context", type=int, default=0, help="ladder rung 2: route context inputs to low-h periphery")
    ap.add_argument("--route_strength", type=float, default=1.0)
    ap.add_argument("--context_gated", type=int, default=1,
                    help="context-gated place fields (rung-1 default ON); 0 = OFF, to measure how much "
                         "of corr(h,|CPI|) is the input geometry vs the learned recurrent solution")
    ap.add_argument("--no_train", action="store_true",
                    help="frozen random-init baseline (earned-vs-built-in control): export+readout WITHOUT training")
    ap.add_argument("--export_seed", type=int, default=0)
    ap.add_argument("--n_streams", type=int, default=24)
    ap.add_argument("--loo", action="store_true")
    ap.add_argument("--gate", action="store_true", help="weak/strong CD split + PR/k90 dimensionality")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny fast run to validate the pipeline (not science)")
    ap.add_argument("--print_tag", action="store_true", help="print the readout tag (rd_<tag> date) and exit; for batch scripts")
    a = ap.parse_args()

    if a.print_tag:
        print(make_tag(a)); return

    tc = EnrichedTaskConfig(place_field_gain=a.place_field_gain, context_gated_place=bool(a.context_gated))
    model_tag = make_model_tag(a)
    tag = make_tag(a)
    model, steady_acc = get_model(a, tc, model_tag)
    h = model.coupling_scale()          # per-unit prior

    # export balanced battery (identical protocol to the enriched driver)
    xs = a.export_seed
    task_x = EnrichedCrossModalTask(
        EnrichedTaskConfig(**{**tc.__dict__, "block_len_range": EXPORT_BLOCK}), seed=101 + xs)
    exp = EnrichedRNNSessionExporter(model, task_x, ExportConfig(
        target_deconv_mean=0.08, observation_noise="poisson", rollout_noise=True, seed=7 + xs))
    gdd = exp.build_glm_data_dict(n_streams=a.n_streams, n_trials=48, rng_seed=2 + xs,
                                  obs_rng=np.random.default_rng(3 + xs),
                                  force_random_choice=bool(a.no_train))
    # A frozen (--no_train) net makes degenerate choices, so context×choice×outcome
    # balancing fails; the baseline only needs CONTEXT balance to compute CPI. Trained
    # nets keep the full balance so choice/outcome are regressed out cleanly.
    bal_keys = ("context",) if a.no_train else ("context", "choice", "outcome")
    gdd_b, per_cell, _ = balance_trials(gdd, keys=bal_keys, rng=np.random.default_rng(0 + xs))
    print(f"balanced battery ({'x'.join(bal_keys)}): {per_cell}/cell x{2**len(bal_keys)} = {len(gdd_b)} trials")

    rd = GLMReadout(RESULTS, mouse_ID="RNN", date=f"rd_{tag}", config=ReadoutConfig())
    r = rd.fit(glm_data_dict=gdd_b, run_subpop=False, verbose=False)
    resp = r["responsive"]; cpi = r["cpi"]; abscpi = np.abs(cpi)
    gain = r["coupling_gain"]; fde = r["fde_full"]
    assert len(resp) == len(h), (      # guard: h (orig order, len N) must align with readout arrays
        f"h (len {len(h)}) misaligned with readout ({len(resp)}) — did the exporter drop units?")
    ci = resp & (abscpi < 0.1); cd = resp & (abscpi >= 0.8)
    vis_cd = int(((cpi >= 0.8) & resp).sum()); aud_cd = int(((cpi <= -0.8) & resp).sum())

    ok = resp & np.isfinite(abscpi) & np.isfinite(gain)
    slope_naive = _corr(abscpi[ok], gain[ok])
    fde_ci = float(fde[ci].mean()) if ci.any() else float("nan")
    fde_cd = float(fde[cd].mean()) if cd.any() else float("nan")
    cig_naive = float(gain[ci].mean()) if ci.any() else float("nan")
    cdg_naive = float(gain[cd].mean()) if cd.any() else float("nan")

    # ---- M4.1 diagnostics --------------------------------------------------------
    # EARNED alignment (the thing M4.1 must earn): does the built-in coupling scale h
    # align with context-INVARIANCE? Compare against the --no_train baseline & context
    # gating OFF — a genuine reproduction needs the TRAINED, context-gated net to beat both.
    h_abscpi = _corr(h[resp], abscpi[resp])                 # want < 0  (EARNED — the headline mechanism)
    # SANITY CHECK (near-mechanical, NOT evidence): h scales population drive by
    # construction, so the GLM must recover it. Confirms the readout sees the prior; a
    # positive value is expected and is NOT a passed prediction.
    h_gain_naive = _corr(h[resp], gain[resp])               # sanity: >0 expected by construction
    # Structural hub-erosion guard (readout-independent): did training keep high-h units
    # as the strongly-coupled hubs the prior built in?  want strongly > 0.
    strength = model.effective_inout_strength()
    h_strength = _corr(h[resp], strength[resp])
    # "Hubs are mush" disqualifier: if high-h units are merely weakly responsive, |CPI|→0
    # for a degenerate reason. Clean signature = corr(h,|CPI|)<0 WITH corr(h,fde)≈0.
    h_fde = _corr(h[resp], fde[resp])                       # want ≈ 0  (strongly <0 = artifact red flag)
    # Named saboteur locator (input-side, pre-readout-cheap): are the context/belief-driven
    # units the high-h hubs?  positive → belief-CD becoming hubs → flat slope → go to rung 2.
    belief_drive = np.abs(model.W_in.detach().cpu().numpy()[:, list(CONTEXT_CHANNELS)]).sum(1)
    corr_belief_h = _corr(belief_drive[resp], h[resp])      # want ≤ 0

    print(f"\n{tag}: responsive={int(resp.sum())}/{a.n_units} "
          f"CI={int(ci.sum())} CD={int(cd.sum())} (visualCD={vis_cd} audioCD={aud_cd})")
    print(f"  BASE FDE:  CI={fde_ci:.3f}  CD={fde_cd:.3f}")
    print(f"  NAIVE slope(gain,|CPI|)={slope_naive:+.3f}  CIgain={cig_naive:.3f} CDgain={cdg_naive:.3f}")
    print(f"  EARNED  : corr(h,|CPI|)={h_abscpi:+.3f} (want<0; compare --no_train baseline)")
    print(f"  guards  : corr(h,strength)={h_strength:+.3f} (hub kept, want>0)   "
          f"corr(h,fde)={h_fde:+.3f} (want~0)   corr(belief,h)={corr_belief_h:+.3f} (saboteur, want<=0)")
    print(f"  sanity  : corr(h,gain_naive)={h_gain_naive:+.3f} (built-in: GLM recovers the prior, NOT evidence)")

    slope_loo = ci_loo = cd_loo = h_gain_loo = float("nan"); gain_loo = None
    if a.loo:
        print("  computing LOO global coupling (target excluded from population PCA)...")
        loo = rd.global_coupling_loo(targets="responsive", skip_existing=True, verbose=True)
        gain_loo = loo["gain"]; ci_loo = loo["ci_mean_gain"]; cd_loo = loo["cd_mean_gain"]
        slope_loo = loo["corr_gain_abscpi"]
        h_gain_loo = _corr(h[resp], gain_loo[resp])
        print(f"  HEADLINE: LOO slope(gain,|CPI|)={slope_loo:+.3f} (want<0; real data ≈ -0.27)   "
              f"[sanity corr(h,gain_loo)={h_gain_loo:+.3f}]")

    n_weak = n_strong = n_strong_robust = ""
    pr_all = k90_all = pr_resp = k90_resp = ""
    if a.gate:
        ws = rd.weak_vs_strong_cd(verbose=True)
        n_weak, n_strong, n_strong_robust = ws["n_weak_cd"], ws["n_strong_cd"], ws["n_strong_robust_cd"]
        d_all = rd.hidden_dimensionality(responsive_only=False, verbose=True)
        d_resp = rd.hidden_dimensionality(responsive_only=True, verbose=True)
        pr_all, k90_all = round(d_all["participation_ratio"], 3), d_all["k90"]
        pr_resp, k90_resp = round(d_resp["participation_ratio"], 3), d_resp["k90"]

    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    resp_frac = round(int(resp.sum()) / a.n_units, 4)
    def _rnd(v):
        return round(v, 4) if v == v else ""     # NaN -> "" (v==v is False for NaN)
    row = dict(tag=tag, seed=a.seed, g=a.g, n_units=a.n_units, coupling_mode=a.coupling_mode,
               coupling_sigma=a.coupling_sigma, route_context=a.route_context, route_strength=a.route_strength,
               context_gated=a.context_gated, no_train=int(a.no_train), n_streams=a.n_streams,
               lambda_l1=a.lambda_l1, place_field_gain=a.place_field_gain, lambda_act=a.lambda_act,
               export_seed=a.export_seed, recurrent=a.recurrent, iters=a.iters,
               steady_acc=round(steady_acc, 3), responsive=int(resp.sum()), responsive_frac=resp_frac,
               ci=int(ci.sum()), cd=int(cd.sum()), visual_cd=vis_cd, audio_cd=aud_cd,
               weak_cd=n_weak, strong_cd=n_strong, strong_robust_cd=n_strong_robust,
               fde_ci=round(fde_ci, 4), fde_cd=round(fde_cd, 4),
               slope_naive=round(slope_naive, 4),
               ci_gain_naive=round(cig_naive, 4), cd_gain_naive=round(cdg_naive, 4),
               slope_loo=_rnd(slope_loo), ci_gain_loo=_rnd(ci_loo), cd_gain_loo=_rnd(cd_loo),
               corr_h_abscpi=_rnd(h_abscpi),          # EARNED alignment (headline mechanism)
               corr_h_strength=_rnd(h_strength),      # hub-erosion guard (readout-independent)
               corr_h_fde=_rnd(h_fde),                # "hubs are mush" disqualifier
               corr_belief_h=_rnd(corr_belief_h),     # saboteur locator
               corr_h_gain_naive=_rnd(h_gain_naive),  # SANITY only (built-in)
               corr_h_gain_loo=_rnd(h_gain_loo),      # SANITY only (built-in)
               pr_all=pr_all, k90_all=k90_all, pr_resp=pr_resp, k90_resp=k90_resp, per_cell=per_cell)
    write_header = not os.path.exists(CSV_PATH)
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
        b, aa = np.polyfit(x, yy, 1); rr = _corr(x, yy)
        bins = np.linspace(0, 1, 11); bc = 0.5 * (bins[:-1] + bins[1:]); idx = np.digitize(x, bins) - 1
        bm = np.array([yy[idx == k].mean() if (idx == k).any() else np.nan for k in range(10)])
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
        ax[0].scatter(x, yy, s=22, c="0.6", alpha=0.5, edgecolor="none")
        m = ~np.isnan(bm); ax[0].plot(bc[m], bm[m], "-o", color="0.15", lw=2.5, ms=7)
        xs2 = np.linspace(0, 1, 20); ax[0].plot(xs2, aa + b * xs2, "--", color="#e8613c", lw=2)
        ax[0].text(0.97, 0.95, f"r = {rr:.2f}", transform=ax[0].transAxes, ha="right", va="top", fontsize=15)
        ax[0].set_xlabel("|CPI|  (0=invariant, 1=dependent)"); ax[0].set_ylabel(f"ΔFDE ({which})")
        ax[0].set_title(f"coupling vs |CPI|  ({tag})", fontsize=9)
        ax[0].set_xlim(0, 1); ax[0].set_ylim(bottom=0); ax[0].spines[["top", "right"]].set_visible(False)
        # h -> coupling alignment panel
        ax[1].scatter(h[okp], yy, s=22, c="#3c6ee8", alpha=0.6, edgecolor="none")
        ax[1].set_xlabel("built-in coupling scale h_i"); ax[1].set_ylabel(f"ΔFDE ({which})")
        ax[1].set_title(f"h -> coupling  (corr={_corr(h[okp], yy):+.2f})", fontsize=9)
        ax[1].spines[["top", "right"]].set_visible(False)
        plt.tight_layout(); out = os.path.join(RNN_ROOT, "report", f"fig_ppc_{tag}_{which}.png")
        plt.savefig(out, dpi=140); print(f"  wrote {out}")


if __name__ == "__main__":
    main()
