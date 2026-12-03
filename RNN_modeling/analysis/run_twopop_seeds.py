"""
run_twopop_seeds.py
===================
Phase-5 M5.1 driver: train (or load) the two-population network (`model_twopop`), export
with its actual self-generated movement + recurrent noise ON, run the FAITHFUL GLM
coupling readout, and report the three gate tests:

  (1) GLOBAL slope   corr(coupling_gain, |CPI|) < 0   (target ~ -0.27)   [global_coupling_loo]
  (2) BLOCK          CI<-CI > CI<-CD  AND  CD<-CD > CD<-CI               [block_coupling_loo]
  (3) alignment      structural CI backbone  ==  functional |CPI|<0.1    (built-in check)

plus population health (responsive frac, CD two-sided, |CPI| range, steady accuracy, PR).
This is a BUILT-IN reproduction (the architecture is assigned in model_twopop, not earned);
the driver labels which structural knobs are active. Multi-seed at N=256 is the real gate —
single seeds are noise.

    python RNN_modeling/analysis/run_twopop_seeds.py --seed 1 --n_units 256 --loo
    python RNN_modeling/analysis/run_twopop_seeds.py --seed 1 --n_units 96 --iters 600 --loo   # fast smoke
"""
import argparse, csv, hashlib, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RNN_ROOT = os.path.abspath(os.path.join(HERE, os.pardir))
GLM_ROOT = os.path.abspath(os.path.join(RNN_ROOT, os.pardir))
for p in (RNN_ROOT, GLM_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)
import torch  # noqa: E402
torch.set_num_threads(6)
from rnn.task_behav import (BehavCrossModalTask, BehavTaskConfig, N_MOTOR, N_CORE,   # noqa: E402
                            IDX_VIS_EV, IDX_AUD_EV, IDX_PREVCH, IDX_PREVRW,
                            IDX_CUE_VIS, IDX_CUE_AUD, IDX_GO, IDX_OUTCOME)
from rnn.train_behav import BehavTrainer, BehavTrainConfig                 # noqa: E402
from rnn.model_twopop import TwoPopRecurrentNetwork, TwoPopModelConfig     # noqa: E402
from readout.export_behav import BehavRNNSessionExporter                  # noqa: E402
from readout.export import ExportConfig                                    # noqa: E402
from readout.export_latent import balance_trials                          # noqa: E402
from readout.glm_readout import GLMReadout, ReadoutConfig                 # noqa: E402

RESULTS = os.path.join(RNN_ROOT, "results")
CKPT = os.path.join(RESULTS, "checkpoints")
CSV_PATH = os.path.join(RNN_ROOT, "report", "twopop_seed_metrics.csv")


def routing_channels(tc: BehavTaskConfig):
    """Map the behavioral task's input layout to CI/CD routing groups.
      CD periphery  <- sensory evidence + belief/reward-history + context cue + stim features
      CI backbone   <- outcome + place-field navigation + efference (movement backbone)
      broadcast     <- go pulse only

    Efference (the network's own movement, fed back) is routed to CI, NOT broadcast: if CD
    units receive full movement drive they encode context-INVARIANT movement in BOTH contexts,
    which gives them explainable off-context FDE and caps |CPI| below the CD threshold (the
    N=96 smoke: no CD units, |CPI| maxed at 0.44). Routed to CI (leaked to CD at input_cross_leak),
    CD units keep only weak movement drive; they stay non-silent via the tonic cd_baseline (a
    constant — it adds no trial-to-trial variance, so it neither inflates FDE nor forms a coupling
    mode), and their explainable variance becomes context-gated sensory -> high |CPI| (real CD).
    """
    pbase = N_CORE + N_MOTOR
    npf = tc.n_place_fields
    sbase = pbase + npf
    K = tc.n_stim_features
    cd_channels = [IDX_VIS_EV, IDX_AUD_EV, IDX_PREVCH, IDX_PREVRW, IDX_CUE_VIS, IDX_CUE_AUD]
    cd_channels += list(range(sbase, sbase + 2 * K))                 # high-D sensory features
    efference = list(range(N_CORE, N_CORE + N_MOTOR))               # movement feedback -> CI backbone
    ci_channels = [IDX_OUTCOME] + efference + list(range(pbase, pbase + npf))   # outcome + movement + place fields
    return tuple(cd_channels), tuple(ci_channels)


def build_model_config(a, tc):
    cd_ch, ci_ch = routing_channels(tc)
    return TwoPopModelConfig(
        n_units=a.n_units, n_inputs=tc.n_inputs, n_motor=N_MOTOR, g=a.g, g_ci=a.g_ci,
        recurrent_noise=a.recurrent_noise, ci_frac=a.ci_frac,
        amp_ci_ci=a.amp_ci_ci, amp_cd_cd=a.amp_cd_cd,
        amp_ci_cd=a.amp_cross, amp_cd_ci=a.amp_cross,
        p_ci_ci=a.p_ci_ci, p_cd_cd=a.p_cd_cd, p_cross=a.p_cross,
        n_ci_shared=a.n_ci_shared, ci_shared_noise=a.ci_shared_noise, ci_shared_cd_leak=a.ci_shared_cd_leak,
        cd_private_noise=a.cd_private_noise, cd_dynamics_noise=a.cd_dynamics_noise,
        cd_input_channels=cd_ch, ci_input_channels=ci_ch,
        homogeneous=a.homogeneous, input_cross_leak=a.input_leak,
        motor_cross_leak=a.motor_leak, cd_baseline=a.cd_baseline, seed=a.seed)


_TASK_HASH_FIELDS = ("coh_scale", "distractor_gain", "n_stim_features", "stim_feature_gain",
                     "motor_noise", "nuisance_gain", "input_noise")
# ci_shared_noise is a pure runtime SCALAR applied at injection time (not baked into the loading
# buffer P) and the shared mode fires only at EXPORT, so it doesn't affect the trained weights ->
# excluded from the checkpoint hash so one training serves every ci_shared_noise value (crucial at
# N=256). (n_ci_shared / ci_shared_cd_leak DO shape P, so they stay in the hash -> retrain if changed.)
_EXPORT_ONLY_MODEL_FIELDS = ("ci_shared_noise", "cd_private_noise", "cd_dynamics_noise")


def _train_config(a, tc):
    mcfg = {k: v for k, v in build_model_config(a, tc).__dict__.items()
            if k not in _EXPORT_ONLY_MODEL_FIELDS}
    return {**mcfg, **{f"task_{k}": getattr(tc, k) for k in _TASK_HASH_FIELDS}, "iters": a.iters}


def config_tag(a, tc):
    """Checkpoint tag = human prefix + an 8-char hash of everything that affects the TRAINED model
    or its data (model config minus export-only fields + training-affecting task fields + iters). Any
    training lever change -> new hash -> retrain; a sweep can never silently reload a stale checkpoint
    (design-review findings #5/#8/#10). Export-only knobs (ci_shared_*) do NOT change the tag."""
    h = hashlib.sha1(repr(sorted(_train_config(a, tc).items())).encode()).hexdigest()[:8]
    prefix = f"twopop_N{a.n_units}_ci{a.ci_frac}" + ("_homog" if a.homogeneous else "")
    return f"{prefix}_s{a.seed}_{h}"


def get_model(a, tc, tag):
    """Returns (model, steady_acc, retrained). Loads a cached checkpoint only if its stored
    config EXACTLY matches the requested one (defensive vs the hash); otherwise retrains."""
    ckpath = os.path.join(CKPT, f"{tag}.pt")
    want = build_model_config(a, tc).__dict__
    if os.path.exists(ckpath):
        ck = BehavTrainer.load_checkpoint(ckpath)
        got = dict(ck["model_config"])
        # ignore export-only fields (they don't affect the trained weights)
        if all(got.get(k) == v for k, v in want.items() if k not in _EXPORT_ONLY_MODEL_FIELDS):
            got.update({k: want[k] for k in _EXPORT_ONLY_MODEL_FIELDS})   # apply requested export scalar
            model = TwoPopRecurrentNetwork(TwoPopModelConfig(**got))
            # strict=False: deterministic buffers (cd_mask_f, struct, in_route, ...) are rebuilt in
            # __init__, so older checkpoints that predate a new buffer still load. Guard the learned params.
            missing, _ = model.load_state_dict(ck["model_state"], strict=False)
            learned_missing = [k for k in missing if k.startswith("W_") or k in ("b", "b_out", "b_motor", "b_pos")]
            if learned_missing:
                print(f"WARNING: {tag} missing LEARNED params {learned_missing} — retraining")
            else:
                model.eval()
                print(f"loaded {tag} (config verified; ci_shared_noise={want['ci_shared_noise']})")
                return model, ck.get("steady_acc", float("nan")), False
        print(f"WARNING: cached {tag} config MISMATCH — retraining (stale checkpoint ignored)")
    model = TwoPopRecurrentNetwork(build_model_config(a, tc))
    tr = BehavTrainer(model, BehavCrossModalTask(tc, seed=a.seed),
                      BehavTrainConfig(n_iterations=a.iters, seed=a.seed))
    print(f"=== training {tag} (n_ci={model.n_ci}/{a.n_units}, homogeneous={a.homogeneous}) ===")
    tr.train(verbose=True)
    steady = tr.evaluate(n_trials=120)["acc_steady"]
    tr.save_checkpoint(ckpath, extra={"steady_acc": steady})
    return model, steady, True


def _corr(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return float("nan")
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n_units", type=int, default=256)
    ap.add_argument("--iters", type=int, default=1200)
    ap.add_argument("--g", type=float, default=1.2)
    ap.add_argument("--g_ci", type=float, default=0.0,
                    help="if >0, renorm the CI<->CI sub-block to this radius (near-critical backbone that "
                         "concentrates injected noise on CI). 0 = renorm whole matrix to g (weak CI concentration).")
    ap.add_argument("--recurrent_noise", type=float, default=0.10)
    # two-population structure
    ap.add_argument("--ci_frac", type=float, default=0.60)
    ap.add_argument("--amp_ci_ci", type=float, default=1.0)
    ap.add_argument("--amp_cd_cd", type=float, default=0.5)
    ap.add_argument("--amp_cross", type=float, default=0.25)
    ap.add_argument("--p_ci_ci", type=float, default=0.80)
    ap.add_argument("--p_cd_cd", type=float, default=0.40)
    ap.add_argument("--p_cross", type=float, default=0.20)
    ap.add_argument("--input_leak", type=float, default=0.15)
    ap.add_argument("--motor_leak", type=float, default=0.15)
    ap.add_argument("--cd_baseline", type=float, default=0.20)
    # low-rank shared "state" fluctuation on the CI backbone (the coupling source that makes CI
    # couple in the ΔFDE readout — a few shared modes the base GLM can't model, concentrated on CI)
    ap.add_argument("--n_ci_shared", type=int, default=0, help="# low-rank shared noise modes on the CI backbone (0=off)")
    ap.add_argument("--ci_shared_noise", type=float, default=0.0, help="log-gain std of the SHARED CI state modulation (raises CIgain)")
    ap.add_argument("--ci_shared_cd_leak", type=float, default=0.0, help="fraction of the shared drive that also loads on CD")
    ap.add_argument("--cd_private_noise", type=float, default=0.0, help="log-gain std of PRIVATE per-unit CD GAIN noise (multiplicative; does NOT decorrelate)")
    ap.add_argument("--cd_dynamics_noise", type=float, default=0.0, help="CD TASK SURGERY: extra per-unit recurrent noise on CD during export -> DECORRELATES CD -> drops CD<-CD self-coupling")
    ap.add_argument("--homogeneous", action="store_true", help="uniform struct (coupling-homogeneous control)")
    # task
    ap.add_argument("--distractor_gain", type=float, default=0.0,
                    help="irrelevant-modality amplitude; 0 = one-modality-per-context (faithful) -> CD population")
    ap.add_argument("--coh_scale", type=float, default=0.50,
                    help="evidence strength (the ONLY context-gated, GLM-MODELED CD drive). Higher -> CD units "
                         "more evidence-tuned -> higher |CPI| (grows the CD population). 0.35 is near-threshold.")
    ap.add_argument("--nuisance_gain", type=float, default=0.0,
                    help="amplitude of the 2 spontaneous nuisance movements. 0 (default) removes them: they are "
                         "UNMODELED by the base GLM, so at >0 they add a confounding shared residual (review #3/#4).")
    ap.add_argument("--n_stim_features", type=int, default=0,
                    help="high-D sensory features/modality (0 = side-coded evidence the base GLM models -> low CD residual)")
    ap.add_argument("--stim_feature_gain", type=float, default=1.0)
    ap.add_argument("--evidence_noise", type=float, default=0.30,
                    help="SHARED trial-to-trial noise on the evidence channel (one draw/trial, seen by all "
                         "units). This is a shared sensory fluctuation that co-varies CD units -> inflates CD "
                         "coupling. Lower -> more reliable stimulus -> CD sensory residual more private -> less CD coupling.")
    ap.add_argument("--motor_noise", type=float, default=0.15)
    # readout / export
    ap.add_argument("--n_streams", type=int, default=24)
    ap.add_argument("--export_seed", type=int, default=0)
    ap.add_argument("--no_velocity", action="store_true")
    ap.add_argument("--loo", action="store_true", help="run global + block LOO coupling (the real gate)")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()

    tc = BehavTaskConfig(distractor_gain=a.distractor_gain, coh_scale=a.coh_scale,
                         nuisance_gain=a.nuisance_gain, n_stim_features=a.n_stim_features,
                         stim_feature_gain=a.stim_feature_gain, motor_noise=a.motor_noise,
                         input_noise=a.evidence_noise)
    tag = config_tag(a, tc)
    model, steady, retrained = get_model(a, tc, tag)

    # Shared CI 'state' fluctuation is added to the OBSERVED activity inside the exporter
    # (BehavRNNSessionExporter._finalize_behav -> model.ci_shared_additive): a per-trial low-rank mode
    # on the CI backbone that gives CI shared residual (coupling) without perturbing the closed-loop
    # behavior or entering the modeled movement. Controlled by n_ci_shared / ci_shared_noise on the model.
    if (a.n_ci_shared > 0 and a.ci_shared_noise > 0) or a.cd_private_noise > 0:
        print(f"  [ci_shared] export-time gain modulation: shared CI (std={a.ci_shared_noise}, "
              f"n={a.n_ci_shared}) + private CD gain (std={a.cd_private_noise})")
    if a.cd_dynamics_noise > 0:
        model.enable_cd_dyn_noise(True)   # decorrelate CD units during the export rollout
        print(f"  [cd_surgery] CD private dynamics noise={a.cd_dynamics_noise} (export rollout) -> decorrelates CD")

    # --- export (recurrent noise ON = the shared-fluctuation source) ---
    xs = a.export_seed
    task_x = BehavCrossModalTask(BehavTaskConfig(**{**tc.__dict__}), seed=101 + xs)
    exp = BehavRNNSessionExporter(model, task_x, ExportConfig(
        target_deconv_mean=0.08, observation_noise="poisson", rollout_noise=True, seed=7 + xs))
    gdd = exp.build_glm_data_dict(n_streams=a.n_streams, n_trials=48, rng_seed=2 + xs,
                                  obs_rng=np.random.default_rng(3 + xs))
    gdd_b, per_cell, _ = balance_trials(gdd, keys=("context", "choice", "outcome"),
                                        rng=np.random.default_rng(0 + xs))
    print(f"balanced battery: {per_cell}/cell x8 = {len(gdd_b)} trials")

    # --- readout (run_subpop=True so block_coupling_loo has the CI/CD subpop models) ---
    rdtag = (f"rd_{tag}" + ("_novel" if a.no_velocity else "")
             + (f"_cs{a.ci_shared_noise}" if (a.n_ci_shared > 0 and a.ci_shared_noise > 0) else "")
             + (f"_cd{a.cd_private_noise}" if a.cd_private_noise > 0 else "")
             + (f"_cdd{a.cd_dynamics_noise}" if a.cd_dynamics_noise > 0 else "")
             + (f"_x{xs}" if xs else ""))
    rd = GLMReadout(RESULTS, mouse_ID="RNN", date=rdtag,
                    config=ReadoutConfig(include_velocity=not a.no_velocity, audio_start_position=0.0))
    r = rd.fit(glm_data_dict=gdd_b, run_subpop=a.loo, verbose=False)
    resp = r["responsive"]; cpi = r["cpi"]; abscpi = np.abs(cpi)
    gain = r["coupling_gain"]; fde = r["fde_full"]
    ci = resp & (abscpi < 0.1); cd = resp & (abscpi >= 0.8)
    vis_cd = int(((cpi >= 0.8) & resp).sum()); aud_cd = int(((cpi <= -0.8) & resp).sum())
    ok = resp & np.isfinite(abscpi) & np.isfinite(gain)
    slope_naive = _corr(abscpi[ok], gain[ok])
    cig = float(gain[ci].mean()) if ci.any() else float("nan")
    cdg = float(gain[cd].mean()) if cd.any() else float("nan")

    # structural/functional alignment: does the built-in CI backbone == functional CI?
    is_ci_struct = model.ci_mask_structural()
    struct_coup = model.coupling_scale()
    align = _corr((is_ci_struct[resp]).astype(float), (abscpi[resp]))   # want NEGATIVE (backbone=invariant)
    corr_structcoup_abscpi = _corr(struct_coup[resp], abscpi[resp])     # want NEGATIVE

    # CD-population health: |CPI| percentiles among responsive + a loud gate-status flag so a
    # CD-empty (hollow) run cannot masquerade as a pass (design-review finding #1).
    ac_resp = abscpi[resp]
    pcts = np.percentile(ac_resp, [50, 75, 90, 95, 100]) if resp.any() else [np.nan] * 5
    cd_ok = int(cd.sum()) >= 5 and vis_cd >= 1 and aud_cd >= 1
    print(f"\n{tag}: responsive={int(resp.sum())}/{a.n_units} CI={int(ci.sum())} CD={int(cd.sum())} "
          f"(visualCD={vis_cd} audioCD={aud_cd})  acc={steady:.3f}")
    print(f"  |CPI| among responsive: p50={pcts[0]:.2f} p75={pcts[1]:.2f} p90={pcts[2]:.2f} "
          f"p95={pcts[3]:.2f} max={pcts[4]:.2f}  (CD needs |CPI|>=0.8)")
    print(f"  GATE STATUS: CD population {'OK' if cd_ok else 'TOO SMALL — block test untestable, slope over truncated |CPI|'}")
    print(f"  NAIVE slope(gain,|CPI|)={slope_naive:+.3f}  CIgain={cig:.3f} CDgain={cdg:.3f}  (want<0; CI>CD)")
    print(f"  alignment corr(structCI, |CPI|)={align:+.3f}  corr(structCoupling,|CPI|)={corr_structcoup_abscpi:+.3f} (want<0)")

    # --- (1) GLOBAL LOO slope + (2) BLOCK LOO dissociation ---
    # If the model was (re)trained this run, force fresh LOO fits (never reuse pkls that could
    # straddle two models — review #10; the hash tag already prevents cross-config reuse).
    skip_loo = not retrained
    slope_loo = ci_loo = cd_loo = float("nan"); gain_loo = None
    ci_ci = ci_cd = cd_cd = cd_ci = float("nan")
    if a.loo:
        print("  [gate 1] global LOO coupling (target excluded from population PCA)...")
        loo = rd.global_coupling_loo(targets="responsive", skip_existing=skip_loo, verbose=True)
        gain_loo = loo["gain"]; ci_loo = loo["ci_mean_gain"]; cd_loo = loo["cd_mean_gain"]
        slope_loo = loo["corr_gain_abscpi"]
        if ci.sum() > 1 and cd.sum() > 1:
            print("  [gate 2] block LOO dissociation (CI-source vs CD-source PCs)...")
            blk = rd.block_coupling_loo(skip_existing=skip_loo, verbose=True)
            ci_ci = blk["mean_gain_ci_on_ci"]; ci_cd = blk["mean_gain_cd_on_ci"]
            cd_cd = blk["mean_gain_cd_on_cd"]; cd_ci = blk["mean_gain_ci_on_cd"]
        else:
            print("  [gate 2] SKIPPED — need >1 CI and >1 CD unit for the block test.")

    # --- CSV row ---
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    row = dict(tag=tag, seed=a.seed, n_units=a.n_units, ci_frac=a.ci_frac, homogeneous=int(a.homogeneous),
               g=a.g, g_ci=a.g_ci, recurrent_noise=a.recurrent_noise, coh_scale=a.coh_scale,
               evidence_noise=a.evidence_noise, nuisance_gain=a.nuisance_gain,
               amp_ci_ci=a.amp_ci_ci, amp_cd_cd=a.amp_cd_cd, amp_cross=a.amp_cross,
               export_seed=xs, steady_acc=round(steady, 3), responsive=int(resp.sum()),
               ci=int(ci.sum()), cd=int(cd.sum()), visual_cd=vis_cd, audio_cd=aud_cd, cd_ok=int(cd_ok),
               cpi_p90=round(float(pcts[2]), 3), cpi_max=round(float(pcts[4]), 3),
               align_structci_abscpi=round(align, 4), corr_structcoup_abscpi=round(corr_structcoup_abscpi, 4),
               slope_naive=round(slope_naive, 4), ci_gain_naive=round(cig, 4), cd_gain_naive=round(cdg, 4),
               slope_loo=round(slope_loo, 4) if slope_loo == slope_loo else "",
               ci_gain_loo=round(ci_loo, 4) if ci_loo == ci_loo else "",
               cd_gain_loo=round(cd_loo, 4) if cd_loo == cd_loo else "",
               ci_on_ci=round(ci_ci, 4) if ci_ci == ci_ci else "",
               ci_on_cd=round(ci_cd, 4) if ci_cd == ci_cd else "",
               cd_on_cd=round(cd_cd, 4) if cd_cd == cd_cd else "",
               cd_on_ci=round(cd_ci, 4) if cd_ci == cd_ci else "", per_cell=per_cell)
    write_header = not os.path.exists(CSV_PATH)
    fields = list(row.keys()); existing = []
    if not write_header:
        with open(CSV_PATH) as f:
            existing = list(csv.DictReader(f))
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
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
        fig, ax = plt.subplots(figsize=(6.4, 5))
        ax.scatter(x, yy, s=22, c="0.6", alpha=0.5, edgecolor="none")
        m = ~np.isnan(bm); ax.plot(bc[m], bm[m], "-o", color="0.15", lw=2.5, ms=7)
        xs2 = np.linspace(0, 1, 20); ax.plot(xs2, aa + b * xs2, "--", color="#3c6ce8", lw=2)
        ax.text(0.97, 0.95, f"r = {rr:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=17)
        ax.set_xlabel("|CPI|  (0=invariant, 1=dependent)"); ax.set_ylabel(f"ΔFDE ({which})")
        ax.set_title(f"Two-population model: coupling vs |CPI|\n({tag}, {which})", fontsize=11)
        ax.set_xlim(0, 1); ax.set_ylim(bottom=0); ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout(); out = os.path.join(RNN_ROOT, "report", f"fig_twopop_{tag}_{which}.png")
        plt.savefig(out, dpi=140); print(f"  wrote {out}")


if __name__ == "__main__":
    main()
