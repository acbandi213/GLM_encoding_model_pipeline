"""
run_behav_seeds.py
==================
Phase-4 driver for the behavioral-variance-dominance model. Trains (or loads) the
closed-loop behavioral net, exports with its ACTUAL self-generated movement, runs the
movement-aware GLM readout (include_velocity=True), and reports the coupling-vs-|CPI|
slope — the M4.1 headline. The hypothesis: because movement (context-invariant) is now
the dominant shared variance, CI (movement-encoding) units ride it and couple, CD
(context-specialist) units sit off it and couple less -> NEGATIVE slope, emergent, with
homogeneous connectivity.

    python RNN_modeling/analysis/run_behav_seeds.py --seed 1 --n_units 256 --behav_gain 1.0 --loo
"""
import argparse, csv, os, sys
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
from rnn.task_behav import BehavCrossModalTask, BehavTaskConfig, N_MOTOR   # noqa: E402
from rnn.train_behav import BehavTrainer, BehavTrainConfig                 # noqa: E402
from rnn.model_ppc import PPCRecurrentNetwork, PPCModelConfig              # noqa: E402
from readout.export_behav import BehavRNNSessionExporter                  # noqa: E402
from readout.export import ExportConfig                                    # noqa: E402
from readout.export_latent import balance_trials                          # noqa: E402
from readout.glm_readout import GLMReadout, ReadoutConfig                 # noqa: E402

RESULTS = os.path.join(RNN_ROOT, "results")
CKPT = os.path.join(RESULTS, "checkpoints")
CSV_PATH = os.path.join(RNN_ROOT, "report", "behav_seed_metrics.csv")


def get_model(a, tc, tag):
    ckpath = os.path.join(CKPT, f"{tag}.pt")
    if os.path.exists(ckpath):
        ck = BehavTrainer.load_checkpoint(ckpath)
        model = PPCRecurrentNetwork(PPCModelConfig(**ck["model_config"]))
        model.load_state_dict(ck["model_state"]); model.eval()
        print(f"loaded {tag}")
        return model, ck.get("steady_acc", float("nan"))
    model = PPCRecurrentNetwork(PPCModelConfig(
        n_units=a.n_units, n_inputs=tc.n_inputs, coupling_mode='homogeneous',
        n_motor=N_MOTOR, seed=a.seed))
    tr = BehavTrainer(model, BehavCrossModalTask(tc, seed=a.seed),
                      BehavTrainConfig(n_iterations=a.iters, seed=a.seed))
    print(f"=== training {tag} ===")
    tr.train(verbose=True)
    steady = tr.evaluate(n_trials=120)["acc_steady"]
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
    ap.add_argument("--n_units", type=int, default=256)
    ap.add_argument("--iters", type=int, default=1200)
    ap.add_argument("--behav_gain", type=float, default=1.0)
    ap.add_argument("--distractor_gain", type=float, default=1.0,
                    help="irrelevant-modality amplitude; <1 gates evidence by context -> creates CD units")
    ap.add_argument("--n_stim_features", type=int, default=8, help="higher-D sensory feature channels/modality")
    ap.add_argument("--stim_feature_gain", type=float, default=1.0, help="amplitude of the diverse sensory features")
    ap.add_argument("--n_streams", type=int, default=24)
    ap.add_argument("--export_seed", type=int, default=0)
    ap.add_argument("--behav_noise", action="store_true",
                    help="coupling source = BEHAVIORAL motor noise (export with uniform recurrent noise OFF), "
                         "instead of uniform injected recurrent noise -> tests if behavior driving the shared "
                         "fluctuations gives CI>CD")
    ap.add_argument("--motor_noise", type=float, default=0.15, help="motor-noise amplitude (behavioral variability)")
    ap.add_argument("--no_velocity", action="store_true",
                    help="do NOT model movement in the base GLM -> movement drives the COUPLING term "
                         "(the M4.1 measurement); velocity-ON vs OFF is the A2 'regress movement out' test")
    ap.add_argument("--loo", action="store_true")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()

    tc = BehavTaskConfig(behav_gain=a.behav_gain, distractor_gain=a.distractor_gain,
                         n_stim_features=a.n_stim_features, stim_feature_gain=a.stim_feature_gain,
                         motor_noise=a.motor_noise)
    tag = f"behav_N{a.n_units}_bg{a.behav_gain}"
    if a.distractor_gain != 1.0:
        tag += f"_dg{a.distractor_gain}"
    if a.n_stim_features != 8:
        tag += f"_sf{a.n_stim_features}"
    if a.stim_feature_gain != 1.0:
        tag += f"_sg{a.stim_feature_gain}"
    if a.motor_noise != 0.15:
        tag += f"_mn{a.motor_noise}"
    tag += f"_s{a.seed}"
    model, steady = get_model(a, tc, tag)

    xs = a.export_seed
    task_x = BehavCrossModalTask(BehavTaskConfig(**{**tc.__dict__}), seed=101 + xs)
    exp = BehavRNNSessionExporter(model, task_x, ExportConfig(
        target_deconv_mean=0.08, observation_noise="poisson",
        rollout_noise=not a.behav_noise, seed=7 + xs))   # behav_noise: uniform recurrent noise OFF
    gdd = exp.build_glm_data_dict(n_streams=a.n_streams, n_trials=48, rng_seed=2 + xs,
                                  obs_rng=np.random.default_rng(3 + xs))
    gdd_b, per_cell, _ = balance_trials(gdd, keys=("context", "choice", "outcome"),
                                        rng=np.random.default_rng(0 + xs))
    print(f"balanced battery: {per_cell}/cell x8 = {len(gdd_b)} trials")

    rdtag = f"rd_{tag}" + ("_bn" if a.behav_noise else "") + ("_novel" if a.no_velocity else "") + (f"_x{xs}" if xs else "")
    rd = GLMReadout(RESULTS, mouse_ID="RNN", date=rdtag,
                    config=ReadoutConfig(include_velocity=not a.no_velocity, audio_start_position=0.0))
    r = rd.fit(glm_data_dict=gdd_b, run_subpop=False, verbose=False)
    resp = r["responsive"]; cpi = r["cpi"]; abscpi = np.abs(cpi)
    gain = r["coupling_gain"]; fde = r["fde_full"]
    ci = resp & (abscpi < 0.1); cd = resp & (abscpi >= 0.8)
    vis_cd = int(((cpi >= 0.8) & resp).sum()); aud_cd = int(((cpi <= -0.8) & resp).sum())
    ok = resp & np.isfinite(abscpi) & np.isfinite(gain)
    slope_naive = _corr(abscpi[ok], gain[ok])
    cig = float(gain[ci].mean()) if ci.any() else float("nan")
    cdg = float(gain[cd].mean()) if cd.any() else float("nan")

    print(f"\n{tag}: responsive={int(resp.sum())}/{a.n_units} CI={int(ci.sum())} CD={int(cd.sum())} "
          f"(visualCD={vis_cd} audioCD={aud_cd})  |CPI| range=[{abscpi[resp].min():.2f},{abscpi[resp].max():.2f}]")
    print(f"  NAIVE slope(gain,|CPI|)={slope_naive:+.3f}  CIgain={cig:.3f} CDgain={cdg:.3f}  (want<0; CI>CD)")

    slope_loo = ci_loo = cd_loo = float("nan"); gain_loo = None
    if a.loo:
        print("  computing LOO global coupling (target excluded from population PCA)...")
        loo = rd.global_coupling_loo(targets="responsive", skip_existing=True, verbose=True)
        gain_loo = loo["gain"]; ci_loo = loo["ci_mean_gain"]; cd_loo = loo["cd_mean_gain"]
        slope_loo = loo["corr_gain_abscpi"]

    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    row = dict(tag=tag, seed=a.seed, n_units=a.n_units, behav_gain=a.behav_gain,
               export_seed=xs, steady_acc=round(steady, 3), responsive=int(resp.sum()),
               ci=int(ci.sum()), cd=int(cd.sum()), visual_cd=vis_cd, audio_cd=aud_cd,
               slope_naive=round(slope_naive, 4), ci_gain_naive=round(cig, 4), cd_gain_naive=round(cdg, 4),
               slope_loo=round(slope_loo, 4) if slope_loo == slope_loo else "",
               ci_gain_loo=round(ci_loo, 4) if ci_loo == ci_loo else "",
               cd_gain_loo=round(cd_loo, 4) if cd_loo == cd_loo else "", per_cell=per_cell)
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
        xs2 = np.linspace(0, 1, 20); ax.plot(xs2, aa + b * xs2, "--", color="#e8613c", lw=2)
        ax.text(0.97, 0.95, f"r = {rr:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=17)
        ax.set_xlabel("|CPI|  (0=invariant, 1=dependent)"); ax.set_ylabel(f"ΔFDE ({which})")
        ax.set_title(f"Behavioral model: coupling vs |CPI|\n({tag}, {which})", fontsize=11)
        ax.set_xlim(0, 1); ax.set_ylim(bottom=0); ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout(); out = os.path.join(RNN_ROOT, "report", f"fig_behav_{tag}_{which}.png")
        plt.savefig(out, dpi=140); print(f"  wrote {out}")


if __name__ == "__main__":
    main()
