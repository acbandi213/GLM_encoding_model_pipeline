"""
run_enriched.py
===============
Train the §2.2 enriched net, export with the balanced battery, run the readout, and
test whether the coupling result now matches biology (coupling gain DECREASES with
|CPI|; CD units less coupled than CI). Reports CD-vs-CI base-model FDE (should be
comparable now, unlike the impoverished net where CD=0.12 << CI=0.22) and the
coupling-vs-|CPI| slope + plot.

    python RNN_modeling/analysis/run_enriched.py --seed 1
"""
import argparse, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RNN_ROOT = os.path.abspath(os.path.join(HERE, os.pardir))
GLM_ROOT = os.path.abspath(os.path.join(RNN_ROOT, os.pardir))
for p in (RNN_ROOT, GLM_ROOT):
    if p not in sys.path: sys.path.insert(0, p)
import torch; torch.set_num_threads(6)
from rnn.task_enriched import EnrichedCrossModalTask, EnrichedTaskConfig
from rnn.train_enriched import EnrichedTrainer, EnrichedTrainConfig
from rnn.model import RecurrentNetwork, ModelConfig
from readout.export_enriched import EnrichedRNNSessionExporter
from readout.export import ExportConfig
from readout.export_latent import balance_trials
from readout.glm_readout import GLMReadout, ReadoutConfig

RESULTS = os.path.join(RNN_ROOT, "results"); CKPT = os.path.join(RESULTS, "checkpoints")
EXPORT_BLOCK = (25, 40)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--g", type=float, default=1.2)
    ap.add_argument("--iters", type=int, default=1200)
    ap.add_argument("--recurrent", type=int, default=1)
    a = ap.parse_args()
    tc = EnrichedTaskConfig()
    tag = (f"enriched_g{a.g}_s{a.seed}" + ("_cgp" if tc.context_gated_place else "")
           + ("" if a.recurrent else "_ff"))
    ckpath = os.path.join(CKPT, f"{tag}.pt")

    if os.path.exists(ckpath):
        ck = EnrichedTrainer.load_checkpoint(ckpath)
        model = RecurrentNetwork(ModelConfig(**ck["model_config"])); model.load_state_dict(ck["model_state"]); model.eval()
        print(f"loaded {tag}")
    else:
        model = RecurrentNetwork(ModelConfig(n_units=128, n_inputs=tc.n_inputs,
                    recurrent=bool(a.recurrent), aux_position=True, g=a.g, recurrent_noise=0.10, seed=a.seed))
        tr = EnrichedTrainer(model, EnrichedCrossModalTask(tc, seed=a.seed),
                             EnrichedTrainConfig(n_iterations=a.iters, seed=a.seed))
        print(f"=== training {tag} (n_inputs={tc.n_inputs}, recurrent={bool(a.recurrent)}) ===")
        tr.train(verbose=True); tr.save_checkpoint(ckpath)

    task_x = EnrichedCrossModalTask(EnrichedTaskConfig(**{**tc.__dict__, "block_len_range": EXPORT_BLOCK}), seed=101)
    exp = EnrichedRNNSessionExporter(model, task_x, ExportConfig(
        target_deconv_mean=0.08, observation_noise="poisson", rollout_noise=True, seed=7))
    gdd = exp.build_glm_data_dict(n_streams=24, n_trials=48, rng_seed=2, obs_rng=np.random.default_rng(3))
    gdd_b, per_cell, _ = balance_trials(gdd, keys=("context", "choice", "outcome"), rng=np.random.default_rng(0))
    print(f"balanced battery: {per_cell}/cell x8 = {len(gdd_b)} trials")

    rd = GLMReadout(RESULTS, mouse_ID="RNN", date=f"rd_{tag}", config=ReadoutConfig())
    r = rd.fit(glm_data_dict=gdd_b, run_subpop=False, verbose=False)
    resp = r["responsive"]; cpi = np.abs(r["cpi"]); gain = r["coupling_gain"]
    fde = r["fde_full"]
    ci = resp & (cpi < 0.1); cd = resp & (cpi >= 0.8)
    print(f"\n{tag}: responsive={resp.sum()} CI={ci.sum()} CD={cd.sum()} "
          f"(visualCD={((r['cpi']>=0.8)&resp).sum()} audioCD={((r['cpi']<=-0.8)&resp).sum()})")
    print(f"  BASE-model FDE:  CI={fde[ci].mean():.3f}  CD={fde[cd].mean():.3f}  "
          f"(impoverished net was CI 0.22 >> CD 0.12; want them comparable)")
    ok = resp & np.isfinite(cpi) & np.isfinite(gain)
    slope = float(np.corrcoef(cpi[ok], gain[ok])[0, 1])
    print(f"  COUPLING gain:   CI={gain[ci].mean():.3f}  CD={gain[cd].mean():.3f}  "
          f"| slope(gain,|CPI|)={slope:+.3f}  (data=-0.27; NEGATIVE=CD<CI=biological)")
    print("  -> " + ("*** MATCHES biology (CD<CI) ***" if slope < 0 else "still CD>=CI; needs iteration"))

    # plot
    x = cpi[ok]; y = gain[ok]; b, aa = np.polyfit(x, y, 1)
    bins = np.linspace(0, 1, 11); bc = 0.5*(bins[:-1]+bins[1:]); idx = np.digitize(x, bins)-1
    bm = np.array([y[idx==k].mean() if (idx==k).any() else np.nan for k in range(10)])
    fig, ax = plt.subplots(figsize=(6.4, 5))
    ax.scatter(x, y, s=22, c="0.6", alpha=0.5, edgecolor="none")
    m = ~np.isnan(bm); ax.plot(bc[m], bm[m], "-o", color="0.15", lw=2.5, ms=7)
    xs = np.linspace(0, 1, 20); ax.plot(xs, aa+b*xs, "--", color="#e8613c", lw=2)
    ax.text(0.97, 0.95, f"r = {slope:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=17)
    ax.set_xlabel("|CPI|  (0=invariant, 1=dependent)", fontsize=12); ax.set_ylabel("ΔFDE (coupling − base)", fontsize=12)
    ax.set_title(f"Enriched model: coupling vs context preference\n({tag}, balanced battery)", fontsize=12)
    ax.set_xlim(0, 1); ax.set_ylim(bottom=0); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); out = os.path.join(RNN_ROOT, "report", f"fig_coupling_{tag}.png")
    plt.savefig(out, dpi=140); print(f"  wrote {out}")


if __name__ == "__main__":
    main()
