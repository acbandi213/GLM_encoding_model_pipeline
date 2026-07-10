"""
sweep_coupling.py
=================
CORE experiment: does the model reproduce the real-data coupling result —
coupling gain DECREASES with |CPI| (CD neurons less coupled to the population than
CI, r_data = -0.27)? Sweep effective recurrence (spectral gain g) and a couple of
other levers, always with a WELL-SAMPLED BALANCED battery (equal context x choice
x outcome), and report the coupling-vs-|CPI| slope at each point.

For speed the slope uses the full-population coupling gain (shared PCA; 1/n self is
negligible for n=128 — confirm the winner with global_coupling_loo). Also reports a
diagnostic: how much of the top coupling PCs is the CONTEXT signal (leakage test).

    python RNN_modeling/analysis/sweep_coupling.py
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RNN_ROOT = os.path.abspath(os.path.join(HERE, os.pardir))
GLM_ROOT = os.path.abspath(os.path.join(RNN_ROOT, os.pardir))
for p in (RNN_ROOT, GLM_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402
torch.set_num_threads(6)
from sklearn.decomposition import PCA  # noqa: E402
from rnn.task_latent import LatentCrossModalTask, LatentTaskConfig  # noqa: E402
from rnn.model import RecurrentNetwork, ModelConfig                 # noqa: E402
from rnn.train_latent import LatentTrainer, LatentTrainConfig       # noqa: E402
from readout.export_latent import LatentRNNSessionExporter, balance_trials  # noqa: E402
from readout.export import ExportConfig                             # noqa: E402
from readout.glm_readout import GLMReadout, ReadoutConfig           # noqa: E402
import configs.latent_network as C                                  # noqa: E402

RESULTS = os.path.join(RNN_ROOT, "results")
CKPT = os.path.join(RESULTS, "checkpoints")
CSV_PATH = os.path.join(RNN_ROOT, "report", "coupling_sweep.csv")

# name -> (model overrides, task overrides)
CONFIGS = [
    ("g0.8",  {"g": 0.8}, {}),
    ("g1.2",  {"g": 1.2}, {}),
    ("g1.6",  {"g": 1.6}, {}),
    ("g2.0",  {"g": 2.0}, {}),
    ("g2.5",  {"g": 2.5}, {}),
    ("g1.6_navlo", {"g": 1.6}, {"place_field_gain": 1.0}),
]
SEED = 1
N_STREAMS = 24     # enough for a balanced battery with decent per-cell counts


def get_net(name, mo, to):
    ckpath = os.path.join(CKPT, f"cpl_{name}_s{SEED}.pt")
    task_cfg = LatentTaskConfig(**{**C.TASK.__dict__, **to})
    if os.path.exists(ckpath):
        ck = LatentTrainer.load_checkpoint(ckpath)
        model = RecurrentNetwork(ModelConfig(**ck["model_config"])); model.load_state_dict(ck["model_state"])
        model.eval(); acc = float("nan")
    else:
        mcfg = ModelConfig(**{**C.MODEL.__dict__, "recurrent": True,
                              "n_inputs": task_cfg.n_inputs, "seed": SEED, **mo})
        model = RecurrentNetwork(mcfg)
        tr = LatentTrainer(model, LatentCrossModalTask(task_cfg, seed=SEED),
                           LatentTrainConfig(**{**C.TRAIN.__dict__, "seed": SEED}))
        print(f"  training {name} (g={mcfg.g}) ...")
        acc = tr.train(verbose=False).get("acc", float("nan"))
        tr.save_checkpoint(ckpath)
    return model, task_cfg, acc


def run_config(name, mo, to):
    model, task_cfg, acc = get_net(name, mo, to)
    task_x = LatentCrossModalTask(LatentTaskConfig(**{**task_cfg.__dict__, "block_len_range": C.EXPORT_BLOCK}),
                                  seed=C.SEED + 100)
    exp = LatentRNNSessionExporter(model, task_x, ExportConfig(
        target_deconv_mean=C.TARGET_DECONV_MEAN, observation_noise="poisson", rollout_noise=True, seed=7))
    gdd = exp.build_glm_data_dict(n_streams=N_STREAMS, n_trials=C.EXPORT_N_TRIALS,
                                  rng_seed=2, obs_rng=np.random.default_rng(3))
    gdd_b, per_cell, _ = balance_trials(gdd, keys=("context", "choice", "outcome"),
                                        rng=np.random.default_rng(0))
    rd = GLMReadout(RESULTS, mouse_ID="RNN", date=f"cpl_{name}", config=ReadoutConfig())
    r = rd.fit(glm_data_dict=gdd_b, run_subpop=False, verbose=False)
    cpi, resp = r["cpi"], r["responsive"]
    gain = r["coupling_gain"]
    ok = resp & np.isfinite(cpi) & np.isfinite(gain)
    ac, g = np.abs(cpi)[ok], gain[ok]
    slope = float(np.corrcoef(ac, g)[0, 1]) if ok.sum() > 3 and np.std(ac) > 0 else float("nan")
    ci = r["ci_mask"]; cd = r["cd_mask"]
    ci_g = float(gain[ci].mean()) if ci.any() else float("nan")
    cd_g = float(gain[cd].mean()) if cd.any() else float("nan")

    # leakage diagnostic: fraction of top-5 activity PCs explained by context
    _, Y, meta, _ = rd._load_filtered()
    P = PCA(n_components=5).fit_transform(Y)
    ctx = (meta["context"] == 2).astype(float)
    ctx_r2 = float(max(np.corrcoef(P[:, k], ctx)[0, 1] ** 2 for k in range(5)))

    row = dict(config=name, g=mo.get("g"), acc=round(acc, 3) if acc == acc else "",
               responsive=int(resp.sum()), ci=int(ci.sum()), cd=int(cd.sum()),
               visual_cd=int(((cpi >= 0.8) & resp).sum()),
               audio_cd=int(((cpi <= -0.8) & resp).sum()),
               slope_gain_abscpi=round(slope, 3),
               ci_gain=round(ci_g, 3), cd_gain=round(cd_g, 3),
               ci_gt_cd=(ci_g > cd_g), top_pc_ctx_r2=round(ctx_r2, 3),
               per_cell=per_cell)
    print(f"  {name}: resp={row['responsive']} CI={row['ci']} CD={row['cd']} "
          f"(V{row['visual_cd']}/A{row['audio_cd']}) | slope(gain,|CPI|)={row['slope_gain_abscpi']:+.3f} "
          f"CIgain={row['ci_gain']} CDgain={row['cd_gain']} CI>CD={row['ci_gt_cd']} "
          f"| topPC ctx R²={row['top_pc_ctx_r2']}")
    return row


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--summary", action="store_true"); a = ap.parse_args()
    print("=" * 78)
    print("COUPLING-vs-RECURRENCE SWEEP — target: slope(gain,|CPI|) NEGATIVE (CD<CI), data=-0.27")
    print("=" * 78)
    rows = []
    for name, mo, to in CONFIGS:
        try:
            rows.append(run_config(name, mo, to))
        except Exception as e:
            import traceback; traceback.print_exc(); print(f"  [FAIL] {name}: {e}")
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("\n" + "=" * 78)
    print("SUMMARY — does higher recurrence give the negative (CD<CI) coupling slope?")
    for r in rows:
        flag = "  <-- MATCHES data (CD<CI)" if isinstance(r["slope_gain_abscpi"], float) and r["slope_gain_abscpi"] < 0 else ""
        print(f"  {r['config']:12s} g={r['g']}: slope={r['slope_gain_abscpi']:+.3f} "
              f"(CIgain {r['ci_gain']} vs CDgain {r['cd_gain']}) topPC-ctx-R²={r['top_pc_ctx_r2']}{flag}")
    print(f"\n  wrote {CSV_PATH}")


if __name__ == "__main__":
    main()
