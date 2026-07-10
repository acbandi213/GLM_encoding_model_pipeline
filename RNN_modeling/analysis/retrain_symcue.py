"""
retrain_symcue.py
=================
Retrain the latent RNN with the SYMMETRIC two-channel context cue (fixes the
visual-preference bias from the old signed cue) and check whether audio-preferring
CD units (CPI<=-0.8) now appear alongside visual (CPI>=+0.8). No change to the
task's stimulus time courses (already symmetric) — only the cue representation.

Preserves the v1 baseline: new checkpoints/results under tag 'latent_v2sym'.

    python RNN_modeling/analysis/retrain_symcue.py            # gate: rec base only
    python RNN_modeling/analysis/retrain_symcue.py --full     # + ff + coupling + subpop
    python RNN_modeling/analysis/retrain_symcue.py --seed 3   # a different seed
"""
import argparse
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
from rnn.task_latent import LatentCrossModalTask, LatentTaskConfig  # noqa: E402
from rnn.model import RecurrentNetwork, ModelConfig                 # noqa: E402
from rnn.train_latent import LatentTrainer, LatentTrainConfig       # noqa: E402
from readout.export_latent import LatentRNNSessionExporter          # noqa: E402
from readout.export import ExportConfig                             # noqa: E402
from readout.glm_readout import GLMReadout, ReadoutConfig           # noqa: E402
import configs.latent_network as C                                  # noqa: E402
from core.session_pipeline import get_ci_cd_masks                   # noqa: E402

RESULTS = os.path.join(RNN_ROOT, "results")
CKPT = os.path.join(RESULTS, "checkpoints")
DATE_TAG = "latent_v2sym"


def train_net(recurrent, tag, seed):
    ckpath = os.path.join(CKPT, f"{DATE_TAG}_{tag}.pt")
    mcfg = ModelConfig(**{**C.MODEL.__dict__, "recurrent": recurrent,
                          "n_inputs": C.TASK.n_inputs, "seed": seed})
    model = RecurrentNetwork(mcfg)
    task = LatentCrossModalTask(LatentTaskConfig(**C.TASK.__dict__), seed=seed)
    tcfg = LatentTrainConfig(**{**C.TRAIN.__dict__, "seed": seed})
    tr = LatentTrainer(model, task, tcfg)
    print(f"\n=== training {tag} (recurrent={recurrent}, seed={seed}, "
          f"n_inputs={C.TASK.n_inputs}, symmetric cue) ===")
    tr.train(verbose=True)
    tr.save_checkpoint(ckpath)
    print(f"  saved {ckpath}")
    return model


def read_net(model, tag, subpop):
    task = LatentCrossModalTask(
        LatentTaskConfig(**{**C.TASK.__dict__, "block_len_range": C.EXPORT_BLOCK}),
        seed=C.SEED + 100)
    exp = LatentRNNSessionExporter(model, task, ExportConfig(
        target_deconv_mean=C.TARGET_DECONV_MEAN, observation_noise="poisson",
        rollout_noise=True, seed=7))
    gdd = exp.build_glm_data_dict(n_streams=C.EXPORT_N_STREAMS, n_trials=C.EXPORT_N_TRIALS,
                                  rng_seed=2, obs_rng=np.random.default_rng(3))
    date = f"{DATE_TAG}_{tag}"
    rd = GLMReadout(RESULTS, mouse_ID="RNN", date=date, config=ReadoutConfig())
    res = rd.fit(glm_data_dict=gdd, run_subpop=subpop, verbose=False)
    cpi, r = res["cpi"], res["responsive"]
    vis_cd = int(((cpi >= 0.8) & r).sum()); aud_cd = int(((cpi <= -0.8) & r).sum())
    aud_lean = int(((cpi < -0.3) & r).sum())
    print(f"\n  [{tag}] responsive={r.sum()} CI={res['ci_mask'].sum()} "
          f"CD total={res['cd_mask'].sum()} | visual-CD(+)={vis_cd} audio-CD(-)={aud_cd} "
          f"| audio-leaning(CPI<-0.3)={aud_lean}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="also fit ff + coupling + subpop")
    ap.add_argument("--seed", type=int, default=C.SEED)
    args = ap.parse_args()

    model_rec = train_net(True, "recurrent", args.seed)
    print("\n>>> GATE: does the symmetric cue surface audio-CD units? (recurrent base readout)")
    res = read_net(model_rec, "rec", subpop=args.full)

    if args.full:
        model_ff = train_net(False, "feedforward", args.seed)
        read_net(model_ff, "ff", subpop=False)

    cpi, r = res["cpi"], res["responsive"]
    aud_cd = int(((cpi <= -0.8) & r).sum()); vis_cd = int(((cpi >= 0.8) & r).sum())
    print("\n" + "=" * 60)
    print(f"RESULT (symmetric cue, seed {args.seed}): audio-CD={aud_cd}  visual-CD={vis_cd}")
    print("  -> " + ("BALANCED: both audio & visual CD present" if aud_cd > 0 and vis_cd > 0
                      else "still skewed — try more seeds (option B)"))


if __name__ == "__main__":
    main()
