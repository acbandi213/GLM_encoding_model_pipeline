"""
test_balance.py
===============
Cheap, no-retrain solution probe for the audio-CD gap: the export is 64% visual
trials, which biases the joint GLM toward visual context (-> higher FDE_vis ->
visual-CD skew). Roll MORE streams, subsample to an EQUAL visual/audio trial
count, refit the base GLM, and check whether audio-preferring CD units appear.

    python RNN_modeling/analysis/test_balance.py --ckpt latent_v1_recurrent --tag v1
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
from rnn.train_latent import LatentTrainer                          # noqa: E402
from readout.export_latent import LatentRNNSessionExporter, balance_trials  # noqa: E402
from readout.export import ExportConfig                             # noqa: E402
from readout.glm_readout import GLMReadout, ReadoutConfig           # noqa: E402
import configs.latent_network as C                                  # noqa: E402
from core.session_pipeline import get_ci_cd_masks                   # noqa: E402

RESULTS = os.path.join(RNN_ROOT, "results")
CKPT = os.path.join(RESULTS, "checkpoints")


def readout(gdd, date, cfg=None):
    rd = GLMReadout(RESULTS, mouse_ID="RNN", date=date, config=cfg or ReadoutConfig())
    rd.build_stacked(gdd)
    X, Y, meta, pinfo = rd._load_filtered()
    rd._fit(X, Y, meta, dict(pinfo), rd.cfg.base_dir, rd.cfg.base_prefix)
    base = rd._load_model_res(rd.cfg.base_dir, rd.cfg.base_prefix)
    fde = np.asarray(base["test_frac_dev"], float); pc = base["test_frac_dev_per_ctx"]
    fv = np.asarray(pc[1], float); fa = np.asarray(pc[2], float)
    cpi = (fv - fa) / (fv + fa + 1e-9); r = fde > 0.1
    return dict(resp=int(r.sum()), ci=int(((np.abs(cpi) < 0.1) & r).sum()),
                vcd=int(((cpi >= 0.8) & r).sum()), acd=int(((cpi <= -0.8) & r).sum()),
                alean=int(((cpi < -0.3) & r).sum()),
                fv=float(fv[r].mean()), fa=float(fa[r].mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="latent_v1_recurrent")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--streams", type=int, default=16)
    args = ap.parse_args()
    ck = LatentTrainer.load_checkpoint(os.path.join(CKPT, f"{args.ckpt}.pt"))
    model = RecurrentNetwork(ModelConfig(**ck["model_config"])); model.load_state_dict(ck["model_state"]); model.eval()
    task = LatentCrossModalTask(LatentTaskConfig(**{**ck["task_config"], "block_len_range": C.EXPORT_BLOCK}), seed=C.SEED + 100)
    exp = LatentRNNSessionExporter(model, task, ExportConfig(
        target_deconv_mean=C.TARGET_DECONV_MEAN, observation_noise="poisson", rollout_noise=True, seed=7))
    gdd = exp.build_glm_data_dict(n_streams=args.streams, n_trials=C.EXPORT_N_TRIALS,
                                  rng_seed=2, obs_rng=np.random.default_rng(3))
    nctx = np.array([gdd[i]["context"] for i in range(len(gdd))])
    print(f"raw export: {(nctx==1).sum()} visual + {(nctx==2).sum()} audio ({len(gdd)} trials)")

    print("\n[unbalanced] full export:")
    u = readout(gdd, f"bal_{args.tag}_unbal")
    print(f"  resp={u['resp']} CI={u['ci']} | visual-CD={u['vcd']} audio-CD={u['acd']} "
          f"audio-lean={u['alean']} | FDE_vis={u['fv']:.3f} FDE_aud={u['fa']:.3f}")

    # Balanced battery: equal counts per context x choice x outcome cell.
    gdd_b, per_cell, ncells = balance_trials(
        gdd, keys=('context', 'choice', 'outcome'), rng=np.random.default_rng(0), verbose=True)
    print(f"[balanced] {ncells} cells x {per_cell} = {len(gdd_b)} trials "
          f"(equal context/choice/outcome):")
    b = readout(gdd_b, f"bal_{args.tag}_bal")
    print(f"  resp={b['resp']} CI={b['ci']} | visual-CD={b['vcd']} audio-CD={b['acd']} "
          f"audio-lean={b['alean']} | FDE_vis={b['fv']:.3f} FDE_aud={b['fa']:.3f}")
    print("\n  -> " + ("BALANCING SURFACES AUDIO-CD" if b["acd"] > 0
                       else "balancing alone insufficient for audio-CD"))


if __name__ == "__main__":
    main()
