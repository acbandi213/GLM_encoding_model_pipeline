"""
rerun_readout.py
================
Regenerate the committed GLM readout pkls (latent_v1_rec + feedforward twin) with
the current ReadoutConfig — in particular audio_start_position=0 so the audio
stimulus predictor gets the same frame-0 temporal support as visual (§2.1 fix:
surfaces audio-preferring CD units) — and with the leakage-free coupling path.

No RNN retraining: loads the committed checkpoints, re-exports (deterministic),
re-fits the base + coupling + subpop GLMs. Mirrors notebook 04's export_and_read.

    python RNN_modeling/analysis/rerun_readout.py
"""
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
from readout.export_latent import LatentRNNSessionExporter          # noqa: E402
from readout.export import ExportConfig                             # noqa: E402
from readout.glm_readout import GLMReadout, ReadoutConfig           # noqa: E402
import configs.latent_network as C                                  # noqa: E402

RESULTS = os.path.join(RNN_ROOT, "results")
CKPT = os.path.join(RESULTS, "checkpoints")


def load_net(tag):
    ck = LatentTrainer.load_checkpoint(os.path.join(CKPT, f"{C.DATE_TAG}_{tag}.pt"))
    model = RecurrentNetwork(ModelConfig(**ck["model_config"]))
    model.load_state_dict(ck["model_state"]); model.eval()
    task = LatentCrossModalTask(
        LatentTaskConfig(**{**ck["task_config"], "block_len_range": C.EXPORT_BLOCK}),
        seed=C.SEED + 100)
    return model, task


def export_and_read(tag, ckpt_tag, subpop):
    model, task = load_net(ckpt_tag)
    exp = LatentRNNSessionExporter(model, task, ExportConfig(
        target_deconv_mean=C.TARGET_DECONV_MEAN, observation_noise="poisson",
        rollout_noise=True, seed=7))
    gdd = exp.build_glm_data_dict(n_streams=C.EXPORT_N_STREAMS, n_trials=C.EXPORT_N_TRIALS,
                                  rng_seed=2, obs_rng=np.random.default_rng(3))
    rd = GLMReadout(RESULTS, mouse_ID=C.MOUSE_ID, date=C.DATE_TAG + f"_{tag}",
                    config=ReadoutConfig())     # audio_start_position=0 by default now
    res = rd.fit(glm_data_dict=gdd, run_subpop=subpop, verbose=False)
    resp = res["responsive"]
    cpi = res["cpi"]
    vis_cd = int(((cpi >= 0.8) & resp).sum())
    aud_cd = int(((cpi <= -0.8) & resp).sum())
    print(f"  {tag:11s}: responsive={resp.sum():3d} CI={res['ci_mask'].sum():3d} "
          f"CD={res['cd_mask'].sum():3d} (visual+ {vis_cd} / audio- {aud_cd}) "
          f"| median coupling gain={np.median(res['coupling_gain'][resp]) if resp.any() else float('nan'):.3f}")
    return res


def main():
    print("=== re-running readout with audio_start_position=0 (§2.1) + LOO coupling ===")
    export_and_read("rec", "recurrent", subpop=True)
    export_and_read("ff", "feedforward", subpop=False)
    print("done — committed pkls regenerated (latent_v1_rec, latent_v1_ff)")


if __name__ == '__main__':
    main()
