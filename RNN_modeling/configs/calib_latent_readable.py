"""
calib_latent_readable.py
=======================
Parameterized: train one latent recurrent net with a given place-field gain and
auxiliary position-decoding weight, then report steady-state accuracy and the
cross-trial-baseline fraction (lower = more within-trial temporal structure = more
GLM-readable). Prints one RESULT_JSON: line.

  python configs/calib_latent_readable.py --gain 1.5 --lambda_pos 1.0 --n_iter 800
"""
import argparse, json, os, sys
import numpy as np, torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from rnn.task_latent import LatentCrossModalTask, LatentTaskConfig
from rnn.model import RecurrentNetwork, ModelConfig
from rnn.train_latent import LatentTrainer, LatentTrainConfig
from readout.export_latent import LatentRNNSessionExporter
from readout.export import ExportConfig


def baseline_fraction(model, cfg_kwargs, seed=7):
    t = LatentCrossModalTask(LatentTaskConfig(**{**cfg_kwargs, 'block_len_range': (25, 40)}), seed=seed)
    exp = LatentRNNSessionExporter(model, t, ExportConfig(observation_noise='none', rollout_noise=True, seed=seed))
    gdd = exp.build_glm_data_dict(n_streams=8, n_trials=48, rng_seed=2)
    r = np.stack([gdd[i]['neural']['deconv'] for i in range(len(gdd))])
    cv = r.mean(1).var(0); wv = r.mean(0).var(0); act = r.mean((0, 1))
    a = act > act.max() * 0.02
    return float(np.median(cv[a] / (cv[a] + wv[a] + 1e-12))), int(a.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gain', type=float, default=1.5)
    ap.add_argument('--lambda_pos', type=float, default=0.0)
    ap.add_argument('--n_iter', type=int, default=800)
    ap.add_argument('--recurrent', type=int, default=1)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    task_kwargs = dict(coh_scale=0.35, block_len_range=(12, 22),
                       position_mode='placefields', n_place_fields=8, place_field_gain=a.gain)
    task = LatentCrossModalTask(LatentTaskConfig(**task_kwargs), seed=a.seed)
    model = RecurrentNetwork(ModelConfig(n_units=128, n_inputs=task.cfg.n_inputs, seed=a.seed,
                                         recurrent=bool(a.recurrent), recurrent_noise=0.1,
                                         aux_position=(a.lambda_pos > 0)))
    tr = LatentTrainer(model, task, LatentTrainConfig(
        n_iterations=a.n_iter, batch_size=32, rollout_trials=40, tbptt_trials=12,
        lambda_position=a.lambda_pos, log_every=10**9, seed=a.seed), device='cpu')
    tr.train(verbose=False)
    bf, n_active = baseline_fraction(model, task_kwargs, seed=7)
    out = {
        'gain': a.gain, 'lambda_pos': a.lambda_pos, 'recurrent': bool(a.recurrent),
        'steady_acc': round(tr.history['acc_ss'][-1], 4),
        'baseline_fraction': round(bf, 3), 'n_active': n_active,
    }
    print('RESULT_JSON:' + json.dumps(out))


if __name__ == '__main__':
    main()
